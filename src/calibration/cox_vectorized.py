"""Experimental batched Cox: one covariate, unit weights, all events observed.

Columns are independent locations. Unsupported/unstable columns are evaluated
by the existing fitter. This engine is opt-in; it does not replace lifelines.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, wait
from functools import lru_cache
import hashlib
import inspect
import logging

import numpy as np
import pandas as pd
from lifelines.fitters.coxph_fitter import SemiParametricPHFitter
from lifelines.utils import StepSizer

from .cox_fitter import optimized_fitter_supported

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def vectorized_supported():
    sources = (
        (SemiParametricPHFitter, '_newton_raphson_for_efron_model', 'b4f2a8c727b9069d498f4475863bd472fb2eeae5eaa0d5b75de3bae1c1ae60a3'),
        (SemiParametricPHFitter, '_compute_baseline_hazard', 'd7e81c8de1dec13fe9f6aef983cfde9cf465543cf8b6f16ccd22241faaf335a4'),
        (StepSizer, 'update', 'd2ed74c2e61df430a9914cc47fd5f476ca0fedd418d6c108de577cefc736c0cb'),
    )
    try:
        return optimized_fitter_supported() and all(
            hashlib.sha256(inspect.getsource(getattr(cls, name)).encode()).hexdigest() == expected
            for cls, name, expected in sources)
    except (AttributeError, OSError, TypeError):
        return False


def _tie_layout(times):
    n, p = times.shape
    rank = np.arange(n)[:, None]
    starts = np.vstack([np.ones((1, p), dtype=bool), times[1:] != times[:-1]])
    ends = np.vstack([times[:-1] != times[1:], np.ones((1, p), dtype=bool)])
    first = np.maximum.accumulate(np.where(starts, rank, 0), axis=0)
    last = np.minimum.accumulate(np.where(ends, rank, n - 1)[::-1], axis=0)[::-1]
    fraction = (rank - first) / (last - first + 1)
    return first, last, fraction


def efron_derivatives(x, times, beta, layout=None):
    """Efron Hessian, gradient and log likelihood, independently per column.

    Every sample is an observed event with weight one, exactly as _fit_survival.
    x and times must be sorted together by ascending observation in each column.
    """
    first, last, fraction = _tie_layout(times) if layout is None else layout
    scores = np.exp(x * beta[None, :])
    weighted_x = scores * x
    weighted_xx = weighted_x * x

    def risks(values):
        suffix = np.vstack([np.cumsum(values[::-1], axis=0)[::-1], np.zeros((1, values.shape[1]))])
        risk = np.take_along_axis(suffix, first, axis=0)
        tied = risk - np.take_along_axis(suffix, last + 1, axis=0)
        return risk - fraction * tied

    denom = risks(scores)
    numer = risks(weighted_x)
    second = risks(weighted_xx)
    expected_x = numer / denom
    gradient = np.sum(x, axis=0) - np.sum(expected_x, axis=0)
    hessian = np.sum(expected_x * expected_x - second / denom, axis=0)
    likelihood = beta * np.sum(x, axis=0) - np.sum(np.log(denom), axis=0)
    return hessian, gradient, likelihood


def fit_survival_block(observations, hindcast_anomaly):
    """Return the same (coefficient, curve x, survival) contract for each point."""
    observations = np.asarray(observations, dtype=float)
    hindcast_anomaly = np.asarray(hindcast_anomaly, dtype=float)
    if observations.ndim != 2 or observations.shape != hindcast_anomaly.shape:
        raise ValueError('Entradas do bloco Cox devem ter forma (amostras, pontos) identica')
    paired = np.isfinite(observations) & np.isfinite(hindcast_anomaly)
    if paired.all():
        return _fit_complete_survival_block(observations, hindcast_anomaly)

    # Fit together points with the same valid dates, retaining the original pairs.
    masks, groups = np.unique(paired.T, axis=0, return_inverse=True)
    fits = [None] * observations.shape[1]
    stats = dict(points=len(fits), vectorized=0, fallback=0, fallback_reasons={}, max_iterations=0)
    for index, rows in enumerate(masks):
        columns = np.flatnonzero(groups == index)
        block, summary = _fit_complete_survival_block(
            observations[np.ix_(rows, columns)], hindcast_anomaly[np.ix_(rows, columns)],
        )
        for column, fit in zip(columns, block):
            fits[column] = fit
        for key in ('vectorized', 'fallback'):
            stats[key] += summary[key]
        for reason, count in summary['fallback_reasons'].items():
            stats['fallback_reasons'][reason] = stats['fallback_reasons'].get(reason, 0) + count
        stats['max_iterations'] = max(stats['max_iterations'], summary['max_iterations'])
    return fits, stats


def _fit_complete_survival_block(observations, hindcast_anomaly):
    from .cox import MIN_COX_PAIRS, _fit_survival
    n, p = observations.shape
    fits = [None] * p
    reasons = np.full(p, '', dtype=object)
    iterations = np.zeros(p, dtype=int)
    if n < MIN_COX_PAIRS:
        reasons[:] = 'insufficient_pairs'
    elif not vectorized_supported():
        reasons[:] = 'unsupported'
    candidates = np.flatnonzero(reasons == '')
    if candidates.size:
        order = np.argsort(observations[:, candidates], axis=0, kind='stable')
        times = np.take_along_axis(observations[:, candidates], order, axis=0)
        raw = np.take_along_axis(hindcast_anomaly[:, candidates], order, axis=0)
        # pandas uses the same mean/std(ddof=1) convention as the stock fitter.
        frame = pd.DataFrame(raw)
        mean, std = frame.mean().to_numpy(), frame.std(ddof=1).to_numpy()
        good = np.isfinite(std) & (std > 0) & (std * std >= 1e-4)
        reasons[candidates[~good]] = 'low_variance'
        ids = candidates[good]
        times, raw, mean, std = times[:, good], raw[:, good], mean[good], std[good]
        with np.errstate(all='ignore'):
            x = (raw - mean) / std
            layout = _tie_layout(times)
            count = len(ids)
            beta, delta, previous = np.zeros(count), np.zeros(count), np.zeros(count)
            active = np.ones(count, dtype=bool)
            sizers = [StepSizer(0.95) for _ in range(count)]
            steps = np.full(count, 0.95)
            for iteration in range(1, 501):
                indices = np.flatnonzero(active)
                if not len(indices):
                    break
                beta[indices] += steps[indices] * delta[indices]
                subset_layout = tuple(v[:, indices] for v in layout)
                hessian, gradient, likelihood = efron_derivatives(x[:, indices], times[:, indices], beta[indices], subset_layout)
                update = gradient / -hessian
                valid = (np.isfinite(hessian) & np.isfinite(gradient) & np.isfinite(likelihood)
                         & np.isfinite(update) & (hessian < 0))
                failed = indices[~valid]
                reasons[ids[failed]] = 'numerical'
                active[failed] = False
                for local, position in enumerate(indices):
                    iterations[ids[position]] = iteration
                    if not valid[local]:
                        continue
                    norm = abs(update[local])
                    ll = likelihood[local]
                    decrement = gradient[local] * update[local] / 2
                    converged = (norm < 1e-7 or
                                 (previous[position] != 0 and abs(ll - previous[position]) / -previous[position] < 1e-9)
                                 or decrement < 1e-7)
                    if converged:
                        active[position] = False
                        if norm > 0.1:
                            reasons[ids[position]] = 'nonunique'
                    elif (iteration >= 500 or steps[position] <= 1e-5
                          or (abs(ll) < 1e-4 and norm > 1)):
                        active[position] = False
                        reasons[ids[position]] = 'convergence'
                    delta[position] = update[local]
                    previous[position] = ll
                    steps[position] = sizers[position].update(norm).next()
            # Breslow baseline, as in lifelines; Efron above is used for fitting.
            for position, point in enumerate(ids):
                if reasons[point]:
                    continue
                values, starts, counts = np.unique(times[:, position], return_index=True, return_counts=True)
                scores = np.exp(x[:, position] * beta[position])
                grouped = np.add.reduceat(scores, starts)
                risk = np.cumsum(grouped[::-1])[::-1]
                survival = np.exp(-np.cumsum(counts / risk))
                coefficient = beta[position] / std[position]
                if not np.isfinite(coefficient) or not np.isfinite(survival).all():
                    reasons[point] = 'baseline'
                else:
                    fits[point] = (float(coefficient), values, survival)
    for point in range(p):
        if fits[point] is None:
            fits[point] = _fit_survival(observations[:, point], hindcast_anomaly[:, point])
            if not reasons[point]:
                reasons[point] = 'numerical'
    reason_counts = {str(reason): int(np.sum(reasons == reason)) for reason in np.unique(reasons) if reason}
    return fits, dict(points=p, vectorized=int(np.sum(reasons == '')),
                      fallback=int(np.sum(reasons != '')), fallback_reasons=reason_counts,
                      max_iterations=int(iterations.max()) if p else 0)


def _process_block(start, observations, anomaly, fields, compute_precipitation):
    from .cox import _products_from_survival
    fits, stats = fit_survival_block(observations, anomaly)
    products = []
    for point, (coefficient, values, survival) in enumerate(fits):
        products.append(_products_from_survival(
            coefficient, values, survival, observations.shape[0],
            fields['forecast_anomaly'][point], fields['observation_median'][point],
            fields['observation_tinf'][point], fields['observation_tsup'][point],
            compute_precipitation=compute_precipitation))
    return start, products, stats


def compute_vectorized_outputs(inputs, compute_precipitation=False, *, executor=None, block_size=256):
    from .cox import _initialize_outputs, CURVE_PRODUCTS
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('Tamanho do bloco Cox deve ser inteiro positivo')
    outputs = _initialize_outputs(inputs, compute_precipitation)
    n = inputs['sample_size']
    total = len(inputs['lat']) * len(inputs['lon'])
    obs = inputs['observations'].reshape(n, total)
    hc = inputs['hindcast_anomaly'].reshape(n, total)
    fields = {key: inputs[key].reshape(total) for key in
              ['forecast_anomaly', 'observation_median', 'observation_tinf', 'observation_tsup']}
    totals = dict(points=0, vectorized=0, fallback=0, fallback_reasons={}, max_iterations=0)

    def arguments(start):
        end = min(start + block_size, total)
        return (start, obs[:, start:end], hc[:, start:end],
                {key: value[start:end] for key, value in fields.items()}, compute_precipitation)

    def store(result):
        start, products, stats = result
        for offset, point in enumerate(products):
            for key, value in point.items():
                if key in CURVE_PRODUCTS:
                    outputs[key].reshape(n, total)[:, start + offset] = value
                else:
                    outputs[key].reshape(total)[start + offset] = value
        for key in ['points', 'vectorized', 'fallback']:
            totals[key] += stats[key]
        totals['max_iterations'] = max(totals['max_iterations'], stats['max_iterations'])
        for reason, count in stats['fallback_reasons'].items():
            totals['fallback_reasons'][reason] = totals['fallback_reasons'].get(reason, 0) + count

    starts = iter(range(0, total, block_size))
    if executor is None:
        for start in starts:
            store(_process_block(*arguments(start)))
    else:
        pending = set()
        limit = max(1, 2 * getattr(executor, '_max_workers', 1))
        for _ in range(limit):
            start = next(starts, None)
            if start is None:
                break
            pending.add(executor.submit(_process_block, *arguments(start)))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                store(future.result())
                start = next(starts, None)
                if start is not None:
                    pending.add(executor.submit(_process_block, *arguments(start)))
    logger.info('Cox vetorizado experimental: %s', totals)
    return outputs, totals
