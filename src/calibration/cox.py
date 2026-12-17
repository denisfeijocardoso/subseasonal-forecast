from __future__ import annotations

from concurrent.futures import Executor, as_completed
import os
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from .cox_fitter import create_cox_fitter
from .regr import PRECIPITATION_PERCENTILES, PRECIPITATION_THRESHOLDS
from .statistics import (
    align_calibration_samples,
    compute_most_likely_terciles,
    stack_calibration_samples,
)


SCALAR_PRODUCTS = (
    "coef_beta",
    "total",
    "anomaly",
    "iqr",
    "above_median",
    "below_tinf",
    "above_tinf",
    "below_tsup",
    "above_tsup",
    "prob_central",
)
CURVE_PRODUCTS = ("varx", "proby_clim", "proby_forecast")


def prepare_survival_curve(
    values: np.ndarray,
    survival: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Limpa e ordena a curva, como na preparacao do seasonal."""

    values = np.asarray(values, dtype=float)
    survival = np.asarray(survival, dtype=float)
    valid = np.isfinite(values) & np.isfinite(survival)
    values = values[valid]
    survival = survival[valid]
    if values.size == 0:
        return values, survival

    order = np.argsort(values)
    values = values[order]
    survival = survival[order]
    return values, survival


def interpolate_curve(
    vetorx: np.ndarray,
    prob: np.ndarray,
    target: float,
    *,
    inverse: bool = False,
    alongar: bool = True,
    use_cdf: bool = True,
    verbose: bool = False,
) -> float:
    """Interpola a curva com a mesma regra usada no modulo seasonal."""

    vetorx = np.asarray(vetorx, dtype=float)
    prob = np.asarray(prob, dtype=float)
    mask = np.isfinite(vetorx) & np.isfinite(prob)
    vetorx = vetorx[mask]
    prob = prob[mask]
    if vetorx.size == 0:
        return np.nan

    order = np.argsort(vetorx)
    vetorx = vetorx[order]
    prob = prob[order]
    curva = 1 - prob if use_cdf else prob

    if alongar:
        xmin = vetorx.min()
        xmax = vetorx.max()
        delta = max(0.01 * abs(xmax - xmin), 1e-10)
        extremos = [0, 1] if use_cdf else [1, 0]
        curva = np.concatenate(([extremos[0]], curva, [extremos[1]]))
        vetorx = np.concatenate(([xmin - delta], vetorx, [xmax + delta]))

    if inverse:
        mask = np.concatenate(([True], np.diff(curva) != 0))
        curva = curva[mask]
        vetorx = vetorx[mask]
        if curva.size > 1 and curva[0] > curva[-1]:
            curva = curva[::-1]
            vetorx = vetorx[::-1]
        if curva.size == 0:
            return np.nan
        target = np.clip(target, curva.min(), curva.max())
        return float(np.interp(target, curva, vetorx))

    target = np.clip(target, vetorx.min(), vetorx.max())
    return float(np.clip(np.interp(target, vetorx, curva), 0, 1))


def _pad_to_sample_size(values: np.ndarray, sample_size: int) -> np.ndarray:
    padded = np.full(sample_size, np.nan)
    size = min(len(values), sample_size)
    padded[:size] = values[:size]
    return padded


MIN_COX_PAIRS = 3


def _fit_survival(
    observations: np.ndarray,
    hindcast_anomaly: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    paired = np.isfinite(observations) & np.isfinite(hindcast_anomaly)
    if np.count_nonzero(paired) < MIN_COX_PAIRS:
        return np.nan, np.empty(0), np.empty(0)
    observations = observations[paired]
    hindcast_anomaly = hindcast_anomaly[paired]
    frame = pd.DataFrame(
        {
            "observation": observations,
            "hindcast_anomaly": hindcast_anomaly,
            "event": np.ones(observations.size),
        }
    )
    try:
        model = create_cox_fitter()
        model.fit(
            frame,
            duration_col="observation",
            event_col="event",
        )
        coefficient = float(model.params_["hindcast_anomaly"])
        baseline = model.baseline_survival_
        values = baseline.index.to_numpy(dtype=float)
        survival = baseline.iloc[:, 0].to_numpy(dtype=float)
        return coefficient, values, survival
    except Exception:
        fallback = pd.Series(
            np.linspace(1, 0, len(frame)),
            index=np.sort(frame["observation"]),
        )
        return 0.0, fallback.index.to_numpy(), fallback.to_numpy()


def compute_cox_gridpoint(
    observations: np.ndarray,
    hindcast_anomaly: np.ndarray,
    forecast_anomaly: float,
    observation_median: float,
    observation_tinf: float,
    observation_tsup: float,
    *,
    compute_precipitation: bool = False,
) -> dict[str, Any]:
    """Ajusta Cox e calcula os produtos para um ponto de grade."""

    observations = np.asarray(observations, dtype=float)
    hindcast_anomaly = np.asarray(hindcast_anomaly, dtype=float)
    sample_size = observations.size
    if observations.shape != hindcast_anomaly.shape:
        raise ValueError("Observacao e hindcast possuem amostras incompativeis")

    coefficient, values, climatological_survival = _fit_survival(
        observations,
        hindcast_anomaly,
    )
    return _products_from_survival(
        coefficient, values, climatological_survival, sample_size,
        forecast_anomaly, observation_median, observation_tinf, observation_tsup,
        compute_precipitation=compute_precipitation,
    )


def _products_from_survival(
    coefficient, values, climatological_survival, sample_size,
    forecast_anomaly, observation_median, observation_tinf, observation_tsup,
    *, compute_precipitation=False,
):
    """Product formulas shared unchanged by the original and experimental engines."""
    relative_risk = np.exp(coefficient * forecast_anomaly)
    forecast_survival = climatological_survival ** relative_risk

    median = interpolate_curve(
        values, forecast_survival, 0.5, inverse=True, use_cdf=False
    )
    quartile1 = interpolate_curve(
        values, forecast_survival, 0.75, inverse=True, use_cdf=False
    )
    quartile3 = interpolate_curve(
        values, forecast_survival, 0.25, inverse=True, use_cdf=False
    )
    above_median = interpolate_curve(
        values, forecast_survival, observation_median, use_cdf=False
    )
    above_tinf = interpolate_curve(
        values, forecast_survival, observation_tinf, use_cdf=False
    )
    above_tsup = interpolate_curve(
        values, forecast_survival, observation_tsup, use_cdf=False
    )
    below_tinf = 1 - above_tinf
    below_tsup = 1 - above_tsup

    result = {
        "varx": _pad_to_sample_size(values, sample_size),
        "proby_clim": _pad_to_sample_size(climatological_survival, sample_size),
        "proby_forecast": _pad_to_sample_size(forecast_survival, sample_size),
        "coef_beta": coefficient,
        "total": median,
        "anomaly": median - observation_median,
        "iqr": quartile3 - quartile1,
        "above_median": above_median,
        "below_tinf": below_tinf,
        "above_tinf": above_tinf,
        "below_tsup": below_tsup,
        "above_tsup": above_tsup,
        "prob_central": below_tsup - below_tinf,
    }

    if compute_precipitation:
        for percentile in PRECIPITATION_PERCENTILES:
            result[f"percent{percentile}"] = interpolate_curve(
                values,
                forecast_survival,
                percentile / 100,
                inverse=True,
                use_cdf=True,
            )
        for threshold in PRECIPITATION_THRESHOLDS:
            result[f"prob{threshold}mm"] = interpolate_curve(
                values,
                forecast_survival,
                float(threshold),
                use_cdf=False,
            )
    return result


def prepare_cox_inputs(
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
    realtime_forecast: xr.DataArray,
    period: str,
) -> dict[str, Any]:
    """Prepara arrays NumPy alinhados para um periodo."""

    required_obs = {"total", "median", "tinf", "tsup"}
    required_hcst = {"mean", "anom"}
    if missing := required_obs - set(observation_statistics):
        raise ValueError("Estatisticas observacionais ausentes: " + ", ".join(sorted(missing)))
    if missing := required_hcst - set(hindcast_statistics):
        raise ValueError("Estatisticas de hindcast ausentes: " + ", ".join(sorted(missing)))

    observations, hindcast_anomaly = align_calibration_samples(
        observation_statistics["total"],
        hindcast_statistics["anom"],
    )
    observations = stack_calibration_samples(observations).sel(period=period, drop=True)
    hindcast_anomaly = stack_calibration_samples(hindcast_anomaly).sel(
        period=period,
        drop=True,
    )
    fields = [
        realtime_forecast.sel(period=period, drop=True),
        hindcast_statistics["mean"].sel(period=period, drop=True),
        observation_statistics["median"].sel(period=period, drop=True),
        observation_statistics["tinf"].sel(period=period, drop=True),
        observation_statistics["tsup"].sel(period=period, drop=True),
    ]
    try:
        forecast, hcst_mean, obs_median, obs_tinf, obs_tsup = xr.align(
            *fields,
            join="exact",
        )
        observations, hindcast_anomaly, forecast = xr.align(
            observations,
            hindcast_anomaly,
            forecast,
            join="exact",
        )
    except ValueError as exc:
        raise ValueError("Entradas Cox possuem coordenadas incompativeis") from exc

    return {
        "observations": observations.transpose("sample", "lat", "lon").to_numpy(),
        "hindcast_anomaly": hindcast_anomaly.transpose("sample", "lat", "lon").to_numpy(),
        "forecast_anomaly": (forecast - hcst_mean).transpose("lat", "lon").to_numpy(),
        "observation_median": obs_median.transpose("lat", "lon").to_numpy(),
        "observation_tinf": obs_tinf.transpose("lat", "lon").to_numpy(),
        "observation_tsup": obs_tsup.transpose("lat", "lon").to_numpy(),
        "lat": forecast.coords["lat"].to_numpy(),
        "lon": forecast.coords["lon"].to_numpy(),
        "sample_size": observations.sizes["sample"],
    }


def process_latitude(
    latitude_index: int,
    inputs: dict[str, Any],
    compute_precipitation: bool,
) -> tuple[int, list[dict[str, Any]]]:
    """Processa todos os pontos de uma latitude."""

    results = [
        compute_cox_gridpoint(
            inputs["observations"][:, latitude_index, longitude_index],
            inputs["hindcast_anomaly"][:, latitude_index, longitude_index],
            inputs["forecast_anomaly"][latitude_index, longitude_index],
            inputs["observation_median"][latitude_index, longitude_index],
            inputs["observation_tinf"][latitude_index, longitude_index],
            inputs["observation_tsup"][latitude_index, longitude_index],
            compute_precipitation=compute_precipitation,
        )
        for longitude_index in range(len(inputs["lon"]))
    ]
    return latitude_index, results


def _product_names(compute_precipitation: bool) -> tuple[str, ...]:
    if not compute_precipitation:
        return SCALAR_PRODUCTS
    return SCALAR_PRODUCTS + tuple(
        [f"percent{value}" for value in PRECIPITATION_PERCENTILES]
        + [f"prob{value}mm" for value in PRECIPITATION_THRESHOLDS]
    )


def _initialize_outputs(
    inputs: dict[str, Any],
    compute_precipitation: bool,
) -> dict[str, np.ndarray]:
    spatial_shape = (len(inputs["lat"]), len(inputs["lon"]))
    outputs = {
        name: np.full(spatial_shape, np.nan)
        for name in _product_names(compute_precipitation)
    }
    outputs.update(
        {
            name: np.full((inputs["sample_size"], *spatial_shape), np.nan)
            for name in CURVE_PRODUCTS
        }
    )
    return outputs


def _store_latitude(
    outputs: dict[str, np.ndarray],
    latitude_index: int,
    results: list[dict[str, Any]],
) -> None:
    for longitude_index, point in enumerate(results):
        for name, value in point.items():
            if name in CURVE_PRODUCTS:
                outputs[name][:, latitude_index, longitude_index] = value
            else:
                outputs[name][latitude_index, longitude_index] = value


def compute_cox_period(
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
    realtime_forecast: xr.DataArray,
    period: str,
    variable: str,
    *,
    executor: Executor | None = None,
    backend: str = "vectorized",
    block_size: int = 256,
) -> dict[str, xr.DataArray]:
    """Calcula Cox para um periodo, sequencialmente ou com executor."""

    if variable not in {"prec", "t2mt"}:
        raise ValueError(f"Variavel invalida: {variable}")
    inputs = prepare_cox_inputs(
        observation_statistics,
        hindcast_statistics,
        realtime_forecast,
        period,
    )

    # Produtos adicionais de precipitacao permanecem implementados em
    # compute_cox_gridpoint(), mas nao entram nos resultados subsazonais por
    # enquanto. Para reativa-los, usar: compute_precipitation = variable == "prec"
    
    compute_precipitation = False
    if backend not in {"legacy", "vectorized"}:
        raise ValueError(f"Motor Cox invalido: {backend}")
    outputs = _initialize_outputs(inputs, compute_precipitation) if backend == "legacy" else None

    if backend == "vectorized":
        from .cox_vectorized import compute_vectorized_outputs
        outputs, _ = compute_vectorized_outputs(inputs, compute_precipitation,
                                                 executor=executor, block_size=block_size)
    elif executor is None:
        latitude_results = (
            process_latitude(index, inputs, compute_precipitation)
            for index in range(len(inputs["lat"]))
        )
        for latitude_index, results in latitude_results:
            _store_latitude(outputs, latitude_index, results)
    else:
        futures = [
            executor.submit(process_latitude, index, inputs, compute_precipitation)
            for index in range(len(inputs["lat"]))
        ]
        for future in as_completed(futures):
            latitude_index, results = future.result()
            _store_latitude(outputs, latitude_index, results)

    converted = {}
    for name, values in outputs.items():
        if name in CURVE_PRODUCTS:
            converted[name] = xr.DataArray(
                values,
                dims=("event", "lat", "lon"),
                coords={
                    "event": range(inputs["sample_size"]),
                    "lat": inputs["lat"],
                    "lon": inputs["lon"],
                },
                name=name,
            )
        else:
            converted[name] = xr.DataArray(
                values,
                dims=("lat", "lon"),
                coords={"lat": inputs["lat"], "lon": inputs["lon"]},
                name=name,
            )
    return converted


def get_cox_results(
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
    realtime_forecast: xr.DataArray,
    variable: str,
    *,
    executor: Executor | None = None,
    backend: str | None = None,
    block_size: int | None = None,
) -> dict[str, xr.DataArray]:
    """Calcula os produtos Cox para todos os periodos."""

    backend = os.environ.get("SUBSEASONAL_COX_BACKEND", "vectorized") if backend is None else backend
    block_size = int(os.environ.get("SUBSEASONAL_COX_BLOCK_SIZE", "256")) if block_size is None else block_size
    if backend not in {"legacy", "vectorized"}:
        raise ValueError(f"Motor Cox invalido: {backend}")
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("Tamanho do bloco Cox deve ser inteiro positivo")
    periods = realtime_forecast.coords["period"].to_numpy().tolist()
    period_results = {
        period: compute_cox_period(
            observation_statistics,
            hindcast_statistics,
            realtime_forecast,
            period,
            variable,
            executor=executor,
            backend=backend, block_size=block_size,
        )
        for period in periods
    }
    product_names = next(iter(period_results.values()))
    results = {
        name: xr.concat(
            [
                period_results[period][name].expand_dims(period=[period])
                for period in periods
            ],
            dim="period",
        )
        for name in product_names
    }
    results["mlterciles"] = compute_most_likely_terciles(
        results["below_tinf"],
        results["prob_central"],
        results["above_tsup"],
    )
    return results
