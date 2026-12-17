"""Metricas e campos de diagramas da verificacao subsazonal."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr
from sklearn.metrics import roc_auc_score

from .cross_validation import (
    CrossValidationContext,
    concatenate_fold_targets,
)


FORECAST_PRODUCTS = frozenset(
    {"total", "anomaly", "above_mean", "below_tinf", "above_tsup"}
)
METRIC_NAMES = (
    "corskill",
    "arocmed",
    "aroctinf",
    "aroctsup",
    "mssskill",
    "msssfase",
    "msssamplitude",
    "bias",
)
DIAGRAM_FIELD_NAMES = (
    "probmed",
    "probtinf",
    "probtsup",
    "binobsmed",
    "binobstinf",
    "binobstsup",
)


def build_observation_reference(
    context: CrossValidationContext,
    calibration: str,
) -> dict[str, xr.DataArray]:
    """Monta os 18 alvos observados e seus limiares fora da amostra."""

    if calibration not in {"nocalib", "regr", "cox"}:
        raise ValueError(f"Calibracao invalida: {calibration}")
    center_name = "median" if calibration == "cox" else "mean"
    by_product: dict[str, list[xr.DataArray]] = {
        name: [] for name in ("total", "anomaly", "center", "tinf", "tsup")
    }

    for fold_context in context.folds:
        target = fold_context.observation.target
        statistics = fold_context.observation_statistics
        required = {center_name, "tinf", "tsup"}
        if missing := required - set(statistics):
            raise ValueError(
                "Estatisticas observacionais ausentes: "
                + ", ".join(sorted(missing))
            )
        center = target * 0 + statistics[center_name]
        by_product["total"].append(target)
        by_product["anomaly"].append(target - statistics[center_name])
        by_product["center"].append(center)
        by_product["tinf"].append(target * 0 + statistics["tinf"])
        by_product["tsup"].append(target * 0 + statistics["tsup"])

    observations = {
        product: concatenate_fold_targets(values, context.plan)
        for product, values in by_product.items()
    }
    for product, values in observations.items():
        values.name = product
        values.attrs.update(
            reference="observation",
            central_threshold=center_name,
            cross_validation="grouped_leave_one_year_out",
        )
    return observations


def compute_verification_metrics(
    forecast: Mapping[str, xr.DataArray],
    observations: Mapping[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    """Calcula as oito metricas usadas pela verificacao seasonal."""

    _validate_inputs(forecast, observations)
    aligned = _align_inputs(forecast, observations)
    fcst_anomaly = aligned["forecast_anomaly"]
    obs_anomaly = aligned["observation_anomaly"]
    correlation = compute_correlation_skill(obs_anomaly, fcst_anomaly)
    phase, amplitude = compute_msss_phase_amplitude(
        fcst_anomaly,
        obs_anomaly,
        correlation,
    )
    events = _observed_events(aligned)

    metrics = {
        "corskill": correlation,
        "arocmed": compute_auroc(events["central"], aligned["above_mean"]),
        "aroctinf": compute_auroc(events["lower"], aligned["below_tinf"]),
        "aroctsup": compute_auroc(events["upper"], aligned["above_tsup"]),
        "mssskill": compute_msss(fcst_anomaly, obs_anomaly),
        "msssfase": phase,
        "msssamplitude": amplitude,
        "bias": compute_bias(aligned["forecast_total"], aligned["observation_total"]),
    }
    for name, values in metrics.items():
        values.name = name
        values.attrs["verification_sample_size"] = forecast["total"].sizes["time"]
    return metrics


def build_diagram_fields(
    forecast: Mapping[str, xr.DataArray],
    observations: Mapping[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    """Preserva probabilidades e eventos para confiabilidade e curva ROC."""

    _validate_inputs(forecast, observations)
    aligned = _align_inputs(forecast, observations)
    events = _observed_events(aligned)
    fields = {
        "probmed": aligned["above_mean"],
        "probtinf": aligned["below_tinf"],
        "probtsup": aligned["above_tsup"],
        "binobsmed": events["central"],
        "binobstinf": events["lower"],
        "binobstsup": events["upper"],
    }
    for name, values in fields.items():
        values.name = name
        values.attrs["verification_sample_size"] = forecast["total"].sizes["time"]
    return fields


def compute_correlation_skill(
    observation_anomaly: xr.DataArray,
    forecast_anomaly: xr.DataArray,
) -> xr.DataArray:
    observation_anomaly, forecast_anomaly = xr.align(
        observation_anomaly,
        forecast_anomaly,
        join="exact",
    )
    valid = observation_anomaly.notnull() & forecast_anomaly.notnull()
    correlation = xr.corr(
        forecast_anomaly.where(valid),
        observation_anomaly.where(valid),
        dim="time",
    )
    return correlation.where(valid.sum("time") >= 3).clip(min=0)


def compute_auroc(
    binary_observation: xr.DataArray,
    probability: xr.DataArray,
) -> xr.DataArray:
    binary_observation, probability = xr.align(
        binary_observation,
        probability,
        join="exact",
    )
    return xr.apply_ufunc(
        _roc_auc_1d,
        binary_observation,
        probability,
        input_core_dims=[["time"], ["time"]],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )


def compute_msss(
    forecast_anomaly: xr.DataArray,
    observation_anomaly: xr.DataArray,
) -> xr.DataArray:
    forecast_anomaly, observation_anomaly = xr.align(
        forecast_anomaly,
        observation_anomaly,
        join="exact",
    )
    valid = forecast_anomaly.notnull() & observation_anomaly.notnull()
    forecast_mse = (
        (forecast_anomaly - observation_anomaly).where(valid) ** 2
    ).mean("time", skipna=True)
    reference_mse = (observation_anomaly.where(valid) ** 2).mean(
        "time",
        skipna=True,
    )
    return (1 - forecast_mse / reference_mse.where(reference_mse > 0)).where(
        valid.sum("time") >= 1
    )


def compute_bias(
    forecast_total: xr.DataArray,
    observation_total: xr.DataArray,
) -> xr.DataArray:
    forecast_total, observation_total = xr.align(
        forecast_total,
        observation_total,
        join="exact",
    )
    valid = forecast_total.notnull() & observation_total.notnull()
    return (forecast_total - observation_total).where(valid).mean(
        "time",
        skipna=True,
    ).where(valid.sum("time") >= 1)


def compute_msss_phase_amplitude(
    forecast_anomaly: xr.DataArray,
    observation_anomaly: xr.DataArray,
    correlation: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    forecast_anomaly, observation_anomaly = xr.align(
        forecast_anomaly,
        observation_anomaly,
        join="exact",
    )
    valid = forecast_anomaly.notnull() & observation_anomaly.notnull()
    forecast_std = forecast_anomaly.where(valid).std("time", skipna=True)
    observation_std = observation_anomaly.where(valid).std("time", skipna=True)
    ratio = forecast_std / observation_std.where(observation_std > 0)
    return 2 * ratio * correlation, ratio**2


def _roc_auc_1d(
    binary_observation: np.ndarray,
    probability: np.ndarray,
) -> float:
    valid = np.isfinite(binary_observation) & np.isfinite(probability)
    if valid.sum() < 3:
        return np.nan
    binary = binary_observation[valid].astype(int)
    if np.unique(binary).size < 2:
        return np.nan
    try:
        return float(roc_auc_score(binary, probability[valid]))
    except ValueError:
        return np.nan


def _validate_inputs(
    forecast: Mapping[str, xr.DataArray],
    observations: Mapping[str, xr.DataArray],
) -> None:
    if missing := FORECAST_PRODUCTS - set(forecast):
        raise ValueError("Produtos de forecast ausentes: " + ", ".join(sorted(missing)))
    required_observations = {"total", "anomaly", "center", "tinf", "tsup"}
    if missing := required_observations - set(observations):
        raise ValueError(
            "Campos observacionais ausentes: " + ", ".join(sorted(missing))
        )
    for label, fields in (("forecast", forecast), ("observacao", observations)):
        for name, values in fields.items():
            if set(values.dims) != {"period", "time", "lat", "lon"}:
                raise ValueError(f"Dimensoes invalidas em {label}/{name}: {values.dims}")


def _align_inputs(
    forecast: Mapping[str, xr.DataArray],
    observations: Mapping[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    names = (
        "forecast_total",
        "forecast_anomaly",
        "above_mean",
        "below_tinf",
        "above_tsup",
        "observation_total",
        "observation_anomaly",
        "center",
        "tinf",
        "tsup",
    )
    values = (
        forecast["total"],
        forecast["anomaly"],
        forecast["above_mean"],
        forecast["below_tinf"],
        forecast["above_tsup"],
        observations["total"],
        observations["anomaly"],
        observations["center"],
        observations["tinf"],
        observations["tsup"],
    )
    try:
        aligned = xr.align(*values, join="exact", copy=False)
    except ValueError as exc:
        raise ValueError("Forecast e observacoes possuem coordenadas incompativeis") from exc
    return dict(zip(names, aligned, strict=True))


def _observed_events(fields: Mapping[str, xr.DataArray]) -> dict[str, xr.DataArray]:
    total = fields["observation_total"]
    valid = total.notnull()
    return {
        "central": xr.where(valid & fields["center"].notnull(), total >= fields["center"], np.nan),
        "lower": xr.where(valid & fields["tinf"].notnull(), total <= fields["tinf"], np.nan),
        "upper": xr.where(valid & fields["tsup"].notnull(), total >= fields["tsup"], np.nan),
    }
