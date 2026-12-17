from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.special import ndtr, ndtri

from .statistics import (
    compute_anomaly_correlation,
    compute_most_likely_terciles,
)


PRECIPITATION_PERCENTILES = (20, 50, 80)
PRECIPITATION_THRESHOLDS = (
    10, 20, 40, 60, 80, 100, 150,
    200, 250, 300, 400, 500, 600,
)


def _required_statistics(
    statistics: dict[str, xr.DataArray],
    required: set[str],
    *,
    label: str,
) -> None:
    missing = required - set(statistics)
    if missing:
        raise ValueError(
            f"Estatisticas ausentes em {label}: " + ", ".join(sorted(missing))
        )


def _align_fields(*fields: xr.DataArray) -> tuple[xr.DataArray, ...]:
    try:
        return xr.align(*fields, join="exact")
    except ValueError as exc:
        raise ValueError("Campos possuem coordenadas incompativeis") from exc


def compute_linear_calibration(
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
    correlation: xr.DataArray,
    realtime_forecast: xr.DataArray,
) -> dict[str, xr.DataArray]:
    """Aplica a regressao linear usada no sistema seasonal."""

    _required_statistics(
        observation_statistics,
        {"mean", "std"},
        label="observacao",
    )
    _required_statistics(
        hindcast_statistics,
        {"mean", "std"},
        label="hindcast",
    )
    forecast, hcst_mean, hcst_std, obs_mean, obs_std, correlation = _align_fields(
        realtime_forecast,
        hindcast_statistics["mean"],
        hindcast_statistics["std"],
        observation_statistics["mean"],
        observation_statistics["std"],
        correlation,
    )

    valid_hcst_std = hcst_std.where(hcst_std > 0)
    forecast_anomaly = forecast - hcst_mean
    prediction_signal = forecast_anomaly / valid_hcst_std
    standardized_mean = prediction_signal * correlation
    calibrated_anomaly = standardized_mean * obs_std
    calibrated_total = obs_mean + calibrated_anomaly
    calibrated_std = obs_std * np.sqrt((1 - correlation**2).clip(min=0))

    results = {
        "anomaly": calibrated_anomaly,
        "total": calibrated_total,
        "stdev": calibrated_std,
    }
    for name, data in results.items():
        data.name = name
        data.attrs = forecast.attrs.copy()
        data.attrs["statistic"] = name
    return results


def _normal_cdf(
    threshold: xr.DataArray,
    mean: xr.DataArray,
    stdev: xr.DataArray,
) -> xr.DataArray:
    threshold, mean, stdev = _align_fields(threshold, mean, stdev)
    z_score = (threshold - mean) / stdev.where(stdev > 0)
    return xr.apply_ufunc(ndtr, z_score).clip(min=0, max=1)


def compute_normal_probabilities(
    calibration: dict[str, xr.DataArray],
    observation_statistics: dict[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    """Calcula probabilidades gaussianas de media e tercis.

    Como no sistema subsazonal legado, os tercis sao calculados no espaco
    padronizado da regressao. Os limites sao os quantis 1/3 e 2/3 da normal
    padrao, em vez dos tercis empiricos em unidades fisicas. Isso evita que a
    assimetria da precipitacao introduza uma preferencia climatologica
    artificial pelo tercil superior.
    """

    _required_statistics(calibration, {"total", "stdev"}, label="calibracao")
    _required_statistics(
        observation_statistics,
        {"mean", "std"},
        label="observacao",
    )
    mean, stdev, obs_mean, obs_std = _align_fields(
        calibration["total"],
        calibration["stdev"],
        observation_statistics["mean"],
        observation_statistics["std"],
    )
    valid_obs_std = obs_std.where(obs_std > 0)
    standardized_mean = (mean - obs_mean) / valid_obs_std
    standardized_stdev = stdev / valid_obs_std

    below_mean = _normal_cdf(obs_mean, mean, stdev)
    lower_limit = xr.full_like(standardized_mean, ndtri(1 / 3))
    upper_limit = xr.full_like(standardized_mean, ndtri(2 / 3))
    below_tinf = _normal_cdf(
        lower_limit,
        standardized_mean,
        standardized_stdev,
    )
    below_tsup = _normal_cdf(
        upper_limit,
        standardized_mean,
        standardized_stdev,
    )

    return {
        "above_mean": 1 - below_mean,
        "below_tinf": below_tinf,
        "above_tinf": 1 - below_tinf,
        "below_tsup": below_tsup,
        "above_tsup": 1 - below_tsup,
        "prob_central": (below_tsup - below_tinf).clip(min=0, max=1),
    }


def compute_precipitation_products(
    calibration: dict[str, xr.DataArray],
) -> dict[str, xr.DataArray]:
    """Calcula percentis e probabilidades de excedencia de precipitacao."""

    _required_statistics(calibration, {"total", "stdev"}, label="calibracao")
    mean, stdev = _align_fields(calibration["total"], calibration["stdev"])
    valid_stdev = stdev.where(stdev > 0)
    results = {
        f"percent{percentile}": mean + valid_stdev * ndtri(percentile / 100)
        for percentile in PRECIPITATION_PERCENTILES
    }
    for threshold in PRECIPITATION_THRESHOLDS:
        threshold_field = xr.full_like(mean, float(threshold))
        results[f"prob{threshold}mm"] = 1 - _normal_cdf(
            threshold_field,
            mean,
            valid_stdev,
        )
    return results


def get_linear_regression_results(
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
    realtime_forecast: xr.DataArray,
    variable: str,
) -> dict[str, xr.DataArray]:
    """Calcula todos os produtos da regressao linear."""

    if variable not in {"prec", "t2mt"}:
        raise ValueError(f"Variavel invalida: {variable}")
    _required_statistics(observation_statistics, {"anom"}, label="observacao")
    _required_statistics(hindcast_statistics, {"anom"}, label="hindcast")

    correlation = compute_anomaly_correlation(
        observation_statistics["anom"],
        hindcast_statistics["anom"],
    )
    calibration = compute_linear_calibration(
        observation_statistics,
        hindcast_statistics,
        correlation,
        realtime_forecast,
    )
    probabilities = compute_normal_probabilities(
        calibration,
        observation_statistics,
    )
    most_likely = compute_most_likely_terciles(
        probabilities["below_tinf"],
        probabilities["prob_central"],
        probabilities["above_tsup"],
    )
    # Produtos adicionais de precipitacao mantidos para possivel uso futuro:
    # precipitation = (
    #     compute_precipitation_products(calibration)
    #     if variable == "prec"
    #     else {}
    # )
    return {
        "correlation": correlation,
        **calibration,
        **probabilities,
        "mlterciles": most_likely,
        # **precipitation,
    }
