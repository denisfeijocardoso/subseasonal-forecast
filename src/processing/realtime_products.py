from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor

import xarray as xr

from ..calibration.cox import get_cox_results
from ..calibration.nocalib import get_no_calibration_results
from ..calibration.regr import get_linear_regression_results
from ..forecast.forecast import (
    load_forecast_multimodel,
    load_forecast_periods,
)
from ..hindcast.hindcast import (
    compute_hindcast_statistics,
    load_hindcast_multimodel,
    load_hindcast_periods,
)
from ..observation.observation import (
    compute_observation_statistics,
    load_observation_periods,
)


def align_to_observation_grid(
    observations: xr.DataArray,
    hindcast: xr.DataArray,
    forecast: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Seleciona hindcast e forecast na grade espacial exata das observacoes."""

    for coordinate in ("lat", "lon"):
        if coordinate not in observations.coords:
            raise ValueError(
                f"Coordenada {coordinate!r} ausente nas observacoes"
            )

    target = {
        "lat": observations.coords["lat"],
        "lon": observations.coords["lon"],
    }
    try:
        aligned_hindcast = hindcast.sel(target)
        aligned_forecast = forecast.sel(target)
    except KeyError as exc:
        raise ValueError(
            "A grade dos modelos nao contem toda a grade observacional"
        ) from exc

    return aligned_hindcast, aligned_forecast


# Compatibilidade com os consumidores existentes da funcao de precipitacao.
align_precipitation_to_observation_grid = align_to_observation_grid


def build_realtime_products(
    forecast_date: str,
    model: str,
    variable: str,
    models_available: Sequence[str],
    calibrations: Sequence[str],
    *,
    cox_executor: Executor | None = None,
) -> tuple[
    dict[str, dict[str, xr.DataArray]],
    dict[str, xr.DataArray] | None,
]:
    """Carrega as amostras e calcula as calibrações solicitadas."""

    if model == "multimodel":
        selected_models = list(models_available)
        hindcast = load_hindcast_multimodel(
            forecast_date,
            variable,
            models=selected_models,
        )
        forecast = load_forecast_multimodel(
            forecast_date,
            variable,
            models=selected_models,
        )
    else:
        hindcast = load_hindcast_periods(
            forecast_date,
            model,
            variable,
            keep_member=False,
        )
        forecast = load_forecast_periods(
            forecast_date,
            model,
            variable,
            keep_member=False,
        )

    observation_statistics = None
    if {"regr", "cox"}.intersection(calibrations):
        observations = load_observation_periods(forecast_date, variable)
        hindcast, forecast = align_to_observation_grid(
            observations,
            hindcast,
            forecast,
        )
        observation_statistics = compute_observation_statistics(observations)

    hindcast_statistics = compute_hindcast_statistics(hindcast)

    results: dict[str, dict[str, xr.DataArray]] = {}
    for calibration in calibrations:
        if calibration == "nocalib":
            results[calibration] = get_no_calibration_results(
                hindcast_statistics,
                forecast,
            )
        elif calibration == "regr":
            assert observation_statistics is not None
            results[calibration] = get_linear_regression_results(
                observation_statistics,
                hindcast_statistics,
                forecast,
                variable,
            )
        elif calibration == "cox":
            assert observation_statistics is not None
            results[calibration] = get_cox_results(
                observation_statistics,
                hindcast_statistics,
                forecast,
                variable,
                executor=cox_executor,
            )
        else:
            raise ValueError(f"Calibracao invalida: {calibration}")

    return results, observation_statistics
