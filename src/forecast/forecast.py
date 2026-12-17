from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import xarray as xr

from ..config.config_models import (
    build_forecast_path,
    get_coordinate_config,
    get_dim_names,
    get_forecast_config,
    get_list_models,
    get_model_base,
    get_model_variable,
)
from ..config.loader import get_variable_config
from ..config.paths import PATH_FORECAST
from ..processing.coordinates import normalize_coordinates
from ..processing.dimensions import standardize_dimensions
from ..processing.ensemble import ensemble_mean, equal_weight_model_mean
from ..processing.periods import aggregate_periods, required_lead_count


ForecastDate = str | date | datetime | pd.Timestamp


def _parse_forecast_date(forecast_date: ForecastDate) -> pd.Timestamp:
    if isinstance(forecast_date, str):
        parsed = pd.to_datetime(forecast_date, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(forecast_date)
    return parsed.normalize()


def _forecast_path(
    forecast_root: Path,
    model: str,
    variable: str,
    forecast_date: pd.Timestamp,
) -> Path:
    """Constroi o caminho canonico de uma previsao diaria."""

    return build_forecast_path(forecast_root, model, variable, forecast_date)


def _load_forecast_initialization(
    forecast_date: pd.Timestamp,
    model: str,
    variable: str,
    *,
    forecast_root: Path,
    keep_member: bool,
) -> xr.DataArray:
    """Carrega e padroniza uma inicializacao de tempo real."""

    base = get_model_base(model)
    config = get_forecast_config(model)
    path = _forecast_path(forecast_root, model, variable, forecast_date)
    variable_name = get_model_variable(model, variable)

    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
        if variable_name not in dataset:
            raise ValueError(
                f"Variavel {variable_name!r} ausente em {path}; "
                f"disponiveis: {list(dataset.data_vars)}"
            )

        data = dataset[variable_name]
        source_attrs = data.attrs.copy()
        data = data.where(data != -9999.0)

        if variable == "prec":
            data = data.where(data >= 0)
            data = data * config["precipitation_factor"]
            source_attrs["units"] = "mm/day"

        data = standardize_dimensions(
            data,
            get_dim_names(base, model, product="forecast"),
            keep_member=True,
        )
        data = normalize_coordinates(
            data,
            get_coordinate_config(base, model),
        )

        lead_count = required_lead_count()
        if data.sizes["lead"] < lead_count:
            raise ValueError(
                f"Forecast {model} em {forecast_date:%Y-%m-%d} possui "
                f"{data.sizes['lead']} leads; sao necessarios {lead_count}"
            )
        data = data.isel(lead=slice(0, lead_count)).assign_coords(
            lead=range(lead_count)
        )

        if not keep_member:
            data = ensemble_mean(data)

        data.attrs = source_attrs
        data = data.load()

    data.name = "forecast"
    return data


def load_forecast_daily(
    forecast_date: ForecastDate,
    model: str,
    variable: str,
    *,
    keep_member: bool = True,
    forecast_root: str | Path = PATH_FORECAST,
) -> xr.DataArray:
    """Carrega os primeiros 30 dias de uma previsao em tempo real."""

    initialization = _parse_forecast_date(forecast_date)
    forecast = _load_forecast_initialization(
        initialization,
        model,
        variable,
        forecast_root=Path(forecast_root),
        keep_member=keep_member,
    )
    valid_dates = initialization + pd.to_timedelta(
        forecast.coords["lead"].to_numpy(),
        unit="D",
    )
    forecast = forecast.assign_coords(
        init_date=initialization,
        valid_date=("lead", valid_dates),
    )

    order = ["member"] if keep_member else []
    forecast = forecast.transpose(*order, "lead", "lat", "lon")
    forecast.attrs.update(
        {
            "base": get_model_base(model),
            "model": model,
            "variable": variable,
        }
    )
    return forecast


def load_forecast_periods(
    forecast_date: ForecastDate,
    model: str,
    variable: str,
    *,
    keep_member: bool = True,
    forecast_root: str | Path = PATH_FORECAST,
) -> xr.DataArray:
    """Carrega a previsao e calcula os periodos subsazonais."""

    daily = load_forecast_daily(
        forecast_date,
        model,
        variable,
        keep_member=keep_member,
        forecast_root=forecast_root,
    )
    periods = aggregate_periods(
        daily,
        variable,
        on_incomplete="raise",
    )
    periods.attrs["units"] = (
        "mm" if variable == "prec" else daily.attrs.get("units", "")
    )
    periods.attrs["aggregation"] = get_variable_config(variable)["aggregation"]
    return periods


def ensemble_mean_forecast(forecast: xr.DataArray) -> xr.DataArray:
    """Calcula a media dos membros de uma previsao."""

    return ensemble_mean(forecast)


def combine_forecast_models(
    forecasts: Mapping[str, xr.DataArray],
) -> xr.DataArray:
    """Combina ensemble means com o mesmo peso para cada modelo."""

    model_means = {
        model: (
            ensemble_mean_forecast(forecast)
            if "member" in forecast.dims
            else forecast
        )
        for model, forecast in forecasts.items()
    }
    multimodel = equal_weight_model_mean(model_means)
    multimodel.name = "forecast"
    multimodel.attrs["model"] = "multimodel"
    multimodel.attrs["models"] = ",".join(model_means)
    return multimodel


def load_forecast_multimodel(
    forecast_date: ForecastDate,
    variable: str,
    *,
    models: Sequence[str] | None = None,
    forecast_root: str | Path = PATH_FORECAST,
) -> xr.DataArray:
    """Carrega os modelos e calcula a previsao multimodelo por periodo."""

    selected_models = list(
        get_list_models("subc") if models is None else models
    )
    if len(selected_models) < 2:
        raise ValueError(
            "Sao necessarios pelo menos 2 modelos para o multimodelo"
        )
    if len(selected_models) != len(set(selected_models)):
        raise ValueError("A lista de modelos contem valores repetidos")

    forecasts = {
        model: load_forecast_periods(
            forecast_date,
            model,
            variable,
            keep_member=False,
            forecast_root=forecast_root,
        )
        for model in selected_models
    }
    return combine_forecast_models(forecasts)
