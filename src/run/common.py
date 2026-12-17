from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from collections.abc import Sequence

import pandas as pd

from ..config.config_models import (
    build_forecast_path,
    get_list_models,
)
from ..config.loader import get_calibrations, get_variables
from ..config.paths import PATH_FORECAST


ForecastDate = str | date | datetime | pd.Timestamp


def parse_forecast_date(value: ForecastDate) -> pd.Timestamp:
    if isinstance(value, str):
        parsed = pd.to_datetime(value, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(value)
    return parsed.normalize()


def resolve_forecast_date(reference_date: ForecastDate) -> pd.Timestamp:
    """Retorna a ultima quarta-feira, incluindo a data quando for quarta."""

    reference = parse_forecast_date(reference_date)
    days_since_wednesday = (reference.weekday() - 2) % 7
    return reference - pd.Timedelta(days=days_since_wednesday)


def select_variables(variable: str) -> list[str]:
    available = get_variables()
    if variable == "all":
        return available
    if variable not in available:
        raise ValueError(f"Variavel invalida: {variable}")
    return [variable]


def select_calibrations(calibration: str) -> list[str]:
    available = get_calibrations()
    if calibration == "calibrated":
        return [name for name in ("regr", "cox") if name in available]
    if calibration == "all":
        return available
    if calibration not in available:
        raise ValueError(f"Calibracao invalida: {calibration}")
    return [calibration]


def validate_model(model: str, configured_models: Sequence[str]) -> None:
    if model in {"all", "multimodel"}:
        return
    if model not in configured_models:
        raise ValueError(
            f"Modelo invalido: {model}; configurados: {list(configured_models)}"
        )


def forecast_path(
    forecast_date: ForecastDate,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_FORECAST,
) -> Path:
    initialization = parse_forecast_date(forecast_date)
    return build_forecast_path(root, model, variable, initialization)


def find_available_models(
    forecast_date: ForecastDate,
    variable: str,
    *,
    models: Sequence[str] | None = None,
    root: str | Path = PATH_FORECAST,
) -> tuple[list[str], list[str]]:
    configured = list(get_list_models("subc") if models is None else models)
    available = [
        model
        for model in configured
        if forecast_path(
            forecast_date,
            model,
            variable,
            root=root,
        ).is_file()
    ]
    missing = [model for model in configured if model not in available]
    return available, missing


def select_models_to_download(
    model: str,
    configured_models: Sequence[str],
    include_multimodel: bool,
) -> list[str]:
    downloadable = {"cfs", "esrl", "gefs"}
    if model in {"all", "multimodel"} or include_multimodel:
        return [item for item in configured_models if item in downloadable]
    return [model] if model in downloadable else []


def select_models_to_run(
    model: str,
    available_models: Sequence[str],
    include_multimodel: bool,
) -> list[str]:
    if model == "all":
        selected = list(available_models)
    elif model == "multimodel":
        selected = ["multimodel"]
    elif model in available_models:
        selected = [model]
    else:
        raise FileNotFoundError(
            f"Forecast do modelo {model!r} nao esta disponivel"
        )

    if include_multimodel and "multimodel" not in selected:
        selected.insert(0, "multimodel")
    if "multimodel" in selected and len(available_models) < 2:
        raise ValueError(
            "Sao necessarios pelo menos 2 modelos disponiveis para o multimodelo"
        )
    return selected
