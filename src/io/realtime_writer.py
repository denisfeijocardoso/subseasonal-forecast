from __future__ import annotations

from datetime import date, datetime
import logging
from pathlib import Path

import pandas as pd
import xarray as xr

from ..config.config_models import (
    build_model_dir_name,
    get_multimodel_version,
)
from ..config.loader import get_calibrations, get_periods_aggregation
from ..config.paths import PATH_POSTPROCESSING


logger = logging.getLogger(__name__)

ForecastDate = str | date | datetime | pd.Timestamp

OBSERVATION_PRODUCTS = {
    "obsmean": "mean",
    "obsstd": "std",
    "obsmedian": "median",
    "obsiqr": "iqr",
    "obstotal": "total",
    "obstercinf": "tinf",
    "obstercsup": "tsup",
}

PRODUCT_ATTRIBUTES = {
    "correlation": {"long_name": "Anomaly correlation", "units": "1"},
    "total": {"long_name": "Forecast total or mean"},
    "stdev": {"long_name": "Calibrated forecast standard deviation"},
    "anomaly": {"long_name": "Forecast anomaly"},
    "above_mean": {
        "long_name": "Probability above climatological mean",
        "units": "1",
    },          
    "below_tinf": {"long_name": "Probability below lower tercile", "units": "1"},
    "below_tsup": {"long_name": "Probability below upper tercile", "units": "1"},
    "above_tinf": {"long_name": "Probability above lower tercile", "units": "1"},
    "above_tsup": {"long_name": "Probability above upper tercile", "units": "1"},
    "prob_central": {"long_name": "Probability within central tercile", "units": "1"},
    "mlterciles": {"long_name": "Most likely tercile", "units": "1"},
    "coef_beta": {"long_name": "Cox calibration beta coefficient", "units": "1"},
    "iqr": {"long_name": "Interquartile range"},
    "above_median": {"long_name": "Probability above median", "units": "1"},
    "varx": {"long_name": "Cox transformed variable"},
    "proby_clim": {"long_name": "Climatological survival probability", "units": "1"},
    "proby_forecast": {"long_name": "Forecast survival probability", "units": "1"},
    "obsmean": {"long_name": "Observed climatological mean"},
    "obsstd": {"long_name": "Observed climatological standard deviation"},
    "obsmedian": {"long_name": "Observed climatological median"},
    "obsiqr": {"long_name": "Observed climatological interquartile range"},
    "obstotal": {"long_name": "Observed climatological values"},
    "obstercinf": {"long_name": "Observed climatological lower tercile"},
    "obstercsup": {"long_name": "Observed climatological upper tercile"},
}


def _parse_forecast_date(forecast_date: ForecastDate) -> pd.Timestamp:
    if isinstance(forecast_date, str):
        parsed = pd.to_datetime(forecast_date, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(forecast_date)
    return parsed.normalize()


def _initialization_name(forecast_date: pd.Timestamp) -> str:
    return f"{forecast_date:%Y%m%d}00"


def compute_period_dates(
    forecast_date: ForecastDate,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Calcula as datas inicial e final inclusivas de cada periodo."""

    initialization = _parse_forecast_date(forecast_date)
    return {
        period: (
            initialization + pd.Timedelta(days=start),
            initialization + pd.Timedelta(days=end - 1),
        )
        for period, (start, end) in get_periods_aggregation().items()
    }


def build_realtime_output_path(
    base: str,
    model: str,
    calibration: str,
    forecast_date: ForecastDate,
    *,
    output_root: str | Path = PATH_POSTPROCESSING,
) -> Path:
    """Constroi a arvore de saida dos produtos em tempo real."""

    initialization = _parse_forecast_date(forecast_date)
    if calibration not in get_calibrations():
        raise ValueError(f"Calibracao invalida: {calibration}")
    return (
        Path(output_root)
        / base
        / get_multimodel_version(base)
        / "forecast"
        / calibration
        / build_model_dir_name(model)
        / str(initialization.year)
        / _initialization_name(initialization)
    )


def build_realtime_filename(
    model: str,
    variable: str,
    calibration: str,
    product: str,
    period: str,
    forecast_date: ForecastDate,
) -> str:
    """Constroi o nome de um produto NetCDF subsazonal."""

    initialization = _parse_forecast_date(forecast_date)
    suffix = (
        "nocalib_"
        if calibration == "nocalib"
        else f"calibrated_{calibration}_"
    )
    return (
        f"fcst_{variable}_{product}_{period}_"
        f"{build_model_dir_name(model)}_{suffix}"
        f"{_initialization_name(initialization)}.nc"
    )


def _add_coordinate_attributes(data: xr.DataArray) -> xr.DataArray:
    data = data.copy()
    if "lon" in data.coords:
        data.coords["lon"].attrs.update(
            {"standard_name": "longitude", "units": "degrees_east", "axis": "X"}
        )
    if "lat" in data.coords:
        data.coords["lat"].attrs.update(
            {"standard_name": "latitude", "units": "degrees_north", "axis": "Y"}
        )
    if "event" in data.coords:
        data.coords["event"].attrs.update(
            {"long_name": "Climatological sample index"}
        )
    return data


def _build_dataset(data: xr.DataArray, product: str) -> xr.Dataset:
    prepared = _add_coordinate_attributes(data)
    prepared.name = product
    prepared.attrs.update(PRODUCT_ATTRIBUTES.get(product, {}))
    return prepared.to_dataset()


def _add_global_attributes(
    dataset: xr.Dataset,
    *,
    base: str,
    model: str,
    variable: str,
    calibration: str,
    product: str,
    period: str,
    forecast_date: pd.Timestamp,
    valid_start: pd.Timestamp,
    valid_end: pd.Timestamp,
    source: str,
) -> xr.Dataset:
    dataset.attrs = {
        "base": base,
        "model": model,
        "variable": variable,
        "calibration": calibration,
        "product": product,
        "period": period,
        "forecast_date": f"{forecast_date:%Y-%m-%d}",
        "forecast_year": forecast_date.year,
        "forecast_month": forecast_date.month,
        "forecast_day": forecast_date.day,
        "valid_start": f"{valid_start:%Y-%m-%d}",
        "valid_end": f"{valid_end:%Y-%m-%d}",
        "institution": "CPTEC/INPE",
        "description": f"{product} generated from {calibration} calibration",
        "source": source,
        "history": (
            f"Issued: {forecast_date:%Y-%m-%d}; "
            f"Valid: {valid_start:%Y-%m-%d} to {valid_end:%Y-%m-%d}"
        ),
    }
    return dataset


def _select_period(data: xr.DataArray, period: str, product: str) -> xr.DataArray:
    if "period" not in data.dims:
        raise ValueError(f"Dimensao period ausente no produto: {product}")
    try:
        return data.sel(period=period, drop=True)
    except KeyError as exc:
        raise ValueError(f"Periodo {period!r} ausente no produto: {product}") from exc


def _write_dataset(dataset: xr.Dataset, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    try:
        dataset.to_netcdf(temporary)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_realtime_results(
    results: dict[str, xr.DataArray],
    base: str,
    model: str,
    variable: str,
    calibration: str,
    forecast_date: ForecastDate,
    *,
    output_root: str | Path = PATH_POSTPROCESSING,
) -> list[Path]:
    """Escreve todos os produtos calibrados ou nao calibrados."""

    initialization = _parse_forecast_date(forecast_date)
    output_path = build_realtime_output_path(
        base,
        model,
        calibration,
        initialization,
        output_root=output_root,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    period_dates = compute_period_dates(initialization)
    written: list[Path] = []

    for period, (valid_start, valid_end) in period_dates.items():
        for product, all_periods in results.items():
            data = _select_period(all_periods, period, product)
            dataset = _build_dataset(data, product)
            dataset = _add_global_attributes(
                dataset,
                base=base,
                model=model,
                variable=variable,
                calibration=calibration,
                product=product,
                period=period,
                forecast_date=initialization,
                valid_start=valid_start,
                valid_end=valid_end,
                source=f"{build_model_dir_name(model)} subseasonal forecast",
            )
            file_path = output_path / build_realtime_filename(
                model,
                variable,
                calibration,
                product,
                period,
                initialization,
            )
            _write_dataset(dataset, file_path)
            written.append(file_path)
            logger.info("Arquivo gerado: %s", file_path)
    return written


def write_observation_statistics(
    observation_statistics: dict[str, xr.DataArray],
    base: str,
    model: str,
    variable: str,
    calibration: str,
    forecast_date: ForecastDate,
    *,
    output_root: str | Path = PATH_POSTPROCESSING,
) -> list[Path]:
    """Escreve as estatisticas observacionais usadas nas calibracoes."""

    if model != "multimodel" or calibration not in {"regr", "cox"}:
        return []

    available_products = {
        product: observation_statistics[statistic]
        for product, statistic in OBSERVATION_PRODUCTS.items()
        if statistic in observation_statistics
    }
    initialization = _parse_forecast_date(forecast_date)
    output_path = build_realtime_output_path(
        base,
        model,
        calibration,
        initialization,
        output_root=output_root,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for period, (valid_start, valid_end) in compute_period_dates(initialization).items():
        for product, all_periods in available_products.items():
            data = _select_period(all_periods, period, product)
            dataset = _build_dataset(data, product)
            dataset = _add_global_attributes(
                dataset,
                base=base,
                model=model,
                variable=variable,
                calibration=calibration,
                product=product,
                period=period,
                forecast_date=initialization,
                valid_start=valid_start,
                valid_end=valid_end,
                source="observational climatology",
            )
            file_path = output_path / build_realtime_filename(
                model,
                variable,
                calibration,
                product,
                period,
                initialization,
            )
            _write_dataset(dataset, file_path)
            written.append(file_path)
            logger.info("Estatistica observacional gerada: %s", file_path)
    return written


