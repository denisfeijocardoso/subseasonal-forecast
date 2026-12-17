"""Escrita dos produtos NetCDF da verificacao subsazonal."""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Mapping
from zoneinfo import ZoneInfo

import pandas as pd
import xarray as xr

from ..config.config_models import build_model_dir_name, get_multimodel_version
from ..config.loader import (
    get_calibrations,
    get_periods_aggregation,
    get_variable_config,
)
from ..config.paths import PATH_POSTPROCESSING
from ..run.common import resolve_forecast_date
from ..verification.metrics import DIAGRAM_FIELD_NAMES, METRIC_NAMES
from .realtime_writer import compute_period_dates


logger = logging.getLogger(__name__)

ForecastDate = str | date | datetime | pd.Timestamp
EXPECTED_FILE_COUNT = len(get_periods_aggregation()) * (
    len(METRIC_NAMES) + len(DIAGRAM_FIELD_NAMES)
)

PRODUCT_ATTRIBUTES = {
    "corskill": {"long_name": "Anomaly correlation skill", "units": "1"},
    "arocmed": {"long_name": "Area under ROC curve for central event", "units": "1"},
    "aroctinf": {"long_name": "Area under ROC curve below lower tercile", "units": "1"},
    "aroctsup": {"long_name": "Area under ROC curve above upper tercile", "units": "1"},
    "mssskill": {"long_name": "Mean squared skill score", "units": "1"},
    "msssfase": {"long_name": "MSSS phase component", "units": "1"},
    "msssamplitude": {"long_name": "MSSS amplitude component", "units": "1"},
    "bias": {"long_name": "Mean forecast bias"},
    "probmed": {"long_name": "Forecast probability for central event", "units": "1"},
    "probtinf": {"long_name": "Forecast probability below lower tercile", "units": "1"},
    "probtsup": {"long_name": "Forecast probability above upper tercile", "units": "1"},
    "binobsmed": {"long_name": "Observed central-event indicator", "units": "1"},
    "binobstinf": {"long_name": "Observed lower-tercile indicator", "units": "1"},
    "binobstsup": {"long_name": "Observed upper-tercile indicator", "units": "1"},
}


def monthly_verification_reference(month: int, year: int | None = None) -> str:
    if year is None:
        year = datetime.now(ZoneInfo("America/Sao_Paulo")).year
    reference = date(year, month, 1)
    return f"month{reference.year:04d}{reference.month:02d}"


def verification_date(value):
    """Resolve a weekly date or an explicit monthly verification reference."""
    if isinstance(value, str) and value.startswith("month"):
        reference = value.removeprefix("month")
        if len(reference) == 2 and reference.isascii() and reference.isdecimal():
            reference = monthly_verification_reference(int(reference)).removeprefix("month")
        if len(reference) != 6 or not reference.isascii() or not reference.isdecimal():
            raise ValueError("Referencia mensal invalida")
        return pd.Timestamp(year=int(reference[:4]), month=int(reference[4:]), day=1)
    return resolve_forecast_date(value)


def verification_stamp(value):
    return verification_date(value).strftime("%Y%m%d00")


def build_verification_output_path(
    base: str,
    model: str,
    calibration: str,
    *,
    output_root: str | Path = PATH_POSTPROCESSING,
) -> Path:
    """Retorna a arvore compativel com a verificacao seasonal."""

    if calibration not in get_calibrations():
        raise ValueError(f"Calibracao invalida: {calibration}")
    return (
        Path(output_root)
        / base
        / get_multimodel_version(base)
        / "verification"
        / calibration
        / build_model_dir_name(model)
    )


def build_verification_filename(
    model: str,
    variable: str,
    calibration: str,
    product: str,
    period: str,
    forecast_date: ForecastDate,
) -> str:
    """Constroi o nome de um campo de verificacao."""

    suffix = "nocalib" if calibration == "nocalib" else f"calibrated_{calibration}"
    return (
        f"{variable}_{product}_{period}_{build_model_dir_name(model)}_"
        f"{suffix}_{verification_stamp(forecast_date)}.nc"
    )


def write_verification_netcdf(
    metrics: Mapping[str, xr.DataArray],
    diagram_fields: Mapping[str, xr.DataArray],
    base: str,
    model: str,
    variable: str,
    calibration: str,
    forecast_date: ForecastDate,
    *,
    output_root: str | Path = PATH_POSTPROCESSING,
    overwrite: bool = True,
) -> list[Path]:
    """Valida e escreve os 112 campos de verificacao, um por arquivo."""

    initialization = verification_date(forecast_date)
    monthly = isinstance(forecast_date, str) and forecast_date.startswith("month")
    _validate_products(metrics, diagram_fields, monthly=monthly)
    get_variable_config(variable)
    output_path = build_verification_output_path(
        base,
        model,
        calibration,
        output_root=output_root,
    )
    jobs = _build_write_jobs(
        metrics,
        diagram_fields,
        output_path,
        base,
        model,
        variable,
        calibration,
        initialization,
        monthly=monthly,
    )
    if len(jobs) != EXPECTED_FILE_COUNT:
        raise ValueError(
            f"Quantidade inesperada de arquivos: {len(jobs)}/{EXPECTED_FILE_COUNT}"
        )
    if not overwrite:
        existing = [path for path, _ in jobs if path.exists()]
        if existing:
            raise FileExistsError(f"Arquivo de verificacao ja existe: {existing[0]}")

    output_path.mkdir(parents=True, exist_ok=True)
    written = []
    for path, dataset in jobs:
        _write_dataset(dataset, path)
        written.append(path)
        logger.info("Arquivo de verificacao gerado: %s", path)
    return written


def _build_write_jobs(
    metrics: Mapping[str, xr.DataArray],
    diagram_fields: Mapping[str, xr.DataArray],
    output_path: Path,
    base: str,
    model: str,
    variable: str,
    calibration: str,
    initialization: pd.Timestamp,
    *, monthly: bool = False,
) -> list[tuple[Path, xr.Dataset]]:
    all_products = {**metrics, **diagram_fields}
    dates = compute_period_dates(initialization)
    jobs = []
    for period in get_periods_aggregation():
        valid_start, valid_end = dates[period]
        for product in (*METRIC_NAMES, *DIAGRAM_FIELD_NAMES):
            data = all_products[product].sel(period=period, drop=True)
            dataset = _prepare_dataset(
                data,
                product=product,
                period=period,
                base=base,
                model=model,
                variable=variable,
                calibration=calibration,
                initialization=initialization,
                valid_start=valid_start,
                valid_end=valid_end,
            )
            path = output_path / build_verification_filename(
                model,
                variable,
                calibration,
                product,
                period,
                monthly_verification_reference(initialization.month, initialization.year) if monthly else initialization,
            )
            if monthly:
                for key in ("forecast_date", "forecast_year", "forecast_day", "valid_start", "valid_end", "history"):
                    dataset.attrs.pop(key, None)
                dataset.attrs.update(verification_scope="monthly", verification_samples=data.attrs["verification_sample_size"],
                                     target_week="first_four_wednesdays",
                                     climatology_month=initialization.month,
                                     adjacent_month_year="realtime windows: January first three; December includes next January")
            jobs.append((path, dataset))
    return jobs


def _prepare_dataset(
    data: xr.DataArray,
    *,
    product: str,
    period: str,
    base: str,
    model: str,
    variable: str,
    calibration: str,
    initialization: pd.Timestamp,
    valid_start: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> xr.Dataset:
    prepared = data.copy()
    prepared.name = product
    prepared.attrs.update(PRODUCT_ATTRIBUTES[product])
    prepared.coords["lat"].attrs.update(
        standard_name="latitude",
        units="degrees_north",
        axis="Y",
    )
    prepared.coords["lon"].attrs.update(
        standard_name="longitude",
        units="degrees_east",
        axis="X",
    )
    if "time" in prepared.coords:
        prepared.coords["time"].attrs.update(
            standard_name="time",
            long_name="cross-validation central initialization date",
            axis="T",
        )
    dataset = prepared.to_dataset()
    dataset.attrs = {
        "base": base,
        "model": model,
        "variable": variable,
        "calibration": calibration,
        "product": product,
        "period": period,
        "forecast_date": f"{initialization:%Y-%m-%d}",
        "forecast_year": initialization.year,
        "forecast_month": initialization.month,
        "forecast_day": initialization.day,
        "valid_start": f"{valid_start:%Y-%m-%d}",
        "valid_end": f"{valid_end:%Y-%m-%d}",
        "cross_validation": "grouped_leave_one_year_out",
        "training_samples_per_fold": 51,
        "verification_samples": 18,
        "target_week": "central",
        "institution": "CPTEC/INPE",
        "description": f"{product} subsazonal verification product",
        "source": f"{build_model_dir_name(model)} subseasonal hindcast cross-validation",
        "history": (
            f"Issued: {initialization:%Y-%m-%d}; "
            f"Valid: {valid_start:%Y-%m-%d} to {valid_end:%Y-%m-%d}"
        ),
    }
    return dataset


def _validate_products(
    metrics: Mapping[str, xr.DataArray],
    diagram_fields: Mapping[str, xr.DataArray],
    *, monthly: bool = False,
) -> None:
    _require_exact_names(metrics, METRIC_NAMES, "metricas")
    _require_exact_names(diagram_fields, DIAGRAM_FIELD_NAMES, "diagramas")
    periods = tuple(get_periods_aggregation())
    reference = None
    for group, names, expected_dims in (
        (metrics, METRIC_NAMES, ("period", "lat", "lon")),
        (diagram_fields, DIAGRAM_FIELD_NAMES, ("period", "time", "lat", "lon")),
    ):
        for name in names:
            values = group[name]
            if values.dims != expected_dims:
                raise ValueError(f"Dimensoes invalidas em {name}: {values.dims}")
            if tuple(str(value) for value in values.period.values) != periods:
                raise ValueError(f"Periodos invalidos em {name}")
            spatial = values.isel(period=0, drop=True)
            if "time" in spatial.dims:
                spatial = spatial.isel(time=0, drop=True)
            if reference is None:
                reference = spatial
            else:
                try:
                    xr.align(reference, spatial, join="exact", copy=False)
                except ValueError as exc:
                    raise ValueError(f"Grade incompativel no produto {name}") from exc

    for name in ("probmed", "probtinf", "probtsup"):
        finite = diagram_fields[name].where(diagram_fields[name].notnull(), drop=True)
        if finite.size and bool(((finite < 0) | (finite > 1)).any()):
            raise ValueError(f"Probabilidade fora de [0, 1] em {name}")
    for name in ("binobsmed", "binobstinf", "binobstsup"):
        values = diagram_fields[name]
        if bool((values.notnull() & ~values.isin([0, 1])).any()):
            raise ValueError(f"Evento observado nao binario em {name}")

    first = diagram_fields[DIAGRAM_FIELD_NAMES[0]]
    if first.sizes["time"] != (72 if monthly else 18) or first.get_index("time").has_duplicates:
        raise ValueError(f"Diagramas devem possuir {72 if monthly else 18} datas centrais unicas")
    for values in diagram_fields.values():
        xr.align(first, values, join="exact", copy=False)
    if monthly:
        dates = pd.DatetimeIndex(first.time.values)
        if len(set(dates.month)) != 1 or any(dates.weekday != 2) or any(dates.day > 28):
            raise ValueError("Amostras mensais devem ser as quatro primeiras quartas do mesmo mes")
        if not all(count == 4 for count in pd.Series(dates.year).value_counts()):
            raise ValueError("Amostras mensais devem possuir quatro inicializacoes por ano")
    if not first.get_index("time").is_monotonic_increasing:
        raise ValueError("Datas da validacao cruzada nao estao ordenadas")
    if "window_position" in first.coords and set(first.window_position.values) != {"central"}:
        raise ValueError("Foram encontrados alvos fora da semana central")


def _require_exact_names(
    products: Mapping[str, xr.DataArray],
    expected: tuple[str, ...],
    label: str,
) -> None:
    actual = set(products)
    required = set(expected)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        raise ValueError(f"Produtos invalidos em {label}: ausentes={missing}, extras={extra}")


def _write_dataset(dataset: xr.Dataset, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.unlink(missing_ok=True)
    try:
        dataset.to_netcdf(temporary, encoding={next(iter(dataset.data_vars)): {"_FillValue": -999.99}})
        with xr.open_dataset(temporary) as written:
            written.load()
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
