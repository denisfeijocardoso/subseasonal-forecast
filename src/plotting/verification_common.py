"""Labels and paths for graphics of existing verification products."""

from pathlib import Path

from ..config.config_models import build_model_dir_name, build_model_title
from ..config.loader import get_climatology_period, get_observation_config, get_periods_aggregation
from ..io.verification_writer import build_verification_output_path, verification_date, verification_stamp
from .realtime_maps import PERIOD_TITLES


def period_label(period: str) -> str:
    start, end = get_periods_aggregation()[period]
    return f"{PERIOD_TITLES[period]} (DAYS {start + 1} TO {end})"


def issued_label(forecast_date: str) -> str:
    return verification_date(forecast_date).strftime("%b").upper()


def model_label(model: str, calibration: str) -> str:
    label = "SUBC MULTIMODEL" if model == "multimodel" else build_model_title(model)
    if calibration != "nocalib":
        method = {"regr": "REGR.", "cox": "COX"}[calibration]
        label = f"CALIBR. {label} ({method})"
    return label


def reference_label(variable: str) -> str:
    return get_observation_config(variable)["source"].upper()


def climatology_label() -> str:
    start, end = get_climatology_period("subc")
    return f"({start} - {end})"


def field_label(variable: str, product: str) -> str:
    name = {"prec": "PRECIPITATION", "t2mt": "2-METRE TEMPERATURE"}[variable]
    if product == "arocmed":
        label = f"POS. OR NEG. {name} ANOMALY"
    elif product in {"aroctinf", "aroctsup"}:
        tercile = "LOWER" if product == "aroctinf" else "UPPER"
        label = f"{name} IN {tercile} TERCILE"
    else:
        label = f"{name} {'TOTAL' if product == 'bias' else 'ANOMALY'}"
    return f"{label} {climatology_label()}"


def graphic_directory(root: Path, model: str, calibration: str, forecast_date: str) -> Path:
    # Keep monthly and weekly graphics in distinct subdirectories.
    directory = build_verification_output_path("subc", model, calibration, output_root=root)
    return directory / _graphic_stamp(forecast_date)


def _graphic_stamp(forecast_date: str) -> str:
    if forecast_date.startswith("month"):
        return verification_date(forecast_date).strftime("month%m")
    return verification_stamp(forecast_date)


def graphic_stem(model: str, variable: str, calibration: str, product: str,
                 period: str, forecast_date: str, region: str) -> str:
    date = _graphic_stamp(forecast_date)
    return (f"subc_{build_model_dir_name(model)}_{calibration}_{product}_"
            f"{variable}_{period}_{date}_{region}")
