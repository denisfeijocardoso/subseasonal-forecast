from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path

import pandas as pd

from seasonal.src.plotting.palettes import forecast_palette
from seasonal.src.plotting.seasonal_map_common import (
    REGIONS,
    MapStyle,
    open_product_data,
    render_map,
)

from ..config.config_models import (
    build_model_dir_name,
    build_model_title,
    get_multimodel_version,
)
from ..config.loader import get_periods_aggregation
from ..config.paths import PATH_FIGURES, PATH_POSTPROCESSING
from ..io.realtime_writer import build_realtime_filename


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForecastProduct:
    product_name: str
    figure_name: str


PERIOD_TITLES = {
    "week01": "WEEK 1",
    "week02": "WEEK 2",
    "week03": "WEEK 3",
    "week04": "WEEK 4",
    "fort01": "FORTNIGHT 1",
    "fort02": "FORTNIGHT 2",
    "3wks01": "3 WEEKS",
    "mnth01": "1 MONTH",
}

SHORT_PRECIPITATION_PERIODS = {
    "week01",
    "week02",
    "week03",
    "week04",
    "fort01",
    "fort02",
}


def run_python_maps_realtime(
    base: str,
    model: str,
    variable: str,
    calibration: str,
    forecast_date: str,
    *,
    skip_existing: bool = True,
) -> list[Path]:
    """Gera os mapas de uma previsao subsazonal ja pos-processada."""

    initialization = _parse_forecast_date(forecast_date)
    model_dir = build_model_dir_name(model)
    input_dir = _product_directory(
        PATH_POSTPROCESSING,
        base,
        calibration,
        model_dir,
        initialization,
    )
    output_dir = _product_directory(
        PATH_FIGURES,
        base,
        calibration,
        model_dir,
        initialization,
    )
    palette = forecast_palette()
    generated: list[Path] = []

    for period in get_periods_aggregation():
        for product in _forecast_products(variable, calibration):
            style = _forecast_style(variable, product.product_name, period)
            if style is None:
                continue

            nc_file = input_dir / build_realtime_filename(
                model,
                variable,
                calibration,
                product.product_name,
                period,
                initialization,
            )
            if not nc_file.exists():
                logger.warning("Arquivo nao encontrado, pulando: %s", nc_file)
                continue

            png_files = tuple(
                output_dir
                / _output_filename(
                    model_dir,
                    variable,
                    product.figure_name,
                    calibration,
                    initialization,
                    period,
                    region.name,
                )
                for region in REGIONS
            )
            if skip_existing and all(path.exists() for path in png_files):
                logger.info("Todos os mapas ja existem, pulando: %s", nc_file)
                continue

            dataset, data = open_product_data(nc_file, product.product_name)
            try:
                titles = _forecast_titles(
                    dataset.attrs,
                    model,
                    variable,
                    calibration,
                    style.title,
                    period,
                    initialization,
                )
                for region, output_file in zip(REGIONS, png_files):
                    if render_map(
                        data,
                        region,
                        style,
                        output_file,
                        titles,
                        palette,
                        skip_existing=skip_existing,
                    ):
                        generated.append(output_file)
            finally:
                dataset.close()

    return generated


def _parse_forecast_date(value: str | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, str):
        return pd.to_datetime(value, format="%Y%m%d", errors="raise").normalize()
    return pd.Timestamp(value).normalize()


def _product_directory(
    root: Path,
    base: str,
    calibration: str,
    model_dir: str,
    initialization: pd.Timestamp,
) -> Path:
    return (
        root
        / base
        / get_multimodel_version(base)
        / "forecast"
        / calibration
        / model_dir
        / str(initialization.year)
        / f"{initialization:%Y%m%d}00"
    )


def _forecast_products(
    variable: str,
    calibration: str,
) -> tuple[ForecastProduct, ...]:
    if calibration == "nocalib":
        return (
            ForecastProduct("anomaly", "anomaly"),
            ForecastProduct("total", "total"),
        )

    positive_name = "above_mean" if calibration == "regr" else "above_median"
    return (
        ForecastProduct("anomaly", "anomaly"),
        ForecastProduct("total", "total"),
        ForecastProduct("mlterciles", "probability_tercile"),
        ForecastProduct(positive_name, "probability_positive"),
    )


def _forecast_style(
    variable: str,
    product_name: str,
    period: str,
) -> MapStyle | None:
    if variable == "prec":
        if product_name == "anomaly":
            return MapStyle(
                "PRECIPITATION ANOMALY (mm)",
                (-180, -130, -90, -60, -30, -10, -5, 5, 10, 30, 60, 90, 130, 180),
                (34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20),
            )
        if product_name == "total":
            levels = (
                (0, 5, 10, 20, 30, 50, 70, 100, 150, 200)
                if period in SHORT_PRECIPITATION_PERIODS
                else (0, 10, 20, 40, 60, 100, 140, 200, 300, 400)
            )
            return MapStyle(
                "PRECIPITATION (mm)",
                levels,
                (27, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83),
            )
        if product_name == "mlterciles":
            return MapStyle(
                "PROB. MOST LIKELY PRECIP. TERCILE (%)",
                (-100, -90, -80, -70, -60, -50, -40, 40, 50, 60, 70, 80, 90, 100),
                (34, 33, 32, 31, 30, 29, 27, 26, 25, 24, 23, 22, 20),
                factor=100.0,
                tercile_colorbar_labels=True,
                colorbar_extend="neither",
            )
        if product_name in {"above_mean", "above_median"}:
            return MapStyle(
                "PROB. PRECIP. ABOVE NORMAL (%)",
                (0, 10, 20, 30, 40, 45, 55, 60, 70, 80, 90, 100),
                (34, 33, 32, 30, 29, 27, 26, 25, 24, 22, 20),
                factor=100.0,
                colorbar_extend="neither",
            )

    if variable == "t2mt":
        if product_name == "anomaly":
            return MapStyle(
                "2-METRE TEMPERATURE ANOMALY (°C)",
                (-6, -5, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 5, 6),
                (47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61),
                compact_colorbar_ticks=True,
            )
        if product_name == "total":
            return MapStyle(
                "2-METRE TEMPERATURE (°C)",
                (-30, -27, -24, -21, -18, -15, -12, -8, -4, 4, 8, 12, 15, 18, 21, 24, 27, 30),
                (100, 83, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99),
                draw_contours=True,
            )
        if product_name == "mlterciles":
            return MapStyle(
                "PROB. MOST LIKELY TEMP. TERCILE (%)",
                (-100, -90, -80, -70, -60, -50, -40, 40, 50, 60, 70, 80, 90, 100),
                (20, 22, 23, 24, 25, 26, 27, 29, 30, 31, 32, 33, 34),
                factor=100.0,
                tercile_colorbar_labels=True,
                colorbar_extend="neither",
            )
        if product_name in {"above_mean", "above_median"}:
            return MapStyle(
                "PROB. TEMPERATURE ABOVE NORMAL (%)",
                (0, 10, 20, 30, 40, 45, 55, 70, 80, 90, 100),
                (20, 22, 24, 25, 26, 27, 30, 32, 33, 34),
                factor=100.0,
                colorbar_extend="neither",
            )
    return None


def _forecast_titles(
    attributes: dict,
    model: str,
    variable: str,
    calibration: str,
    product_title: str,
    period: str,
    initialization: pd.Timestamp,
) -> tuple[str, str, str]:
    del variable
    calibration_label = {
        "nocalib": "",
        "regr": " CALIBRATED (REGR.)",
        "cox": " CALIBRATED (COX)",
    }[calibration]
    model_label = (
        "MULTIMODEL" if model == "multimodel" else build_model_title(model).upper()
    )
    line_1 = f"{model_label}{calibration_label} {product_title}"
    source_label = (
        "MULTIMODEL SUBC + BAM1.2"
        if model == "multimodel"
        else build_model_title(model).upper()
    )
    line_2 = (
        f"FORECAST ({source_label}) ISSUED: "
        f"{_format_title_date(initialization)}"
    )
    valid_start, valid_end = _valid_dates(attributes, period, initialization)
    duration = (valid_end - valid_start).days + 1
    line_3 = (
        f"FOR {PERIOD_TITLES[period]}: {_format_title_date(valid_start)} "
        f"TO {_format_title_date(valid_end)} ({duration} DAYS)"
    )
    return line_1, line_2, line_3


def _valid_dates(
    attributes: dict,
    period: str,
    initialization: pd.Timestamp,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    try:
        valid_start = pd.Timestamp(attributes["valid_start"]).normalize()
        valid_end = pd.Timestamp(attributes["valid_end"]).normalize()
    except (KeyError, TypeError, ValueError):
        start, end = get_periods_aggregation()[period]
        valid_start = initialization + pd.Timedelta(days=start)
        valid_end = initialization + pd.Timedelta(days=end - 1)
    return valid_start, valid_end


def _format_title_date(value: pd.Timestamp | datetime) -> str:
    return pd.Timestamp(value).strftime("%d %b %Y").upper()


def _output_filename(
    model_dir: str,
    variable: str,
    figure_name: str,
    calibration: str,
    initialization: pd.Timestamp,
    period: str,
    region: str,
) -> str:
    return (
        f"subc_{model_dir}_{calibration}_{variable}_{figure_name}_"
        f"{initialization:%Y%m%d}00_{period}_{region}.png"
    )
