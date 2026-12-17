"""Verification maps using the seasonal renderer, palettes and metric scales."""

import logging
from pathlib import Path

from seasonal.src.plotting.palettes import verification_palette
from seasonal.src.plotting.seasonal_map_common import REGIONS, open_product_data, render_map
from seasonal.src.plotting.verification_maps import VERIFICATION_PRODUCTS, _verification_style

from ..config.loader import get_periods_aggregation
from ..config.paths import PATH_FIGURES, PATH_POSTPROCESSING
from ..io.verification_writer import build_verification_filename, build_verification_output_path
from .verification_common import (
    field_label, graphic_directory, graphic_stem, issued_label,
    model_label, period_label, reference_label,
)

logger = logging.getLogger(__name__)


def run_python_maps_verification(
    model: str, variable: str, calibration: str, forecast_date: str, *,
    skip_existing: bool = True, input_root: Path = PATH_POSTPROCESSING,
    output_root: Path = PATH_FIGURES, regions=None,
) -> list[Path]:
    """Plot existing NetCDFs without calculating or modifying verification metrics."""
    in_dir = build_verification_output_path("subc", model, calibration, output_root=input_root)
    out_dir = graphic_directory(output_root, model, calibration, forecast_date)
    generated = []
    for period in get_periods_aggregation():
        for product in VERIFICATION_PRODUCTS:
            # All eight subseasonal accumulations are at most 30 days. Use the
            # seasonal monthly precipitation bias scale, retaining its colors.
            style = _verification_style(variable, product.product_name, "mnth")
            if style is None:
                continue
            path = in_dir / build_verification_filename(
                model, variable, calibration, product.product_name, period, forecast_date)
            if not path.is_file():
                logger.warning("Arquivo nao encontrado, pulando: %s", path)
                continue
            outputs = [(region, out_dir / (graphic_stem(
                model, variable, calibration, product.figure_name, period,
                forecast_date, region.name) + ".png"))
                for region in (REGIONS if regions is None else regions)]
            if skip_existing and all(output.is_file() for _, output in outputs):
                continue
            ds, da = open_product_data(path, product.product_name)
            try:
                if set(da.dims) != {"lat", "lon"}:
                    raise ValueError(f"Grade invalida em {path}: {da.dims}")
                titles = (
                    f"{product.metric_title}: {model_label(model, calibration)} REF: {reference_label(variable)}",
                    field_label(variable, product.product_name),
                    f"ISSUED: {issued_label(forecast_date)} VALID FOR {period_label(period)}",
                )
                palette = verification_palette(style.palette_files)
                for region, output in outputs:
                    if render_map(da, region, style, output, titles, palette,
                                  skip_existing=skip_existing):
                        generated.append(output)
            finally:
                ds.close()
    return generated
