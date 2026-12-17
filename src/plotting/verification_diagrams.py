"""Subseasonal diagrams; rendering helpers mirror seasonal diagrams_verif_seasonal.

The five helpers below retain the seasonal colors, binning, ROC and layout.
Only input paths, issue/period labels and climatology are subseasonal.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from sklearn.metrics import roc_auc_score, roc_curve

from seasonal.src.plotting.seasonal_map_common import REGIONS, Region
from ..config.loader import get_periods_aggregation
from ..config.paths import PATH_FIGURES, PATH_POSTPROCESSING
from ..io.verification_writer import build_verification_filename, build_verification_output_path
from .verification_common import (
    climatology_label, graphic_directory, graphic_stem, issued_label,
    model_label, period_label, reference_label,
)

logger = logging.getLogger(__name__)
DIAGRAM_PRODUCTS = (
    ("lowertercile", "binobstinf", "probtinf"),
    ("uppertercile", "binobstsup", "probtsup"),
    ("positiveanom", "binobsmed", "probmed"),
)


def run_python_diagrams_verification(
    model: str, variable: str, calibration: str, forecast_date: str, *,
    skip_existing: bool = True, input_root: Path = PATH_POSTPROCESSING,
    output_root: Path = PATH_FIGURES, regions=None,
) -> list[Path]:
    in_dir = build_verification_output_path("subc", model, calibration, output_root=input_root)
    out_dir = graphic_directory(output_root, model, calibration, forecast_date)
    generated = []
    for period in get_periods_aggregation():
        for product, obs_name, prob_name in DIAGRAM_PRODUCTS:
            paths = [in_dir / build_verification_filename(
                model, variable, calibration, name, period, forecast_date)
                for name in (obs_name, prob_name)]
            if not all(path.is_file() for path in paths):
                logger.warning("Arquivos de diagrama ausentes: %s", paths)
                continue
            with xr.open_dataset(paths[0]) as obs_ds, xr.open_dataset(paths[1]) as prob_ds:
                observations, probabilities = xr.align(obs_ds[obs_name], prob_ds[prob_name], join="exact")
                if set(observations.dims) != {"time", "lat", "lon"} or set(probabilities.dims) != set(observations.dims):
                    raise ValueError(f"Dimensoes de diagrama invalidas: {paths}")
                probabilities = probabilities.transpose(*observations.dims)
                for region in (REGIONS if regions is None else regions):
                    outputs = {kind: out_dir / (graphic_stem(
                        model, variable, calibration, f"{kind}diagram_{product}",
                        period, forecast_date, region.name) + ".png")
                        for kind in ("roc", "reliability")}
                    if skip_existing and all(path.is_file() for path in outputs.values()):
                        continue
                    obs = _select_geographic_region(observations, region).values.ravel()
                    prob = _select_geographic_region(probabilities, region).values.ravel()
                    valid = np.isfinite(obs) & np.isfinite(prob)
                    obs, prob = obs[valid], prob[valid]
                    if not np.isin(obs, [0, 1]).all() or ((prob < 0) | (prob > 1)).any():
                        raise ValueError(f"Eventos/probabilidades invalidos: {paths}")
                    if obs.size == 0 or np.unique(obs).size < 2:
                        logger.warning("Sem duas classes observadas: %s %s %s", period, product, region.name)
                        continue
                    title1 = f"{model_label(model, calibration)} REF: {reference_label(variable)}"
                    var_title = {"prec": "PRECIPITATION", "t2mt": "2-METRE TEMPERATURE"}[variable]
                    event = {"lowertercile": "IN LOWER TERCILE", "uppertercile": "IN UPPER TERCILE",
                             "positiveanom": "POS. OR NEG. ANOMALY"}[product]
                    title2 = f"{var_title} {event} {climatology_label()}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    args = (obs.astype(int), prob)
                    titles = (title1, title2, issued_label(forecast_date), period_label(period))
                    if _plot_roc_diagram(*args, outputs["roc"], *titles, skip_existing=skip_existing):
                        generated.append(outputs["roc"])
                    if _plot_reliability_diagram(*args, outputs["reliability"], *titles,
                                                  calibration, product, skip_existing=skip_existing):
                        generated.append(outputs["reliability"])
    return generated


def _select_geographic_region(data: xr.DataArray, region: Region) -> xr.DataArray:
    """Seleciona uma regiao pelos limites usados nos mapas Python.

    As longitudes sao comparadas em 0--360 e regioes que cruzam Greenwich
    usam a uniao dos intervalos dos dois lados do meridiano.
    """
    if "lat" not in data.coords or "lon" not in data.coords:
        raise ValueError("Dados dos diagramas precisam ter coordenadas lat e lon")

    lat_mask = (data.lat >= region.lat_min) & (data.lat <= region.lat_max)
    longitude_span = region.lon_max - region.lon_min
    normalized_lon = data.lon % 360

    if abs(longitude_span) >= 360:
        lon_mask = xr.ones_like(data.lon, dtype=bool)
    else:
        lon_min = region.lon_min % 360
        lon_max = region.lon_max % 360
        if lon_min <= lon_max:
            lon_mask = (normalized_lon >= lon_min) & (normalized_lon <= lon_max)
        else:
            lon_mask = (normalized_lon >= lon_min) | (normalized_lon <= lon_max)

    selected = data.where(lat_mask & lon_mask, drop=True)
    if selected.sizes.get("lat", 0) == 0 or selected.sizes.get("lon", 0) == 0:
        raise ValueError(f"Grade sem pontos na regiao {region.name}")
    return selected


def _plot_roc_diagram(
    obs: np.ndarray,
    prob: np.ndarray,
    output_file: Path,
    title1: str,
    title2: str,
    issued_label: str,
    valid_label: str,
    *,
    skip_existing: bool,
) -> bool:
    if skip_existing and output_file.exists():
        return False

    roc_auc = roc_auc_score(obs, prob)
    fpr, tpr, _ = roc_curve(obs, prob)

    plt.figure(figsize=(4, 4))
    plt.plot(fpr, tpr, color="black", lw=1.5)
    plt.plot([-0.08, 1.08], [-0.08, 1.08], color="grey", lw=1)
    plt.xlim([-0.08, 1.08])
    plt.ylim([-0.08, 1.08])
    plt.xlabel("FALSE ALARM RATE", fontsize=8)
    plt.ylabel("HIT RATE", fontsize=8)
    plt.title(
        f"ROC DIAGRAM: {title1}"
        f"\n{title2}\n"
        f"ISSUED: {issued_label}  VALID FOR {valid_label}",
        fontsize=9,
    )
    plt.text(0.5, 0.2, f"ROC AREA = {roc_auc:.2f}", fontsize=8)
    plt.grid(False)
    plt.savefig(output_file, dpi=120, bbox_inches="tight")
    plt.close()

    logger.info("ROC salvo: %s", output_file)
    return True


def _plot_reliability_diagram(
    obs: np.ndarray,
    prob: np.ndarray,
    output_file: Path,
    title1: str,
    title2: str,
    issued_label: str,
    valid_label: str,
    calibration: str,
    product: str,
    *,
    skip_existing: bool,
) -> bool:
    if skip_existing and output_file.exists():
        return False

    title1 = re.sub(r"\bMULTIMODEL ([AB])\b", r"MULTIMODEL (GROUP \1)", title1)
    title1 = re.sub(r"\(REF:\s*(ERA5|GPCP)\)", r"REF: \1", title1)

    # Replica o R do fluxo BAM/Jaci: arredonda antes de distribuir as
    # probabilidades nos intervalos fechados a direita.
    prob = np.round(np.clip(np.asarray(prob, dtype=np.float64), 0, 1), 1)
    prob_pred, prob_true = _reliability_curve_r(obs, prob)

    plt.figure(figsize=(4, 4))

    bin_centers, bin_heights = _attribute_histogram(prob)

    if bin_heights is None:
        plt.close()
        logger.warning("Sem bins validos para reliability: %s", output_file)
        return False

    bin_width = 0.0008
    ax = plt.gca()
    for x, h in zip(bin_centers, bin_heights):
        bar = patches.FancyBboxPatch(
            (x - bin_width / 2, 0),
            bin_width,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.015",
            linewidth=0,
            facecolor="gray",
            alpha=0.6,
        )
        ax.add_patch(bar)

    plt.plot(prob_pred, prob_true, color="black", linewidth=2)
    plt.plot(
        [-0.03, 1.03],
        [-0.03, 1.03],
        color="black",
        linestyle="-",
        linewidth=1,
    )
    plt.xlabel("FORECAST PROBABILITY", fontsize=8)
    plt.ylabel("OBSERVED RELATIVE FREQUENCY", fontsize=8)
    plt.title(
        f"RELIAB. DIAGR.: {title1}\n"
        f"{title2}\n"
        f"ISSUED: {issued_label}  VALID FOR {valid_label}",
        fontsize=9,
    )
    plt.xlim(-0.03, 1.03)
    plt.ylim(-0.03, 1.03)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(output_file, dpi=120, bbox_inches="tight")
    plt.close()

    logger.info("RELIABILITY salvo: %s", output_file)
    return True


def _reliability_bin_ids(prob: np.ndarray, nbins: int) -> np.ndarray:
    """Right-closed bins after decimal rounding in double precision.

    Round after conversion: float32 0.6 is slightly above the 0.6 boundary.
    Use the same assignments for the curve and its probability histogram.
    """
    rounded = np.round(np.asarray(prob, dtype=np.float64), 1)
    edges = np.arange(1, nbins, dtype=np.float64) / nbins
    return np.searchsorted(edges, rounded, side="left")


def _reliability_curve_r(
    obs: np.ndarray,
    prob: np.ndarray,
    nbins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula ``g1 / h1``, mantendo bins vazios sem frequencia definida.

    ``prob`` deve chegar arredondada para uma casa decimal, como ocorre em
    ``reliability_diagram_prec.r`` e ``reliability_diagram_t2mt.r``.
    """
    bin_edges = np.linspace(0, 1, nbins + 1)
    bin_centers = bin_edges[:-1] + (1 / nbins) / 2
    bin_ids = _reliability_bin_ids(prob, nbins)
    bin_counts = np.bincount(bin_ids, minlength=nbins)[:nbins]
    event_counts = np.bincount(
        bin_ids[obs == 1],
        minlength=nbins,
    )[:nbins]
    observed_frequency = np.divide(
        event_counts,
        bin_counts,
        out=np.full(nbins, np.nan, dtype=float),
        where=bin_counts > 0,
    )
    return bin_centers, observed_frequency


def _attribute_histogram(
    prob: np.ndarray,
    nbins: int = 10,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Replica os bins e a normalizacao de ``hist`` em attributediagr.r."""

    bin_edges = np.linspace(0, 1, nbins + 1)
    bin_centers = bin_edges[:-1] + (1 / nbins) / 2

    # O hist() do R usa intervalos fechados a direita por padrao:
    # [0, 0.1], (0.1, 0.2], ..., (0.9, 1.0].
    bin_ids = _reliability_bin_ids(prob, nbins)
    bin_counts = np.bincount(
        bin_ids,
        minlength=nbins,
    )[:nbins]

    total = bin_counts.sum()
    if total == 0:
        return bin_centers, None

    return bin_centers, bin_counts / total
