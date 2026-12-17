from __future__ import annotations

import numpy as np
import xarray as xr


CLIMATOLOGY_DIMENSIONS = {"period", "week", "year", "lat", "lon"}
FORECAST_DIMENSIONS = {"period", "lat", "lon"}


def _require_exact_dimensions(
    data: xr.DataArray,
    expected: set[str],
    *,
    label: str,
) -> None:
    dimensions = set(data.dims)
    missing = expected - dimensions
    unexpected = dimensions - expected
    if not missing and not unexpected:
        return

    details = []
    if missing:
        details.append("ausentes: " + ", ".join(sorted(missing)))
    if unexpected:
        details.append("inesperadas: " + ", ".join(sorted(unexpected)))
    raise ValueError(f"Dimensoes invalidas em {label}: " + "; ".join(details))


def stack_calibration_samples(data: xr.DataArray) -> xr.DataArray:
    """Empilha as tres semanas e os anos na dimensao amostral."""

    _require_exact_dimensions(
        data,
        CLIMATOLOGY_DIMENSIONS,
        label="climatologia",
    )
    if data.sizes["week"] != 3:
        raise ValueError(
            "A climatologia deve possuir exatamente tres semanas; "
            f"recebeu {data.sizes['week']}"
        )

    return data.stack(sample=("week", "year")).transpose(
        "period",
        "sample",
        "lat",
        "lon",
    )


def align_calibration_samples(
    observation: xr.DataArray,
    hindcast: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Alinha observacao e hindcast sem alterar suas coordenadas."""

    _require_exact_dimensions(
        observation,
        CLIMATOLOGY_DIMENSIONS,
        label="observacao",
    )
    _require_exact_dimensions(
        hindcast,
        CLIMATOLOGY_DIMENSIONS,
        label="hindcast",
    )
    try:
        return xr.align(observation, hindcast, join="exact")
    except ValueError as exc:
        raise ValueError(
            "Observacao e hindcast possuem coordenadas climatologicas "
            "incompativeis"
        ) from exc


def compute_anomaly_correlation(
    observation_anomaly: xr.DataArray,
    hindcast_anomaly: xr.DataArray,
) -> xr.DataArray:
    """Calcula a correlacao sobre as semanas e anos climatologicos."""

    observation, hindcast = align_calibration_samples(
        observation_anomaly,
        hindcast_anomaly,
    )
    observation_samples = stack_calibration_samples(observation)
    hindcast_samples = stack_calibration_samples(hindcast)
    correlation = (
        xr.corr(observation_samples, hindcast_samples, dim="sample")
        .fillna(0)
        .clip(min=0)
    )
    correlation.name = "correlation"
    correlation.attrs.update(
        {
            "statistic": "anomaly_correlation",
            "sample_dimensions": "week,year",
            "sample_size": observation_samples.sizes["sample"],
        }
    )
    return correlation.transpose("period", "lat", "lon")


def compute_most_likely_terciles(
    probability_below: xr.DataArray,
    probability_central: xr.DataArray,
    probability_above: xr.DataArray,
) -> xr.DataArray:
    """Codifica a categoria mais provavel pelo sinal da probabilidade."""

    for label, probability in (
        ("abaixo", probability_below),
        ("central", probability_central),
        ("acima", probability_above),
    ):
        _require_exact_dimensions(
            probability,
            FORECAST_DIMENSIONS,
            label=f"probabilidade {label}",
        )

    try:
        below, central, above = xr.align(
            probability_below,
            probability_central,
            probability_above,
            join="exact",
        )
    except ValueError as exc:
        raise ValueError("Probabilidades possuem coordenadas incompativeis") from exc

    probabilities = xr.concat(
        [below, central, above],
        dim=xr.IndexVariable("tercile", ["below", "central", "above"]),
    )
    all_missing = probabilities.isnull().all("tercile")
    maximum_index = probabilities.fillna(-np.inf).argmax("tercile")
    maximum_value = probabilities.max("tercile", skipna=True)

    most_likely = xr.zeros_like(maximum_value)
    most_likely = xr.where(
        maximum_index == 0,
        -maximum_value,
        most_likely,
    )
    most_likely = xr.where(
        maximum_index == 2,
        maximum_value,
        most_likely,
    )
    most_likely = xr.where(all_missing, np.nan, most_likely)
    most_likely.name = "mlterciles"
    return most_likely.transpose("period", "lat", "lon")
