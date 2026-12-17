from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import xarray as xr

from ..config.config_models import get_coordinate_config
from ..config.loader import get_observation_config
from ..config.paths import PATH_OBSERVATION
from ..processing.climatology_window import ClimatologyWindow, build_climatology_window
from ..processing.climatology_statistics import (
    compute_climatology_statistics,
    compute_tercile_thresholds,
    stack_climatology_samples,
)
from ..processing.coordinates import normalize_coordinates
from ..processing.dimensions import standardize_dimensions
from ..processing.periods import aggregate_periods, required_lead_count


class ObservationUnavailableError(ValueError):
    """A fonte observacional solicitada ainda nao esta disponivel."""

def _available_config(variable: str) -> dict:
    config = get_observation_config(variable)

    if not config.get("available", False):
        reason = config.get("reason", "fonte observacional indisponivel")
        raise ObservationUnavailableError(
            f"Observacao de {variable!r} indisponivel: {reason}"
        )
    
    return config


def _observation_path(
    observation_root: Path,
    config: dict,
    valid_date: pd.Timestamp,
) -> Path:
    return (
        observation_root
        / config["directory"]
        / str(valid_date.year)
        / config["filename"].format(date=valid_date)
    )


def _load_observation_day(
    valid_date: pd.Timestamp,
    lead: int,
    *,
    observation_root: Path,
    config: dict,
    latitudes=None,
) -> xr.DataArray:

    path = _observation_path(observation_root, config, valid_date)

    with xr.open_dataset(path, decode_times=True, mask_and_scale=True) as dataset:
        data = dataset[config["variable"]]
        source_attrs = data.attrs.copy()

        data = standardize_dimensions(
            data,
            config["dimensions"],
            keep_member=False,
        )

        if latitudes is not None:
            data = normalize_coordinates(data, get_coordinate_config()).sel(lat=latitudes)

        minimum = config.get("minimum_valid_value")
        if minimum is not None:
            negative_values = config.get("negative_values")

            if negative_values == "zero":
                data = xr.where(data < minimum, minimum, data)
            elif negative_values == "nan":
                data = data.where(data >= minimum)
            else:
                raise ValueError(
                    "Regra para valores abaixo de "
                    f"{minimum} nao suportada: {negative_values!r}"
                )

        data.attrs = source_attrs

        conversion = config.get("unit_conversion")
        if conversion:
            data = (
                data * float(conversion.get("scale_factor", 1.0))
                + float(conversion.get("add_offset", 0.0))
            )
            data.attrs = source_attrs
            data.attrs["units"] = conversion["units"]

        data = data.assign_coords(lead=[lead])
        data = data.load()

    data.name = "observation"
    return data


def _load_initialization(
    init_date: pd.Timestamp,
    *,
    observation_root: Path,
    config: dict,
    latitudes=None,
) -> xr.DataArray:
    daily_data = [
        _load_observation_day(
            init_date + pd.Timedelta(days=lead),
            lead,
            observation_root=observation_root,
            config=config,
            latitudes=latitudes,
        )
        for lead in range(required_lead_count())
    ]
    return xr.concat(daily_data, dim="lead")


def load_observation_daily(
    forecast_date: str | date | datetime | pd.Timestamp,
    variable: str,
    *,
    observation_root: str | Path = PATH_OBSERVATION,
    window: ClimatologyWindow | None = None,
) -> xr.DataArray:
    """Carrega 44 dias observados para a janela climatologica subsazonal."""

    config = _available_config(variable)
    window = window if window is not None else build_climatology_window(forecast_date)
    coordinate_config = get_coordinate_config()
    root = Path(observation_root)

    week_data: list[xr.DataArray] = []
    
    for week in window.dates.get_index("week"):

        year_data: list[xr.DataArray] = []

        for year in window.dates.get_index("year"):

            init_date = pd.Timestamp(
                window.dates.sel(week=week, year=year).item()
            ).normalize()
            initialized = _load_initialization(
                init_date,
                observation_root=root,
                config=config,
            )

            year_data.append(initialized.expand_dims(year=[int(year)]))

        week_data.append(
            xr.concat(year_data, dim="year").expand_dims(week=[str(week)])
        )

    observation = xr.concat(week_data, dim="week")
    observation = normalize_coordinates(
        observation,
        coordinate_config,
    )
    init_dates = window.dates.transpose("week", "year")

    valid_dates = init_dates.expand_dims(
        lead=observation.coords["lead"]
    ).transpose("week", "year", "lead")

    lead_offsets = xr.DataArray(
        pd.timedelta_range(
            start="0D",
            periods=observation.sizes["lead"],
            freq="D",
        ),
        dims="lead",
        coords={"lead": observation.coords["lead"]},
    )

    valid_dates = valid_dates + lead_offsets

    observation = observation.assign_coords(
        init_date=init_dates,
        valid_date=valid_dates,
    ).transpose("week", "year", "lead", "lat", "lon")

    observation.name = "observation"

    observation.attrs.update(
        {
            "source": config["source"],
            "variable": variable,
            "units": config["daily_units"][0],
            "week_group": window.week_group,
        }
    )
    
    return observation


def load_observation_periods(
    forecast_date: str | date | datetime | pd.Timestamp,
    variable: str,
    *,
    observation_root: str | Path = PATH_OBSERVATION,
    window: ClimatologyWindow | None = None,
) -> xr.DataArray:
    """Carrega a observacao diaria e calcula os periodos subsazonais."""

    daily = load_observation_daily(
        forecast_date,
        variable,
        observation_root=observation_root,
        **({"window": window} if window is not None else {}),
    )

    periods = aggregate_periods(
        daily,
        variable,
        on_incomplete="raise",
    )

    config = _available_config(variable)
    periods.attrs["units"] = config["aggregated_units"]
    
    return periods


def compute_observation_statistics(
    observations: xr.DataArray,
    *,
    exclude_year: int | None = None,
) -> dict[str, xr.DataArray]:
    """Calcula estatisticas da climatologia observacional subsazonal.

    As tres semanas e os anos climatologicos formam uma unica amostra. Quando
    ``exclude_year`` e informado, as tres semanas desse ano sao removidas da
    climatologia e suas anomalias sao calculadas com as 51 amostras
    restantes.
    """

    required_dimensions = {"period", "week", "year"}
    missing_dimensions = required_dimensions - set(observations.dims)

    if missing_dimensions:
        missing = ", ".join(sorted(missing_dimensions))
        raise ValueError(
            f"Dimensoes obrigatorias ausentes nas observacoes: {missing}"
        )

    statistics = compute_climatology_statistics(
        observations,
        exclude_year=exclude_year,
    )
    samples = stack_climatology_samples(statistics["total"])
    tinf, tsup = compute_tercile_thresholds(samples)
    statistics["tinf"] = tinf
    statistics["tsup"] = tsup

    for name in ("tinf", "tsup"):
        statistics[name].name = name
        statistics[name].attrs = observations.attrs.copy()
        statistics[name].attrs["statistic"] = name
        statistics[name].attrs["climatology_sample_size"] = samples.sizes["sample"]
        if exclude_year is not None:
            statistics[name].attrs["excluded_year"] = exclude_year

    return statistics


def observation_latitudes(date, variable, observation_root):
    """Read the normalized latitude index without loading precipitation or temperature."""
    config = _available_config(variable)
    path = _observation_path(Path(observation_root), config, pd.Timestamp(date))
    with xr.open_dataset(path, decode_times=False) as dataset:
        data = standardize_dimensions(dataset[config["variable"]], config["dimensions"],
                                      keep_member=False)
        return normalize_coordinates(data, get_coordinate_config()).get_index("lat")


def load_observation_periods_streaming(forecast_date, variable, *,
                                       observation_root=PATH_OBSERVATION, window=None, latitudes=None):
    """Agrega uma inicializacao por vez sem reter todos os dados diarios."""
    config = _available_config(variable)
    window = window if window is not None else build_climatology_window(forecast_date)
    def load(init_date):
        daily = _load_initialization(init_date, observation_root=Path(observation_root), config=config, latitudes=latitudes)
        return normalize_coordinates(daily, get_coordinate_config())
    weeks = []
    for week in window.dates.get_index("week"):
        years = []
        for year in window.dates.get_index("year"):
            init_date = pd.Timestamp(window.dates.sel(week=week, year=year).item()).normalize()
            daily = load(init_date)
            periods = aggregate_periods(daily, variable, on_incomplete="raise")
            periods = periods.assign_coords(init_date=init_date)
            years.append(periods.expand_dims(year=[int(year)]))
            del daily, periods
        weeks.append(xr.concat(years, dim="year").expand_dims(week=[str(week)]))
    result = xr.concat(weeks, dim="week")
    result = result.assign_coords(init_date=window.dates.transpose("week", "year"))
    result.attrs.update(variable=variable, week_group=window.week_group)
    result.name = "observation"
    result.attrs.update(source=config["source"], units=config["aggregated_units"])
    order = ["period", "week", "year"]
    if "member" in result.dims:
        order.append("member")
    return result.transpose(*order, "lat", "lon")
