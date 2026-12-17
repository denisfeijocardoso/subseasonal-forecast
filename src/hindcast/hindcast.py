from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import xarray as xr

from ..config.config_models import (
    build_model_dir_name,
    get_coordinate_config,
    get_dim_names,
    get_hindcast_config,
    get_list_models,
    get_model_base,
    get_model_variable,
)
from ..config.loader import get_variable_config
from ..config.paths import PATH_HINDCAST
from ..processing.climatology_statistics import compute_climatology_statistics
from ..processing.climatology_window import ClimatologyWindow, build_climatology_window
from ..processing.coordinates import normalize_coordinates
from ..processing.dimensions import standardize_dimensions
from ..processing.ensemble import ensemble_mean, equal_weight_model_mean
from ..processing.periods import aggregate_periods, required_lead_count


def _hindcast_path(
    hindcast_root: Path,
    base: str,
    model: str,
    variable: str,
    init_date: pd.Timestamp,
) -> Path:
    """Constroi o caminho de um hindcast diario."""

    model_dir = build_model_dir_name(model)
    filename = (
        f"{variable}_daily_{model_dir}_hcst_{init_date:%Y%m%d}.nc"
    )
    return hindcast_root / base / model_dir / str(init_date.year) / filename


def _load_hindcast_initialization(
    init_date: pd.Timestamp,
    model: str,
    variable: str,
    *,
    hindcast_root: Path,
    keep_member: bool,
    latitudes=None,
) -> xr.DataArray:
    """Carrega e padroniza uma inicializacao do hindcast."""

    base = get_model_base(model)
    hindcast_config = get_hindcast_config(model)
    path = _hindcast_path(
        hindcast_root,
        base,
        model,
        variable,
        init_date,
    )

    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
        variable_name = get_model_variable(model, variable)
        if variable_name not in dataset:
            raise ValueError(
                f"Variavel {variable_name!r} ausente em {path}; "
                f"disponiveis: {list(dataset.data_vars)}"
            )

        data = dataset[variable_name]
        source_attrs = data.attrs.copy()
        data = standardize_dimensions(
            data,
            get_dim_names(base, model, product="hindcast"),
            keep_member=True,
        )
        data = normalize_coordinates(
            data,
            get_coordinate_config(base, model),
        )

        lead_count = required_lead_count()
        if data.sizes["lead"] < lead_count:
            raise ValueError(
                f"Hindcast {model} em {init_date:%Y-%m-%d} possui "
                f"{data.sizes['lead']} leads; sao necessarios {lead_count}"
            )
        data = data.isel(lead=slice(0, lead_count)).assign_coords(
            lead=range(lead_count)
        )

        if latitudes is not None:
            data = data.sel(lat=latitudes)

        data = data.where(data != -9999.0)

        if variable == "prec":
            data = data.where(data >= 0)
            factor = hindcast_config["precipitation_factor"]
            data = data * factor
            source_attrs["units"] = "mm/day"

        if not keep_member:
            if "member" not in data.dims:
                raise ValueError(f"Dimensao de membro ausente no modelo {model}")
            data = data.mean("member", skipna=True)

        data.attrs = source_attrs
        data = data.load()

    data.name = "hindcast"
    return data


def load_hindcast_daily(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    keep_member: bool = True,
    hindcast_root: str | Path = PATH_HINDCAST,
    window: ClimatologyWindow | None = None,
) -> xr.DataArray:
    """Carrega as 54 inicializacoes da climatologia subsazonal."""

    window = window if window is not None else build_climatology_window(forecast_date)
    root = Path(hindcast_root)
    week_data: list[xr.DataArray] = []

    for week in window.dates.get_index("week"):
        year_data: list[xr.DataArray] = []

        for year in window.dates.get_index("year"):
            init_date = pd.Timestamp(
                window.dates.sel(week=week, year=year).item()
            ).normalize()
            initialized = _load_hindcast_initialization(
                init_date,
                model,
                variable,
                hindcast_root=root,
                keep_member=keep_member,
            )
            year_data.append(initialized.expand_dims(year=[int(year)]))
        
        week_data.append(
            xr.concat(year_data, dim="year").expand_dims(week=[str(week)])
        )

    hindcast = xr.concat(week_data, dim="week")
    init_dates = window.dates.transpose("week", "year")
    lead_offsets = xr.DataArray(
        pd.timedelta_range(
            start="0D",
            periods=hindcast.sizes["lead"],
            freq="D",
        ),
        dims="lead",
        coords={"lead": hindcast.coords["lead"]},
    )
    valid_dates = (
        init_dates.expand_dims(lead=hindcast.coords["lead"])
        .transpose("week", "year", "lead")
        + lead_offsets
    )
    hindcast = hindcast.assign_coords(
        init_date=init_dates,
        valid_date=valid_dates,
    )

    dimension_order = ["week", "year"]
    if keep_member:
        dimension_order.append("member")
    dimension_order.extend(["lead", "lat", "lon"])
    hindcast = hindcast.transpose(*dimension_order)
    hindcast.name = "hindcast"
    hindcast.attrs.update(
        {
            "base": get_model_base(model),
            "model": model,
            "variable": variable,
            "week_group": window.week_group,
        }
    )
    return hindcast


def load_hindcast_periods(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    keep_member: bool = True,
    hindcast_root: str | Path = PATH_HINDCAST,
    window: ClimatologyWindow | None = None,
) -> xr.DataArray:
    """Carrega o hindcast diario e calcula os periodos subsazonais."""

    daily = load_hindcast_daily(
        forecast_date,
        model,
        variable,
        keep_member=keep_member,
        hindcast_root=hindcast_root,
        **({"window": window} if window is not None else {}),
    )
    periods = aggregate_periods(
        daily,
        variable,
        on_incomplete="raise",
    )
    variable_config = get_variable_config(variable)
    periods.attrs["units"] = (
        "mm" if variable == "prec" else daily.attrs.get("units", "")
    )
    periods.attrs["aggregation"] = variable_config["aggregation"]
    return periods


def ensemble_mean_hindcast(hindcast: xr.DataArray) -> xr.DataArray:
    """Calcula a media dos membros de um hindcast."""

    return ensemble_mean(hindcast)


def combine_hindcast_models(
    hindcasts: Mapping[str, xr.DataArray],
) -> xr.DataArray:
    """Combina medias de ensemble com o mesmo peso para cada modelo."""

    if len(hindcasts) < 2:
        raise ValueError(
            "Sao necessarios pelo menos 2 modelos para o multimodelo"
        )

    model_means = {
        model: (
            ensemble_mean_hindcast(hindcast)
            if "member" in hindcast.dims
            else hindcast
        )
        for model, hindcast in hindcasts.items()
    }
    multimodel = equal_weight_model_mean(model_means)
    multimodel.name = "hindcast"
    multimodel.attrs["model"] = "multimodel"
    multimodel.attrs["models"] = ",".join(model_means)
    return multimodel


def load_hindcast_multimodel(
    forecast_date: str | date | datetime | pd.Timestamp,
    variable: str,
    *,
    models: Sequence[str] | None = None,
    hindcast_root: str | Path = PATH_HINDCAST,
) -> xr.DataArray:
    """Carrega os modelos e calcula o hindcast multimodelo por periodo."""

    selected_models = list(
        get_list_models("subc") if models is None else models
    )
    if len(selected_models) < 2:
        raise ValueError(
            "Sao necessarios pelo menos 2 modelos para o multimodelo"
        )
    if len(selected_models) != len(set(selected_models)):
        raise ValueError("A lista de modelos contem valores repetidos")

    hindcasts = {
        model: load_hindcast_periods(
            forecast_date,
            model,
            variable,
            keep_member=False,
            hindcast_root=hindcast_root,
        )
        for model in selected_models
    }
    return combine_hindcast_models(hindcasts)


def compute_hindcast_statistics(
    hindcast: xr.DataArray,
    *,
    exclude_year: int | None = None,
) -> dict[str, xr.DataArray]:
    """Calcula estatisticas do ensemble mean do hindcast."""

    if "period" not in hindcast.dims:
        raise ValueError("Dimensao obrigatoria ausente: period")
    ensemble_mean = (
        ensemble_mean_hindcast(hindcast)
        if "member" in hindcast.dims
        else hindcast
    )
    all_statistics = compute_climatology_statistics(
        ensemble_mean,
        exclude_year=exclude_year,
    )
    return {
        name: all_statistics[name]
        for name in ("total", "mean", "std", "anom")
    }


def load_hindcast_periods_streaming(forecast_date, model, variable, *,
                                    keep_member=True, hindcast_root=PATH_HINDCAST,
                                    window=None, mean_after_aggregation=False, latitudes=None):
    """Agrega uma inicializacao por vez e permite reduzir membros apos agregar."""
    window = window if window is not None else build_climatology_window(forecast_date)
    def load(init_date):
        return _load_hindcast_initialization(
            init_date, model, variable, hindcast_root=Path(hindcast_root),
            keep_member=keep_member or mean_after_aggregation, latitudes=latitudes)
    weeks = []
    for week in window.dates.get_index("week"):
        years = []
        for year in window.dates.get_index("year"):
            init_date = pd.Timestamp(window.dates.sel(week=week, year=year).item()).normalize()
            daily = load(init_date)
            periods = aggregate_periods(daily, variable, on_incomplete="raise")
            if mean_after_aggregation:
                periods = ensemble_mean_hindcast(periods)
            periods = periods.assign_coords(init_date=init_date)
            years.append(periods.expand_dims(year=[int(year)]))
            del daily, periods
        weeks.append(xr.concat(years, dim="year").expand_dims(week=[str(week)]))
    result = xr.concat(weeks, dim="week")
    result = result.assign_coords(init_date=window.dates.transpose("week", "year"))
    result.attrs.update(variable=variable, week_group=window.week_group)
    result.name = "hindcast"
    result.attrs.update(base=get_model_base(model), model=model,
                        units="mm" if variable == "prec" else result.attrs.get("units", ""),
                        aggregation=get_variable_config(variable)["aggregation"])
    order = ["period", "week", "year"]
    if "member" in result.dims:
        order.append("member")
    return result.transpose(*order, "lat", "lon")
