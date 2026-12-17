from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd
import xarray as xr

from ..config.loader import get_climatology_period


@dataclass(frozen=True)
class WeekSpec:
    """Posicao e faixa mensal de uma inicializacao climatologica."""

    name: str
    month_offset: int
    first_day: int


@dataclass(frozen=True)
class ClimatologyWindow:
    """Datas das tres semanas usadas pela climatologia subsazonal."""

    dates: xr.DataArray
    month_name: str
    week_group: str


def _parse_forecast_date(
    forecast_date: str | date | datetime | pd.Timestamp,
) -> pd.Timestamp:
    if isinstance(forecast_date, str):
        parsed = pd.to_datetime(forecast_date, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(forecast_date)

    return parsed.normalize()


def _selected_week_specs(
    forecast_date: pd.Timestamp,
) -> tuple[str, tuple[WeekSpec, ...]]:
    """Retorna o grupo operacional e suas tres inicializacoes."""

    month = forecast_date.month
    day = forecast_date.day

    if 1 <= day <= 7:
        if month == 1:
            return "week01", (
                WeekSpec("central", 0, 1),
                WeekSpec("next", 0, 8),
                WeekSpec("next2", 0, 15),
            )

        return "week01", (
            WeekSpec("previous", -1, 22),
            WeekSpec("central", 0, 1),
            WeekSpec("next", 0, 8),
        )
    if 8 <= day <= 14:
        return "week02", (
            WeekSpec("previous", 0, 1),
            WeekSpec("central", 0, 8),
            WeekSpec("next", 0, 15),
        )
    if 15 <= day <= 21:
        return "week03", (
            WeekSpec("previous", 0, 8),
            WeekSpec("central", 0, 15),
            WeekSpec("next", 0, 22),
        )

    return "week04", (
        WeekSpec("previous", 0, 15),
        WeekSpec("central", 0, 22),
        WeekSpec("next", 1, 1),
    )


def _wednesday_in_week(year: int, month: int, first_day: int) -> pd.Timestamp:
    """Localiza a unica quarta-feira na faixa mensal de sete dias."""

    final_day = min(first_day + 6, calendar.monthrange(year, month)[1])
    candidates = pd.date_range(
        start=pd.Timestamp(year=year, month=month, day=first_day),
        end=pd.Timestamp(year=year, month=month, day=final_day),
        freq="W-WED",
    )

    if len(candidates) != 1:
        raise ValueError(
            "Esperava exatamente uma quarta-feira para "
            f"year={year}, month={month}, days={first_day}-{final_day}"
        )

    return candidates[0]


def build_climatology_window(
    forecast_date: str | date | datetime | pd.Timestamp,
    *,
    base: str = "subc",
) -> ClimatologyWindow:
    """Constroi as tres semanas climatologicas para uma inicializacao.

    A dimensao ``week`` identifica as tres semanas selecionadas; ``year``
    preserva os anos climatologicos para permitir leave-one-out sem converter
    os dados para NumPy.
    """

    parsed = _parse_forecast_date(forecast_date)
    start_year, end_year = get_climatology_period(base)

    if start_year > end_year:
        raise ValueError(
            f"Periodogost climatologico invalido: {start_year}-{end_year}"
        )

    week_group, week_specs = _selected_week_specs(parsed)
    years = list(range(start_year, end_year + 1))

    dates = [
        [
            _wednesday_in_week(
                target_month.year,
                target_month.month,
                spec.first_day,
            )
            for year in years
            for target_month in (
                pd.Timestamp(
                    year=year,
                    month=parsed.month,
                    day=1,
                )
                + pd.DateOffset(months=spec.month_offset),
            )
        ]
        for spec in week_specs
    ]

    dates_array = xr.DataArray(
        dates,
        dims=("week", "year"),
        coords={
            "week": [spec.name for spec in week_specs],
            "year": years,
        },
        name="init_date",
        attrs={
            "description": (
                "Three weekly initialization dates used by the "
                "subseasonal climatology"
            ),
        },
    )

    return ClimatologyWindow(
        dates=dates_array,
        month_name=calendar.month_name[parsed.month].casefold(),
        week_group=week_group,
    )


def build_monthly_climatology_windows(month: int, *, base: str = "subc") -> tuple[ClimatologyWindow, ...]:
    """Build four monthly positions using the same windows as realtime.

    January's first position uses its first three initializations in every
    climatological year. December's fourth position includes January of the
    following year, including 2017 for the 2016 group. Fifth Wednesdays are
    excluded; ``central`` always identifies the evaluated initialization.
    """
    if not 1 <= month <= 12:
        raise ValueError("month precisa estar entre 1 e 12")
    start, _ = get_climatology_period(base)
    return tuple(
        build_climatology_window(pd.Timestamp(year=start, month=month, day=day), base=base)
        for day in (1, 8, 15, 22)
    )
