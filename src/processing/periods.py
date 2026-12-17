from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import xarray as xr

from ..config.loader import get_periods_aggregation, get_variable_config


IncompletePeriodPolicy = Literal["drop", "raise"]


def required_lead_count(
    periods: Mapping[str, Sequence[int]] | None = None,
) -> int:
    """Retorna a quantidade de leads exigida pelos periodos configurados."""

    selected_periods = (
        get_periods_aggregation()
        if periods is None
        else periods
    )
    if not selected_periods:
        raise ValueError("Nenhum periodo configurado")

    final_leads: list[int] = []
    for period_name, bounds in selected_periods.items():
        if len(bounds) != 2:
            raise ValueError(
                f"Limites invalidos para {period_name}: {list(bounds)}"
            )
        start, end = bounds
        if start < 0 or end <= start:
            raise ValueError(
                f"Intervalo invalido para {period_name}: [{start}, {end}]"
            )
        final_leads.append(end)

    return max(final_leads)


def aggregate_periods(
    data: xr.DataArray,
    variable: str,
    *,
    lead_dim: str = "lead",
    periods: Mapping[str, Sequence[int]] | None = None,
    on_incomplete: IncompletePeriodPolicy = "drop",
) -> xr.DataArray:
    """Agrega os periodos subsazonais ao longo da dimensao de lead.

    Periodos sem todos os leads podem ser omitidos ou provocar erro. Em
    nenhuma situacao os leads ausentes sao completados com zero.
    """

    if lead_dim not in data.dims:
        raise ValueError(f"Dimensao de lead ausente: {lead_dim}")
    if on_incomplete not in {"drop", "raise"}:
        raise ValueError(
            f"Politica para periodo incompleto invalida: {on_incomplete}"
        )

    variable_config = get_variable_config(variable)
    aggregation = variable_config["aggregation"]
    if aggregation not in {"sum", "mean"}:
        raise ValueError(
            f"Agregacao invalida para {variable}: {aggregation}"
        )

    selected_periods = periods or get_periods_aggregation()
    lead_size = data.sizes[lead_dim]
    results: list[xr.DataArray] = []
    names: list[str] = []
    starts: list[int] = []
    ends: list[int] = []

    for period_name, bounds in selected_periods.items():
        if len(bounds) != 2:
            raise ValueError(
                f"Limites invalidos para {period_name}: {list(bounds)}"
            )

        start, end = bounds
        if start < 0 or end <= start:
            raise ValueError(
                f"Intervalo invalido para {period_name}: [{start}, {end}]"
            )

        if end > lead_size:
            if on_incomplete == "raise":
                raise ValueError(
                    f"Periodo {period_name} requer {end} leads, "
                    f"mas os dados possuem {lead_size}"
                )
            continue

        period_data = data.isel({lead_dim: slice(start, end)})

        if aggregation == "sum":
            aggregated = period_data.sum(
                dim=lead_dim,
                skipna=True,
                min_count=1,
            )
        else:
            aggregated = period_data.mean(dim=lead_dim, skipna=True)

        results.append(aggregated)
        names.append(period_name)
        starts.append(start)
        ends.append(end)

    if not results:
        raise ValueError("Nenhum periodo possui todos os leads necessarios")

    aggregated_periods = xr.concat(
        results,
        dim=xr.IndexVariable("period", names),
    )

    aggregated_periods.attrs = data.attrs.copy()
    
    aggregated_periods.attrs["aggregation"] = aggregation

    return aggregated_periods
