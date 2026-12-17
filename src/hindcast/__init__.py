"""Leitura e estatisticas dos hindcasts subsazonais."""

from .hindcast import (
    compute_hindcast_statistics,
    load_hindcast_daily,
    load_hindcast_periods,
)

__all__ = [
    "compute_hindcast_statistics",
    "load_hindcast_daily",
    "load_hindcast_periods",
]
