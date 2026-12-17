from __future__ import annotations

from collections.abc import Mapping

import xarray as xr


def _require_1d_coordinate(
    data: xr.DataArray | xr.Dataset,
    coordinate: str,
) -> None:
    if coordinate not in data.coords:
        raise ValueError(f"Coordenada obrigatoria ausente: {coordinate}")
    if data[coordinate].dims != (coordinate,):
        raise ValueError(
            f"A coordenada {coordinate!r} deve ser unidimensional e "
            f"indexar a dimensao homonima; recebeu {data[coordinate].dims}"
        )


def normalize_coordinates(
    data: xr.DataArray | xr.Dataset,
    config: Mapping[str, str],
) -> xr.DataArray | xr.Dataset:
    """Normaliza latitude e longitude sem assumir o tamanho da grade."""

    _require_1d_coordinate(data, "lat")
    _require_1d_coordinate(data, "lon")

    latitude_order = config.get("latitude_order")
    longitude_order = config.get("longitude_order")
    longitude_convention = config.get("longitude_convention")

    if latitude_order not in {"ascending", "descending"}:
        raise ValueError(f"Ordem de latitude invalida: {latitude_order}")
    if longitude_order not in {"ascending", "descending"}:
        raise ValueError(f"Ordem de longitude invalida: {longitude_order}")
    if longitude_convention not in {"0_360", "-180_180", "preserve"}:
        raise ValueError(
            f"Convencao de longitude invalida: {longitude_convention}"
        )

    normalized = data

    if longitude_convention == "0_360":
        normalized = normalized.assign_coords(lon=normalized["lon"] % 360)
    elif longitude_convention == "-180_180":
        normalized = normalized.assign_coords(
            lon=((normalized["lon"] + 180) % 360) - 180
        )

    if not normalized.get_index("lon").is_unique:
        raise ValueError(
            "A normalizacao de longitude produziu coordenadas duplicadas"
        )

    normalized = normalized.sortby(
        "lat",
        ascending=latitude_order == "ascending",
    )
    normalized = normalized.sortby(
        "lon",
        ascending=longitude_order == "ascending",
    )

    return normalized
