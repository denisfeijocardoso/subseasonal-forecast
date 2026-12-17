from __future__ import annotations

from collections.abc import Mapping

import xarray as xr


STANDARD_DIMENSIONS = {
    "time": "lead",
    "member": "member",
    "lat": "lat",
    "lon": "lon",
}


def standardize_dimensions(
    data: xr.DataArray | xr.Dataset,
    dims: Mapping[str, str],
    *,
    keep_member: bool = True,
    drop_auxiliary_singletons: bool = True,
) -> xr.DataArray | xr.Dataset:
    """Renomeia dimensoes e remove dimensoes auxiliares singleton."""

    missing_config = set(STANDARD_DIMENSIONS) - set(dims)
    if missing_config:
        missing = ", ".join(sorted(missing_config))
        raise ValueError(f"Configuracao de dimensoes incompleta: {missing}")

    rename_dims: dict[str, str] = {}

    for logical_name, standard_name in STANDARD_DIMENSIONS.items():
        if logical_name == "member" and not keep_member:
            continue

        source_name = dims[logical_name]

        if source_name == standard_name:
            continue

        if source_name not in data.dims:
            continue

        if standard_name in data.dims:
            raise ValueError(
                f"Nao e possivel renomear {source_name!r} para "
                f"{standard_name!r}: a dimensao de destino ja existe"
            )

        rename_dims[source_name] = standard_name

    standardized = data.rename(rename_dims)

    if drop_auxiliary_singletons:
        standard_names = set(STANDARD_DIMENSIONS.values())
        auxiliary_singletons = {
            dim
            for dim, size in standardized.sizes.items()
            if size == 1 and dim not in standard_names
        }
        if auxiliary_singletons:
            standardized = standardized.squeeze(
                dim=sorted(auxiliary_singletons),
                drop=True,
            )

    required = {"lead", "lat", "lon"}
    missing_required = required - set(standardized.dims)
    if missing_required:
        missing = ", ".join(sorted(missing_required))
        raise ValueError(f"Dimensoes obrigatorias ausentes: {missing}")

    return standardized
