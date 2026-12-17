from __future__ import annotations

from collections.abc import Mapping

import xarray as xr


def ensemble_mean(data: xr.DataArray) -> xr.DataArray:
    """Calcula a media dos membros de um ensemble."""

    if "member" not in data.dims:
        raise ValueError("Dimensao obrigatoria ausente: member")
    return data.mean("member", skipna=True, keep_attrs=True)


def equal_weight_model_mean(
    model_data: Mapping[str, xr.DataArray],
) -> xr.DataArray:
    """Calcula a media de modelos alinhados, com pesos iguais."""

    if len(model_data) < 2:
        raise ValueError(
            "Sao necessarios pelo menos 2 modelos para o multimodelo"
        )

    aligned = xr.align(*model_data.values(), join="exact")
    stacked = xr.concat(
        [
            data.expand_dims(model=[model])
            for model, data in zip(model_data, aligned)
        ],
        dim="model",
    )
    return stacked.mean("model", skipna=True, keep_attrs=True)
