from __future__ import annotations

import xarray as xr


def _validate_climatology_dimensions(data: xr.DataArray) -> None:
    missing = {"week", "year"} - set(data.dims)
    if missing:
        raise ValueError(
            "Dimensoes climatologicas ausentes: " + ", ".join(sorted(missing))
        )
    if data.sizes["week"] != 3:
        raise ValueError(
            "A climatologia deve possuir exatamente tres semanas; "
            f"recebeu {data.sizes['week']}"
        )


def split_climatology_target(
    data: xr.DataArray,
    *,
    exclude_year: int | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Separa a climatologia e o alvo para leave-one-year-out."""

    _validate_climatology_dimensions(data)
    if exclude_year is None:
        return data, data
    if exclude_year not in data.coords["year"]:
        raise ValueError(f"Ano ausente na climatologia: {exclude_year}")
    return data.drop_sel(year=exclude_year), data.sel(year=[exclude_year])


def stack_climatology_samples(data: xr.DataArray) -> xr.DataArray:
    """Empilha as dimensoes subsazonais week e year em sample."""

    _validate_climatology_dimensions(data)
    return data.stack(sample=("week", "year"))


def compute_tercile_thresholds(
    samples: xr.DataArray,
    *,
    lower_quantile: float = 0.33,
    upper_quantile: float = 0.66,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calcula os limiares inferior e superior dos tercis."""

    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("Quantis dos tercis invalidos")
    if "sample" not in samples.dims:
        raise ValueError("Dimensao sample ausente")
    return (
        samples.quantile(lower_quantile, "sample", skipna=True),
        samples.quantile(upper_quantile, "sample", skipna=True),
    )


def compute_climatology_statistics(
    data: xr.DataArray,
    *,
    exclude_year: int | None = None,
) -> dict[str, xr.DataArray]:
    """Calcula estatisticas comuns de uma climatologia subsazonal."""

    climatology, target = split_climatology_target(
        data,
        exclude_year=exclude_year,
    )
    samples = stack_climatology_samples(climatology)
    mean = samples.mean("sample", skipna=True)
    q1 = samples.quantile(0.25, "sample", skipna=True)
    q3 = samples.quantile(0.75, "sample", skipna=True)

    statistics = {
        "total": climatology,
        "mean": mean,
        "median": samples.median("sample", skipna=True),
        "std": samples.std("sample", skipna=True),
        "iqr": q3 - q1,
        "anom": target - mean,
    }
    for name, statistic in statistics.items():
        statistic.name = name
        statistic.attrs = data.attrs.copy()
        statistic.attrs["statistic"] = name
        statistic.attrs["climatology_sample_size"] = samples.sizes["sample"]
        if exclude_year is not None:
            statistic.attrs["excluded_year"] = exclude_year
    return statistics
