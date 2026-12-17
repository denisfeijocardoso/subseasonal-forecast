from __future__ import annotations

import xarray as xr


def get_no_calibration_results(
    hindcast_statistics: dict[str, xr.DataArray],
    realtime_forecast: xr.DataArray,
) -> dict[str, xr.DataArray]:
    """Retorna a previsao bruta e sua anomalia em relacao ao hindcast."""

    if "mean" not in hindcast_statistics:
        raise ValueError("Estatistica obrigatoria ausente no hindcast: mean")

    hindcast_mean = hindcast_statistics["mean"]
    try:
        forecast, mean = xr.align(
            realtime_forecast,
            hindcast_mean,
            join="exact",
        )
    except ValueError as exc:
        raise ValueError(
            "Forecast e media do hindcast possuem coordenadas incompativeis"
        ) from exc

    expected = {"period", "lat", "lon"}
    for label, data in (("forecast", forecast), ("media do hindcast", mean)):
        if set(data.dims) != expected:
            raise ValueError(
                f"Dimensoes invalidas em {label}: {data.dims}; "
                "esperadas: period, lat, lon"
            )

    anomaly = forecast - mean
    anomaly.name = "anomaly"
    anomaly.attrs = forecast.attrs.copy()
    anomaly.attrs["statistic"] = "anomaly"
    return {"total": forecast, "anomaly": anomaly}
