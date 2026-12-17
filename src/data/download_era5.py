from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
from datetime import date, datetime
import logging
from pathlib import Path
import tempfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

from ..config.paths import PATH_OBSERVATION


logger = logging.getLogger(__name__)

ERA5_DAILY_DATASET = "derived-era5-single-levels-daily-statistics"
ERA5_DIRECTORY = "era5"
TARGET_LATITUDE = np.arange(-90.0, 90.0, 1.0)
TARGET_LONGITUDE = np.arange(0.0, 360.0, 1.0)


@dataclass(frozen=True)
class MonthRequest:
    year: int
    month: int
    first_day: int
    last_day: int

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.date_range(
            f"{self.year}-{self.month:02d}-{self.first_day:02d}",
            f"{self.year}-{self.month:02d}-{self.last_day:02d}",
            freq="D",
        )


def _parse_date(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, str):
        parsed = pd.to_datetime(value, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(value)
    return parsed.normalize()


def plan_months(
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
) -> list[MonthRequest]:
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if start > end:
        raise ValueError("Data inicial posterior a data final")

    requests: list[MonthRequest] = []
    for period in pd.period_range(start, end, freq="M"):
        first_day = start.day if period == start.to_period("M") else 1
        month_end = calendar.monthrange(period.year, period.month)[1]
        last_day = end.day if period == end.to_period("M") else month_end
        requests.append(
            MonthRequest(period.year, period.month, first_day, last_day)
        )
    return requests


def build_era5_request(month: MonthRequest) -> dict[str, object]:
    """Monta a requisicao CDS para medias diarias de T2m em UTC."""

    return {
        "product_type": "reanalysis",
        "variable": ["2m_temperature"],
        "year": str(month.year),
        "month": [f"{month.month:02d}"],
        "day": [f"{day.day:02d}" for day in month.dates],
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def era5_daily_path(
    valid_date: str | date | datetime | pd.Timestamp,
    *,
    root: str | Path = PATH_OBSERVATION,
) -> Path:
    timestamp = _parse_date(valid_date)
    return (
        Path(root)
        / ERA5_DIRECTORY
        / str(timestamp.year)
        / f"era5_t2mt_daily_{timestamp:%Y%m%d}.nc"
    )


def _time_dimension(data: xr.DataArray) -> str:
    candidates = (
        dimension
        for dimension in ("valid_time", "time", "date")
        if dimension in data.dims
    )
    try:
        return next(candidates)
    except StopIteration as exc:
        raise ValueError(
            f"Dimensao temporal ERA5 ausente; dimensoes: {data.dims}"
        ) from exc


def _prepare_month(path: Path) -> xr.DataArray:
    with xr.open_dataset(path, decode_times=True, mask_and_scale=True) as dataset:
        if "t2m" not in dataset:
            raise ValueError(
                "Variavel 't2m' ausente no ERA5; "
                f"disponiveis: {list(dataset.data_vars)}"
            )
        data = dataset["t2m"]
        time_dimension = _time_dimension(data)
        rename = {
            source: target
            for source, target in (
                (time_dimension, "time"),
                ("latitude", "latitude"),
                ("longitude", "longitude"),
            )
            if source != target
        }
        if rename:
            data = data.rename(rename)
        if "latitude" not in data.dims or "longitude" not in data.dims:
            raise ValueError(
                "Coordenadas latitude/longitude ausentes no ERA5: "
                f"{data.dims}"
            )
        if data.latitude[0] > data.latitude[-1]:
            data = data.sortby("latitude")
        data = data.interp(
            latitude=TARGET_LATITUDE,
            longitude=TARGET_LONGITUDE,
            method="linear",
        ).astype("float32")
        data = data.load()

    data.name = "t2m"
    data.attrs.update(
        {
            "long_name": "Daily mean 2 metre temperature",
            "units": "K",
            "source": "ERA5",
            "daily_statistic": "daily_mean",
            "time_zone": "UTC+00:00",
            "source_frequency": "1_hourly",
        }
    )
    return data.transpose("time", "latitude", "longitude")


def split_monthly_file(
    monthly_path: str | Path,
    *,
    root: str | Path = PATH_OBSERVATION,
    overwrite: bool = False,
    selected_dates: pd.DatetimeIndex | None = None,
) -> list[Path]:
    """Interpola um download mensal e o publica em arquivos diarios."""

    monthly = _prepare_month(Path(monthly_path))
    available = pd.DatetimeIndex(monthly.time.values).normalize()
    requested = available if selected_dates is None else selected_dates.normalize()
    missing = requested.difference(available)
    if not missing.empty:
        raise ValueError(
            "Datas solicitadas ausentes no download ERA5: "
            + ", ".join(date.strftime("%Y%m%d") for date in missing)
        )

    outputs: list[Path] = []
    for valid_date in requested:
        destination = era5_daily_path(valid_date, root=root)
        outputs.append(destination)
        if destination.exists() and not overwrite:
            logger.info("Arquivo ja existe, pulando: %s", destination)
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".part")
        temporary.unlink(missing_ok=True)
        daily = monthly.sel(time=[valid_date.to_datetime64()])
        daily.to_dataset().to_netcdf(temporary)
        with xr.open_dataset(temporary) as check:
            if check.sizes.get("time") != 1 or "t2m" not in check:
                raise ValueError(f"Arquivo diario ERA5 invalido: {temporary}")
        temporary.replace(destination)
        logger.info("Arquivo salvo: %s", destination)

    return outputs


def download_era5_daily(
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
    *,
    root: str | Path = PATH_OBSERVATION,
    overwrite: bool = False,
    client: cdsapi.Client | None = None,
) -> list[Path]:
    """Baixa ERA5 mensalmente e grava T2m em um NetCDF por dia."""

    cds_client = client or cdsapi.Client()
    outputs: list[Path] = []
    for month in plan_months(start_date, end_date):
        destinations = [era5_daily_path(day, root=root) for day in month.dates]
        if not overwrite and all(path.exists() for path in destinations):
            logger.info("Mes completo ja existe, pulando: %04d-%02d", month.year, month.month)
            outputs.extend(destinations)
            continue

        with tempfile.TemporaryDirectory(prefix="subseasonal-era5-") as temp_dir:
            monthly_path = Path(temp_dir) / f"era5_t2mt_{month.year}{month.month:02d}.nc"
            logger.info("Solicitando ERA5: %04d-%02d", month.year, month.month)
            cds_client.retrieve(
                ERA5_DAILY_DATASET,
                build_era5_request(month),
                str(monthly_path),
            )
            outputs.extend(
                split_monthly_file(
                    monthly_path,
                    root=root,
                    overwrite=overwrite,
                    selected_dates=month.dates,
                )
            )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixar medias diarias ERA5 de temperatura a 2 metros.",
    )
    parser.add_argument("--start-date", default="19980101")
    parser.add_argument("--end-date", default="20171231")
    parser.add_argument("--output-root", type=Path, default=PATH_OBSERVATION)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    months = plan_months(args.start_date, args.end_date)
    logger.info(
        "ERA5 diario: %s a %s (%d requisicoes mensais); destino=%s/era5",
        args.start_date,
        args.end_date,
        len(months),
        args.output_root,
    )
    if args.dry_run:
        for month in months:
            print(
                f"{month.year}-{month.month:02d}: "
                f"{month.first_day:02d}..{month.last_day:02d}"
            )
        return
    download_era5_daily(
        args.start_date,
        args.end_date,
        root=args.output_root,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
