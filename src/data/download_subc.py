from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import logging
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry
import xarray as xr

from ..config.config_models import (
    build_model_dir_name,
    get_dim_names,
    get_model_base,
)
from ..config.loader import get_variable_config
from ..config.paths import PATH_FORECAST, PATH_HINDCAST
from ..processing.periods import required_lead_count


logger = logging.getLogger(__name__)

SUBC_DOWNLOAD_MODELS = ("cfs", "esrl", "gefs")
SUBC_DOWNLOAD_VARIABLES = ("prec", "t2mt")

SUBC_ENDPOINTS = {
    "cfs": {
        "forecast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.NCEP/.CFSv2/.forecast"
        ),
        "hindcast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.NCEP/.CFSv2/.hindcast"
        ),
    },
    "esrl": {
        "forecast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.ESRL/.FIMr1p1/.forecast_weekly"
        ),
        "hindcast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.ESRL/.FIMr1p1/.hindcast"
        ),
    },
    "gefs": {
        "forecast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.EMC/.GEFSv12_CPC/.forecast"
        ),
        "hindcast": (
            "https://iridl.ldeo.columbia.edu/"
            "SOURCES/.Models/.SubC/.EMC/.GEFSv12_CPC/.hindcast/.weekly"
        ),
    },
}


@dataclass(frozen=True)
class DownloadRequest:
    """Uma transferencia SubC completamente resolvida."""

    product: str
    model: str
    variable: str
    initialization: pd.Timestamp
    url: str
    destination: Path


def _parse_date(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    if isinstance(value, str):
        parsed = pd.to_datetime(value, format="%Y%m%d", errors="raise")
    else:
        parsed = pd.Timestamp(value)
    return parsed.normalize()


def _validate_model_variable(model: str, variable: str) -> None:
    if model not in SUBC_DOWNLOAD_MODELS:
        raise ValueError(f"Modelo sem download SubC configurado: {model}")
    if variable not in SUBC_DOWNLOAD_VARIABLES:
        raise ValueError(f"Variavel de download invalida: {variable}")


def _iri_variable(variable: str) -> str:
    return get_variable_config(variable)["model_variable"]


def _iri_date(timestamp: pd.Timestamp) -> str:
    return f"{timestamp.day}%20{timestamp:%b}%20{timestamp.year}"


def build_subc_forecast_url(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
) -> str:
    """Constroi a URL IRI de uma previsao em tempo real."""

    _validate_model_variable(model, variable)
    initialization = _parse_date(forecast_date)
    endpoint = SUBC_ENDPOINTS[model]["forecast"]
    iri_variable = _iri_variable(variable)
    return (
        f"{endpoint}/.{iri_variable}/S/"
        f"%280000%20{_iri_date(initialization)}%29VALUES/data.nc"
    )


def build_subc_hindcast_url(
    init_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
) -> str:
    """Constroi a URL IRI de uma inicializacao de hindcast."""

    _validate_model_variable(model, variable)
    initialization = _parse_date(init_date)
    endpoint = SUBC_ENDPOINTS[model]["hindcast"]
    iri_variable = _iri_variable(variable)
    iri_date = _iri_date(initialization)
    return (
        f"{endpoint}/.{iri_variable}/S/"
        f"%280000%20{iri_date}%29"
        f"%281800%20{iri_date}%29RANGEEDGES/data.nc"
    )


def subc_hindcast_path(
    init_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_HINDCAST,
) -> Path:
    """Retorna o destino padronizado de um hindcast."""

    _validate_model_variable(model, variable)
    initialization = _parse_date(init_date)
    model_dir = build_model_dir_name(model)
    base = get_model_base(model)
    filename = (
        f"{variable}_daily_{model_dir}_hcst_"
        f"{initialization:%Y%m%d}.nc"
    )
    return Path(root) / base / model_dir / str(initialization.year) / filename


def subc_forecast_path(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_FORECAST,
) -> Path:
    """Retorna o destino padronizado de uma previsao em tempo real."""

    _validate_model_variable(model, variable)
    initialization = _parse_date(forecast_date)
    model_dir = build_model_dir_name(model)
    base = get_model_base(model)
    filename = (
        f"{variable}_daily_{model_dir}_fcst_"
        f"{initialization:%Y%m%d}.nc"
    )
    return (
        Path(root)
        / base
        / model_dir
        / str(initialization.year)
        / f"{initialization:%Y%m}"
        / filename
    )


def plan_subc_forecast(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_FORECAST,
) -> DownloadRequest:
    initialization = _parse_date(forecast_date)
    return DownloadRequest(
        product="forecast",
        model=model,
        variable=variable,
        initialization=initialization,
        url=build_subc_forecast_url(initialization, model, variable),
        destination=subc_forecast_path(
            initialization,
            model,
            variable,
            root=root,
        ),
    )


def plan_subc_hindcast(
    init_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_HINDCAST,
) -> DownloadRequest:
    initialization = _parse_date(init_date)
    return DownloadRequest(
        product="hindcast",
        model=model,
        variable=variable,
        initialization=initialization,
        url=build_subc_hindcast_url(initialization, model, variable),
        destination=subc_hindcast_path(
            initialization,
            model,
            variable,
            root=root,
        ),
    )


def _wednesdays(
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
) -> pd.DatetimeIndex:
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if start > end:
        raise ValueError("Data inicial posterior a data final")
    return pd.date_range(start=start, end=end, freq="W-WED")


def plan_subc_hindcast_range(
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
    *,
    models: Sequence[str] = SUBC_DOWNLOAD_MODELS,
    variables: Sequence[str] = SUBC_DOWNLOAD_VARIABLES,
    root: str | Path = PATH_HINDCAST,
) -> list[DownloadRequest]:
    """Planeja downloads para todas as quartas-feiras de um intervalo."""

    requests_to_make: list[DownloadRequest] = []
    for initialization in _wednesdays(start_date, end_date):
        for model in models:
            for variable in variables:
                requests_to_make.append(
                    plan_subc_hindcast(
                        initialization,
                        model,
                        variable,
                        root=root,
                    )
                )
    return requests_to_make


def _requests_session() -> requests.Session:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _validate_netcdf(path: Path, request: DownloadRequest) -> None:
    """Confirma variavel e dimensoes essenciais antes de publicar o arquivo."""

    expected_variable = _iri_variable(request.variable)
    dimensions = get_dim_names(
        get_model_base(request.model),
        request.model,
        product=request.product,
    )
    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as dataset:
        if expected_variable not in dataset:
            raise ValueError(
                f"Variavel {expected_variable!r} ausente no download; "
                f"disponiveis: {list(dataset.data_vars)}"
            )
        data = dataset[expected_variable]
        required_sources = {
            dimensions[logical]
            for logical in ("time", "member", "lat", "lon")
        }
        missing = required_sources - set(data.dims)
        if missing:
            raise ValueError(
                "Dimensoes esperadas ausentes no download: "
                + ", ".join(sorted(missing))
            )
        lead_dimension = dimensions["time"]
        if data.sizes[lead_dimension] < required_lead_count():
            raise ValueError(
                f"Download possui {data.sizes[lead_dimension]} leads; "
                f"sao necessarios {required_lead_count()}"
            )


def download_request(
    request: DownloadRequest,
    *,
    overwrite: bool = False,
    timeout: int = 300,
    session: requests.Session | None = None,
) -> Path:
    """Transfere, valida e publica atomicamente um arquivo NetCDF."""

    destination = request.destination
    if destination.exists() and not overwrite:
        logger.info("Arquivo ja existe, pulando: %s", destination)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        temporary.unlink()

    client = session or _requests_session()
    close_session = session is None
    try:
        logger.info(
            "Baixando %s %s %s: %s",
            request.model,
            request.variable,
            request.initialization.strftime("%Y%m%d"),
            request.url,
        )
        with client.get(
            request.url,
            stream=True,
            timeout=timeout,
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with temporary.open("wb") as output, tqdm(
                desc=destination.name,
                total=total,
                unit="B",
                unit_scale=True,
                ncols=100,
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
                        progress.update(len(chunk))

        _validate_netcdf(temporary, request)
        temporary.replace(destination)
        logger.info("Arquivo salvo: %s", destination)
        return destination
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        if close_session:
            client.close()


def download_subc_forecast(
    forecast_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_FORECAST,
    overwrite: bool = False,
) -> Path:
    request = plan_subc_forecast(
        forecast_date,
        model,
        variable,
        root=root,
    )
    return download_request(request, overwrite=overwrite)


def download_subc_hindcast(
    init_date: str | date | datetime | pd.Timestamp,
    model: str,
    variable: str,
    *,
    root: str | Path = PATH_HINDCAST,
    overwrite: bool = False,
) -> Path:
    request = plan_subc_hindcast(
        init_date,
        model,
        variable,
        root=root,
    )
    return download_request(request, overwrite=overwrite)


def download_subc_hindcast_range(
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
    *,
    models: Sequence[str] = SUBC_DOWNLOAD_MODELS,
    variables: Sequence[str] = SUBC_DOWNLOAD_VARIABLES,
    root: str | Path = PATH_HINDCAST,
    overwrite: bool = False,
) -> list[Path]:
    requests_to_make = plan_subc_hindcast_range(
        start_date,
        end_date,
        models=models,
        variables=variables,
        root=root,
    )
    session = _requests_session()
    try:
        return [
            download_request(
                request,
                overwrite=overwrite,
                session=session,
            )
            for request in requests_to_make
        ]
    finally:
        session.close()


def _expand_choice(value: str, available: Sequence[str]) -> tuple[str, ...]:
    return tuple(available) if value == "all" else (value,)


def _print_requests(requests_to_make: Iterable[DownloadRequest]) -> None:
    for request in requests_to_make:
        print(f"[{request.model} {request.variable} {request.initialization:%Y%m%d}]")
        print(f"URL: {request.url}")
        print(f"OUT: {request.destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baixar forecasts e hindcasts dos modelos SubC via IRI.",
    )
    parser.add_argument(
        "--product",
        required=True,
        choices=("forecast", "hindcast"),
    )
    parser.add_argument("--date")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument(
        "--model",
        default="all",
        choices=("all", *SUBC_DOWNLOAD_MODELS),
    )
    parser.add_argument(
        "--var",
        default="all",
        choices=("all", *SUBC_DOWNLOAD_VARIABLES),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    models = _expand_choice(args.model, SUBC_DOWNLOAD_MODELS)
    variables = _expand_choice(args.var, SUBC_DOWNLOAD_VARIABLES)

    if args.product == "forecast":
        if not args.date or args.start_date or args.end_date:
            raise ValueError(
                "Forecast requer --date e nao aceita --start-date/--end-date"
            )
        requests_to_make = [
            plan_subc_forecast(args.date, model, variable)
            for model in models
            for variable in variables
        ]
    else:
        if not args.start_date or not args.end_date or args.date:
            raise ValueError(
                "Hindcast requer --start-date e --end-date e nao aceita --date"
            )
        requests_to_make = plan_subc_hindcast_range(
            args.start_date,
            args.end_date,
            models=models,
            variables=variables,
        )

    _print_requests(requests_to_make)
    if args.dry_run:
        logger.info("Dry-run: nenhuma transferencia foi iniciada.")
        return

    session = _requests_session()
    try:
        for request in requests_to_make:
            download_request(
                request,
                overwrite=args.overwrite,
                session=session,
            )
    finally:
        session.close()


if __name__ == "__main__":
    main()
