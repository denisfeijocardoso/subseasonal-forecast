from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import os

from ..config.config_logging import setup_logging
from ..config.config_models import get_list_models
from ..data.download_subc import download_subc_forecast
from ..data.prepare_bam_forecast import prepare_bam_forecast
from ..io.realtime_writer import (
    write_observation_statistics,
    write_realtime_results,
)
from ..plotting import run_python_maps_realtime
from ..processing.realtime_products import build_realtime_products
from .common import (
    find_available_models,
    parse_forecast_date,
    resolve_forecast_date,
    select_calibrations,
    select_models_to_download,
    select_models_to_run,
    select_variables,
    validate_model,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MapTask:
    model: str
    variable: str
    calibration: str
    forecast_date: str
    overwrite: bool = False


@dataclass(frozen=True)
class RealtimeRunConfig:
    forecast_date: str
    variable: str = "all"
    model: str = "all"
    calibration: str = "all"
    include_multimodel: bool = False
    skip_download: bool = False
    overwrite_download: bool = False
    cox_workers: int = 4
    skip_maps: bool = False
    only_maps: bool = False
    map_workers: int = min(4, os.cpu_count() or 1)
    overwrite_maps: bool = False

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "RealtimeRunConfig":
        return cls(
            forecast_date=args.forecast_date,
            variable=args.variable,
            model=args.model,
            calibration=args.calibration,
            include_multimodel=args.include_multimodel,
            skip_download=args.skip_download,
            overwrite_download=args.overwrite_download,
            cox_workers=args.cox_workers,
            skip_maps=args.skip_maps,
            only_maps=args.only_maps,
            map_workers=args.map_workers,
            overwrite_maps=args.overwrite_maps,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Baixar forecasts e gerar previsoes subsazonais calibradas e "
            "nao calibradas."
        )
    )
    parser.add_argument(
        "--forecast-date",
        required=True,
        help="Data de inicializacao no formato YYYYMMDD.",
    )
    parser.add_argument(
        "--var",
        dest="variable",
        default="all",
        choices=("all", "prec", "t2mt"),
    )
    parser.add_argument(
        "--model",
        default="all",
        choices=("all", "multimodel", "cfs", "esrl", "gefs", "bam"),
    )
    parser.add_argument(
        "--calibration",
        default="all",
        choices=("all", "nocalib", "regr", "cox"),
    )
    parser.add_argument(
        "--include-multimodel",
        action="store_true",
        help="Inclui o multimodelo junto aos modelos individuais.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Usa os forecasts que ja estao em disco.",
    )
    parser.add_argument(
        "--overwrite-download",
        action="store_true",
        help="Substitui os forecasts existentes durante o download.",
    )
    parser.add_argument(
        "--cox-workers",
        type=int,
        default=4,
        help="Numero de processos usados na calibracao COX (padrao: 4).",
    )
    parser.add_argument(
        "--skip-maps",
        action="store_true",
        help="Nao gera os mapas depois dos produtos NetCDF.",
    )
    parser.add_argument(
        "--only-maps",
        action="store_true",
        help="Gera somente mapas a partir dos NetCDFs existentes no posproc.",
    )
    parser.add_argument(
        "--map-workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Numero de processos usados para gerar mapas (padrao: 4).",
    )
    parser.add_argument(
        "--overwrite-maps",
        action="store_true",
        help="Refaz os mapas que ja existem.",
    )
    return parser.parse_args()


def _run_map_task(task: MapTask) -> int:
    return len(
        run_python_maps_realtime(
            "subc",
            task.model,
            task.variable,
            task.calibration,
            task.forecast_date,
            skip_existing=not task.overwrite,
        )
    )


def _run_map_queue(tasks: list[MapTask], workers: int) -> int:
    if not tasks:
        return 0
    if workers <= 1:
        return sum(_run_map_task(task) for task in tasks)

    generated = 0
    logger.info(
        "Gerando mapas em paralelo: tarefas=%s processos=%s",
        len(tasks),
        workers,
    )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_task = {
            executor.submit(_run_map_task, task): task for task in tasks
        }
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                generated += future.result()
            except Exception:
                logger.exception(
                    "Falha nos mapas: var=%s model=%s calibration=%s",
                    task.variable,
                    task.model,
                    task.calibration,
                )
                raise
    return generated


def _models_for_maps(
    model: str,
    configured_models: list[str],
    include_multimodel: bool,
) -> list[str]:
    if model == "all":
        selected = list(configured_models)
    else:
        selected = [model]
    if include_multimodel and "multimodel" not in selected:
        selected.insert(0, "multimodel")
    return selected


def _build_map_tasks(
    config: RealtimeRunConfig,
    forecast_date: str,
    variables: list[str],
    calibrations: list[str],
    configured_models: list[str],
) -> list[MapTask]:
    return [
        MapTask(
            model=model,
            variable=variable,
            calibration=calibration,
            forecast_date=forecast_date,
            overwrite=config.overwrite_maps,
        )
        for variable in variables
        for model in _models_for_maps(
            config.model,
            configured_models,
            config.include_multimodel,
        )
        for calibration in calibrations
    ]


def _download_forecasts(
    forecast_date: str,
    variable: str,
    models: list[str],
    *,
    overwrite: bool,
) -> None:
    for model in models:
        logger.info(
            "Baixando forecast: date=%s var=%s model=%s",
            forecast_date,
            variable,
            model,
        )
        download_subc_forecast(
            forecast_date,
            model,
            variable,
            overwrite=overwrite,
        )


def _report_models(
    forecast_date: str,
    variable: str,
    available: list[str],
    missing: list[str],
) -> None:
    logger.info(
        "Modelos disponiveis para %s em %s: %s",
        variable,
        forecast_date,
        available,
    )
    if missing:
        logger.warning(
            "Modelos indisponiveis para %s em %s: %s",
            variable,
            forecast_date,
            missing,
        )


def run_realtime(config: RealtimeRunConfig) -> list[str]:
    """Executa download, calibrações e escrita dos NetCDFs."""

    reference_date = parse_forecast_date(config.forecast_date)
    initialization = resolve_forecast_date(reference_date)
    forecast_date = initialization.strftime("%Y%m%d")
    setup_logging()

    logger.info(
        "Data de referencia informada: %s",
        reference_date.strftime("%Y%m%d"),
    )
    logger.info(
        "Inicializacao SubC selecionada: %s",
        forecast_date,
    )

    configured_models = list(get_list_models("subc"))
    if config.cox_workers < 1:
        raise ValueError("--cox-workers precisa ser maior ou igual a 1")
    if config.map_workers < 1:
        raise ValueError("--map-workers precisa ser maior ou igual a 1")
    if config.only_maps and config.skip_maps:
        raise ValueError("--only-maps e --skip-maps nao podem ser usados juntos")
    validate_model(config.model, configured_models)
    variables = select_variables(config.variable)
    calibrations = select_calibrations(config.calibration)

    if config.only_maps:
        map_tasks = _build_map_tasks(
            config,
            forecast_date,
            variables,
            calibrations,
            configured_models,
        )
        logger.info(
            "Modo somente mapas: date=%s vars=%s models=%s calibrations=%s",
            forecast_date,
            variables,
            [task.model for task in map_tasks[::len(calibrations)]],
            calibrations,
        )
        generated_maps = _run_map_queue(map_tasks, config.map_workers)
        logger.info("Mapas subsazonais gerados: %s", generated_maps)
        return []

    models_to_download = select_models_to_download(
        config.model,
        configured_models,
        config.include_multimodel,
    )

    logger.info(
        "Iniciando realtime subsazonal: date=%s vars=%s model=%s "
        "calibrations=%s",
        forecast_date,
        variables,
        config.model,
        calibrations,
    )

    written: list[str] = []
    map_tasks: list[MapTask] = []
    executor_context = (
        ProcessPoolExecutor(max_workers=config.cox_workers)
        if "cox" in calibrations
        else nullcontext(None)
    )
    if "cox" in calibrations:
        logger.info(
            "Calibracao COX configurada com %s processos.",
            config.cox_workers,
        )

    with executor_context as cox_executor:
        _run_variables(
            config,
            forecast_date,
            variables,
            calibrations,
            configured_models,
            models_to_download,
            cox_executor,
            written,
            map_tasks=map_tasks,
        )

    if config.skip_maps:
        logger.info("Geracao de mapas ignorada.")
    else:
        generated_maps = _run_map_queue(map_tasks, config.map_workers)
        logger.info("Mapas subsazonais gerados: %s", generated_maps)

    logger.info(
        "Realtime subsazonal concluido: date=%s arquivos=%s",
        forecast_date,
        len(written),
    )
    return written


def _run_variables(
    config: RealtimeRunConfig,
    forecast_date: str,
    variables: list[str],
    calibrations: list[str],
    configured_models: list[str],
    models_to_download: list[str],
    cox_executor,
    written: list[str],
    *,
    map_tasks: list[MapTask],
) -> None:
    for variable in variables:
        if config.skip_download:
            logger.info("Download ignorado para %s.", variable)
        else:
            _download_forecasts(
                forecast_date,
                variable,
                models_to_download,
                overwrite=config.overwrite_download,
            )

        if "bam" in configured_models and (
            config.model in {"all", "multimodel", "bam"} or config.include_multimodel
        ):
            prepare_bam_forecast(forecast_date, [variable])

        available, missing = find_available_models(
            forecast_date,
            variable,
            models=configured_models,
        )
        _report_models(forecast_date, variable, available, missing)
        models_to_run = select_models_to_run(
            config.model,
            available,
            config.include_multimodel,
        )

        if "multimodel" in models_to_run:
            logger.info(
                "Modelos usados no multimodelo para %s em %s: %s",
                variable,
                forecast_date,
                available,
            )

        for model in models_to_run:
            logger.info(
                "Gerando produtos: date=%s var=%s model=%s calibrations=%s",
                forecast_date,
                variable,
                model,
                calibrations,
            )
            results, observation_statistics = build_realtime_products(
                forecast_date,
                model,
                variable,
                available,
                calibrations,
                cox_executor=cox_executor,
            )

            for calibration in calibrations:
                result_paths = write_realtime_results(
                    results[calibration],
                    "subc",
                    model,
                    variable,
                    calibration,
                    forecast_date,
                )
                written.extend(str(path) for path in result_paths)

                if observation_statistics is not None:
                    observation_paths = write_observation_statistics(
                        observation_statistics,
                        "subc",
                        model,
                        variable,
                        calibration,
                        forecast_date,
                    )
                    written.extend(str(path) for path in observation_paths)

                map_tasks.append(
                    MapTask(
                        model=model,
                        variable=variable,
                        calibration=calibration,
                        forecast_date=forecast_date,
                        overwrite=config.overwrite_maps,
                    )
                )

def main() -> None:
    run_realtime(RealtimeRunConfig.from_args(parse_args()))


if __name__ == "__main__":
    main()
