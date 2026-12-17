"""Orquestracao operacional da verificacao subsazonal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import logging
import os

from ..config.config_logging import setup_logging
from ..config.config_models import get_list_models
from ..io.verification_writer import monthly_verification_reference, verification_date, verification_stamp
from .common import (
    resolve_forecast_date,
    select_calibrations,
    select_variables,
)
from .verification import (
    VerificationRunConfig,
    exclude_models,
    run_verification,
    select_verification_models,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerificationGraphicTask:
    forecast_date: str
    variable: str
    model: str
    calibration: str
    overwrite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rodar o pipeline operacional da verificacao subsazonal."
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--forecast-date", help="Data YYYYMMDD (verificacao semanal).")
    selection.add_argument("--month", type=int, choices=range(1, 13), help="Mes da verificacao climatologica mensal.")
    parser.add_argument("--year", type=int, help="Ano do nome dos produtos mensais (padrao: ano atual).")
    parser.add_argument("--var", dest="variable", default="all", choices=("all", "prec", "t2mt"))
    parser.add_argument("--model", default="all", choices=("all", "multimodel", "cfs", "esrl", "gefs", "bam"))
    parser.add_argument("--calibration", default="all",
                        choices=("all", "calibrated", "nocalib", "regr", "cox"))
    parser.add_argument("--include-multimodel", action=argparse.BooleanOptionalAction)
    parser.add_argument("--exclude-model", action="append", default=[])
    parser.add_argument("--cox-workers", type=int, default=4)
    parser.add_argument("--map-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--diagram-workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-maps", action="store_true")
    parser.add_argument("--skip-diagrams", action="store_true")
    parser.add_argument("--only-maps", action="store_true")
    parser.add_argument("--only-diagrams", action="store_true")
    parser.add_argument("--overwrite-verification", action="store_true")
    parser.add_argument("--overwrite-maps", action="store_true")
    parser.add_argument("--overwrite-diagrams", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "year", None) is not None and getattr(args, "month", None) is None:
        raise ValueError("--year requer --month")
    for name in ("cox_workers", "map_workers", "diagram_workers"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} precisa ser maior ou igual a 1")
    if args.only_maps and args.only_diagrams:
        raise ValueError("--only-maps e --only-diagrams nao podem ser usados juntos")
    if args.only_maps and args.skip_maps:
        raise ValueError("--only-maps e --skip-maps nao podem ser usados juntos")
    if args.only_diagrams and args.skip_diagrams:
        raise ValueError("--only-diagrams e --skip-diagrams nao podem ser usados juntos")


def _graphic_tasks(args: argparse.Namespace, *, diagrams: bool, reference: str) -> list[VerificationGraphicTask]:
    month = getattr(args, "month", None)
    available = exclude_models(get_list_models("subc"), args.exclude_model)
    models = select_verification_models(args.model, available, args.include_multimodel, monthly=month is not None)
    overwrite = args.overwrite_diagrams if diagrams else args.overwrite_maps
    return [
        VerificationGraphicTask(
            forecast_date=reference,
            variable=variable,
            model=model,
            calibration=calibration,
            overwrite=overwrite,
        )
        for variable in select_variables(args.variable)
        for model in models
        for calibration in select_calibrations(args.calibration)
    ]


def _run_map_task(task: VerificationGraphicTask) -> int:
    from ..plotting.verification_maps import run_python_maps_verification
    return len(
        run_python_maps_verification(
            task.model,
            task.variable,
            task.calibration,
            task.forecast_date,
            skip_existing=not task.overwrite,
        )
    )


def _run_diagram_task(task: VerificationGraphicTask) -> int:
    from ..plotting.verification_diagrams import run_python_diagrams_verification
    return len(
        run_python_diagrams_verification(
            task.model,
            task.variable,
            task.calibration,
            task.forecast_date,
            skip_existing=not task.overwrite,
        )
    )


def _run_queue(tasks, workers: int, worker, label: str) -> int:
    if not tasks:
        return 0
    if workers <= 1:
        return sum(worker(task) for task in tasks)
    generated = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(worker, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                generated += future.result()
            except Exception:
                task = futures[future]
                logger.exception(
                    "Falha em %s: var=%s model=%s calibration=%s",
                    label,
                    task.variable,
                    task.model,
                    task.calibration,
                )
                raise
    return generated


def run_operational_verification(args: argparse.Namespace) -> list[str]:
    _validate_args(args)
    setup_logging()
    month = getattr(args, "month", None)
    reference = (monthly_verification_reference(month, getattr(args, "year", None)) if month
                 else resolve_forecast_date(args.forecast_date).strftime("%Y%m%d"))
    initialization = verification_stamp(reference) if month else reference
    logger.info(
        "Pipeline de verificacao iniciado: reference=%s initialization=%s",
        args.forecast_date,
        initialization,
    )

    written = []
    graphics_only = args.only_maps or args.only_diagrams
    if not graphics_only and not args.skip_verification:
        paths = run_verification(
            VerificationRunConfig(
                forecast_date=args.forecast_date or "",
                **({"month": month, "year": verification_date(reference).year} if month else {}),
                variable=args.variable,
                model=args.model,
                calibration=args.calibration,
                include_multimodel=args.include_multimodel,
                exclude_models=tuple(args.exclude_model),
                cox_workers=args.cox_workers,
                overwrite=args.overwrite_verification,
            )
        )
        written.extend(str(path) for path in paths)

    if not args.only_diagrams and not args.skip_maps:
        tasks = _graphic_tasks(args, diagrams=False, reference=reference)
        generated = _run_queue(tasks, args.map_workers, _run_map_task, "mapas")
        logger.info("Mapas de verificacao gerados: %s", generated)

    if not args.only_maps and not args.skip_diagrams:
        tasks = _graphic_tasks(args, diagrams=True, reference=reference)
        generated = _run_queue(
            tasks,
            args.diagram_workers,
            _run_diagram_task,
            "diagramas",
        )
        logger.info("Diagramas de verificacao gerados: %s", generated)

    logger.info(
        "Pipeline de verificacao concluido: initialization=%s arquivos=%s",
        initialization,
        len(written),
    )
    return written


def main() -> None:
    run_operational_verification(parse_args())


if __name__ == "__main__":
    main()
