"""Entrypoint geral dos pipelines operacionais subsazonais."""

from __future__ import annotations

import argparse
import logging

from ..config.config_logging import setup_logging
from .common import resolve_forecast_date
from .operational_realtime import run_operational_realtime
from .operational_verification import run_operational_verification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rodar realtime e, opcionalmente, verificacao subsazonal."
    )
    parser.add_argument("--forecast-date", required=True, help="Data YYYYMMDD.")
    parser.add_argument("--var", dest="variable", default="all", choices=("all", "prec", "t2mt"))
    parser.add_argument("--model", default="all", choices=("all", "multimodel", "cfs", "esrl", "gefs", "bam"))
    parser.add_argument("--calibration", default="all", choices=("all", "nocalib", "regr", "cox"))
    parser.add_argument("--include-multimodel", action="store_true")
    parser.add_argument("--exclude-verification-model", action="append", default=[])
    parser.add_argument("--cox-workers", type=int, default=4)
    parser.add_argument("--map-workers", type=int, default=4)
    parser.add_argument("--diagram-workers", type=int, default=4)

    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--overwrite-download", action="store_true")
    parser.add_argument("--skip-products", action="store_true")
    parser.add_argument("--skip-maps", action="store_true")
    parser.add_argument("--only-maps", action="store_true")
    parser.add_argument("--overwrite-maps", action="store_true")
    parser.add_argument("--skip-realtime", action="store_true")

    parser.add_argument("--run-verification", action="store_true")
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-verification-products", action="store_true")
    parser.add_argument("--skip-verification-maps", action="store_true")
    parser.add_argument("--skip-verification-diagrams", action="store_true")
    parser.add_argument("--verification-only-maps", action="store_true")
    parser.add_argument("--verification-only-diagrams", action="store_true")
    parser.add_argument("--overwrite-verification", action="store_true")
    parser.add_argument("--overwrite-verification-maps", action="store_true")
    parser.add_argument("--overwrite-verification-diagrams", action="store_true")
    return parser.parse_args()


def _realtime_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        forecast_date=args.forecast_date,
        variable=args.variable,
        model=args.model,
        calibration=args.calibration,
        include_multimodel=args.include_multimodel,
        skip_download=args.skip_download,
        overwrite_download=args.overwrite_download,
        skip_products=args.skip_products,
        skip_maps=args.skip_maps,
        only_maps=args.only_maps,
        cox_workers=args.cox_workers,
        map_workers=args.map_workers,
        overwrite_maps=args.overwrite_maps,
    )


def _verification_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        forecast_date=args.forecast_date,
        variable=args.variable,
        model=args.model,
        calibration=args.calibration,
        include_multimodel=args.include_multimodel,
        exclude_model=args.exclude_verification_model,
        cox_workers=args.cox_workers,
        map_workers=args.map_workers,
        diagram_workers=args.diagram_workers,
        skip_verification=args.skip_verification_products,
        skip_maps=args.skip_verification_maps,
        skip_diagrams=args.skip_verification_diagrams,
        only_maps=args.verification_only_maps,
        only_diagrams=args.verification_only_diagrams,
        overwrite_verification=args.overwrite_verification,
        overwrite_maps=args.overwrite_verification_maps,
        overwrite_diagrams=args.overwrite_verification_diagrams,
    )


def run_operational(args: argparse.Namespace) -> None:
    if args.run_verification and args.skip_verification:
        raise ValueError("--run-verification e --skip-verification nao podem ser usados juntos")
    if args.only_maps and args.skip_maps:
        raise ValueError("--only-maps e --skip-maps nao podem ser usados juntos")

    setup_logging()
    initialization = resolve_forecast_date(args.forecast_date).strftime("%Y%m%d")
    logger = logging.getLogger(__name__)
    logger.info(
        "Pipeline geral iniciado: reference=%s initialization=%s",
        args.forecast_date,
        initialization,
    )

    if not args.skip_realtime:
        run_operational_realtime(_realtime_args(args))
    if args.run_verification and not args.skip_verification:
        run_operational_verification(_verification_args(args))

    logger.info("Pipeline geral concluido: initialization=%s", initialization)


def main() -> None:
    run_operational(parse_args())


if __name__ == "__main__":
    main()
