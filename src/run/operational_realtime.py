"""Entrypoint operacional da previsao subsazonal em tempo real."""

from __future__ import annotations

import argparse

from .realtime import RealtimeRunConfig, run_realtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rodar o pipeline operacional da previsao subsazonal."
    )
    parser.add_argument("--forecast-date", required=True, help="Data YYYYMMDD.")
    parser.add_argument("--var", dest="variable", default="all", choices=("all", "prec", "t2mt"))
    parser.add_argument("--model", default="all", choices=("all", "multimodel", "cfs", "esrl", "gefs", "bam"))
    parser.add_argument("--calibration", default="all", choices=("all", "nocalib", "regr", "cox"))
    parser.add_argument("--include-multimodel", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--overwrite-download", action="store_true")
    parser.add_argument("--skip-products", action="store_true")
    parser.add_argument("--skip-maps", action="store_true")
    parser.add_argument("--only-maps", action="store_true")
    parser.add_argument("--cox-workers", type=int, default=4)
    parser.add_argument("--map-workers", type=int, default=4)
    parser.add_argument("--overwrite-maps", action="store_true")
    return parser.parse_args()


def run_operational_realtime(args: argparse.Namespace) -> list[str]:
    only_maps = args.only_maps or args.skip_products
    return run_realtime(
        RealtimeRunConfig(
            forecast_date=args.forecast_date,
            variable=args.variable,                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             
            model=args.model,
            calibration=args.calibration,
            include_multimodel=args.include_multimodel,
            skip_download=args.skip_download,
            overwrite_download=args.overwrite_download,
            cox_workers=args.cox_workers,
            skip_maps=args.skip_maps,
            only_maps=only_maps,
            map_workers=args.map_workers,
            overwrite_maps=args.overwrite_maps,
        )
    )


def main() -> None:
    run_operational_realtime(parse_args())


if __name__ == "__main__":
    main()
