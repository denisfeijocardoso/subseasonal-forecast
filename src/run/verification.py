"""Nucleo operacional da verificacao subsazonal."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import logging
from pathlib import Path
from collections.abc import Sequence

from ..config.config_models import get_list_models
from ..io.verification_writer import write_verification_netcdf
from ..processing.climatology_window import build_monthly_climatology_windows
from ..verification.cross_validation import (
    build_cross_validation_context,
    build_cross_validation_plan,
    find_complete_hindcast_models,
    run_cox_cross_validation,
    run_nocalib_cross_validation,
    run_regr_cross_validation,
)
from ..verification.metrics import (
    build_diagram_fields,
    build_observation_reference,
    compute_verification_metrics,
)
from .common import (
    parse_forecast_date,
    resolve_forecast_date,
    select_calibrations,
    select_variables,
    validate_model,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VerificationRunConfig:
    forecast_date: str = ""
    variable: str = "all"
    model: str = "all"
    calibration: str = "all"
    include_multimodel: bool | None = None
    exclude_models: tuple[str, ...] = ()
    cox_workers: int = 4
    overwrite: bool = True
    month: int | None = None
    year: int | None = None


def exclude_models(
    models: Sequence[str],
    excluded_models: Sequence[str],
) -> list[str]:
    excluded = set(excluded_models)
    unknown = excluded - set(models)
    if unknown:
        raise ValueError(
            "Modelos excluidos invalidos: " + ", ".join(sorted(unknown))
        )
    return [model for model in models if model not in excluded]


def select_verification_models(
    model: str,
    available_models: Sequence[str],
    include_multimodel: bool | None,
    *,
    monthly: bool = False,
) -> list[str]:
    validate_model(model, available_models)
    if model == "all":
        selected = list(available_models)
    elif model == "multimodel":
        selected = ["multimodel"]
    else:
        selected = [model]

    if include_multimodel is None:
        include_multimodel = monthly and model == "all" and len(available_models) >= 2
    if include_multimodel and "multimodel" not in selected:
        selected.insert(0, "multimodel")
    if "multimodel" in selected and len(available_models) < 2:
        raise ValueError(
            "Sao necessarios pelo menos dois modelos para o multimodelo"
        )
    return selected


def run_verification(config: VerificationRunConfig) -> list[Path]:
    """Calcula e escreve metricas subsazonais semanais ou mensais."""

    if config.cox_workers < 1:
        raise ValueError("cox_workers precisa ser maior ou igual a 1")

    if config.month is not None:
        return run_monthly_verification(config)

    reference = parse_forecast_date(config.forecast_date)
    initialization = resolve_forecast_date(reference)
    forecast_date = initialization.strftime("%Y%m%d")
    variables = select_variables(config.variable)
    calibrations = select_calibrations(config.calibration)
    configured = list(get_list_models("subc"))
    available = exclude_models(configured, config.exclude_models)
    models = select_verification_models(
        config.model,
        available,
        config.include_multimodel,
    )

    logger.info(
        "Verificacao iniciada: reference=%s initialization=%s variables=%s "
        "models=%s calibrations=%s excluded_models=%s",
        reference.strftime("%Y%m%d"),
        forecast_date,
        variables,
        models,
        calibrations,
        list(config.exclude_models),
    )

    written: list[Path] = []
    executor_context = (
        ProcessPoolExecutor(max_workers=config.cox_workers)
        if "cox" in calibrations
        else nullcontext(None)
    )
    if "cox" in calibrations:
        logger.info("Verificacao Cox configurada com %s processos", config.cox_workers)

    with executor_context as cox_executor:
        for variable in variables:
            for model in models:
                context = build_cross_validation_context(
                    forecast_date,
                    model,
                    variable,
                    models=available,
                )
                if context.unavailable_models:
                    logger.warning(
                        "Modelos sem os 54 hindcasts para %s/%s: %s",
                        variable,
                        model,
                        list(context.unavailable_models),
                    )

                for calibration in calibrations:
                    logger.info(
                        "Calculando verificacao: date=%s var=%s model=%s calibration=%s",
                        forecast_date,
                        variable,
                        model,
                        calibration,
                    )
                    if calibration == "nocalib":
                        forecast = run_nocalib_cross_validation(context)
                    elif calibration == "regr":
                        forecast = run_regr_cross_validation(context)
                    else:
                        forecast = run_cox_cross_validation(
                            context,
                            executor=cox_executor,
                        )

                    observations = build_observation_reference(context, calibration)
                    metrics = compute_verification_metrics(forecast, observations)
                    diagram_fields = build_diagram_fields(forecast, observations)
                    written.extend(
                        write_verification_netcdf(
                            metrics,
                            diagram_fields,
                            "subc",
                            model,
                            variable,
                            calibration,
                            forecast_date,
                            overwrite=config.overwrite,
                        )
                    )

    logger.info(
        "Verificacao concluida: initialization=%s arquivos=%s",
        forecast_date,
        len(written),
    )
    return written


def concatenate_monthly_samples(parts):
    """Join four sets of out-of-sample targets before computing any metric."""
    import xarray as xr
    if len(parts) != 4:
        raise ValueError("A verificacao mensal requer quatro posicoes")
    combined = {}
    for name in parts[0]:
        arrays = [part[name] for part in parts]
        expected = arrays[0].sizes["time"] * 4
        values = xr.concat(arrays, dim="time", join="exact").sortby("time")
        if values.sizes["time"] != expected or values.get_index("time").has_duplicates:
            raise ValueError("Amostras mensais incompletas ou repetidas")
        values.attrs.update(verification_sample_size=expected, verification_samples=expected,
                            verification_scope="monthly")
        combined[name] = values
    return combined


def _validate_monthly_products(jobs, model, variable, calibration, month, target_dates):
    import xarray as xr

    expected = dict(model=model, variable=variable, calibration=calibration,
                    verification_scope="monthly", verification_samples=len(target_dates),
                    climatology_month=month)
    for path, product, period, temporal in jobs:
        with xr.open_dataset(path) as dataset:
            if (product not in dataset or dataset.attrs.get("period") != period
                    or any(dataset.attrs.get(key) != value for key, value in expected.items())):
                raise ValueError(f"Produto mensal incompativel: {path}")
            dimensions = {"time", "lat", "lon"} if temporal else {"lat", "lon"}
            if (set(dataset[product].dims) != dimensions
                    or (temporal and list(dataset.get_index("time")) != target_dates)):
                raise ValueError(f"Dimensoes ou datas incompativeis: {path}")
            dataset[product].load()


def run_monthly_verification(config: VerificationRunConfig, *,
                             hindcast_root=None, observation_root=None, output_root=None):
    """Pool the same four windows, checkpointing them before monthly scoring."""
    import gc
    from ..config.paths import PATH_HINDCAST, PATH_OBSERVATION
    from ..io.verification_writer import (
        EXPECTED_FILE_COUNT, build_verification_filename, build_verification_output_path,
        monthly_verification_reference,
    )
    from ..config.loader import get_periods_aggregation
    from ..verification.metrics import DIAGRAM_FIELD_NAMES, METRIC_NAMES
    from ..verification.monthly_storage import (
        calculate_window, checkpoint_directory, clear_nocalib_blocks, lock_monthly_outputs, prepare_calibrated_context,
        processing_signature,
        read_checkpoint, write_checkpoint, write_nocalib_window,
    )

    if config.cox_workers < 1:
        raise ValueError("cox_workers precisa ser maior ou igual a 1")
    windows = build_monthly_climatology_windows(config.month)
    reference = windows[0].dates.sel(week="central").values[0]
    plans = [build_cross_validation_plan(reference, window=window) for window in windows]
    target_dates = sorted(fold.target_date for plan in plans for fold in plan.folds)
    available = exclude_models(get_list_models("subc"), config.exclude_models)
    models = select_verification_models(config.model, available, config.include_multimodel, monthly=True)
    roots = dict(hindcast_root=PATH_HINDCAST if hindcast_root is None else hindcast_root,
                 observation_root=PATH_OBSERVATION if observation_root is None else observation_root)
    write_options = {} if output_root is None else {"output_root": output_root}
    identifier = monthly_verification_reference(config.month, config.year)
    selected = select_calibrations(config.calibration)
    calibrated = [name for name in ("regr", "cox") if name in selected]
    schedule = [(model, calibrated) for model in models if calibrated]
    if "nocalib" in selected:
        schedule.extend((model, ["nocalib"]) for model in models)
    share_inputs = ("regr" in selected and "cox" in selected) or (
        len(models) > 1 and bool({"regr", "cox"}.intersection(selected)))
    written = []
    for variable in select_variables(config.variable):
        cache_directory = (build_verification_output_path("subc", "multimodel", "regr", **write_options)
                           .parents[1] / f"intermd_inputs_{variable}_month{config.month:02d}")
        with lock_monthly_outputs(cache_directory):
            for model, calibrations in schedule:
                participants = available if model == "multimodel" else [model]
                if model == "multimodel":
                    for plan in plans:
                        audit = find_complete_hindcast_models(
                            plan, variable, models=participants, hindcast_root=roots["hindcast_root"])
                        participants = list(audit.complete_models)
                        if len(participants) < 2:
                            raise FileNotFoundError("Multimodelo mensal requer dois modelos completos nas quatro posicoes")
                    logger.info("Participantes fixos do multimodelo mensal: %s", participants)
                for calibration in calibrations:
                    directory = checkpoint_directory("subc", model, variable, calibration,
                                                     config.month, **write_options)
                    jobs = [
                        (directory.parent / build_verification_filename(
                            model, variable, calibration, product, period, identifier),
                         product, period, product in DIAGRAM_FIELD_NAMES)
                        for period in get_periods_aggregation()
                        for product in (*METRIC_NAMES, *DIAGRAM_FIELD_NAMES)
                    ]
                    existing = [path for path, *_ in jobs if path.is_file()]
                    if not config.overwrite and len(existing) == len(jobs):
                        try:
                            _validate_monthly_products(jobs, model, variable, calibration, config.month, target_dates)
                        except (ValueError, OSError, RuntimeError, KeyError) as exc:
                            logger.warning("Produtos mensais invalidos: %s", exc)
                        else:
                            written.extend(existing)
                            if directory.is_dir():
                                if calibration == "nocalib":
                                    for window in windows:
                                        clear_nocalib_blocks(directory / f"{window.week_group}.nc")
                                for path in directory.glob("week*.nc*"):
                                    path.unlink()
                                directory.rmdir()
                            logger.info("Produtos mensais ja validados: %s", directory.parent)
                            continue
                    if existing and not config.overwrite and not all(
                        (directory / f"{window.week_group}.nc").is_file() for window in windows
                    ):
                        raise FileExistsError(f"Produtos mensais parciais sem checkpoints completos: {existing[0]}")
                    checkpoints = []
                    for window, plan in zip(windows, plans):
                        signature = processing_signature(plan, model, variable, calibration,
                                                         participants, **roots)
                        path = directory / f"{window.week_group}.nc"
                        reused = False
                        if path.exists():
                            try:
                                saved = read_checkpoint(path, signature, plan)
                                del saved
                                path.with_suffix('.nc.tmp').unlink(missing_ok=True)
                                if calibration == "nocalib":
                                    clear_nocalib_blocks(path)
                                reused = True
                                logger.info("Checkpoint reutilizado: %s", path)
                            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                                logger.warning("Checkpoint invalido; recalculando %s: %s", path, exc)
                        if not reused:
                            if existing and not config.overwrite:
                                raise ValueError(f"Checkpoint invalido para retomar escrita parcial: {path}")
                            logger.info("Carregando janela mensal: month=%s position=%s model=%s var=%s calibration=%s",
                                        config.month, window.week_group, model, variable, calibration)
                            if calibration == "nocalib":
                                write_nocalib_window(path, signature, plan, model, variable,
                                                     participants, config.cox_workers, roots)
                            else:
                                options = {}
                                if share_inputs:
                                    options["context"] = prepare_calibrated_context(
                                        cache_directory, plan, model, variable, participants, roots)
                                forecast, observed = calculate_window(
                                    reference, model, variable, calibration, participants,
                                    window, config.cox_workers, roots, **options)
                                del options
                                write_checkpoint(path, forecast, observed, signature, plan)
                                del forecast, observed
                            gc.collect()
                            logger.info("Janela concluida e checkpoint validado: %s", path)
                        checkpoints.append((path, signature, plan))
                    forecasts, observations = [], []
                    for path, signature, plan in checkpoints:
                        forecast, observed = read_checkpoint(path, signature, plan)
                        forecasts.append(forecast)
                        observations.append(observed)
                    del forecast, observed
                    forecast = concatenate_monthly_samples(forecasts)
                    observed = concatenate_monthly_samples(observations)
                    del forecasts, observations
                    paths = write_verification_netcdf(
                        compute_verification_metrics(forecast, observed),
                        build_diagram_fields(forecast, observed), "subc", model, variable,
                        calibration, identifier, overwrite=config.overwrite or bool(existing), **write_options)
                    # Reopen every final file before removing the only restart checkpoints.
                    if len(paths) != EXPECTED_FILE_COUNT:
                        raise RuntimeError("Quantidade incompleta de arquivos finais")
                    _validate_monthly_products(jobs, model, variable, calibration, config.month, target_dates)
                    written.extend(paths)
                    for path, _, _ in checkpoints:
                        path.unlink()
                    directory.rmdir()
                    del forecast, observed
                    gc.collect()
                if share_inputs and calibrations == calibrated:
                    for path in cache_directory.glob(f"{model}_week*.nc*"):
                        path.unlink()
                    if model == models[-1] and cache_directory.is_dir():
                        for path in cache_directory.glob("*_week*.nc*"):
                            path.unlink()
                        cache_directory.rmdir()
    logger.info("Verificacao mensal concluida: month=%s arquivos=%s", config.month, len(written))
    return written
