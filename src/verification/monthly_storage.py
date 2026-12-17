"""Monthly-only execution and atomic, lossless window checkpoints."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from fcntl import LOCK_EX, flock
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import xarray as xr

from .cross_validation import (
    CrossValidationContext, _build_fold_context, align_verification_grids,
    build_cross_validation_context, validate_cross_validation_input,
    concatenate_fold_targets, compute_cox_fold, compute_nocalib_fold, compute_regr_fold,
)
from .metrics import build_observation_reference, FORECAST_PRODUCTS
from ..io.verification_writer import build_verification_output_path
from ..config.loader import get_observation_config
from ..hindcast.hindcast import (
    _hindcast_path, combine_hindcast_models, load_hindcast_periods_streaming,
)
from ..observation.observation import load_observation_periods_streaming, observation_latitudes
from ..processing.periods import required_lead_count

logger = logging.getLogger(__name__)
OBS_PRODUCTS = frozenset({'total', 'anomaly', 'center', 'tinf', 'tsup'})
SCHEMA = 1
NOCALIB_LATITUDE_ROWS = 20


def checkpoint_directory(base, model, variable, calibration, month, **options):
    return build_verification_output_path(base, model, calibration, **options) / f'intermd_{variable}_month{month:02d}'


@contextmanager
def lock_monthly_outputs(cache_directory):
    locks = cache_directory.parent / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    name = cache_directory.name.removeprefix("intermd_inputs_")
    with (locks / f"{name}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        yield


@cache
def _source_signature(groups):
    source = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted([*source.rglob('*.py'), *source.rglob('*.yaml')]):
        relative = path.relative_to(source)
        if relative.parts[0] in groups or str(relative) == "verification/monthly_storage.py":
            digest.update(str(relative).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _input_signature(plan, variable, participants, hindcast_root, observation_root):
    dates = sorted({pd.Timestamp(value) for value in plan.window.dates.values.ravel()})
    paths = []
    for participant in participants:
        paths.extend(_hindcast_path(Path(hindcast_root), plan.base, participant, variable, date) for date in dates)
    if observation_root is not None:
        config = get_observation_config(variable)
        valid_dates = sorted({date + pd.Timedelta(days=lead) for date in dates for lead in range(required_lead_count())})
        paths.extend(Path(observation_root) / config['directory'] / str(date.year) /
                     config['filename'].format(date=date) for date in valid_dates)
    digest = hashlib.sha256()
    for path in sorted(paths):
        stat = path.stat()
        digest.update(json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode())
    digest.update(json.dumps([plan.base, variable, list(participants),
                              plan.window.dates.values.astype('datetime64[ns]').astype(str).tolist()]).encode())
    return digest.hexdigest()


PREPARATION_SOURCES = ("config", "processing", "hindcast", "observation")


def processing_signature(plan, model, variable, calibration, participants, hindcast_root, observation_root):
    """Identify fold outputs independently of final NetCDF serialization."""
    signature = [
        SCHEMA, model, calibration,
        _source_signature(PREPARATION_SOURCES + ("calibration", "verification")),
        _input_signature(plan, variable, participants, hindcast_root, observation_root),
    ]
    if calibration == "cox":
        signature.extend([os.environ.get("SUBSEASONAL_COX_BACKEND", "vectorized"),
                          os.environ.get("SUBSEASONAL_COX_BLOCK_SIZE", "256")])
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def _prepared_array(path, signature, plan, prepare):
    def read(filename):
        with xr.open_dataset(filename) as dataset:
            if dataset.attrs.get("preparation_signature") != signature:
                raise ValueError("Assinatura da entrada agregada mudou")
            values = dataset["aggregate"].load()
        validate_cross_validation_input(values, plan)
        return values.rename(values.attrs.pop("original_name"))

    if path.exists():
        try:
            return read(path)
        except (ValueError, OSError, RuntimeError, KeyError):
            logger.warning("Entrada agregada invalida: %s", path)

    values = prepare()
    dataset = values.rename("aggregate").to_dataset()
    dataset["aggregate"].attrs["original_name"] = values.name
    dataset.attrs["preparation_signature"] = signature
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        dataset.to_netcdf(temporary_path, engine="netcdf4",
                          encoding={"aggregate": {"zlib": True, "complevel": 2}})
        del dataset, values
        validated = read(temporary_path)
        temporary_path.replace(path)
        logger.info("Entrada agregada gravada: %s", path)
        return validated
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_calibrated_context(directory, plan, model, variable, participants, roots):
    """Load or build the common input to the monthly REGR and COX folds."""
    window = plan.window
    hindcast_root = roots["hindcast_root"]
    observation_root = roots["observation_root"]
    stamp = window.week_group
    code = _source_signature(PREPARATION_SOURCES)

    def prepared(name, models, obs_root, prepare):
        signature = _input_signature(plan, variable, models, hindcast_root, obs_root)
        return _prepared_array(directory / f"{name}_{stamp}.nc", code + signature, plan, prepare)

    observations = prepared("obs", (), observation_root, lambda: load_observation_periods_streaming(
        plan.initialization_date, variable, observation_root=observation_root, window=window))

    def model_mean(participant):
        return prepared(participant, (participant,), None, lambda: load_hindcast_periods_streaming(
            plan.initialization_date, participant, variable, window=window,
            hindcast_root=hindcast_root, mean_after_aggregation=True))

    def multimodel_mean():
        _, aligned = align_verification_grids(
            observations, {participant: model_mean(participant) for participant in participants}, variable)
        return combine_hindcast_models(aligned)

    hindcast = (prepared(model, participants, observation_root, multimodel_mean)
                if model == "multimodel" else model_mean(model))
    observations, aligned = align_verification_grids(observations, {model: hindcast}, variable)
    return CrossValidationContext(plan.base, model, variable, plan, tuple(participants), (),
                                  observations, aligned[model], {}, ())


def _dataset(forecast, observed, signature):
    # Prefixes prevent forecast/observation variable-name collisions.
    variables = {}
    for prefix, products in [('forecast_', forecast), ('observed_', observed)]:
        for name, value in products.items():
            key = prefix + name
            mapping = {coord: key + '__' + coord for coord in value.coords if coord not in value.dims}
            prepared = value.rename(mapping)
            prepared.attrs = dict(value.attrs, checkpoint_coordinates=json.dumps(mapping))
            variables[key] = prepared
    ds = xr.Dataset(variables)
    ds.attrs.update(checkpoint_schema=SCHEMA, processing_signature=signature)
    return ds


def read_checkpoint(path, signature, plan):
    with xr.open_dataset(path) as ds:
        if ds.attrs.get('processing_signature') != signature or ds.attrs.get('checkpoint_schema') != SCHEMA:
            raise ValueError('Configuracao, entradas ou versao do checkpoint mudaram')
        expected = {'forecast_' + k for k in FORECAST_PRODUCTS} | {'observed_' + k for k in OBS_PRODUCTS}
        if set(ds.data_vars) != expected:
            raise ValueError('Produtos incompletos no checkpoint')
        dates = pd.DatetimeIndex([f.target_date for f in plan.folds])
        if not ds.get_index('time').equals(dates):
            raise ValueError('Datas dos alvos incompativeis no checkpoint')
        for values in ds.data_vars.values():
            if set(values.dims) != {'period', 'time', 'lat', 'lon'}:
                raise ValueError('Dimensoes incompativeis no checkpoint')
        loaded = ds.load()
    def restore(prefix, names):
        result = {}
        for name in sorted(names):
            value = loaded[prefix + name]
            mapping = json.loads(value.attrs['checkpoint_coordinates'])
            unrelated = [coord for coord in value.coords if coord not in value.dims and coord not in mapping.values()]
            value = value.drop_vars(unrelated).rename({v: k for k, v in mapping.items()}).rename(name)
            value.attrs = {k: v for k, v in value.attrs.items() if k != 'checkpoint_coordinates'}
            result[name] = value
        return result
    return restore('forecast_', FORECAST_PRODUCTS), restore('observed_', OBS_PRODUCTS)



def write_checkpoint(path, forecast, observed, signature, plan):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.nc.tmp')
    ds = _dataset(forecast, observed, signature)
    try:
        ds.to_netcdf(temporary, engine='netcdf4', encoding={
            name: {'zlib': True, 'complevel': 2, 'shuffle': True} for name in ds.data_vars})
        read_checkpoint(temporary, signature, plan)
        temporary.replace(path)
    finally:
        ds.close()
        temporary.unlink(missing_ok=True)


def calculate_window(reference, model, variable, calibration, participants, window, workers, roots, *,
                     context=None, latitudes=None):
    """Use unchanged fold calculators, retaining only one training fold at a time."""
    hindcast_options = {"mean_after_aggregation": True} if calibration in {"regr", "cox"} else {}
    if context is None:
        context = build_cross_validation_context(
            reference, model, variable, models=participants, window=window,
            monthly_streaming=True, retain_members=calibration == 'nocalib',
            latitudes=latitudes, **hindcast_options, **roots)
    forecast_parts = []
    observed_parts = []
    # Spawn prevents workers inheriting the parent's entire loaded training context.
    import multiprocessing
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
            if calibration == 'cox' else nullcontext(None))
    with pool as executor:
        for number, fold in enumerate(context.plan.folds, 1):
            logger.info('Fold mensal: position=%s calibration=%s fold=%s/%s year=%s',
                        window.week_group, calibration, number, context.plan.target_count, fold.target_year)
            fold_context = _build_fold_context(context.plan, fold, context.observations, context.hindcast)
            selected = replace(context, folds=(fold_context,))
            if calibration == 'cox':
                forecast = compute_cox_fold(selected, fold_context, executor=executor)
            elif calibration == 'regr':
                forecast = compute_regr_fold(selected, fold_context)
            else:
                forecast = compute_nocalib_fold(selected, fold_context)
            # Observation builder can use its existing checks on a single target plan.
            observed = build_observation_reference(
                replace(selected, plan=replace(context.plan, folds=(fold,), climatology_years=(fold.target_year,))), calibration)
            forecast_parts.append(forecast)
            observed_parts.append(observed)
            del selected, fold_context, forecast, observed
            gc.collect()
    forecast = {k: concatenate_fold_targets([p[k] for p in forecast_parts], context.plan)
                for k in sorted(FORECAST_PRODUCTS)}
    observed = {k: concatenate_fold_targets([p[k] for p in observed_parts], context.plan)
                for k in sorted(OBS_PRODUCTS)}
    for name, values in forecast.items():
        values.name = name
        values.attrs.update(calibration=calibration, cross_validation='grouped_leave_one_year_out',
                            training_samples_per_fold=context.plan.training_sample_count,
                            verification_samples=context.plan.target_count,
                            contributing_models=','.join(context.models))
    del context, forecast_parts, observed_parts
    gc.collect()
    return forecast, observed


def clear_nocalib_blocks(path):
    directory = path.with_suffix(".blocks")
    if directory.is_dir():
        for block in directory.glob("block_*.nc*"):
            block.unlink()
        directory.rmdir()


def write_nocalib_window(path, signature, plan, model, variable, participants, workers, roots):
    """Persist each completed latitude strip until the window checkpoint is valid."""
    latitudes = observation_latitudes(plan.initialization_date, variable, roots["observation_root"])
    directory = path.with_suffix(".blocks")
    forecasts, observations = [], []
    for start in range(0, len(latitudes), NOCALIB_LATITUDE_ROWS):
        rows = latitudes[start:start + NOCALIB_LATITUDE_ROWS]
        block_path = directory / f"block_{start:04d}.nc"
        block_signature = hashlib.sha256(
            json.dumps([signature, rows.tolist()]).encode(),
        ).hexdigest()
        try:
            forecast, observed = read_checkpoint(block_path, block_signature, plan)
            if any(not data.get_index("lat").equals(rows)
                   for data in (*forecast.values(), *observed.values())):
                raise ValueError("Latitudes incompativeis no checkpoint do bloco")
        except (ValueError, OSError, RuntimeError, KeyError):
            logger.info("Calculando bloco nocalib: janela=%s lat=%s a %s",
                        plan.window.week_group, rows[0], rows[-1])
            forecast, observed = calculate_window(
                plan.initialization_date, model, variable, "nocalib", participants, plan.window,
                workers, roots, latitudes=rows,
            )
            write_checkpoint(block_path, forecast, observed, block_signature, plan)
        else:
            logger.info("Bloco nocalib reutilizado: %s", block_path)
        forecasts.append(forecast)
        observations.append(observed)

    def combine(parts):
        return {name: xr.concat([part[name] for part in parts], dim="lat",
                                join="exact", coords="minimal")
                for name in parts[0]}

    write_checkpoint(path, combine(forecasts), combine(observations), signature, plan)
    clear_nocalib_blocks(path)
