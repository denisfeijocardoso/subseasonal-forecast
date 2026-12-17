"""Estrutura da validacao cruzada subsazonal.

Cada fold remove as tres inicializacoes do ano-alvo do treinamento, mas avalia
somente a inicializacao ``central`` desse ano. Com a climatologia 1999--2016,
isso produz 51 amostras de treinamento e um alvo por fold, totalizando 18
previsoes fora da amostra.
"""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd
import xarray as xr

from ..calibration.cox import get_cox_results
from ..calibration.regr import get_linear_regression_results
from ..config.config_models import (
    build_model_dir_name,
    get_list_models,
    get_model_base,
)
from ..config.loader import get_observation_config
from ..config.paths import PATH_HINDCAST, PATH_OBSERVATION
from ..hindcast.hindcast import (
    combine_hindcast_models,
    compute_hindcast_statistics,
    ensemble_mean_hindcast,
    load_hindcast_periods,
    load_hindcast_periods_streaming,
)
from ..observation.observation import (
    compute_observation_statistics,
    load_observation_periods,
    load_observation_periods_streaming,
)
from ..processing.climatology_window import (
    ClimatologyWindow,
    build_climatology_window,
)
from ..processing.periods import required_lead_count
from ..run.common import resolve_forecast_date


CENTRAL_WEEK = "central"
REQUIRED_INPUT_DIMENSIONS = frozenset({"period", "week", "year", "lat", "lon"})
OPTIONAL_INPUT_DIMENSIONS = frozenset({"member"})

ForecastDate = str | date | datetime | pd.Timestamp


@dataclass(frozen=True)
class CrossValidationFold:
    """Um fold grouped leave-one-year-out da climatologia subsazonal."""

    target_year: int
    training_years: tuple[int, ...]
    target_week: str
    target_date: pd.Timestamp

    @property
    def training_sample_count(self) -> int:
        """Numero de amostras: tres semanas para cada ano de treinamento."""

        return 3 * len(self.training_years)


@dataclass(frozen=True)
class CrossValidationPlan:
    """Plano imutavel dos folds associados a uma inicializacao operacional."""

    base: str
    reference_date: pd.Timestamp
    initialization_date: pd.Timestamp
    week_group: str
    week_positions: tuple[str, ...]
    climatology_years: tuple[int, ...]
    folds: tuple[CrossValidationFold, ...]
    window: ClimatologyWindow | None = None

    @property
    def target_count(self) -> int:
        return len(self.folds)

    @property
    def training_sample_count(self) -> int:
        counts = {fold.training_sample_count for fold in self.folds}
        if len(counts) != 1:
            raise ValueError("Os folds possuem tamanhos de treinamento diferentes")
        return counts.pop()


@dataclass(frozen=True)
class CrossValidationSplit:
    """Treinamento com 51 amostras e alvo central de um fold."""

    fold: CrossValidationFold
    training: xr.DataArray
    target: xr.DataArray


@dataclass(frozen=True)
class HindcastAvailability:
    """Cobertura dos 54 hindcasts requeridos para cada modelo."""

    complete_models: tuple[str, ...]
    missing_files: dict[str, tuple[Path, ...]]
    expected_files_per_model: int


@dataclass(frozen=True)
class CrossValidationFoldContext:
    """Dados e estatisticas sem o ano-alvo para um fold."""

    fold: CrossValidationFold
    observation: CrossValidationSplit
    hindcast: CrossValidationSplit
    observation_statistics: dict[str, xr.DataArray]
    hindcast_statistics: dict[str, xr.DataArray]


@dataclass(frozen=True)
class CrossValidationContext:
    """Entradas validadas e composicao fixa de uma verificacao."""

    base: str
    model: str
    variable: str
    plan: CrossValidationPlan
    models: tuple[str, ...]
    unavailable_models: tuple[str, ...]
    observations: xr.DataArray
    hindcast: xr.DataArray
    hindcast_members_by_model: dict[str, xr.DataArray]
    folds: tuple[CrossValidationFoldContext, ...]


def build_cross_validation_plan(
    forecast_date: ForecastDate,
    *,
    base: str = "subc",
    window: ClimatologyWindow | None = None,
) -> CrossValidationPlan:
    """Constroi os 18 folds a partir da inicializacao operacional resolvida."""

    reference = _parse_reference_date(forecast_date)
    initialization = resolve_forecast_date(reference)
    window = window if window is not None else build_climatology_window(initialization, base=base)
    _validate_window(window)

    years = tuple(int(year) for year in window.dates.coords["year"].values)
    central_dates = window.dates.sel(week=CENTRAL_WEEK)
    folds = tuple(
        CrossValidationFold(
            target_year=target_year,
            training_years=tuple(year for year in years if year != target_year),
            target_week=CENTRAL_WEEK,
            target_date=pd.Timestamp(
                central_dates.sel(year=target_year).item()
            ).normalize(),
        )
        for target_year in years
    )

    return CrossValidationPlan(
        base=base,
        reference_date=reference,
        initialization_date=initialization,
        window=window,
        week_group=window.week_group,
        week_positions=tuple(str(value) for value in window.dates.week.values),
        climatology_years=years,
        folds=folds,
    )


def validate_cross_validation_input(
    data: xr.DataArray,
    plan: CrossValidationPlan,
) -> None:
    """Valida dimensoes e coordenadas de um campo climatologico por periodo."""

    dimensions = set(data.dims)
    missing = REQUIRED_INPUT_DIMENSIONS - dimensions
    unexpected = dimensions - REQUIRED_INPUT_DIMENSIONS - OPTIONAL_INPUT_DIMENSIONS
    if missing or unexpected:
        details = []
        if missing:
            details.append("ausentes: " + ", ".join(sorted(missing)))
        if unexpected:
            details.append("inesperadas: " + ", ".join(sorted(unexpected)))
        raise ValueError(
            "Dimensoes invalidas para validacao cruzada: " + "; ".join(details)
        )

    weeks = tuple(str(value) for value in data.coords["week"].values)
    years = tuple(int(value) for value in data.coords["year"].values)
    if weeks != plan.week_positions:
        raise ValueError(
            f"Semanas incompativeis: dados={weeks}, plano={plan.week_positions}"
        )
    if years != plan.climatology_years:
        raise ValueError(
            f"Anos incompativeis: dados={years}, plano={plan.climatology_years}"
        )

    if "init_date" not in data.coords:
        raise ValueError("Coordenada obrigatoria ausente: init_date")
    if data.coords["init_date"].dims != ("week", "year"):
        raise ValueError(
            "Coordenada init_date deve possuir dimensoes ('week', 'year')"
        )

    expected_dates = _window_dates_from_plan(plan)
    actual_dates = data.coords["init_date"].transpose("week", "year")
    if not actual_dates.variable.equals(expected_dates.variable):
        raise ValueError("Datas de inicializacao incompativeis com o plano")


def split_fold_data(
    data: xr.DataArray,
    plan: CrossValidationPlan,
    fold: CrossValidationFold,
) -> CrossValidationSplit:
    """Remove o ano inteiro do treino e seleciona apenas seu alvo central."""

    validate_cross_validation_input(data, plan)
    if fold not in plan.folds:
        raise ValueError("Fold nao pertence ao plano de validacao cruzada")

    training = data.sel(year=list(fold.training_years))
    target = data.sel(
        week=fold.target_week,
        year=fold.target_year,
        drop=True,
    )
    if "init_date" in target.coords:
        target = target.drop_vars("init_date")

    target = target.expand_dims(time=pd.DatetimeIndex([fold.target_date]))
    target = target.assign_coords(
        target_year=("time", [fold.target_year]),
        window_position=("time", [fold.target_week]),
    )
    target = _transpose_target(target)

    if training.sizes["week"] * training.sizes["year"] != fold.training_sample_count:
        raise ValueError("Quantidade inesperada de amostras de treinamento")
    if fold.target_year in training.coords["year"]:
        raise ValueError("O ano-alvo permaneceu no conjunto de treinamento")

    return CrossValidationSplit(
        fold=fold,
        training=training,
        target=target,
    )


def concatenate_fold_targets(
    targets: Sequence[xr.DataArray],
    plan: CrossValidationPlan,
) -> xr.DataArray:
    """Concatena e ordena os 18 alvos centrais pela data de inicializacao."""

    if len(targets) != plan.target_count:
        raise ValueError(
            f"Esperava {plan.target_count} alvos; recebeu {len(targets)}"
        )
    combined = xr.concat(list(targets), dim="time").sortby("time")
    if combined.sizes["time"] != plan.target_count:
        raise ValueError("Quantidade inesperada de alvos concatenados")
    if combined.get_index("time").has_duplicates:
        raise ValueError("Datas de alvos duplicadas")
    if set(int(value) for value in combined.target_year.values) != set(
        plan.climatology_years
    ):
        raise ValueError("Anos-alvo concatenados nao correspondem ao plano")
    if set(str(value) for value in combined.window_position.values) != {
        CENTRAL_WEEK
    }:
        raise ValueError("Foram encontrados alvos fora da semana central")
    return combined


def find_complete_hindcast_models(
    plan: CrossValidationPlan,
    variable: str,
    *,
    models: Sequence[str] | None = None,
    hindcast_root: str | Path = PATH_HINDCAST,
) -> HindcastAvailability:
    """Audita a existencia das 54 inicializacoes de cada modelo."""

    selected = tuple(get_list_models(plan.base) if models is None else models)
    if not selected:
        raise ValueError("Nenhum modelo informado para a auditoria de hindcasts")
    if len(selected) != len(set(selected)):
        raise ValueError("A lista de modelos contem valores repetidos")

    root = Path(hindcast_root)
    dates = tuple(
        pd.Timestamp(value).normalize()
        for value in _window_dates_from_plan(plan).values.ravel()
    )
    missing: dict[str, tuple[Path, ...]] = {}
    complete = []
    for model in selected:
        paths = tuple(
            _hindcast_path(root, model, variable, initialization)
            for initialization in dates
        )
        model_missing = tuple(path for path in paths if not path.is_file())
        missing[model] = model_missing
        if not model_missing:
            complete.append(model)

    return HindcastAvailability(
        complete_models=tuple(complete),
        missing_files=missing,
        expected_files_per_model=len(dates),
    )


def find_missing_observation_files(
    plan: CrossValidationPlan,
    variable: str,
    *,
    observation_root: str | Path = PATH_OBSERVATION,
) -> tuple[Path, ...]:
    """Lista dias observacionais ausentes para todos os alvos climatologicos."""

    config = get_observation_config(variable)
    if not config.get("available", False):
        raise ValueError(f"Observacao indisponivel para a variavel: {variable}")

    initialization_dates = {
        pd.Timestamp(value).normalize()
        for value in _window_dates_from_plan(plan).values.ravel()
    }
    valid_dates = sorted(
        {
            initialization + pd.Timedelta(days=lead)
            for initialization in initialization_dates
            for lead in range(required_lead_count())
        }
    )
    root = Path(observation_root)
    paths = tuple(
        root
        / config["directory"]
        / str(valid_date.year)
        / config["filename"].format(date=valid_date)
        for valid_date in valid_dates
    )
    return tuple(path for path in paths if not path.is_file())


def build_cross_validation_context(
    forecast_date: ForecastDate,
    model: str,
    variable: str,
    *,
    base: str = "subc",
    models: Sequence[str] | None = None,
    hindcast_root: str | Path = PATH_HINDCAST,
    observation_root: str | Path = PATH_OBSERVATION,
    window: ClimatologyWindow | None = None,
    monthly_streaming: bool = False,
    retain_members: bool = True,
    mean_after_aggregation: bool = False,
    latitudes=None,
) -> CrossValidationContext:
    """Carrega entradas completas e prepara os 18 folds sem calibrar."""

    if mean_after_aggregation and (not monthly_streaming or retain_members):
        raise ValueError("A media antecipada requer o fluxo mensal sem retencao de membros")
    if latitudes is not None and not monthly_streaming:
        raise ValueError("A selecao de latitudes requer o carregamento mensal")

    plan = build_cross_validation_plan(forecast_date, base=base, **({"window": window} if window is not None else {}))
    configured_models = tuple(
        get_list_models(base) if models is None else models
    )
    if model != "multimodel" and model not in configured_models:
        raise ValueError(
            f"Modelo invalido para verificacao: {model}; "
            f"disponiveis: {list(configured_models) + ['multimodel']}"
        )

    audit_models = configured_models if model == "multimodel" else (model,)
    availability = find_complete_hindcast_models(
        plan,
        variable,
        models=audit_models,
        hindcast_root=hindcast_root,
    )
    participants = availability.complete_models
    unavailable = tuple(item for item in audit_models if item not in participants)

    if model == "multimodel" and len(participants) < 2:
        raise FileNotFoundError(
            "Sao necessarios pelo menos dois modelos com os "
            f"{availability.expected_files_per_model} hindcasts completos; "
            f"completos={list(participants)}, incompletos={list(unavailable)}"
        )
    if model != "multimodel" and model not in participants:
        missing = availability.missing_files[model]
        example = missing[0] if missing else "indisponivel"
        raise FileNotFoundError(
            f"Hindcast incompleto para {model}: faltam {len(missing)}/"
            f"{availability.expected_files_per_model} arquivos; exemplo={example}"
        )

    missing_observations = find_missing_observation_files(
        plan,
        variable,
        observation_root=observation_root,
    )
    if missing_observations:
        raise FileNotFoundError(
            f"Observacoes incompletas para {variable}: faltam "
            f"{len(missing_observations)} arquivos; "
            f"exemplo={missing_observations[0]}"
        )

    observation_loader = load_observation_periods_streaming if monthly_streaming else load_observation_periods
    hindcast_loader = load_hindcast_periods_streaming if monthly_streaming else load_hindcast_periods
    hindcast_options = {"mean_after_aggregation": True} if mean_after_aggregation else {}
    spatial_options = {"latitudes": latitudes} if latitudes is not None else {}
    observations = observation_loader(
        plan.initialization_date,
        variable,
        observation_root=observation_root,
        **spatial_options,
        **({"window": window} if window is not None else {}),
    )
    members_by_model = {
        participant: hindcast_loader(
            plan.initialization_date,
            participant,
            variable,
            keep_member=True,
            hindcast_root=hindcast_root,
            **hindcast_options,
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            **spatial_options,
            **({"window": window} if window is not None else {}),
        )
        for participant in participants
    }
    observations, members_by_model = align_verification_grids(
        observations,
        members_by_model,
        variable,
    )

    if model == "multimodel":
        hindcast = combine_hindcast_models(members_by_model)
    elif mean_after_aggregation:
        hindcast = members_by_model[model]
    else:
        hindcast = ensemble_mean_hindcast(members_by_model[model])

    validate_cross_validation_input(observations, plan)
    validate_cross_validation_input(hindcast, plan)
    if not retain_members:
        members_by_model = {}
    fold_contexts = () if monthly_streaming else tuple(
        _build_fold_context(
            plan,
            fold,
            observations,
            hindcast,
        )
        for fold in plan.folds
    )

    return CrossValidationContext(
        base=base,
        model=model,
        variable=variable,
        plan=plan,
        models=participants,
        unavailable_models=unavailable,
        observations=observations,
        hindcast=hindcast,
        hindcast_members_by_model=members_by_model,
        folds=fold_contexts,
    )


def align_verification_grids(
    observations: xr.DataArray,
    hindcasts: dict[str, xr.DataArray],
    variable: str,
) -> tuple[xr.DataArray, dict[str, xr.DataArray]]:
    """Alinha todos os modelos a uma unica grade observacional fixa."""

    if not hindcasts:
        raise ValueError("Nenhum hindcast recebido para alinhamento")
    aligned_models = {}
    aligned_observations = observations
    for model, hindcast in hindcasts.items():
        candidate = hindcast
        try:
            candidate = candidate.sel(
                lat=observations.coords["lat"],
                lon=observations.coords["lon"],
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"A grade do modelo {model} nao contem a grade observacional"
            ) from exc
        try:
            aligned_observations, candidate = xr.align(
                aligned_observations,
                candidate,
                join="exact",
                copy=False,
            )
        except ValueError as exc:
            raise ValueError(
                f"Grade ou coordenadas incompativeis para o modelo {model}"
            ) from exc
        aligned_models[model] = candidate
    return aligned_observations, aligned_models


def run_nocalib_cross_validation(
    context: CrossValidationContext,
) -> dict[str, xr.DataArray]:
    """Calcula os produtos nocalib fora da amostra para os 18 folds.

    Os limiares probabilisticos sao estimados com todos os membros das 51
    inicializacoes de treinamento. No multimodelo, cada modelo produz sua
    propria probabilidade e as probabilidades sao entao combinadas com pesos
    iguais, independentemente da quantidade de membros de cada modelo.
    """

    if not context.hindcast_members_by_model:
        raise ValueError("Membros do hindcast nao carregados para nocalib")

    expected_models = set(context.models)
    available_models = set(context.hindcast_members_by_model)
    if available_models != expected_models:
        raise ValueError(
            "Composicao dos membros mudou apos a criacao do contexto: "
            f"esperados={sorted(expected_models)}, "
            f"recebidos={sorted(available_models)}"
        )

    results_by_product: dict[str, list[xr.DataArray]] = {
        product: []
        for product in (
            "total",
            "anomaly",
            "above_mean",
            "below_tinf",
            "above_tsup",
        )
    }
    for fold_context in context.folds:
        fold_results = compute_nocalib_fold(context, fold_context)
        for product, values in fold_results.items():
            results_by_product[product].append(values)

    combined = {
        product: concatenate_fold_targets(targets, context.plan)
        for product, targets in results_by_product.items()
    }
    for product, values in combined.items():
        values.name = product
        values.attrs.update(
            calibration="nocalib",
            cross_validation="grouped_leave_one_year_out",
            training_samples_per_fold=context.plan.training_sample_count,
            verification_samples=context.plan.target_count,
            contributing_models=",".join(context.models),
        )
    return combined


def compute_nocalib_fold(
    context: CrossValidationContext,
    fold_context: CrossValidationFoldContext,
) -> dict[str, xr.DataArray]:
    """Calcula os cinco produtos nocalib de um unico ano-alvo."""

    _require_fold_context(context, fold_context)

    probabilities_by_model = []
    for model in context.models:
        member_split = split_fold_data(
            context.hindcast_members_by_model[model],
            context.plan,
            fold_context.fold,
        )
        probabilities_by_model.append(
            _compute_nocalib_probabilities(
                member_split.training,
                member_split.target,
            )
        )

    if context.model == "multimodel":
        probabilities = {
            product: xr.concat(
                [result[product] for result in probabilities_by_model],
                dim=xr.IndexVariable("model", list(context.models)),
            ).mean("model", skipna=True)
            for product in probabilities_by_model[0]
        }
    else:
        if len(probabilities_by_model) != 1:
            raise ValueError("Modelo individual deve possuir um unico participante")
        probabilities = probabilities_by_model[0]

    total = fold_context.hindcast.target
    anomaly = total - fold_context.hindcast_statistics["mean"]
    return {
        "total": total,
        "anomaly": anomaly,
        **probabilities,
    }


def run_regr_cross_validation(
    context: CrossValidationContext,
) -> dict[str, xr.DataArray]:
    """Executa a regressao linear nos 18 alvos fora da amostra."""

    return _run_calibrated_cross_validation(
        context,
        calibration="regr",
        compute_fold=compute_regr_fold,
    )


def compute_regr_fold(
    context: CrossValidationContext,
    fold_context: CrossValidationFoldContext,
) -> dict[str, xr.DataArray]:
    """Ajusta e aplica a regressao usando somente as 51 amostras do fold."""

    _require_fold_context(context, fold_context)
    target = fold_context.hindcast.target.squeeze("time", drop=True)
    results = get_linear_regression_results(
        fold_context.observation_statistics,
        fold_context.hindcast_statistics,
        target,
        context.variable,
    )
    products = _verification_products(results, mean_probability="above_mean")
    return {
        name: _restore_fold_time(values, fold_context.fold)
        for name, values in products.items()
    }


def run_cox_cross_validation(
    context: CrossValidationContext,
    *,
    executor: Executor | None = None,
) -> dict[str, xr.DataArray]:
    """Executa Cox nos 18 alvos fora da amostra."""

    def compute_fold(
        selected_context: CrossValidationContext,
        fold_context: CrossValidationFoldContext,
    ) -> dict[str, xr.DataArray]:
        return compute_cox_fold(
            selected_context,
            fold_context,
            executor=executor,
        )

    return _run_calibrated_cross_validation(
        context,
        calibration="cox",
        compute_fold=compute_fold,
    )


def compute_cox_fold(
    context: CrossValidationContext,
    fold_context: CrossValidationFoldContext,
    *,
    executor: Executor | None = None,
) -> dict[str, xr.DataArray]:
    """Ajusta Cox nas 51 amostras e avalia apenas a semana central."""

    _require_fold_context(context, fold_context)
    target = fold_context.hindcast.target.squeeze("time", drop=True)
    results = get_cox_results(
        fold_context.observation_statistics,
        fold_context.hindcast_statistics,
        target,
        context.variable,
        executor=executor,
    )
    products = _verification_products(results, mean_probability="above_median")
    return {
        name: _restore_fold_time(values, fold_context.fold)
        for name, values in products.items()
    }


FoldCalculator = Callable[
    [CrossValidationContext, CrossValidationFoldContext],
    dict[str, xr.DataArray],
]


def _run_calibrated_cross_validation(
    context: CrossValidationContext,
    *,
    calibration: str,
    compute_fold: FoldCalculator,
) -> dict[str, xr.DataArray]:
    results_by_product: dict[str, list[xr.DataArray]] = {
        product: []
        for product in (
            "total",
            "anomaly",
            "above_mean",
            "below_tinf",
            "above_tsup",
        )
    }
    for fold_context in context.folds:
        fold_results = compute_fold(context, fold_context)
        if set(fold_results) != set(results_by_product):
            raise ValueError(
                f"Produtos inesperados na calibracao {calibration}: "
                f"{sorted(fold_results)}"
            )
        for product, values in fold_results.items():
            results_by_product[product].append(values)

    combined = {
        product: concatenate_fold_targets(targets, context.plan)
        for product, targets in results_by_product.items()
    }
    for product, values in combined.items():
        values.name = product
        values.attrs.update(
            calibration=calibration,
            cross_validation="grouped_leave_one_year_out",
            training_samples_per_fold=context.plan.training_sample_count,
            verification_samples=context.plan.target_count,
            contributing_models=",".join(context.models),
        )
    return combined


def _verification_products(
    results: dict[str, xr.DataArray],
    *,
    mean_probability: str,
) -> dict[str, xr.DataArray]:
    required = {"total", "anomaly", mean_probability, "below_tinf", "above_tsup"}
    if missing := required - set(results):
        raise ValueError(
            "Produtos de calibracao ausentes: " + ", ".join(sorted(missing))
        )
    return {
        "total": results["total"],
        "anomaly": results["anomaly"],
        "above_mean": results[mean_probability],
        "below_tinf": results["below_tinf"],
        "above_tsup": results["above_tsup"],
    }


def _restore_fold_time(
    values: xr.DataArray,
    fold: CrossValidationFold,
) -> xr.DataArray:
    restored = values.expand_dims(time=pd.DatetimeIndex([fold.target_date]))
    restored = restored.assign_coords(
        target_year=("time", [fold.target_year]),
        window_position=("time", [fold.target_week]),
    )
    return _transpose_target(restored)


def _require_fold_context(
    context: CrossValidationContext,
    fold_context: CrossValidationFoldContext,
) -> None:
    if not any(candidate is fold_context for candidate in context.folds):
        raise ValueError("Fold nao pertence ao contexto de validacao cruzada")


def _compute_nocalib_probabilities(
    training_members: xr.DataArray,
    target_members: xr.DataArray,
) -> dict[str, xr.DataArray]:
    reduction_dimensions = ("week", "year", "member")
    missing = set(reduction_dimensions) - set(training_members.dims)
    if missing:
        raise ValueError(
            "Dimensoes ausentes nos membros de treinamento: "
            + ", ".join(sorted(missing))
        )
    if "member" not in target_members.dims:
        raise ValueError("Dimensao member ausente no alvo nocalib")

    mean_threshold = training_members.mean(
        reduction_dimensions,
        skipna=True,
    )
    thresholds = training_members.quantile(
        [0.33, 0.66], dim=reduction_dimensions, skipna=True,
    )
    lower_threshold = thresholds.isel(quantile=0, drop=True)
    upper_threshold = thresholds.isel(quantile=1, drop=True)
    return {
        "above_mean": _member_event_probability(
            target_members,
            mean_threshold,
            operator="ge",
        ),
        "below_tinf": _member_event_probability(
            target_members,
            lower_threshold,
            operator="le",
        ),
        "above_tsup": _member_event_probability(
            target_members,
            upper_threshold,
            operator="ge",
        ),
    }


def _member_event_probability(
    target_members: xr.DataArray,
    threshold: xr.DataArray,
    *,
    operator: str,
) -> xr.DataArray:
    valid = target_members.notnull() & threshold.notnull()
    if operator == "ge":
        event = target_members >= threshold
    elif operator == "le":
        event = target_members <= threshold
    else:
        raise ValueError(f"Operador de evento invalido: {operator}")
    return xr.where(valid, event.astype(float), float("nan")).mean(
        "member",
        skipna=True,
    )


def _build_fold_context(
    plan: CrossValidationPlan,
    fold: CrossValidationFold,
    observations: xr.DataArray,
    hindcast: xr.DataArray,
) -> CrossValidationFoldContext:
    observation_split = split_fold_data(observations, plan, fold)
    hindcast_split = split_fold_data(hindcast, plan, fold)
    observation_statistics = compute_observation_statistics(
        observation_split.training,
    )
    hindcast_statistics = compute_hindcast_statistics(
        hindcast_split.training,
    )
    _validate_fold_statistics(
        fold,
        observation_statistics,
        hindcast_statistics,
    )
    return CrossValidationFoldContext(
        fold=fold,
        observation=observation_split,
        hindcast=hindcast_split,
        observation_statistics=observation_statistics,
        hindcast_statistics=hindcast_statistics,
    )


def _validate_fold_statistics(
    fold: CrossValidationFold,
    observation_statistics: dict[str, xr.DataArray],
    hindcast_statistics: dict[str, xr.DataArray],
) -> None:
    for label, statistics in (
        ("observacao", observation_statistics),
        ("hindcast", hindcast_statistics),
    ):
        if "mean" not in statistics or "anom" not in statistics:
            raise ValueError(f"Estatisticas obrigatorias ausentes em {label}")
        sample_size = statistics["mean"].attrs.get("climatology_sample_size")
        if sample_size != fold.training_sample_count:
            raise ValueError(
                f"Amostra incorreta em {label}: "
                f"{sample_size}/{fold.training_sample_count}"
            )


def _hindcast_path(
    root: Path,
    model: str,
    variable: str,
    initialization: pd.Timestamp,
) -> Path:
    model_dir = build_model_dir_name(model)
    return (
        root
        / get_model_base(model)
        / model_dir
        / str(initialization.year)
        / f"{variable}_daily_{model_dir}_hcst_{initialization:%Y%m%d}.nc"
    )


def _parse_reference_date(value: ForecastDate) -> pd.Timestamp:
    if isinstance(value, str):
        return pd.to_datetime(value, format="%Y%m%d", errors="raise").normalize()
    return pd.Timestamp(value).normalize()


def _validate_window(window: ClimatologyWindow) -> None:
    if window.dates.dims != ("week", "year"):
        raise ValueError("Janela climatologica deve possuir dimensoes week e year")
    if window.dates.sizes["week"] != 3:
        raise ValueError("Janela climatologica deve possuir exatamente tres semanas")
    if CENTRAL_WEEK not in window.dates.coords["week"]:
        raise ValueError("Janela climatologica nao possui a semana central")


def _window_dates_from_plan(plan: CrossValidationPlan) -> xr.DataArray:
    window = plan.window if plan.window is not None else build_climatology_window(plan.initialization_date, base=plan.base)
    return window.dates.transpose("week", "year")


def _transpose_target(target: xr.DataArray) -> xr.DataArray:
    order = ["period", "time"]
    if "member" in target.dims:
        order.append("member")
    order.extend(["lat", "lon"])
    return target.transpose(*order)
