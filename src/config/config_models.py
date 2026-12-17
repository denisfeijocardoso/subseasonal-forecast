from pathlib import Path

from .loader import MODELS_CONFIG, get_variable_config


def build_forecast_path(root, model, variable, initialization) -> Path:
    """Localiza forecasts SubC e os arquivos locais CPTEC/BAM."""
    model_dir = build_model_dir_name(model)
    if model == "bam":
        filename = (
            f"{get_model_variable(model, variable)}_daily_cptec_fcst_"
            f"{initialization:%Y%m%d}.nc"
        )
        directory = Path(root) / model_dir
    else:
        filename = f"{variable}_daily_{model_dir}_fcst_{initialization:%Y%m%d}.nc"
        directory = Path(root) / get_model_base(model) / model_dir
    return directory / str(initialization.year) / f"{initialization:%Y%m}" / filename


"""Funcoes de configuracao dos modelos subsazonais.

A interface acompanha ``seasonal/src/config/config_models.py``. Os
identificadores internos permanecem independentes dos nomes construidos para
diretorios e titulos.
"""


# Modelos cujo diretorio e titulo ja carregam a versao ou nao a exibem.
diferent_name = {
    "bam",
    "esrl",
}


def get_model_version(model: str) -> str:
    try:
        return MODELS_CONFIG["models"][model]["version"]
    except KeyError as exc:
        raise ValueError(f"Modelo invalido: {model}") from exc


def get_multimodel_version(base: str) -> str:
    try:
        return f"v{MODELS_CONFIG['bases'][base]['multimodel_version']}"
    except KeyError as exc:
        raise ValueError(f"Base invalida: {base}") from exc


def get_dim_names(
    base: str,
    model: str,
    product: str | None = None,
) -> dict[str, str]:
    if product not in (None, "forecast", "hindcast"):
        raise ValueError(f"Produto invalido: {product}")

    try:
        base_dims = MODELS_CONFIG["bases"][base]["dims"]
        model_dims = MODELS_CONFIG["models"][model].get("dims", {})
        base_product_dims = (
            MODELS_CONFIG["bases"][base]
            .get("dims_by_product", {})
            .get(product, {})
        )
        model_product_dims = (
            MODELS_CONFIG["models"][model]
            .get("dims_by_product", {})
            .get(product, {})
        )
    except KeyError as exc:
        raise ValueError(
            f"Base ou modelo invalido: base={base}, model={model}"
        ) from exc

    return {
        **base_dims,
        **base_product_dims,
        **model_dims,
        **model_product_dims,
    }


def get_coordinate_config(
    base: str | None = None,
    model: str | None = None,
) -> dict[str, str]:
    try:
        coordinates = MODELS_CONFIG.get("coordinates", {})
        base_coordinates = (
            MODELS_CONFIG["bases"][base].get("coordinates", {})
            if base is not None
            else {}
        )
        model_coordinates = (
            MODELS_CONFIG["models"][model].get("coordinates", {})
            if model is not None
            else {}
        )
    except KeyError as exc:
        raise ValueError(
            f"Base ou modelo invalido: base={base}, model={model}"
        ) from exc

    return {
        **coordinates,
        **base_coordinates,
        **model_coordinates,
    }


def get_list_models(base: str) -> list[str]:
    try:
        return MODELS_CONFIG["bases"][base]["models"]
    except KeyError as exc:
        raise ValueError(f"Base invalida: {base}") from exc


def get_model_base(model: str) -> str:
    try:
        return MODELS_CONFIG["models"][model]["base"]
    except KeyError as exc:
        raise ValueError(f"Modelo invalido ou sem base: {model}") from exc


def get_hindcast_config(model: str) -> dict:
    try:
        return MODELS_CONFIG["models"][model]["hindcast"].copy()
    except KeyError as exc:
        raise ValueError(
            f"Configuracao de hindcast ausente para o modelo: {model}"
        ) from exc


def get_forecast_config(model: str) -> dict:
    try:
        return MODELS_CONFIG["models"][model]["forecast"].copy()
    except KeyError as exc:
        raise ValueError(
            f"Configuracao de forecast ausente para o modelo: {model}"
        ) from exc


def get_model_variable(model: str, variable: str) -> str:
    """Retorna a variavel interna, permitindo particularidades do modelo."""

    try:
        model_config = MODELS_CONFIG["models"][model]
    except KeyError as exc:
        raise ValueError(f"Modelo invalido: {model}") from exc

    return model_config.get("variables", {}).get(
        variable,
        get_variable_config(variable)["model_variable"],
    )


def build_model_title(model: str) -> str:
    if model == "multimodel":
        return "Multimodel"

    try:
        title = MODELS_CONFIG["models"][model]["title"]
        version = get_model_version(model)

        if model not in diferent_name:
            return f"{title}{version}"

        return title
    except KeyError as exc:
        raise ValueError(f"Modelo invalido: {model}") from exc


def build_model_dir_name(model: str) -> str:
    if model == "multimodel":
        return "multimodel"

    try:
        dir_name = MODELS_CONFIG["models"][model]["directory"]
        version = get_model_version(model)

        if model not in diferent_name:
            return f"{dir_name}{version}"

        return dir_name
    except KeyError as exc:
        raise ValueError(f"Modelo invalido: {model}") from exc
