from pathlib import Path
from typing import Any

import yaml


CONFIG_DIR = Path(__file__).parent


def load_yaml(file_name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / file_name, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


MODELS_CONFIG = load_yaml("models.yaml")

PARAMETERS_RUN = load_yaml("parameters_run.yaml")

VARIABLES_CONFIG = load_yaml("variables.yaml")

OBSERVATIONS_CONFIG = load_yaml("observations.yaml")


def get_periods_aggregation() -> dict[str, list[int]]:
    return PARAMETERS_RUN["periods"]


def get_climatology_period(base: str) -> tuple[int, int]:
    try:
        climatology = PARAMETERS_RUN["bases"][base]["climatology"]
    except KeyError as exc:
        raise ValueError(f"Base invalida: {base}") from exc

    return climatology["start_year"], climatology["end_year"]


def get_variables() -> list[str]:
    return PARAMETERS_RUN["variables"]


def get_calibrations() -> list[str]:
    return PARAMETERS_RUN["calibrations"]


def get_variable_config(variable: str) -> dict[str, str]:
    try:
        return VARIABLES_CONFIG["variables"][variable]
    except KeyError as exc:
        raise ValueError(f"Variavel invalida: {variable}") from exc


def get_observation_config(variable: str) -> dict[str, Any]:
    try:
        return OBSERVATIONS_CONFIG["observations"][variable]
    except KeyError as exc:
        raise ValueError(
            f"Observacao nao configurada para a variavel: {variable}"
        ) from exc
