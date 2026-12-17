from pathlib import Path


"""Diretorios usados pelos produtos subsazonais."""


SUBSEASONAL_ROOT = Path("/dados/mmclima/multimodelo/subseasonal")

PATH_HINDCAST = SUBSEASONAL_ROOT / "hindcast"
PATH_FORECAST = SUBSEASONAL_ROOT / "forecast"
PATH_OBSERVATION = SUBSEASONAL_ROOT / "obs"
PATH_POSTPROCESSING = SUBSEASONAL_ROOT / "posproc"
PATH_FIGURES = SUBSEASONAL_ROOT / "figures"
PATH_LOG = SUBSEASONAL_ROOT / "logs"
