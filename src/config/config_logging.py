from pathlib import Path
from .paths import PATH_LOG
from .simple_logging import configure_logging


def setup_logging(*, log_root: str | Path = PATH_LOG) -> Path:
    return configure_logging(log_root)
