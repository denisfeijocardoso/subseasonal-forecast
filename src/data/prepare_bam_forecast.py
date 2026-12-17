"""Prepara forecasts diarios BAM recebidos na pasta compartilhada da Funceme."""
from __future__ import annotations

import logging
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

from ..config.config_models import build_forecast_path, get_dim_names, get_model_variable
from ..config.paths import PATH_FORECAST
from ..processing.dimensions import standardize_dimensions
from ..processing.periods import required_lead_count

logger = logging.getLogger(__name__)
DEFAULT_BAM_SOURCE = Path('/dados/subsaz/funceme')


def validate_bam_forecast(path: Path, variable: str) -> None:
    """Confere a variavel, a grade e os leads utilizados pelo realtime."""
    name = get_model_variable('bam', variable)
    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
        if name not in ds:
            raise ValueError(f'Variavel {name!r} ausente em {path}')
        data = standardize_dimensions(ds[name], get_dim_names('subc', 'bam', product='forecast'))
        if any(size == 0 for size in data.sizes.values()):
            raise ValueError(f'Forecast BAM com dimensao vazia: {path}')
        count = required_lead_count()
        if data.sizes['lead'] < count:
            raise ValueError(f'Forecast BAM possui {data.sizes["lead"]} leads; necessarios {count}: {path}')
        data = data.isel(lead=slice(0, count))
        valid = np.isfinite(data) & (data != -9999.0)
        if variable == 'prec':
            valid = valid & (data >= 0)
        if not bool(valid.any()):
            raise ValueError(f'Forecast BAM sem dados validos: {path}')


def prepare_bam_forecast(forecast_date, variables, *, source_root=DEFAULT_BAM_SOURCE,
                         root=PATH_FORECAST) -> list[Path]:
    """Copia apenas a emissao solicitada, preservando os arquivos de origem.

    Destinos existentes sao validados e reutilizados. Origens ausentes sao
    registradas sem impedir o processamento dos demais modelos.
    """
    date = pd.to_datetime(forecast_date, format='%Y%m%d').normalize()
    available = []
    for variable in variables:
        destination = build_forecast_path(root, 'bam', variable, date)
        if destination.exists():
            validate_bam_forecast(destination, variable)
            available.append(destination)
            logger.info('BAM ja preparado: %s', destination)
            continue
        source = Path(source_root) / f'{date:%Y%m%d}00' / destination.name
        if not source.exists():
            logger.warning('BAM nao recebido: %s', source)
            continue
        validate_bam_forecast(source, variable)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f'.{destination.name}.',
                                             suffix='.part', delete=False) as stream:
                temporary = Path(stream.name)
                with source.open('rb') as incoming:
                    shutil.copyfileobj(incoming, stream)
            validate_bam_forecast(temporary, variable)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        available.append(destination)
        logger.info('BAM copiado: %s -> %s', source, destination)
    return available
