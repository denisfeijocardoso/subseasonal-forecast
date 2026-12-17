"""Shared Cox fitter with less pandas bookkeeping, for realtime and verification.

The lifelines optimizer, normalization, tie handling, baseline curves and
inference diagnostics are inherited unchanged. No installed library is patched.
Unknown versions/source revisions automatically use the stock fitter.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import inspect
import logging

import lifelines
from lifelines import CoxPHFitter
from lifelines.fitters.coxph_fitter import SemiParametricPHFitter
from lifelines.utils import CovariateParameterMappings, CensoringType, check_nans_or_infs
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# These private interfaces were inspected and regression-tested on this version.
_EXPECTED_SOURCES = (
    (CoxPHFitter, '_fit_model_breslow', '98bf79fef06e3ca11af60b9d83f3ee94b15e488764073ebea6072324b3032b35'),
    (SemiParametricPHFitter, 'fit', '68458820dbbbbf5f525d73960f651c7b248953c7b571b745ea11f70d3ba20b5c'),
    (SemiParametricPHFitter, '_preprocess_dataframe', '38e4692b293afdfad023d630de8855f3f6b6bbab3d56fefddbe4781c9fb65ed5'),
    (SemiParametricPHFitter, '_compute_central_values_of_raw_training_data', '71a6e1f106124a7a936a2803a42ea1b9b92bba12a0f2fcd0ce16d5cd9a80d3d9'),
    (CovariateParameterMappings, '__init__', '28d36192a6b0ee83cbb18401a5f47e7a483c00a97c1a1cef10e50264e37e23dc'),
    (CovariateParameterMappings, 'transform_df', 'ebbbb3fdadd011fd07ca44457db7066a54b4badfdd6a20446e85e6fd04cdfdbd'),
)


@lru_cache(maxsize=1)
def optimized_fitter_supported():
    try:
        supported = lifelines.__version__ == '0.30.0' and all(
            hashlib.sha256(inspect.getsource(getattr(cls, name)).encode()).hexdigest() == expected
            for cls, name, expected in _EXPECTED_SOURCES)
    except (AttributeError, OSError, TypeError):
        supported = False
    if not supported:
        logger.warning('Cox: versao interna de lifelines nao validada; usando ajuste original')
    return supported


class _SingleCovariateMapping(CovariateParameterMappings):
    def transform_df(self, df):
        if (self.mappings == {'beta_': ['hindcast_anomaly']}
                and self.force_no_intercept and not self.force_intercept):
            # The inherited Cox fit/predict paths access ['beta_']. This is the
            # same frame that stock transform_df builds via a pandas MultiIndex.
            return {'beta_': df[['hindcast_anomaly']].astype(float).rename_axis(columns='covariate')}
        return super().transform_df(df)


class _SingleCovariatePHFitter(SemiParametricPHFitter):
    def _compute_central_values_of_raw_training_data(self, df, strata=None, name='baseline'):
        if strata is not None or df.empty or not all(pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t) for t in df.dtypes):
            return super()._compute_central_values_of_raw_training_data(df, strata=strata, name=name)
        # describe() computes count/mean/std/min/quartiles/max, but only its 50%
        # row is used. quantile(0.5) preserves that calculation, including ties,
        # missing values, even sample sizes and floating-point interpolation.
        return df.quantile(0.5).to_frame(name=name).T.astype(df.dtypes)

    def _preprocess_dataframe(self, df):
        if (self.strata is not None or self.formula is not None or self.weights_col is not None
                or self.cluster_col is not None or self.entry_col is not None
                or self.duration_col != 'observation' or self.event_col != 'event'
                or list(df.columns) != ['observation', 'hindcast_anomaly', 'event']):
            return super()._preprocess_dataframe(df)
        # Exact stock preprocessing order for the supported single-covariate
        # schema; only the generic mapping allocation is replaced.
        df = df.copy()
        df = df.sort_values(by=[self.duration_col, self.event_col])
        original_index = df.index.copy()
        times = df.pop(self.duration_col)
        events = df.pop(self.event_col)
        weights = pd.Series(np.ones((self._n_examples,)), index=df.index, name='weights')
        self.regressors = _SingleCovariateMapping({'beta_': self.formula}, df, force_no_intercept=True)
        covariates = self.regressors.transform_df(df)['beta_']
        times = times.astype(float)
        check_nans_or_infs(events)
        events = events.astype(bool)
        self._check_values_pre_fitting(covariates, times, events, weights, None)
        return covariates, times, events, weights, None, original_index, None


class _SharedCoxPHFitter(CoxPHFitter):
    def _fit_model_breslow(self, *args, **kwargs):
        if not CensoringType.is_right_censoring(self):
            return super()._fit_model_breslow(*args, **kwargs)
        model = _SingleCovariatePHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio,
                                       strata=self.strata, alpha=self.alpha, label=self._label)
        model.fit(*args, **kwargs)
        return model


def create_cox_fitter():
    """Same statistical estimator for both callers, with a compatibility fallback."""
    return _SharedCoxPHFitter() if optimized_fitter_supported() else CoxPHFitter()
