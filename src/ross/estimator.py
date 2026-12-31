import math
import numbers

import numpy as np
from sklearn.base import BaseEstimator

from ross.exceptions import (
    InputTypeError, InvalidInputError, NeighborhoodSizeError,
)
from ross.influence import density_scores, inflo_scores
from ross.neighbors import k_nearest
from ross.stratify import stratify

NEIGHBORHOOD_RULES = {
    'sqrt': lambda n_samples: math.ceil(math.sqrt(n_samples)),
    'log': lambda n_samples: math.ceil(math.log2(n_samples)),
}


class ROSS(BaseEstimator):
    """Ranked Outlier Space Stratification: INFLO scores stratified by
    head/tail breaks into levels of outlierness (1 = most inlying)."""

    def __init__(self, n_neighbors=0.05, metric='euclidean', n_jobs=None):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        """Score and stratify X; sets strata_, inflo_, density_score_ and
        n_neighbors_."""
        data = _validate_data(X)
        self.n_features_in_ = data.shape[1]
        self.n_neighbors_ = resolve_n_neighbors(self.n_neighbors, len(data))
        distances, indices = k_nearest(
            data, self.n_neighbors_, metric=self.metric, n_jobs=self.n_jobs)
        self.inflo_ = inflo_scores(distances, indices)
        self.density_score_ = density_scores(distances, self.inflo_)
        order = np.argsort(self.density_score_, kind='stable')
        self.strata_ = np.empty(len(data), dtype=int)
        self.strata_[order] = stratify(
            self.inflo_[order], self.density_score_[order])
        return self

    def fit_predict(self, X, y=None):
        """Fit on X and return each row's stratum, in the original order."""
        return self.fit(X).strata_


def resolve_n_neighbors(n_neighbors, n_samples):
    """Turn an int, a fraction of N in (0, 1), or 'sqrt' / 'log' (log2)
    into a neighborhood size k with 1 <= k < N."""
    if isinstance(n_neighbors, str) and n_neighbors in NEIGHBORHOOD_RULES:
        k = NEIGHBORHOOD_RULES[n_neighbors](n_samples)
    elif isinstance(n_neighbors, bool):
        raise InputTypeError("Neighborhood size may not be a bool.")
    elif isinstance(n_neighbors, numbers.Integral):
        k = int(n_neighbors)
    elif isinstance(n_neighbors, numbers.Real) and 0 < n_neighbors < 1:
        k = round(n_samples * n_neighbors)
    else:
        raise InputTypeError(
            "Neighborhood size must be an int, a fraction in (0, 1), or "
            f"one of {sorted(NEIGHBORHOOD_RULES)}; got {n_neighbors!r}.")
    if not 1 <= k < n_samples:
        raise NeighborhoodSizeError(
            f"Neighborhood size {k} must be at least 1 and below the sample "
            f"count {n_samples}.")
    return k


def _validate_data(X):
    try:
        data = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise InputTypeError(
            f"Data must be a numeric 2-D array: {error}") from error
    if data.ndim != 2:
        raise InputTypeError(
            f"Data must be 2-D, got {data.ndim} dimension(s).")
    if np.isnan(data).any():
        raise InvalidInputError("Data contains NaN values.")
    n_rows, n_cols = data.shape
    if n_cols > n_rows:
        raise InvalidInputError(
            f"Columns may not exceed rows: {n_cols} vs {n_rows}.")
    return data
