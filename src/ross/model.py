import numpy as np

from ross import helpers
from ross.exceptions import (
    InputTypeError, InvalidInputError, InvalidScoresError,
    NeighborhoodSizeError, NoOutliersError,
)
from ross.influence import density_scores, inflo_scores
from ross.neighbors import k_nearest


class InfluenceSpace(object):
    def __init__(self, distance_metric='euclidean', n_neighbors=30):
        self.distance_metric = distance_metric
        self.n_neighbors = n_neighbors

    def run(self, data):
        """Return an (N, 3) array of [INFLO, density score, original index],
        sorted ascending by density score."""
        self._initialize_model(data)
        distances, indices = k_nearest(
            data, self.n_neighbors, metric=self.distance_metric)
        inflo = inflo_scores(distances, indices)
        stratification_params = np.column_stack(
            [inflo, density_scores(distances, inflo)])
        return helpers.sort_by_position(stratification_params, 1)

    def _initialize_model(self, data):
        if type(data) is not np.ndarray or data.ndim != 2:
            raise InputTypeError(
                f"Data must be a 2-D numpy array, not {type(data)}.")
        if np.isnan(data).any():
            raise InvalidInputError("Data contains NaN values.")
        n_rows, n_cols = data.shape
        if n_cols > n_rows:
            raise InvalidInputError(
                f"Columns may not exceed rows: {n_cols} vs {n_rows}.")
        if type(self.n_neighbors) is not int:
            raise InputTypeError(
                "Neighborhood size must be an integer, "
                f"not {type(self.n_neighbors)}.")
        if not 1 <= self.n_neighbors < n_rows:
            raise NeighborhoodSizeError(
                f"Neighborhood size {self.n_neighbors} must be at least 1 "
                f"and below the sample count {n_rows}.")
        self.n_samples = n_rows


class Model(object):
    """Ranked Outlier Space Stratification: head/tail breaks on density
    scores, stopped by mean INFLO."""

    def __init__(self):
        self.cut = 0
        self.layer = 1
        self.gen_threshold = 0

    def run(self, inflo_scores, density_scores):
        """Label scores, sorted ascending by density score, with strata
        1, 2, ...; higher is more outlying."""
        self._initialize_function(inflo_scores, density_scores)
        self._build_threshold(inflo_scores)

        labels = np.zeros(self.n_samples)
        break_code = False
        while not break_code:
            pre_cut = self.cut
            break_code = self._calc_strata(inflo_scores, density_scores)
            labels[pre_cut:self.cut] = self.layer
            self.layer += 1
        labels[self.cut:] = self.layer
        return labels

    def _calc_strata(self, inflo_scores, density_scores):
        """Cut the tail at its mean density score; return True once the new
        stratum's mean INFLO reaches the threshold."""
        if self.n_samples - self.cut == 1:
            return True
        avg_density = np.mean(density_scores[self.cut:])
        new_cut = int(
            np.searchsorted(density_scores, avg_density, side='right'))
        if new_cut == self.n_samples:
            return True
        adj_inflo_avg = np.mean(inflo_scores[self.cut:new_cut])
        self.cut = new_cut
        return bool(adj_inflo_avg >= self.gen_threshold)

    def _initialize_function(self, inflo_scores, density_scores):
        self.n_samples = len(inflo_scores)

        if self.n_samples != len(density_scores):
            raise InvalidScoresError(
                "INFLO and density score arrays differ in size.")
        for arr in (density_scores, inflo_scores):
            if np.isnan(arr).any():
                raise InvalidScoresError(
                    "INFLO or density scores contain NaN values.")
            if (arr <= 0).any():
                raise InvalidScoresError(
                    "INFLO and density scores must be positive.")
        if not (np.diff(density_scores) >= 0).all():
            raise InvalidScoresError(
                "Density scores must be sorted ascending.")

    def _build_threshold(self, inflo_scores):
        self.gen_threshold = np.mean(inflo_scores) + np.var(inflo_scores)
        if self.gen_threshold > np.max(inflo_scores):
            raise NoOutliersError(
                "All points would be labeled inliers: threshold "
                f"{self.gen_threshold}, max INFLO {np.max(inflo_scores)}.")


def fit_predict(data):
    """Return each row's outlier stratum (1 = most inlying), in the
    original row order."""
    densities = InfluenceSpace(n_neighbors=round(len(data) * .05)).run(data)
    sorted_labels = Model().run(densities[:, 0], densities[:, 1])
    labels = np.empty_like(sorted_labels)
    labels[densities[:, 2].astype(int)] = sorted_labels
    return labels
