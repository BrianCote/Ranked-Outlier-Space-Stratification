import numpy as np
from scipy.spatial.distance import pdist, squareform

from ross import helpers
from ross.exceptions import (
    DuplicatePointsError, InputTypeError, InvalidInputError,
    InvalidScoresError, NeighborhoodSizeError, NoOutliersError,
)


class InfluenceSpace(object):
    def __init__(self, distance_metric='euclidean', n_neighbors=30):
        self.distance_metric = distance_metric
        self.n_neighbors = n_neighbors

    def run(self, data):
        """Return an (N, 3) array of [INFLO, density score, original index],
        sorted ascending by density score."""
        self._initialize_model(data)
        dist_mat = squareform(pdist(data, metric=self.distance_metric))
        neighbors, density, knn_dist_sum = self._get_neighborhoods(dist_mat)
        inflo = self._get_inflo(neighbors, density)
        stratification_params = np.column_stack([inflo, inflo + knn_dist_sum])
        return helpers.sort_by_position(stratification_params, 1)

    def _get_neighborhoods(self, dist_mat):
        """Return kNN indices without self (N, k), densities 1 / k_dist,
        and kNN distance sums."""
        k = self.n_neighbors
        nearest = np.argpartition(dist_mat, k, axis=1)[:, :k + 1]
        nearest_dist = np.take_along_axis(dist_mat, nearest, axis=1)
        with np.errstate(divide='ignore'):
            density = 1 / nearest_dist.max(axis=1)
        self._check_densities_finite(density)
        is_self = nearest == np.arange(self.n_samples)[:, None]
        neighbors = nearest[~is_self].reshape(self.n_samples, k)
        return neighbors, density, nearest_dist.sum(axis=1)

    def _get_reverse_neighbors(self, neighbors):
        """Return a list whose entry j holds every point that has j among
        its k nearest neighbors."""
        targets = neighbors.ravel()
        order = np.argsort(targets, kind='stable')
        sources = np.repeat(np.arange(self.n_samples), self.n_neighbors)
        counts = np.bincount(targets, minlength=self.n_samples)
        return np.split(sources[order], np.cumsum(counts)[:-1])

    def _get_inflo(self, neighbors, density):
        """INFLO(x): mean density over the influence space kNN(x) | RNN(x),
        divided by den(x)."""
        reverse_neighbors = self._get_reverse_neighbors(neighbors)
        inflo = np.empty(self.n_samples)
        for idx in range(self.n_samples):
            influence_space = np.union1d(
                neighbors[idx], reverse_neighbors[idx])
            inflo[idx] = (density[influence_space].sum()
                          / (len(influence_space) * density[idx]))
        if np.isnan(inflo).any():
            raise InvalidScoresError(
                f"Neighborhood size {self.n_neighbors} is too small to "
                "discriminate outlier clusters.")
        return inflo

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

    def _check_densities_finite(self, densities):
        if not np.isfinite(densities).all():
            raise DuplicatePointsError(
                "A k-distance is zero: some points have at least "
                f"{self.n_neighbors} exact duplicates. Deduplicate the data "
                "or increase the neighborhood size.")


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
