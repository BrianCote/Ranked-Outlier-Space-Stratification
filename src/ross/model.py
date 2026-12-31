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
        """Return an (N, 3) array of [INFLO, density score, original index], sorted by density score."""
        self._initialize_model(data)
        dist_mat = squareform(pdist(data, metric=self.distance_metric))
        neighbors, density, knn_dist_sum = self._get_neighborhoods(dist_mat)
        inflo = self._get_inflo(neighbors, density)
        stratification_params = np.column_stack([inflo, inflo + knn_dist_sum])
        return helpers.sort_by_position(stratification_params, 1)

    def _get_neighborhoods(self, dist_mat):
        """Return kNN indices excluding self (N, k), k-local densities 1 / k_dist, and kNN distance sums."""
        nearest = np.argpartition(dist_mat, self.n_neighbors, axis=1)[:, :self.n_neighbors + 1]
        nearest_dist = np.take_along_axis(dist_mat, nearest, axis=1)
        with np.errstate(divide='ignore'):
            density = 1 / nearest_dist.max(axis=1)
        self._check_densities_finite(density)
        is_self = nearest == np.arange(self.n_samples)[:, None]
        neighbors = nearest[~is_self].reshape(self.n_samples, self.n_neighbors)
        return neighbors, density, nearest_dist.sum(axis=1)

    def _get_reverse_neighbors(self, neighbors):
        """Return a list whose entry j holds every point that has j among its k nearest neighbors."""
        targets = neighbors.ravel()
        order = np.argsort(targets, kind='stable')
        sources = np.repeat(np.arange(self.n_samples), self.n_neighbors)[order]
        counts = np.bincount(targets, minlength=self.n_samples)
        return np.split(sources, np.cumsum(counts)[:-1])

    def _get_inflo(self, neighbors, density):
        """INFLO(x): mean density over the influence space kNN(x) | RNN(x), divided by den(x)."""
        reverse_neighbors = self._get_reverse_neighbors(neighbors)
        inflo = np.empty(self.n_samples)
        for idx in range(self.n_samples):
            influence_space = np.union1d(neighbors[idx], reverse_neighbors[idx])
            inflo[idx] = density[influence_space].sum() / (len(influence_space) * density[idx])
        if np.isnan(inflo).any():
            raise InvalidScoresError("Neighborhood Value {} not large enough to discriminate outlier clusters effectively."
                             .format(self.n_neighbors))
        return inflo

    def _initialize_model(self, data):
        if type(data) is not np.ndarray or data.ndim != 2:
            raise InputTypeError("[Error] Data must be a 2-D numpy array, not {}".format(type(data)))
        if np.isnan(data).any():
            raise InvalidInputError("[Error] NaN values contained in data")
        if data.shape[1] > data.shape[0]:
            raise InvalidInputError("[Error] Number of columns may not exceed number of records: {} vs {}"
                             .format(data.shape[1], data.shape[0]))
        if type(self.n_neighbors) is not int:
            raise InputTypeError("[Error] Neighborhood must be a discrete integer, not {}".format(type(self.n_neighbors)))
        if not 1 <= self.n_neighbors < data.shape[0]:
            raise NeighborhoodSizeError("[Error] Neighborhood size {} must be at least 1 and below the sample count {}."
                             .format(self.n_neighbors, data.shape[0]))
        self.n_samples = len(data)

    def _check_densities_finite(self, densities):
        if not np.isfinite(densities).all():
            raise DuplicatePointsError("[Error] A k-distance is zero: some points have at least {} exact duplicates. "
                             "Deduplicate the data or increase the neighborhood size.".format(self.n_neighbors))
        
        
class Model(object):
    """Ranked Outlier Space Stratification: head/tail breaks on density scores, stopped by mean INFLO."""

    def __init__(self):
        self.cut = 0
        self.layer = 1
        self.gen_threshold = 0

    def run(self, inflo_scores, density_scores):
        """Label scores, sorted ascending by density score, with strata 1, 2, ...; higher is more outlying."""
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
        """Cut the tail at its mean density score; return True once the new stratum's mean INFLO hits the threshold."""
        if self.n_samples - self.cut == 1:
            return True
        avg_density = np.mean(density_scores[self.cut:])
        new_cut = int(np.searchsorted(density_scores, avg_density, side='right'))
        if new_cut == self.n_samples:
            return True
        adj_inflo_avg = np.mean(inflo_scores[self.cut:new_cut])
        self.cut = new_cut
        return bool(adj_inflo_avg >= self.gen_threshold)

    def _initialize_function(self, inflo_scores, density_scores):
        self.n_samples = len(inflo_scores)

        if not self.n_samples == len(density_scores):
            raise InvalidScoresError("[Error] Mismatched size of inflo and density arrays")
        for arr in [density_scores, inflo_scores]:
            if np.isnan(arr).any():
                raise InvalidScoresError("[Error] NaN values contained in INFLO/Density Scores.")
            if np.array(arr <= 0).any():
                raise InvalidScoresError("[Error] Negative densities/INFLO scores not permitted.")
        if not np.array(np.diff(density_scores) >= 0).all():
            raise InvalidScoresError("[Error] Density scores must be ordered ascending.")

    def _build_threshold(self, inflo_scores):
        self.gen_threshold = np.mean(inflo_scores) + np.var(inflo_scores)
        if self.gen_threshold > max(inflo_scores):
            raise NoOutliersError("[Error] All points would be labeled inliers. Threshold {}, Max INFLO {}"
                            .format(self.gen_threshold, max(inflo_scores)))


def fit_predict(data):
    """Return each row's outlier stratum (1 = most inlying), in the original row order."""
    densities = InfluenceSpace(n_neighbors=round(len(data) * .05)).run(data)
    sorted_labels = Model().run(densities[:, 0], densities[:, 1])
    labels = np.empty_like(sorted_labels)
    labels[densities[:, 2].astype(int)] = sorted_labels
    return labels
