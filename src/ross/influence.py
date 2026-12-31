import numpy as np
from scipy import sparse

from ross.exceptions import DuplicatePointsError


def influence_space(indices):
    """Return the (N, N) boolean sparse matrix whose row x marks
    IS(x) = kNN(x) | RNN(x)."""
    n_samples, n_neighbors = indices.shape
    knn = sparse.csr_array(
        (np.ones(indices.size, dtype=bool), indices.ravel(),
         np.arange(0, indices.size + 1, n_neighbors)),
        shape=(n_samples, n_samples))
    return (knn + knn.T).astype(bool)


def k_distances(distances):
    """Return each point's k-distance, flooring zeros from exact duplicates
    at the smallest positive k-distance."""
    k_dist = distances[:, -1]
    is_zero = k_dist == 0
    if is_zero.all():
        raise DuplicatePointsError(
            "Every k-distance is zero: each point has at least k exact "
            "duplicates. Deduplicate the data or increase the neighborhood "
            "size.")
    if is_zero.any():
        k_dist = np.where(is_zero, k_dist[~is_zero].min(), k_dist)
    return k_dist


def inflo_scores(distances, indices):
    """INFLO(x): mean density over IS(x) divided by den(x), where
    den = 1 / k-distance."""
    density = 1 / k_distances(distances)
    space = influence_space(indices)
    space_density_sum = space.astype(float) @ density
    return space_density_sum / (space.sum(axis=1) * density)


def density_scores(distances, inflo):
    """Density score: INFLO plus the sum of distances to the k nearest
    neighbors."""
    return inflo + distances.sum(axis=1)
