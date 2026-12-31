import numpy as np
from scipy import sparse


def influence_space(indices):
    """Return the (N, N) boolean sparse matrix whose row x marks
    IS(x) = kNN(x) | RNN(x)."""
    n_samples, n_neighbors = indices.shape
    knn = sparse.csr_array(
        (np.ones(indices.size, dtype=bool), indices.ravel(),
         np.arange(0, indices.size + 1, n_neighbors)),
        shape=(n_samples, n_samples))
    return (knn + knn.T).astype(bool)


def inflo_scores(distances, indices):
    """INFLO(x): mean density over IS(x) divided by den(x), where
    den = 1 / k-distance."""
    density = 1 / distances[:, -1]
    space = influence_space(indices)
    space_density_sum = space.astype(float) @ density
    return space_density_sum / (space.sum(axis=1) * density)


def density_scores(distances, inflo):
    """Density score: INFLO plus the sum of distances to the k nearest
    neighbors."""
    return inflo + distances.sum(axis=1)
