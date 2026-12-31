import numpy as np


def _planted_outliers(rng, n_outliers, centers, scales, low, high,
                      margin=4.0):
    outliers = []
    while len(outliers) < n_outliers:
        candidate = rng.uniform(low, high, size=len(centers[0]))
        distances = np.linalg.norm(
            np.asarray(centers) - candidate, axis=1)
        if np.all(distances > margin * np.asarray(scales)):
            outliers.append(candidate)
    return np.array(outliers)


def varying_density(seed=0):
    """Dense and sparse Gaussian clusters plus planted outliers.
    Returns (X, is_outlier)."""
    rng = np.random.default_rng(seed)
    centers, scales = [(0.0, 0.0), (6.0, 6.0)], [0.3, 1.0]
    dense = rng.normal(centers[0], scales[0], size=(250, 2))
    sparse = rng.normal(centers[1], scales[1], size=(130, 2))
    outliers = _planted_outliers(rng, 20, centers, scales, -6.0, 12.0)
    return _assemble(rng, [dense, sparse], outliers)


def connected_clusters(seed=0):
    """Two touching Gaussian clusters plus planted outliers.
    Returns (X, is_outlier)."""
    rng = np.random.default_rng(seed)
    centers, scales = [(0.0, 0.0), (2.5, 0.0)], [0.7, 0.7]
    left = rng.normal(centers[0], scales[0], size=(190, 2))
    right = rng.normal(centers[1], scales[1], size=(190, 2))
    outliers = _planted_outliers(rng, 20, centers, scales, -8.0, 10.0)
    return _assemble(rng, [left, right], outliers)


def _assemble(rng, inlier_blocks, outliers):
    data = np.vstack(inlier_blocks + [outliers])
    n_inliers = len(data) - len(outliers)
    is_outlier = np.r_[np.zeros(n_inliers, bool), np.ones(len(outliers), bool)]
    order = rng.permutation(len(data))
    return data[order], is_outlier[order]


DATASETS = {
    'varying_density': varying_density,
    'connected_clusters': connected_clusters,
}
