from sklearn.neighbors import NearestNeighbors

from ross.exceptions import DuplicatePointsError


def k_nearest(data, n_neighbors, metric='euclidean', n_jobs=None):
    """Return (distances, indices) of each row's k nearest other rows, both
    (N, k) and sorted ascending by distance."""
    index = NearestNeighbors(
        n_neighbors=n_neighbors, metric=metric, n_jobs=n_jobs).fit(data)
    distances, indices = index.kneighbors()
    if (distances[:, -1] == 0).any():
        raise DuplicatePointsError(
            "A k-distance is zero: some points have at least "
            f"{n_neighbors} exact duplicates. Deduplicate the data or "
            "increase the neighborhood size.")
    return distances, indices
