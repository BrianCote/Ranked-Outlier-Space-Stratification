from sklearn.neighbors import NearestNeighbors


def k_nearest(data, n_neighbors, metric='euclidean', n_jobs=None):
    """Return (distances, indices) of each row's k nearest other rows, both
    (N, k) and sorted ascending by distance."""
    index = NearestNeighbors(
        n_neighbors=n_neighbors, metric=metric, n_jobs=n_jobs).fit(data)
    return index.kneighbors()
