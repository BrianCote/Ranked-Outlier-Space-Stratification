from ross.estimator import ROSS


def fit_predict(data, n_neighbors=0.05):
    """Return each row's outlier stratum (1 = most inlying), in the
    original row order."""
    return ROSS(n_neighbors=n_neighbors).fit_predict(data)
