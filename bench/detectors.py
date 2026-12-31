import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

from ross import ROSS

OCSVM_MAX_SAMPLES = 20_000


def ross_scores(data, n_neighbors=0.05, seed=0):
    """Return (scores, fitted ROSS); the density score orders points
    exactly as the strata do."""
    fitted = ROSS(n_neighbors=n_neighbors).fit(data)
    return fitted.density_score_, fitted


def lof_scores(data, seed=0):
    lof = LocalOutlierFactor(n_neighbors=20).fit(data)
    return -lof.negative_outlier_factor_, None


def iforest_scores(data, seed=0):
    forest = IsolationForest(random_state=seed).fit(data)
    return -forest.score_samples(data), None


def ocsvm_scores(data, seed=0):
    if len(data) > OCSVM_MAX_SAMPLES:
        raise RuntimeError(f'skipped above {OCSVM_MAX_SAMPLES} samples')
    svm = OneClassSVM(nu=0.1, gamma='scale').fit(data)
    return -svm.decision_function(data), None


def elliptic_scores(data, seed=0):
    envelope = EllipticEnvelope(random_state=seed).fit(data)
    return -envelope.score_samples(data), None


def knn_distance_scores(data, seed=0, n_neighbors=5):
    distances, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(
        data).kneighbors()
    return distances[:, -1], None


BASELINES = {
    'lof': lof_scores,
    'iforest': iforest_scores,
    'ocsvm': ocsvm_scores,
    'elliptic': elliptic_scores,
    'knn_dist': knn_distance_scores,
}


def ablation_scores(fitted):
    """Return the E4 score variants built from one fitted ROSS model."""
    knn_sum = fitted.density_score_ - fitted.inflo_
    return {
        'inflo_plus_knn': fitted.density_score_,
        'inflo_only': fitted.inflo_,
        'knn_only': knn_sum,
        'inflo_plus_scaled_knn': fitted.inflo_ + knn_sum / np.median(knn_sum),
        'rank_sum': (np.argsort(np.argsort(fitted.inflo_))
                     + np.argsort(np.argsort(knn_sum))).astype(float),
    }
