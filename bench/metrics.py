import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def score_metrics(labels, scores):
    """Return AP, ROC-AUC and precision@n (n = true outlier count) for
    scores where higher is more outlying."""
    n_outliers = int(labels.sum())
    top = np.argsort(-scores, kind='stable')[:n_outliers]
    return {
        'ap': average_precision_score(labels, scores),
        'roc_auc': roc_auc_score(labels, scores),
        'p_at_n': labels[top].mean(),
    }


def strata_metrics(labels, strata):
    """Return the true outlier share and the shares ROSS places in its top
    stratum and top two strata."""
    top_two = strata >= max(strata.max() - 1, 2)
    return {
        'true_frac': labels.mean(),
        'top_frac': (strata == strata.max()).mean(),
        'est_frac': top_two.mean(),
        'n_strata': int(strata.max()),
    }
