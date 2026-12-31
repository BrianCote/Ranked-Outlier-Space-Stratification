import numpy as np

from ross.exceptions import InvalidScoresError, NoOutliersError


def stratify(inflo, density_score):
    """Label points sorted ascending by density score with strata 1, 2, ...
    via head/tail breaks, stopping once a stratum's mean INFLO is outlying."""
    _check_scores(inflo, density_score)
    threshold = inflo_threshold(inflo)
    n_samples = len(inflo)
    strata = np.empty(n_samples, dtype=int)
    cut, layer = 0, 1
    while n_samples - cut > 1:
        tail_mean = np.mean(density_score[cut:])
        new_cut = int(np.searchsorted(density_score, tail_mean, side='right'))
        if new_cut == n_samples:
            break
        strata[cut:new_cut] = layer
        stratum_inflo = np.mean(inflo[cut:new_cut])
        cut, layer = new_cut, layer + 1
        if stratum_inflo >= threshold:
            break
    strata[cut:] = layer
    return strata


def inflo_threshold(inflo):
    """Return mean(INFLO) + var(INFLO); raise if no score reaches it."""
    threshold = np.mean(inflo) + np.var(inflo)
    if threshold > np.max(inflo):
        raise NoOutliersError(
            "All points would be labeled inliers: threshold "
            f"{threshold}, max INFLO {np.max(inflo)}.")
    return threshold


def _check_scores(inflo, density_score):
    if len(inflo) != len(density_score):
        raise InvalidScoresError(
            "INFLO and density score arrays differ in size.")
    for scores in (density_score, inflo):
        if np.isnan(scores).any():
            raise InvalidScoresError(
                "INFLO or density scores contain NaN values.")
        if (scores <= 0).any():
            raise InvalidScoresError(
                "INFLO and density scores must be positive.")
    if not (np.diff(density_score) >= 0).all():
        raise InvalidScoresError("Density scores must be sorted ascending.")
