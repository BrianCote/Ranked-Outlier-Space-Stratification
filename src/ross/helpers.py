import numpy as np


def sort_by_position(data, field_idx):
    """Sort rows of data on column field_idx, appending each row's original index as a new last column."""
    ordered_keys = np.argsort(data[:, field_idx])
    ordered_strata_scores = np.concatenate([data[ordered_keys], ordered_keys[:, None]], axis=1)
    return ordered_strata_scores
