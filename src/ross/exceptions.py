class RossError(Exception):
    """Base class for every error raised by ross."""


class InputTypeError(RossError, TypeError):
    """Input data or a parameter has the wrong type."""


class InvalidInputError(RossError, ValueError):
    """Input data has an invalid shape or contains NaN values."""


class NeighborhoodSizeError(RossError, ValueError):
    """The neighborhood size k is outside 1 <= k < N."""


class DuplicatePointsError(InvalidInputError):
    """Exact duplicates make a k-distance zero, so density is undefined."""


class InvalidScoresError(RossError, ValueError):
    """INFLO or density scores are mismatched, NaN, non-positive or
    unsorted."""


class NoOutliersError(RossError, ValueError):
    """The INFLO threshold exceeds every score, so no stratum is outlying."""
