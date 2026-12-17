"""Evidence from a baseline, candidate, independent baseline measurement."""


def paired_floor(before, candidate, after, *, lower_is_better=False):
    """Smallest observed paired gain. Two controls are not a confidence interval."""
    if lower_is_better:
        return min(before, after) / candidate if candidate > 0 else 0.
    best = max(before, after)
    return candidate / best if best > 0 else 0.


def inconclusive(speedup, floor, threshold):
    """Do not award a midpoint win that disappears against the faster control."""
    return speedup >= threshold and floor < threshold
