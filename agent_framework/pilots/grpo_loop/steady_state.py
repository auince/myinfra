"""Rolling stability checks shared by benchmark drivers and receipt validation."""

import math
from statistics import fmean, pstdev


def _positive(values):
    return all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values)


def _stable(values, count, limit):
    window = values[-count:]
    return (len(window) == count and _positive(window)
            and pstdev(window) <= limit * fmean(window))


def steady_training(step_times, gradients, count):
    """The inputs exclude warmup. An unusable step breaks the consecutive window."""
    return (len(gradients) == len(step_times) and _positive(gradients[-count:])
            and _stable(step_times, count, 0.12))


def steady_decode(tpot_ms, tokens_per_s, count):
    return (_stable(tpot_ms, count, 0.10) and _stable(tokens_per_s, count, 0.10))
