"""Compare complete optimizer updates on the common prefix of paired trials."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TrajectoryDifference:
    control: float
    candidate: float


def compare_updates(reference: Sequence[float], candidate: Sequence[float], rollback: Sequence[float],
                    steps: int, *, higher_is_better: bool = False) -> TrajectoryDifference:
    """Measure largest aligned deviation. Rewards use absolute non-inferiority."""
    if steps < 1 or any(len(series) < steps for series in (reference, candidate, rollback)):
        raise ValueError("incomplete update trajectory")

    def relative(value, baseline):
        if value == baseline:
            return 0.
        return abs(value - baseline) / abs(baseline) if baseline else math.inf

    control = change = 0.
    for index in range(steps):
        x, y, z = reference[index], candidate[index], rollback[index]
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (x, y, z)):
            raise ValueError("invalid update evidence")
        if higher_is_better:
            control = max(control, abs(x - z))
            change = max(change, x - y, z - y)
        else:
            control = max(control, relative(z, x))
            change = max(change, relative(y, x), relative(y, z))
    return TrajectoryDifference(control, change)


def rate_after_warmup(cumulative: Sequence[float], durations: Sequence[float], steps: int) -> float:
    """Use the same update boundaries for the work counter and elapsed time."""
    if steps < 2 or len(cumulative) < steps or len(durations) < steps - 1:
        raise ValueError("incomplete steady measurement")
    elapsed = durations[:steps - 1]
    work = cumulative[:steps]
    if (not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (*elapsed, *work))
            or any(x > y for x, y in zip(work, work[1:])) or work[0] == work[-1]):
        raise ValueError("invalid steady measurement")
    return (work[-1] - work[0]) / sum(elapsed)
