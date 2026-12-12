"""CPU-safe measurement primitives and Gate 1. No engine imports or final verdicts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
import os
import signal
from statistics import mean, median
import subprocess
import time

from agent_framework.schemas import canonical_digest
from .gate0 import GateReport, check_run


MAX_SPREAD = Fraction(1, 10)
MIN_SPEEDUP = Fraction(102, 100)


def _number(value, *, positive=True):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("finite number required")
    if value < 0 or (positive and not value):
        raise ValueError("invalid sign or zero")
    # Preserve decimal JSON boundaries, including 0.95 / 1 / 1.05 and 1.02.
    return Fraction(str(value))


def measure_windows(step, *, window_count: int, steps_per_window: int,
                    clock=time.monotonic, synchronize=lambda: None) -> list[float]:
    """Return elapsed seconds per window. The callback acknowledges each completed step ID."""
    if (type(window_count) is not int or window_count < 2
            or type(steps_per_window) is not int or steps_per_window < 1):
        raise ValueError("expected multiple nonempty windows")
    synchronize()
    stamps = [clock()]
    for window in range(window_count):
        for offset in range(steps_per_window):
            index = window * steps_per_window + offset
            completed = step(index)
            if type(completed) is not int or completed != index:
                raise ValueError(f"step {index} was not completed")
        synchronize()
        stamps.append(clock())
    # Do the arithmetic after the last synchronized boundary.
    times = [_number(t, positive=False) for t in stamps]
    elapsed = [float(b - a) for a, b in zip(times, times[1:])]
    if min(elapsed) <= 0:
        raise ValueError("non-increasing window clock")
    return elapsed


def _spread(samples):
    return (max(samples) - min(samples)) / median(samples)


@dataclass(frozen=True)
class WindowStats:
    average: Fraction
    within: tuple[Fraction, ...]
    between: Fraction

    @property
    def spread(self):
        return max(self.between, *self.within)


def window_stats(windows: list, *, window_count: int, samples_per_window: int = 1) -> WindowStats:
    """Accept scalar windows or repeated primary-metric observations within each window."""
    if (type(window_count) is not int or window_count < 2
            or type(samples_per_window) is not int or samples_per_window < 1
            or not isinstance(windows, list) or len(windows) != window_count):
        raise ValueError("window count mismatch")
    means, spreads = [], []
    for window in windows:
        samples = window if isinstance(window, list) else [window]
        if len(samples) != samples_per_window:
            raise ValueError("window sample count mismatch")
        values = [_number(value) for value in samples]
        means.append(mean(values))
        spreads.append(_spread(values))
    stats = WindowStats(mean(means), tuple(spreads), _spread(means))
    if not math.isfinite(float(stats.spread * 100)):
        raise ValueError("unrepresentable spread")
    return stats


@dataclass
class Measurement:
    gate: GateReport
    stats: WindowStats | None
    windows: list | None = None
    pid: int | None = None

    def summary(self):
        stats = self.stats
        return {
            **asdict(self.gate), "pid": self.pid,
            "windows": self.windows,
            "mean": float(stats.average) if stats else None,
            "window_spread_pct": float(stats.spread * 100) if stats else None,
            "within_pct": [float(x * 100) for x in stats.within] if stats else [],
            "between_pct": float(stats.between * 100) if stats else None,
        }


def assess(plan: dict, run: dict) -> Measurement:
    """Apply the same checks to the two controls and the candidate, or to a single B0 run."""
    try:
        canonical_digest(run)  # Reject NaN / infinity anywhere, including nested observations.
    except (ValueError, RecursionError, OverflowError):
        return Measurement(GateReport(invalid=["invalid_json"]), None)
    gate = check_run(plan, run)
    inference = plan.get("kind") == "inference"
    section = run.get("inference" if inference else "training")
    if isinstance(section, dict):
        duration = "window_s" if inference else "wall_s"
        if duration in section:
            gate.check(duration, section[duration], lambda x: type(x) in (int, float) and x > 0)
        if inference:
            gate.check("slo_passed", section.get("slo_passed"), lambda x: x is True)
            offered = section.get("offered_requests")
            if (section.get("successful_requests") == 0
                    or (offered is not None and section.get("zero_token_requests") == offered)):
                gate.invalid.append("no_useful_output")
    elif section is not None:
        gate.invalid.append("invalid_metrics")
    try:
        stats = window_stats(run.get("windows"), window_count=plan.get("window_count"),
                             samples_per_window=plan.get("samples_per_window", 1))
    except (ValueError, OverflowError):
        gate.invalid.append("invalid_windows")
        return Measurement(gate, None)
    if stats.spread > MAX_SPREAD:
        gate.invalid.append("window_spread")
    return Measurement(gate, stats, deepcopy(run["windows"]))


def _decision(plan, runs, *, frozen=None, error=None):
    final = frozen is None
    result = {
        "mode": "bcb" if final else "time", "verdict": "INVALID", "speedup": None,
        "threshold": None, "baseline_drift": None, "baseline_spread": None,
        "runs": {role: run.summary() for role, run in runs.items()},
    }
    if error:
        return dict(result, verdict="ERROR", reason=error)
    if any(run.gate.invalid for run in runs.values()):
        return dict(result, reason="invalid_run")
    if any(run.gate.missing for run in runs.values()):
        return dict(result, verdict="blocked", reason="missing_evidence")
    higher = plan.get("higher_is_better")
    if type(higher) is not bool:
        return dict(result, verdict="blocked", reason="metric_direction")
    try:
        if final:
            first, last = runs["baseline"].stats, runs["rebaseline"].stats
            controls = [first.average, last.average]
            base, drift = mean(controls), _spread(controls)
            result["baseline_drift"] = float(drift)
            if plan.get("max_baseline_drift") is None:
                return dict(result, verdict="blocked", reason="missing_drift_limit")
            if drift > _number(plan["max_baseline_drift"], positive=False):
                return dict(result, reason="baseline_drift")
            spread = max(first.spread, last.spread, drift)
        else:
            base = _number(frozen[0])
            spread = _number(frozen[1], positive=False)
            if spread > MAX_SPREAD:
                return dict(result, reason="frozen_spread")
        candidate = runs["candidate"].stats.average
        threshold = max(MIN_SPEEDUP, 1 + 2 * spread)
        speedup = candidate / base if higher else base / candidate
        result.update(threshold=float(threshold), baseline_spread=float(spread),
                      baseline_mean=float(base))
        if not math.isfinite(float(speedup)) or not float(speedup):
            raise ValueError("unrepresentable ratio")
    except (OverflowError, ValueError):
        return dict(result, reason="invalid_comparison")
    if speedup <= threshold:
        return dict(result, verdict="no_benefit")
    return dict(result, verdict="benefit", speedup=float(speedup))


def development_time(plan: dict, candidate: dict, *, baseline_mean, baseline_spread) -> dict:
    """Screen against the pre-recorded mean and fractional spread of a valid control."""
    return _decision(plan, {"candidate": assess(plan, candidate)},
                     frozen=(baseline_mean, baseline_spread))


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _child(argv, timeout_s, cwd, env):
    """One trusted harness command, one JSON document. Never invoke a shell."""
    if not isinstance(argv, (tuple, list)) or not argv or not all(isinstance(s, str) for s in argv):
        raise ValueError("expected a nonempty argument list")
    with subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as process:
        try:
            payload, _ = process.communicate(timeout=timeout_s)
        finally:
            # Also remove workers left by a failed launcher or holding the pipe open.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        if process.returncode != 0:
            raise ValueError(f"exit {process.returncode}")
        return process.pid, json.loads(payload, object_pairs_hook=_unique_object)


def run_bcb(plan: dict, baseline: list[str], candidate: list[str], *,
            timeout_s: float, cwd=None, env: dict | None = None) -> dict:
    """Launch B → C → B sequentially. Only the external harness supplies commands and env."""
    runs = {}
    for role, argv in (("baseline", baseline), ("candidate", candidate), ("rebaseline", baseline)):
        try:
            _number(timeout_s)
            pid, raw = _child(argv, timeout_s, cwd, {} if env is None else env)
            runs[role] = assess(plan, raw)
        except (OSError, ValueError, OverflowError, RecursionError,
                subprocess.TimeoutExpired) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            return _decision(plan, runs, error=f"{role}: {reason}")
        runs[role].pid = pid
        if not runs[role].gate.passed:
            break
    return _decision(plan, runs)


def benchmark_fragment(decision: dict | Measurement, telemetry: dict | None = None) -> dict:
    """Export a v2 patch. Only the external harness can set final_mode and PASS."""
    if isinstance(decision, Measurement):
        verdict = "pending"
        if decision.gate.invalid:
            verdict = "INVALID"
        elif decision.gate.missing:
            verdict = "blocked"
        decision = {"mode": "single", "verdict": verdict, "speedup": None,
                    "runs": {"single": decision.summary()}}
    runs = decision["runs"]
    hits = [f"{role}.{hit}" for role, summary in runs.items() for hit in summary["invalid"]]
    spreads = [r["window_spread_pct"] for r in runs.values() if r["window_spread_pct"] is not None]
    verdict = decision["verdict"]
    if verdict == "INVALID" and not hits:
        hits.append(decision["reason"])
    status = {"ERROR": "failed_retryable", "INVALID": "invalid", "blocked": "blocked"}.get(
        verdict, "pending")
    telemetry = telemetry or {}
    return {
        "status": status,
        "judge": {
            "verdict": "pending" if verdict in ("benefit", "blocked") else verdict,
            "tier_measured": None, "final_mode": False,
            "window_spread_pct": max(spreads, default=None),
            "invalid_run_signatures_hit": hits,
        },
        "memory_by_gpu_mib": telemetry.get("memory_by_gpu_mib", {}),
        "resource_usage": {"timing": decision, **telemetry.get("resource_usage", {})},
    }
