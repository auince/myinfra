"""Anonymous per-council observations. Never promote a trial or write to memory.

A valid job has a unique closed device interval followed by an independently
reviewed PASS or REJECT. Fast rejects consume a device job without a replay.
The job denominator includes incomplete executions. The node denominator also
includes planning and build failures. Throughput gain is a fraction of one
winner's own paired baseline, never a sum across branches or across rounds.
"""

import csv
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from . import coverage, dimension_report, phases, quality, recall, utilization
from .coordinator import _outcome
from .dispatch import Site
from .memory import is_fast_rejected
from .planner import _REASONS
from .startup import _collisions
from .utilization import _events, _read

_ERRORS = dimension_report._ASSESS_ERRORS + (csv.Error,)
_FAILURES = _REASONS | {
    "request_conservation",
    "provider_request_failed",
    "api_capacity_timeout",
    "operator_stop",
}


def _pct(a, b):
    return round(100 * a / b, 4) if b else None


def _counts(root, now, devices):
    """Join by job identity. An ending without a start still consumes an attempt."""
    state, jobs, end = phases._jobs(root, now, Counter())
    blocked = _collisions(jobs)
    counts = defaultdict(Counter)
    outcomes, nodes = defaultdict(list), set()
    pattern = re.compile(rf"{root.name.lower()}[0-9]{{5}}r1")
    for t, row in _events(root, Counter()):
        if t > end:
            continue
        kind, key = row["event"], row.get("node")
        if kind == "director.finished":
            break
        if not isinstance(key, str) or not pattern.fullmatch(key):
            continue
        if kind in ("device.start", "device.end"):
            counts[key][kind] += 1
        elif kind == "node.finished":
            outcomes[key].append((t, row.get("status")))
        elif kind != "reserved":
            continue
        nodes.add(key)
    total = sum(max(v.values()) for v in counts.values())
    resolved = {}
    for _, stop, dev, key in jobs:
        if (
            stop is None
            or dev not in devices
            or key in blocked
            or counts[key] != {"device.start": 1, "device.end": 1}
            or len(outcomes[key]) != 1
        ):
            continue
        stamp, status = outcomes[key][0]
        if stop <= stamp and status in ("PASS", "REJECT", "INVALID"):
            resolved[key] = status
    return state, total, len(nodes), resolved, outcomes


def _failures(root, outcomes):
    """One count per affected node and allowlisted code. Never expose model prose."""
    reasons = {"INVALID": Counter(), "BUILD_REJECT": Counter()}
    for key, entries in outcomes.items():
        if len(entries) != 1 or entries[0][1] not in ("INVALID", "BUILD_REJECT"):
            continue
        status = entries[0][1]
        work = root / key[:-2].upper()
        row = _read(work / "outcome.json") if not work.is_symlink() else None
        codes = set()
        if (
            isinstance(row, dict)
            and row.get("status") == status
            and row.get("label", key) == key
            and isinstance(row.get("reasons"), list)
        ):
            codes = {s for s in row["reasons"] if isinstance(s, str) and s in _FAILURES}
        reasons[status].update(codes or ["unclassified"])
    return {k: dict(v) for k, v in reasons.items()}


def _gain(root, sites, valid, fast):
    """Only the independent, frozen council replay can supply a gain."""
    data, patches = recall.read_council(root, sites, coverage._index(root, sites))
    measured = {}
    skipped = set()
    for n in data["nodes"]:
        if is_fast_rejected(n):
            skipped.add(n["node_id"])
        elif n["status"] in ("PASS", "REJECT"):
            measured[n["node_id"]] = n["status"]
    if (
        data["run_id"] != root.name
        or skipped != fast
        or measured != valid
        or patches.keys() != valid.keys()
    ):
        raise ValueError("inconsistent job records")
    winners = []
    for n in data["nodes"]:
        if n["status"] != "PASS":
            continue
        m = n["metrics"]
        _outcome(n["node_id"], "PASS", m, n["reasons"], n["review"])
        if (
            n["history"]
            or not m["speedup"] > m["threshold"] >= 1
            or m["speedup"] != m["candidate_tps"] / m["baseline_tps"]
        ):
            raise ValueError("inconsistent independent result")
        winners.append(m)
    best = max(winners, key=lambda m: m["speedup"])
    return {
        "verified_gain": round(best["speedup"] - 1, 12),
        "candidate_tps": best["candidate_tps"],
        "baseline_tps": best["baseline_tps"],
    }


def _hardware(activity, indices):
    """Equal weight per selected device. Leave fleet mean blank if one is missing."""
    hw = activity.get("hardware", {})
    rows = [hw.get("devices", {}).get(i) for i in indices]
    observed = [row["mean_pct"] for row in rows if row]
    return {
        "mean_pct": round(mean(observed), 4) if len(observed) == len(rows) else None,
        "missing": len(rows) - len(observed),
        "malformed": hw.get("malformed", 0),
        "sites": rows,
    }


def report(directory: Path, sites: list[Site], *, samples=None, now_ns=None, indices=None):
    """Report one round. CSV indices correspond to the caller's ordered sites."""
    root = Path(directory).absolute()
    now = time.time_ns() if now_ns is None else now_ns
    devices = [s.device for s in sites]
    slots = tuple(range(len(sites))) if indices is None else tuple(indices)
    if (
        not sites
        or len(set(devices)) != len(sites)
        or len(slots) != len(sites)
        or any(type(i) is not int or i < 0 for i in slots)
        or len(set(slots)) != len(slots)
    ):
        raise ValueError("invalid site mapping")
    quality_data, fast = quality._collect(root, sites=[s.root for s in sites], now_ns=now)
    nodes, api = quality_data["nodes"], quality_data["api"]
    state, jobs, assigned, resolved, outcomes = _counts(root, now, set(devices))
    measured = {k: v for k, v in resolved.items() if v != "INVALID" and k not in fast}
    fast_jobs = fast.intersection(resolved)
    issues = {"quality": quality_data["issues"]}
    elapsed = quality_data["elapsed_s"]
    valid = len(measured)
    if valid != nodes["valid"]:
        issues["unbound_outcomes"] = abs(valid - nodes["valid"])
    registry = _read(root / "sites.json")
    try:
        mapping = dict(zip(devices, slots, strict=True))
        ordered = [mapping[r["device"]] for r in registry]
        if set(ordered) != set(slots) or len(ordered) != len(slots):
            raise ValueError("different sites")
    except (KeyError, TypeError, ValueError):
        ordered = None
        issues["site_mapping_unavailable"] = 1
    try:
        activity = utilization.report(root, now_ns=now, samples=samples)
    except _ERRORS:
        issues["samples_unavailable"] = 1
        samples = None
        activity = utilization.report(root, now_ns=now)
    try:
        timing = phases.report(root, samples=samples, indices=ordered, now_ns=now)
    except _ERRORS:
        issues["phase_markers_unavailable"] = 1
        timing = {}
    # Some older readers have no observation cutoff. Do not mix later results
    # into an earlier snapshot or silently turn a live count into a final one.
    if activity["state"] != state or activity["elapsed_s"] != elapsed:
        issues["activity_window_changed"] = 1
        activity = {}
    usage = activity.get("api", {})
    gpu = _hardware(activity, slots)
    duration = timing.get("jobs", {}).get("duration_s", {})
    kpi = {
        "elapsed_s": elapsed,
        "valid": valid,
        "fast_rejected": len(fast_jobs),
        "valid_per_hour": round(3600 * valid / elapsed, 4) if elapsed else None,
        "valid_pct": _pct(valid, jobs),
        "node_valid_pct": _pct(valid, assigned),
        "verified_gain": None,
        "baseline_tps": None,
        "candidate_tps": None,
        "jobs": jobs,
        "unresolved_jobs": jobs - len(resolved),
        "mean_job_s": duration.get("mean"),
        "gpu_mean_pct": gpu["mean_pct"],
        "api_peak": usage.get("peak") if usage.get("timing") == "journal" else None,
        "api_during_jobs_pct": (usage.get("during_jobs") or {}).get("active_pct"),
    }
    gain = "unsealed" if state != "finished" else "no_pass"
    if state == "finished" and nodes["passed"]:
        gain = "unverified"
        try:
            if (
                ordered is None
                or valid != nodes["valid"]
                or nodes["passed"] != list(measured.values()).count("PASS")
            ):
                raise ValueError("unbound pass")
            kpi.update(_gain(root, sites, measured, fast_jobs))
            gain = "replayed"
        except _ERRORS:
            issues["gain_unverified"] = 1
    try:
        dims = dimension_report.report(root, sites)
        if dims["state"] != state or dims["jobs"]["closed"] != quality_data["devices"]["completed"]:
            raise ValueError("different observation windows")
    except _ERRORS:
        dims = {}
        issues["dimensions_unavailable"] = 1
    for key, section in (("activity", activity), ("phases", timing), ("dimensions", dims)):
        issues[key] = section.get("issues")
    return {
        "version": 1,
        "state": state,
        "provisional": state != "finished",
        "formal": False,
        "acceptance_eligible": False,
        "gain_status": gain,
        "kpi": kpi,
        "nodes": dict(assigned=assigned, **nodes),
        "devices": {
            "hardware": gpu,
            "duration_s": duration,
            "completed": quality_data["devices"]["completed"],
            "resolved": len(resolved),
            "invalid": sum(status == "INVALID" for status in resolved.values()),
        },
        "api": dict(**api, during_jobs=usage.get("during_jobs"), mean=usage.get("mean")),
        "failure": {
            "codes": _failures(root, outcomes),
            "invalid": nodes["invalid"],
            "build_rejected": nodes["build_rejected"],
            "provider_failed": api["provider_failed"],
            "capacity_timeout": api["capacity_timeout"],
            "request_conservation": quality_data["request_conservation"],
        },
        "dimensions": dims.get("dimensions"),
        "after_retest": dims.get("after_retest"),
        "assessment": dims.get("jobs"),
        "unmatched": dims.get("unmatched"),
        "phases": {k: timing[k] for k in ("candidate", "rollback", "verifier") if k in timing},
        "issues": {k: v for k, v in issues.items() if v},
    }
