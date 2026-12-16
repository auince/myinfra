"""Read-only council outcome counters. No candidate, judge or profiler is executed."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from .memory import is_fast_rejected
from .recovery import supplemental_first
from .utilization import _SECOND, _events, _read
from .verifier import inspect_baseline

_PHASES = ("prior", "candidate", "rollback")
_TRIAL_STATUSES = ("PASS", "REJECT")
_FAILURE = ["request_conservation"]


def _seconds(ns):
    return round(ns / _SECOND, 6)


def _directory(path):
    return path.is_dir() and not path.is_symlink()


def _fast_marker(row):
    # Runner outcomes carry the flag directly. Ledger nodes carry a review instead.
    return row.get("status") == "REJECT" and (
        row.get("fast_rejected") is True
        or (isinstance(row.get("review"), dict) and is_fast_rejected(row))
    )


def _fast_in_summary(summary):
    nodes = summary.get("nodes") if isinstance(summary, dict) else None
    if not isinstance(nodes, list):
        return set()
    return {
        n["node_id"]
        for n in nodes
        if isinstance(n, dict) and isinstance(n.get("node_id"), str) and _fast_marker(n)
    }


def _fast_outcome(root, key):
    work = root / key[:-2].upper()
    row = _read(work / "outcome.json") if _directory(work) else None
    return isinstance(row, dict) and row.get("label", key) == key and _fast_marker(row)


def _phases(work, sites, issues):
    """Only attribute a failure when all three records can be read on one site."""
    entries = [r.get("ids") for _, r in _events(work, issues) if r["event"] == "verifier.start"]
    suffix = work.name + "R1"
    if len(entries) != 1 or not isinstance(entries[0], list):
        return None
    ids = entries[0]
    if (
        len(ids) != 3
        or ids[1:] != ["UC" + suffix, "UR" + suffix]
        or not isinstance(ids[0], str)
        or not (
            re.fullmatch(r"UB[A-Z][0-9]{1,8}", ids[0])
            or ids[0] == "UX" + suffix
            or supplemental_first(ids[0], suffix.lower())
            or (re.fullmatch(rf"UR{work.parent.name}[0-9]{{5}}R1", ids[0]) and ids[0] != ids[2])
        )
    ):
        return None
    matches = [
        site
        for site in sites
        if _directory(site / "scratch") and _directory(site / "scratch" / ids[2])
    ]
    if len(matches) != 1:
        return None
    failures = []
    for phase, task in zip(_PHASES, ids, strict=True):
        check = inspect_baseline(matches[0], task)
        if check["status"] == "INVALID" and check["reasons"] == _FAILURE:
            failures.append(phase)
        elif check["status"] != "READY":
            return None
    return failures or None


def _diagnose(root, invalid, sites, issues):
    stages, combinations = Counter(), Counter()
    affected = failed = timeout = 0
    for node in invalid:
        work = root / node[:-2].upper()
        data = _read(work / "outcome.json") if _directory(work) else None
        if not isinstance(data, dict) or data.get("status") != "INVALID":
            issues["unavailable_invalid_outcome"] += 1
            continue
        reasons = data.get("reasons")
        failed += reasons == ["provider_request_failed"]
        timeout += reasons == ["api_capacity_timeout"]
        if reasons == _FAILURE:
            affected += 1
            if sites:
                phases = _phases(work, sites, issues)
                if phases:
                    stages.update(phases)
                    combinations["+".join(phases)] += 1
                else:
                    issues["incomplete_phase_evidence"] += 1
    return (
        failed,
        timeout,
        {
            "affected": affected,
            "attributed": sum(combinations.values()),
            "phases": {name: stages[name] for name in _PHASES},
            "combinations": dict(combinations),
        },
    )


def _budget(root, summary, reserved, valid, jobs, start, issues, first):
    director = root / f"director{first}"
    snap = _read(director / "snapshot.json") if _directory(director) else None
    plan = summary.get("scheduling") if isinstance(summary, dict) else None
    limits = {
        n
        for n in (
            snap.get("remaining") if isinstance(snap, dict) else None,
            plan.get("budget") if isinstance(plan, dict) else None,
        )
        if type(n) is int and 1 <= n <= 10000
    }
    result = {
        "limit": None,
        "reserved": len(reserved),
        "exhausted": None,
        "elapsed_s": None,
        "valid_at_limit": None,
        "devices_completed_at_limit": None,
    }
    if len(limits) != 1 or len(reserved) > max(limits):
        issues["unknown_or_inconsistent_budget"] += 1
        return result
    limit = limits.pop()
    result.update(limit=limit, exhausted=len(reserved) == limit)
    if len(reserved) == limit:
        cut = max(reserved.values())
        result.update(
            elapsed_s=_seconds(cut - start),
            valid_at_limit=sum(t <= cut for t in valid),
            devices_completed_at_limit=sum(t <= cut for t in jobs.values()),
        )
    return result


def report(directory, *, sites=(), now_ns=None):
    data, _ = _collect(directory, sites=sites, now_ns=now_ns)
    return data


def _collect(directory, *, sites, now_ns):
    """Keep node identities private while sharing the same observation with round_report."""
    root = Path(directory)
    sites = tuple(map(Path, sites))
    if not re.fullmatch(r"[A-Z][0-9]{1,4}", root.name) or not all(
        _directory(p) for p in (root, *sites)
    ):
        raise ValueError("invalid council or site directory")
    now = time.time_ns() if now_ns is None else now_ns
    if type(now) is not int or now < 0:
        raise ValueError("invalid observation time")
    key = re.compile(rf"{root.name.lower()}[0-9]{{5}}r1")
    issues = Counter()
    rows = {
        k: {}
        for k in ("api.start", "api.end", "device.start", "device.end", "reserved", "node.finished")
    }
    summary = _read(root / "summary.json")
    marked = _fast_in_summary(summary)
    outcomes, fast = {}, set()
    start = end = None
    first = None
    director_failures = director_timeouts = 0
    for t, row in _events(root, issues):
        if t > now:
            continue
        if end is not None:
            issues["events_after_finish"] += 1
            continue
        start = min(t, start) if start is not None else t
        event = row["event"]
        if event == "director.request" and first is None:
            epoch = row.get("epoch")
            if type(epoch) is int and epoch > 0:
                first = epoch
        elif event == "director.finished":
            end = t
        elif event in ("supplement.skipped", "director.failed"):
            director_failures += row.get("reason") == "TransportError"
            director_timeouts += row.get("reason") == "CapacityTimeout"
        elif event in rows:
            api = event.startswith("api.")
            item = row.get("request" if api else "node")
            if not isinstance(item, str) or not (
                re.fullmatch(r"[A-Za-z0-9_.-]{1,64}(?:/[A-Za-z0-9_.-]{1,64})?", item)
                if api
                else key.fullmatch(item)
            ):
                issues["invalid_identifier"] += 1
                continue
            if item in rows[event]:
                issues["duplicate_event"] += 1
                continue
            if event == "node.finished":
                status = row.get("status")
                if status not in (*_TRIAL_STATUSES, "INVALID", "BUILD_REJECT"):
                    issues["unknown_status"] += 1
                    continue
                outcomes[item] = status
                if status == "REJECT" and (
                    item in marked or _fast_marker(row) or _fast_outcome(root, item)
                ):
                    fast.add(item)
            rows[event][item] = t
    if start is None:
        raise ValueError("missing council events")
    sealed = end is not None
    end = end if sealed else now
    elapsed = end - start
    finished = rows["node.finished"]
    valid = [finished[k] for k, v in outcomes.items() if v in _TRIAL_STATUSES and k not in fast]
    invalid = {k for k, v in outcomes.items() if v == "INVALID"}
    failed, timeout, diagnosis = _diagnose(root, invalid, sites, issues)
    calls, done = rows["api.start"], rows["api.end"]
    active = len(calls.keys() - done.keys())
    idle = None
    if any(k not in calls or not calls[k] <= t <= end for k, t in done.items()) or (
        sealed and active
    ):
        issues["incomplete_api_intervals"] += 1
    elif done and not active:
        idle = _seconds(end - max(done.values()))
    starts = rows["device.start"]
    jobs = {k: t for k, t in rows["device.end"].items() if k in starts and starts[k] <= t <= end}
    if len(jobs) != len(rows["device.end"]) or (sealed and starts.keys() != jobs.keys()):
        issues["incomplete_device_intervals"] += 1
    resolved = {k for k, t in jobs.items() if t <= finished.get(k, -1)}
    bad = len(invalid & resolved)
    if sealed and len(resolved) != len(jobs):
        issues["unfinished_outcomes"] += len(jobs) - len(resolved)
    counts = Counter(outcomes.values())
    data = {
        "state": "finished" if sealed else "unsealed",
        "elapsed_s": _seconds(elapsed),
        "nodes": {
            "completed": len(outcomes),
            "valid": len(valid),
            "passed": counts["PASS"],
            "rejected": counts["REJECT"] - len(fast),
            "fast_rejected": len(fast),
            "build_rejected": counts["BUILD_REJECT"],
            "invalid": len(invalid),
            "valid_per_hour": round(len(valid) * 3600 * _SECOND / elapsed, 4) if elapsed else None,
        },
        "devices": {
            "completed": len(jobs),
            "resolved": len(resolved),
            "invalid": bad,
            "invalid_pct": round(100 * bad / len(resolved), 4) if resolved else None,
        },
        "api": {
            "requests": len(calls),
            "in_flight": active,
            "tail_idle_s": idle,
            "provider_failed": failed + director_failures,
            "capacity_timeout": timeout + director_timeouts,
        },
        "request_conservation": diagnosis,
        "budget": _budget(root, summary, rows["reserved"], valid, jobs, start, issues, first or 1),
        "issues": dict(issues),
    }
    return data, fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--site", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.directory, sites=args.site), sort_keys=True, allow_nan=False))
    except (ValueError, OSError):
        parser.error("council evidence unavailable")


if __name__ == "__main__":
    main()
