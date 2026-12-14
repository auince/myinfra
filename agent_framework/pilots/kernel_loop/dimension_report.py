"""Read-only diagnostics for closed council jobs. Never run, queue or promote a trial."""

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from .dispatch import Site
from .phases import _jobs
from .startup import _ERRORS, _check, _collisions, _directory, _locate, _Missing
from .verifier import _load, _read, _unique

_AXES = ("correctness", "throughput", "latency")
_COUNTS = {"PASS": "passed", "REJECT": "rejected", "INVALID": "invalid", "MISSING": "missing"}
_FROZEN = ("PASS", "REJECT", "INVALID", "UNKNOWN")


def _inputs(directory, sites):
    run = _directory(Path(directory))
    roots = {}
    for site in sites:
        path = _directory(Path(site.root if isinstance(site, Site) else site))
        if path in roots:
            raise ValueError("duplicate site")
        roots[path] = site.device if isinstance(site, Site) else None
    if not roots or not re.fullmatch("[A-Z][0-9]{1,4}", run.name):
        raise ValueError("invalid council directory or site list")
    return run, roots


def _registry(run):
    path = run / "sites.json"
    if not os.path.lexists(path):
        return None
    rows = _load(path)
    known = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError("invalid site registry")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("device"), str):
            raise TypeError("invalid site registry")
        device, baseline = row["device"], row.get("baseline")
        if device in known or (
            baseline is not None and not re.fullmatch("UB[A-Z][0-9]{1,8}", baseline)
        ):
            raise ValueError("invalid site binding")
        known[device] = baseline
    return known


def _control(site, task, device):
    rows = _read(site / (task + ".control")).decode().splitlines()
    marks = [p for p in map(str.split, rows) if len(p) > 1 and p[1] in ("acquired", "released")]
    _check(
        len(marks) == 2
        and len(marks[0]) == 4
        and marks[0][:3] == [device[:12], "acquired", "MiB"]
        and re.fullmatch("[0-9]+", marks[0][3])
        and marks[1] == [device[:12], "released"],
        "invalid_device_control",
    )


def _identity(work, label, begin, end, prior, device):
    """Read identity markers only. Never infer timing or completeness of a metric."""
    _check(work.is_dir() and not work.is_symlink(), "missing_work")
    key = label.upper()
    expected = {"candidate.start": "UC" + key, "rollback.start": "UR" + key}
    order = ("control.recovery.ready", *expected, "verifier.start")
    markers = {}
    for line in _read(work / "journal.jsonl").splitlines():
        row = json.loads(line, object_pairs_hook=_unique)
        name = row["event"]
        if name not in order:
            continue
        _check(name not in markers, "duplicate_marker")
        _check(
            type(row["ts_ns"]) is int
            and begin <= row["ts_ns"] <= end
            and type(row.get("turn", 1)) is int
            and row.get("turn", 1) == 1
            and row.get("node", label) == label,
            "unbound_marker",
        )
        if name in expected:
            _check(row.get("task") == expected[name], "unbound_task")
        markers[name] = row
    stamps = [markers[name]["ts_ns"] for name in order if name in markers]
    _check(stamps == sorted(stamps), "unbound_marker")
    # A candidate can fail after recovery, leaving its recovered baseline for the next job.
    if recovery := markers.get("control.recovery.ready"):
        _check(
            (prior.get(device) or "").startswith("UR")
            and recovery.get("prior") == prior[device]
            and recovery.get("task") == "UX" + key,
            "unbound_recovery",
        )
        prior[device] = "UX" + key
    _check("verifier.start" in markers, "missing_verifier")
    ids = markers["verifier.start"].get("ids")
    _check(
        isinstance(ids, list)
        and len(ids) == 3
        and ids[1:] == ["UC" + key, "UR" + key]
        and isinstance(ids[0], str),
        "unbound_ids",
    )
    before = prior.get(device)
    # run_one advances the rollback id even if this job's prior is unbound.
    # The next job must independently bind that rollback on its own site.
    prior[device] = ids[2]
    _check(
        ids[0] == before or (before is None and re.fullmatch("UB[A-Z][0-9]{1,8}", ids[0])),
        "unbound_prior",
    )
    return tuple(ids)


def _frozen(work, label):
    try:
        row = _load(work / "outcome.json")
    except _ERRORS:
        return "UNKNOWN"
    if not isinstance(row, dict):
        return "UNKNOWN"
    _check(row.get("label", label) == label, "unbound_outcome")
    status = row.get("status")
    return status if status in _FROZEN else "UNKNOWN"


def _trials(run, sites, summary):
    issues, unmatched = Counter(), Counter()
    state, jobs, _ = _jobs(run, time.time_ns(), issues)
    known = _registry(run)
    prior = dict(known or {})
    devices = {d for _, _, d, _ in jobs} | set(prior) | (set(sites.values()) - {None})
    prefixes = Counter(d[:12] for d in devices)
    blocked = _collisions(jobs)
    closed = sum(end is not None for _, end, _, _ in jobs)
    summary.update(
        state=state,
        issues=dict(issues),
        jobs={"closed": closed, "unfinished": len(jobs) - closed, "identified": 0, "unmatched": 0},
        unmatched=unmatched,
    )
    for begin, end, device, label in sorted(jobs, key=lambda j: j[0]):
        if end is None:
            continue
        try:
            _check(re.fullmatch(rf"{run.name.lower()}[0-9]{{5}}r1", label), "invalid_node")
            if label in blocked:
                raise _Missing(blocked[label])
            _check(known is None or device in known, "unknown_device")
            _check(len(device) >= 12 and prefixes[device[:12]] == 1, "ambiguous_device")
            work = run / label[:-2].upper()
            ids = _identity(work, label, begin, end, prior, device)
            # Both sites may reuse the observation name (and therefore the UB id).
            # Locate by UC/UR first, then bind the prior on that same site.
            roots = {_locate(sites, task) for task in ids[1:]}
            _check(len(roots) == 1, "unbound_site")
            site = roots.pop()
            _check(sites[site] in (None, device), "unbound_site")
            prior_sites = (site,) if ids[0].startswith("UB") else sites
            _check(_locate(prior_sites, ids[0]) == site, "unbound_site")
            for task in ids:
                _control(site, task, device)
            frozen = _frozen(work, label)
        except _Missing as exc:
            unmatched[str(exc)] += 1
        except _ERRORS:
            unmatched["identity_unavailable"] += 1
        else:
            summary["jobs"]["identified"] += 1
            yield (site, work, label, ids, device), frozen
    summary["jobs"]["unmatched"] = sum(unmatched.values())


def iter_trials(directory, sites):
    """Yield (site root, work dir, label, (b1, c, b2), device) for bound jobs only."""
    for trial, _ in _trials(*_inputs(directory, sites), {}):
        yield trial


def _assess(*args):
    from .dimensions import assess

    return assess(*args)


def _statuses(record):
    rows = record["dimensions"]
    if (
        set(rows) != set(_AXES)
        or record.get("formal", False) is not False
        or record.get("acceptance_eligible", False) is not False
    ):
        raise ValueError("invalid assessment")
    counts = {name: _COUNTS[rows[name]["status"]] for name in _AXES}
    missing = [k for k, v in counts.items() if v == "missing"]
    if not isinstance(record["retest"], list) or sorted(record["retest"]) != sorted(missing):
        raise ValueError("inconsistent retest")
    json.dumps(record, allow_nan=False)
    return counts


def _destination(path, run, sites):
    target = Path(path)
    target = target.parent.resolve(strict=True) / target.name
    if target.name in ("", "..") or any(target.is_relative_to(r) for r in (run, *sites)):
        raise ValueError("output overlaps history")
    target.mkdir(mode=0o700)
    return target


def _save(path, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "w") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True)


def report(directory, sites, *, output=None):
    """Count frozen outcomes separately from independent read-only dimension checks."""
    run, sites = _inputs(directory, sites)
    dest = _destination(output, run, sites) if output is not None else None
    summary = {
        "version": 1,
        "formal": False,
        "acceptance_eligible": False,
        "frozen": dict.fromkeys(_FROZEN, 0),
        "dimensions": {k: dict.fromkeys(("measured", *_COUNTS.values()), 0) for k in _AXES},
        "retest": dict.fromkeys(_AXES, 0),
    }
    assessed = 0
    for (site, work, label, ids, device), frozen in _trials(run, sites, summary):
        summary["frozen"][frozen] += 1
        try:
            record = _assess(site, label, *ids, device)
            counts = _statuses(record)
        except _ERRORS + (ArithmeticError, AttributeError, ImportError, IndexError):
            # A failed reader has no dimension result and cannot authorize a retest.
            issues = summary["issues"]
            issues["assessment_unavailable"] = issues.get("assessment_unavailable", 0) + 1
            continue
        if dest is not None:
            _save(dest / (work.name + ".json"), {"frozen": frozen, "assessment": record})
        assessed += 1
        for name, count in counts.items():
            row = summary["dimensions"][name]
            row[count] += 1
            row["measured"] += count in ("passed", "rejected")
            summary["retest"][name] += count == "missing"
    summary["jobs"]["assessed"] = assessed
    summary["unmatched"] = dict(summary["unmatched"])
    if dest is not None:
        _save(dest / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--site", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        data = report(args.directory, args.site, output=args.output)
    except _ERRORS:
        parser.error("dimension report unavailable")
    print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
