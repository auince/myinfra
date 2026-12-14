"""Anonymous startup intervals for completed council jobs, using only site records.

Journal wall time selects closed jobs. All durations within an attempt use the
same host monotonic clock. Memory and utilization delays denote first observed
samples from the lease, not service readiness. No trial is run or rejudged.
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

from .phases import _jobs, _stats
from .verifier import _clock, _Invalid, _load, _read

_ROLES = {"candidate": "UC", "rollback": "UR"}
_POINTS = (
    "lease",
    "api",
    "spawn_import",
    "process_begin",
    "warm0",
    "measure0",
    "measure4_end",
    "process_end",
    "clean",
)
_SPANS = {
    f"{a}_to_{b}_s": (a, b)
    for a, b in (*pairwise(_POINTS), ("lease", "warm0"), ("lease", "measure0"), ("lease", "clean"))
}
_SIGNALS = ("first_over_500_mib_s", "first_nonzero_s")
_ERRORS = (_Invalid, OSError, ValueError, KeyError, TypeError, RuntimeError)


class _Missing(Exception):
    """Only static explanations may enter the public report."""


def _check(ok, reason):
    if not ok:
        raise _Missing(reason)


def _directory(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("invalid report directory")
    return path.resolve(strict=True)


def _locate(sites, task):
    matches = [
        site
        for site in sites
        if any(
            os.path.lexists(site / name)
            for name in ("scratch/" + task, task + ".control", task + ".mem")
        )
    ]
    _check(matches, "missing_task")
    _check(len(matches) == 1, "ambiguous_task")
    site = matches[0]
    folder = site / "scratch" / task
    _check(folder.resolve(strict=True) == folder and folder.is_dir(), "unsafe_task")
    return site


def _timeline(site, task, device):
    lines = _read(site / (task + ".control")).decode().splitlines()
    controls = [
        row for row in map(str.split, lines) if len(row) > 1 and row[1] in ("acquired", "released")
    ]
    _check(
        len(controls) == 2
        and len(controls[0]) == 4
        and controls[0][:3] == [device[:12], "acquired", "MiB"]
        and re.fullmatch("[0-9]+", controls[0][3])
        and int(controls[0][3]) < 500
        and controls[1] == [device[:12], "released"],
        "invalid_device_control",
    )
    folder = site / "scratch" / task
    ctx = _load(folder / "run-context.json")
    run = ctx["run_id"]
    _check(
        isinstance(run, str)
        and run.strip()
        and ctx["attempt_id"] == task
        and ctx["clock"] == "time.monotonic_ns"
        and ctx.get("unit", "ns") == "ns",
        "invalid_context",
    )

    def record(path, *, process=False):
        data = _load(path)
        _check(
            data["run_id"] == run
            and data.get("attempt_id", None if process else task) == task
            and data.get("clock", ctx["clock"]) == ctx["clock"],
            "unbound_record",
        )
        return data

    clean = _load(folder / "clean")
    _check(
        type(clean["code"]) is int
        and clean["code"] == 0
        and all(
            type(clean[k]) is int and 0 <= clean[k] < 500 for k in ("start", "post") if k in clean
        ),
        "unclean_exit",
    )
    lease = _read(folder / "lease").strip()
    _check(re.fullmatch(rb"[0-9]{1,19}", lease), "invalid_lease")
    loaded = list(folder.glob("loaded-*.json"))
    _check(len(loaded) == 2, "invalid_imports")
    records = (record(p, process=True) for p in loaded)
    imports = {r["role"]: r["time_ns"] for r in records}
    _check(imports.keys() == {"api", "spawn_import"}, "invalid_imports")
    points = {
        "lease": int(lease),
        **imports,
        "process_begin": record(folder / "process-begin.json", process=True)["before_ns"],
        "warm0": record(folder / "warm0.json")["start_ns"],
        "measure0": record(folder / "measure0.json")["start_ns"],
        "measure4_end": record(folder / "measure4.json")["end_ns"],
        "process_end": record(folder / "process-end.json", process=True)["after_ns"],
        "clean": clean["time_ns"],
    }
    _check(all(_clock(points[a]) < _clock(points[b]) for a, b in pairwise(_POINTS)), "clock_order")
    return run, points


def _samples(path, points):
    start = points["lease"]
    previous = start - 1
    observed = {}
    for line in _read(path).splitlines():
        stamp, memory, util = line.split()
        if not all(field.isdigit() for field in (stamp, memory, util)):
            raise ValueError("bad sample")
        t = _clock(int(stamp))
        if start <= t < points["clean"]:
            if previous >= t or int(util) > 100:
                raise ValueError("bad sample order or utilization")
            previous = t
            if int(memory) > 500:
                observed.setdefault(_SIGNALS[0], t - start)
            if int(util):
                observed.setdefault(_SIGNALS[1], t - start)
    if previous < start:
        raise ValueError("no samples")
    return observed


def _collisions(jobs):
    """Reject both sides of an overlapping job or repeated node."""
    keys = Counter(key for _, _, _, key in jobs)
    blocked = {k: "duplicate_node" for k, n in keys.items() if n > 1}
    previous = {}
    for start, end, device, key in sorted(jobs, key=lambda row: row[0]):
        if device in previous and previous[device][0] > start:
            latest, other = previous[device]
            blocked[other] = blocked[key] = "device_overlap"
            if latest > (end or 2**63):
                continue
        previous[device] = (end or 2**63, key)
    return blocked


def _summarize(rows, missing):
    values = {key: [] for key in (*_SPANS, *_SIGNALS)}
    absent = Counter()
    for path, points in rows:
        for key, (a, b) in _SPANS.items():
            values[key].append(points[b] - points[a])
        try:
            observed = _samples(path, points)
        except _ERRORS:
            absent["unavailable"] += 1
            continue
        for signal in _SIGNALS:
            if signal in observed:
                values[signal].append(observed[signal])
            else:
                absent[signal] += 1
    return {
        "recorded": len(rows),
        "missing": dict(missing),
        "samples_missing": dict(absent),
        **{k: _stats(v) for k, v in values.items()},
    }


def report(directory, *, sites, now_ns=None):
    """Keep each phase whole. Missing GPU samples do not discard valid process timings."""
    root = _directory(Path(directory))
    sites = tuple(_directory(Path(s)) for s in sites)
    now = time.time_ns() if now_ns is None else now_ns
    if not sites or len(set(sites)) != len(sites) or type(now) is not int or now < 0:
        raise ValueError("invalid site list or observation time")
    issues = Counter()
    state, jobs, _ = _jobs(root, now, issues)
    devices = {d for _, _, d, _ in jobs}
    listed = devices
    registered = root / "sites.json"
    if os.path.lexists(registered):
        try:
            listed = [s["device"] for s in _load(registered)]
            if not all(type(d) is str and d for d in listed) or len(set(listed)) != len(listed):
                raise ValueError
        except _ERRORS:
            raise ValueError("invalid site registry") from None
        devices.update(listed)
    prefixes = Counter(d[:12] for d in devices)
    blocked = _collisions(jobs)
    missing = {k: Counter() for k in _ROLES}
    collected = {k: [] for k in _ROLES}
    closed = paired = 0
    for _, end, device, key in jobs:
        if end is None:
            continue
        closed += 1
        pair = {}
        for role, prefix in _ROLES.items():
            try:
                _check(re.fullmatch(r"[a-z][0-9]{1,9}r[1-9][0-9]{0,3}", key), "invalid_node")
                if key in blocked:
                    raise _Missing(blocked[key])
                _check(device in listed, "unknown_device")
                _check(len(device) >= 12 and prefixes[device[:12]] == 1, "ambiguous_device")
                task = prefix + key.upper()
                site = _locate(sites, task)
                run, points = _timeline(site, task, device)
                pair[role] = site, run, points, site / (task + ".mem")
            except _Missing as exc:
                missing[role][str(exc)] += 1
            except _ERRORS:
                missing[role]["unavailable"] += 1
        if len(pair) == 2:
            before, after = pair["candidate"], pair["rollback"]
            if (
                before[0] != after[0]
                or before[1] == after[1]
                or before[2]["clean"] >= after[2]["lease"]
            ):
                for role in pair:
                    missing[role]["inconsistent_pair"] += 1
                continue
            paired += 1
        for role, (_, _, points, path) in pair.items():
            collected[role].append((path, points))
    return {
        "state": state,
        "jobs": {"closed": closed, "unfinished": len(jobs) - closed, "paired": paired},
        "issues": dict(issues),
        **{role: _summarize(collected[role], missing[role]) for role in _ROLES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--site", type=Path, action="append", required=True)
    args = parser.parse_args()
    try:
        data = report(args.directory, sites=args.site)
    except _ERRORS:
        parser.error("startup data unavailable")
    print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
