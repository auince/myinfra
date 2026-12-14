"""Read-only timing for device jobs, candidate launches and independent rollbacks.

Use --indices in sites.json order for a raw run. Redacted card-N aliases
already identify the sample index. The first nonzero GPU sample is an
observational delay at the CSV cadence, not a service readiness timestamp.
Only closed half-open intervals enter distributions. P95 uses nearest rank.
"""

import argparse
import csv
import json
import math
import re
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .utilization import _SECOND, _events, _read

_PHASES = ("candidate.start", "rollback.start", "verifier.start")


def _stats(values):
    values = sorted(values)
    if not values:
        return dict(count=0, min=None, median=None, mean=None, p95=None, max=None, total=None)
    n, total = len(values), sum(values)

    def seconds(value):
        return round(value / _SECOND, 6)

    return dict(
        count=n,
        min=seconds(values[0]),
        median=seconds(median(values)),
        mean=seconds(total / n),
        p95=seconds(values[math.ceil(0.95 * n) - 1]),
        max=seconds(values[-1]),
        total=seconds(total),
    )


def _mapping(root, indices):
    if indices is None:
        return {}
    sites = _read(root / "sites.json")
    if not isinstance(sites, list) or not sites or len(sites) != len(indices):
        raise ValueError("expected one sample index per site")
    result = {}
    for site, slot in zip(sites, indices, strict=True):
        dev = site.get("device") if isinstance(site, dict) else None
        if (
            not isinstance(dev, str)
            or not dev
            or dev in result
            or type(slot) is not int
            or slot < 0
            or slot in result.values()
            or (re.fullmatch(r"card-[0-9]+", dev) and dev != f"card-{slot}")
        ):
            raise ValueError("invalid device mapping")
        result[dev] = slot
    return result


def _samples(path, zone, issues):
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing sample file")
    points = defaultdict(list)
    with path.open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            try:
                stamp, device, util, memory = row
                dt = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                wall = int(dt.replace(tzinfo=zone, microsecond=0).timestamp())
                slot, value = int(device), int(util)
                if slot < 0 or not 0 <= value <= 100 or int(memory) < 0:
                    raise ValueError
                points[slot].append((wall * _SECOND + dt.microsecond * 1000, value))
            except (OSError, ValueError, OverflowError):
                issues["invalid_samples"] += 1
    for seq in points.values():
        seq.sort()
    return points


def _delay(seq, start, end, gap):
    i = bisect_left(seq, (start,))
    previous = start
    for j in range(i, len(seq)):
        t, util = seq[j]
        if t >= end:
            break
        if t - previous > gap:
            return "sample_gap"
        if j + 1 < len(seq) and seq[j + 1][0] == t and seq[j + 1][1] != util:
            return "conflicting_samples"
        if util:
            return t - start
        previous = t
    if i == len(seq) or seq[i][0] >= end:
        return "no_samples"
    return "sample_gap" if end - previous > gap else "all_zero"


def _markers(root, issues):
    """Read the portable timing export or only phase markers in node journals."""
    output = defaultdict(list)
    archive = root / "timing.json"
    if archive.exists() or archive.is_symlink():
        rows = _read(archive)
        if not isinstance(rows, list):
            raise ValueError("invalid timing archive")
        for row in rows:
            try:
                node, t, event = row["node"], row["ts_ns"], row["event"]
                if not isinstance(node, str) or type(t) is not int or t < 0 or event not in _PHASES:
                    raise ValueError
                output[node].append((t, event))
            except (ValueError, TypeError, KeyError):
                issues["invalid_markers"] += 1
    else:
        for work in root.iterdir():
            if (
                not re.fullmatch(r"[A-Z][0-9]+", work.name)
                or work.is_symlink()
                or not work.is_dir()
            ):
                continue
            for t, row in _events(work, issues):
                if row["event"] not in _PHASES:
                    continue
                turn = row.get("turn", 1)
                if type(turn) is not int or turn < 1:
                    issues["invalid_markers"] += 1
                    continue
                output[f"{work.name.lower()}r{turn}"].append((t, row["event"]))
    return output


def _jobs(root, now, issues):
    open_jobs, jobs = {}, []
    sealed = seen = False
    for t, row in _events(root, issues):
        if t > now:
            continue
        seen = True
        kind = row["event"]
        if kind == "director.finished":
            now = t
            sealed = True
            break
        if kind not in ("device.start", "device.end"):
            continue
        key, dev = row.get("node"), row.get("device")
        if not isinstance(key, str) or not key or not isinstance(dev, str) or not dev:
            issues["invalid_device_event"] += 1
        elif kind == "device.start":
            if key in open_jobs:
                issues["duplicate_start"] += 1
                open_jobs[key] = None
            else:
                open_jobs[key] = (t, dev)
        else:
            start = open_jobs.pop(key, None)
            if start is None or start[1] != dev or start[0] >= t:
                issues["invalid_device_end"] += 1
                continue
            jobs.append((start[0], t, dev, key))
    for key, start in open_jobs.items():
        if start:
            if sealed:
                issues["missing_device_end"] += 1
            jobs.append((start[0], None, start[1], key))
    return ("finished" if sealed else "unsealed" if seen else "unavailable"), jobs, now


def report(directory, *, samples=None, indices=None, zone=None, now_ns=None, max_gap_s=2):
    """Return aggregate seconds only. Never include private device IDs, prompts or paths."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink() or not math.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("invalid council directory or sampling interval")
    now = time.time_ns() if now_ns is None else now_ns
    issues = Counter()
    state, jobs, now = _jobs(root, now, issues)
    markers = _markers(root, issues)
    mapping = _mapping(root, indices)
    points = _samples(Path(samples), zone, issues) if samples is not None else {}
    durations, delays, missing, pending = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(Counter),
        Counter(),
    )
    previous, overlap = {}, set()
    for i in sorted(range(len(jobs)), key=lambda i: jobs[i][0]):
        start, end, dev, _ = jobs[i]
        if dev in previous and previous[dev][0] > start:
            issues["device_overlap"] += 1
            overlap.update((i, previous[dev][1]))
        previous[dev] = max(previous.get(dev, (0, 0)), (end or now, i))
    for i, (start, end, dev, key) in enumerate(jobs):
        card = mapping.get(dev)
        if card is None and re.fullmatch(r"card-[0-9]{1,8}", dev):
            card = int(dev[5:])
        rows = sorted((t, k) for t, k in markers[key] if start <= t < (end or now + 1))
        if not rows:
            if end is not None:
                issues["missing_phase_log"] += 1
            continue
        if any(k != _PHASES[n % 3] for n, (_, k) in enumerate(rows)):
            issues["phase_order"] += 1
            continue
        for n, (t, kind) in enumerate(rows):
            phase = kind.split(".")[0]
            following = rows[n + 1][0] if n + 1 < len(rows) else end
            if following is None:
                pending[phase] += 1
                continue
            if following <= t or (following == end and phase != "verifier"):
                # A failed launch can release a device without a completed comparison.
                issues["incomplete_phase"] += 1
                continue
            durations[phase].append(following - t)
            if phase == "verifier":
                continue
            if i in overlap:
                value = "device_overlap"
            elif card is None:
                value = "unmapped_device"
            else:
                value = _delay(points.get(card, ()), t, following, max_gap_s * _SECOND)
            if isinstance(value, str):
                missing[phase][value] += 1
            else:
                delays[phase].append(value)
    result = dict(
        state=state,
        jobs=dict(
            started=len(jobs),
            unfinished=sum(end is None for _, end, _, _ in jobs),
            duration_s=_stats(end - start for start, end, _, _ in jobs if end is not None),
        ),
        issues=dict(issues),
    )
    for phase in ("candidate", "rollback", "verifier"):
        rec = dict(duration_s=_stats(durations[phase]), unfinished=pending[phase])
        if phase != "verifier":
            rec.update(first_nonzero_s=_stats(delays[phase]), missing=dict(missing[phase]))
        result[phase] = rec
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--samples", type=Path, help="local timestamp,index,utilization.gpu,memory.used CSV"
    )
    parser.add_argument("--indices", nargs="+", type=int, help="GPU indices in sites.json order")
    parser.add_argument("--timezone", help="sample timezone, defaults to local time")
    parser.add_argument("--max-gap-s", type=float, default=2.0)
    args = parser.parse_args()
    try:
        data = report(
            args.directory,
            samples=args.samples,
            indices=args.indices,
            zone=ZoneInfo(args.timezone) if args.timezone else None,
            max_gap_s=args.max_gap_s,
        )
    except (ValueError, OSError, ZoneInfoNotFoundError, csv.Error):
        parser.error("timing data unavailable")
    print(json.dumps(data, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
