"""Read-only council utilization over the root journal's wall-clock window.

Intervals are half-open. The mean is slot-seconds divided by elapsed seconds.
Device time includes the candidate, rollback and checks, not hardware SM activity.
Handoffs cover only gaps between consecutive jobs on the same device.
An unsealed journal is evaluated through the observation time and may be stale.
"""

import argparse
import csv
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from .dispatch import MAX_API

_SECOND = 1_000_000_000


def _read(path):
    try:
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024 * 1024:
            return json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _mtime(path):
    try:
        if path.is_file() and not path.is_symlink():
            return path.stat().st_mtime_ns
    except OSError:
        pass
    return None


def _events(folder, problems):
    path = folder / "journal.jsonl"
    if not path.is_file() or path.is_symlink():
        return
    try:
        with path.open("rb") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                    t = record["ts_ns"]
                    if type(t) is not int or not 0 <= t < 2**63 or type(record["event"]) is not str:
                        raise ValueError
                except (ValueError, TypeError, KeyError, RecursionError):
                    problems["invalid_log_rows"] += 1
                    continue
                yield t, record
    except OSError:
        problems["unreadable_logs"] += 1


def _children(folder, pattern):
    try:
        for path in folder.iterdir():
            if re.fullmatch(pattern, path.name) and not path.is_symlink() and path.is_dir():
                yield path
    except OSError:
        return


def _legacy_calls(root):
    """Use request receipts as the start of transport, never read prompts or responses."""
    for folder in _children(root, r"director[0-9]+|[A-Z][0-9]+"):
        if folder.name.startswith("director"):
            calls = [folder]
        else:
            calls = _children(folder, r"round[0-9]+-call[0-9]+")
        for call in calls:
            start = _mtime(call / "request.json")
            end = _mtime(call / "proposal.json") or _mtime(call / "transport.json")
            if start is None and end is not None:
                start = _mtime(call / "role.json")
            if start is not None:
                yield call.relative_to(root).as_posix(), start, end


def _activity(spans, slots, start, end, sealed, issues):
    changes = Counter()
    live = 0
    missing = 0
    busy = 0
    for a, b in spans:
        if b is None and not sealed and a is not None and a <= end:
            live += 1
            b = end
        if a is None or b is None or not start <= a <= b <= end:
            missing += 1
            continue
        changes[a] += 1
        changes[b] -= 1
        busy += b - a
    running = peak = active = 0
    previous = start
    for t in sorted(changes):
        if running:
            active += t - previous
        previous = t
        running += changes[t]
        peak = max(peak, running)
    seconds = end - start
    average = busy / seconds if seconds and not missing else None
    if slots and peak > slots:
        issues["over_capacity"] += 1
    return dict(
        in_flight=live,
        slots=slots,
        untimed=missing,
        slot_seconds=round(busy / _SECOND, 6) if not missing else None,
        peak=peak if not missing else None,
        mean=round(average, 6) if average is not None else None,
        active_pct=round(100 * active / seconds, 6) if average is not None else None,
        capacity_pct=round(100 * average / slots, 6)
        if slots and peak <= slots and average is not None
        else None,
    )


def _during_jobs(calls, jobs, end):
    """Integrate calls over the union of device intervals. Two busy cards count once."""
    api, gpu = Counter(), Counter()
    for spans, delta in ((calls, api), (jobs, gpu)):
        for start, finish in spans.values():
            delta[start] += 1
            delta[end if finish is None else finish] -= 1
    previous = work = both = slots = busy = active = peak = 0
    for t in sorted(set(api) | set(gpu)):
        if busy and t > previous:
            work += t - previous
            if active:
                both += t - previous
                slots += active * (t - previous)
                peak = max(peak, active)
        busy += gpu[t]
        active += api[t]
        previous = t
    if not work:
        return None
    return dict(
        device_wall_s=round(work / _SECOND, 6),
        overlap_s=round(both / _SECOND, 6),
        active_pct=round(100 * both / work, 6),
        mean=round(slots / work, 6),
        peak=peak,
    )


def _handoffs(jobs, devices, end, sealed, issues):
    """Use only observed end-to-start gaps. A live job may close a gap."""
    by_device = {}
    complete = True
    for key, (a, b) in jobs.items():
        device = devices.get(key)
        if b is None and not sealed:
            b = end
        if not device or a is None or b is None or not a <= b <= end:
            complete = False
            continue
        by_device.setdefault(device, []).append((a, b))

    count = total = longest = 0
    for spans in by_device.values():
        previous = None
        for a, b in sorted(spans):
            if previous is not None:
                if a < previous:
                    issues["device_overlap"] += 1
                    previous = max(previous, b)
                    continue
                gap = a - previous
                count += 1
                total += gap
                longest = max(longest, gap)
            previous = b
    if not complete or not count or issues["device_overlap"]:
        return None
    return dict(
        count=count,
        mean_s=round(total / count / _SECOND, 6),
        max_s=round(longest / _SECOND, 6),
        total_s=round(total / _SECOND, 6),
    )


def _hardware(path, start, end, zone=None):
    """Read local-time nvidia-smi samples only inside this journal window.

    A per-device arithmetic mean assumes a uniform sampling interval. Do not
    interpolate missing samples or treat a missing GPU as a zero observation.
    """
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing GPU samples")
    stats = {}
    skipped = 0
    with path.open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            try:
                stamp, device, util, memory = row
                parsed = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                when = parsed.replace(tzinfo=zone).timestamp()
                if not start / _SECOND <= when <= end / _SECOND:
                    continue
                slot, value, used = int(device), int(util), int(memory)
                if slot < 0 or not 0 <= value <= 100 or used < 0:
                    raise ValueError
            except (ValueError, OverflowError):
                skipped += 1
                continue
            rec = stats.setdefault(slot, dict(samples=0, total=0, peak_pct=0, peak_mib=0))
            rec["samples"] += 1
            rec["total"] += value
            rec["peak_pct"] = max(rec["peak_pct"], value)
            rec["peak_mib"] = max(rec["peak_mib"], used)
    for rec in stats.values():
        rec["mean_pct"] = round(rec.pop("total") / rec["samples"], 4)
    return dict(metric="nvidia_smi_utilization_gpu", devices=stats, malformed=skipped)


def report(directory, *, now_ns=None, samples=None, zone=None):
    """Return counts and timing only. Never emit paths, device IDs or provider text."""
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a council directory")
    issues = Counter()
    sites = _read(root / "sites.json")
    slots = None
    if (
        isinstance(sites, list)
        and sites
        and all(
            isinstance(s, dict) and isinstance(s.get("device"), str) and s["device"] for s in sites
        )
    ):
        if len({s["device"] for s in sites}) == len(sites):
            slots = len(sites)
    if slots is None:
        issues["missing_or_invalid_sites"] += 1

    calls, jobs, planners, finished = {}, {}, {}, {}
    job_devices = {}
    timelines = {"api": calls, "device": jobs, "planning": planners}
    assigned = reserved = refilled = 0
    legacy = True
    queued = set()
    first = last = None
    for t, row in _events(root, issues):
        first = min(t, first) if first is not None else t
        kind = row["event"]
        node = row.get("node")
        group, _, action = kind.partition(".")
        if kind == "director.finished":
            last = t
        elif kind == "directive":
            count = row.get("count")
            if type(count) is int and 0 <= count <= MAX_API:
                assigned += count
        elif kind == "refill" and isinstance(row.get("nodes"), list):
            refilled += len(row["nodes"])
        elif kind == "reserved":
            reserved += 1
        elif group in timelines and action in ("start", "end"):
            if kind != "device.start" or "device" in row:
                legacy = False
            key = row.get("request") if group == "api" else node
            if not isinstance(key, str) or not key:
                issues["invalid_log_rows"] += 1
                continue
            entry = timelines[group].setdefault(key, [None, None])
            index = int(action == "end")
            if entry[index] is not None:
                issues["duplicate_events"] += 1
                if group == "device":
                    job_devices[key] = None
                continue
            entry[index] = t
            if group == "device":
                device = row.get("device")
                if not isinstance(device, str) or not device:
                    device = None
                previous = job_devices.setdefault(key, device)
                if previous != device:
                    if previous and device:
                        issues["inconsistent_device"] += 1
                    job_devices[key] = None
        elif isinstance(node, str) and node:
            if kind == "queued":
                queued.add(node)
            if kind == "node.finished":
                status = row.get("status")
                if status in ("PASS", "REJECT", "BUILD_REJECT", "INVALID"):
                    finished[node] = (status, t)
                else:
                    issues["unknown_outcomes"] += 1

    if first is None:
        return dict(state="unavailable", elapsed_s=None, issues=dict(issues, missing_journal=1))
    sealed = last is not None
    end = last if sealed else time.time_ns() if now_ns is None else now_ns
    if end < first:
        raise ValueError("invalid observation window")
    api_source = "journal"
    if legacy:
        api_source = "estimated_file_mtime"
        # Filesystem timestamps can lag the nanosecond journal. Intersect with the
        # observation window, but never fabricate activity from a copied archive
        # whose receipt timestamps are entirely outside that window.
        for key, a, b in _legacy_calls(root):
            if b is not None and a <= b and a < end and b > first:
                a, b = max(first, a), min(end, b)
            calls[key] = (a, b)
    device_source = "journal"
    if legacy and jobs:
        for work in _children(root, r"[A-Z][0-9]+"):
            key = work.name.lower() + "r1"
            if key not in jobs or jobs[key][1] is not None:
                continue
            for t, row in _events(work, issues):
                if row["event"] == "verifier.start":
                    device_source = "estimated_node_log"
                    jobs[key][1] = t
                    break
        for key, span in jobs.items():
            if span[1] is None and key in finished:
                device_source = "estimated_node_log"
                span[1] = finished[key][1]
    planning = _activity(planners.values(), None, first, end, sealed, issues)
    api = _activity(calls.values(), MAX_API, first, end, sealed, issues)
    devices = _activity(jobs.values(), slots, first, end, sealed, issues)
    devices["handoffs"] = _handoffs(jobs, job_devices, end, sealed, issues)
    if issues["device_overlap"]:
        devices["capacity_pct"] = None
    api["during_jobs"] = (
        _during_jobs(calls, jobs, end)
        if not legacy and not api["untimed"] and not devices["untimed"] and not issues
        else None
    )
    counts = Counter(status for status, _ in finished.values())
    return dict(
        **(
            dict(hardware=_hardware(Path(samples), first, end, zone)) if samples is not None else {}
        ),
        state="finished" if sealed else "unsealed",
        elapsed_s=round((end - first) / _SECOND, 6),
        api=dict(requests=len(calls), timing=api_source, **api),
        devices=dict(
            jobs=len(jobs), timing=device_source, metric="scheduled_device_slot_time", **devices
        ),
        nodes=dict(
            assigned=assigned,
            refilled=refilled if not legacy else None,
            reserved=reserved if not legacy else None,
            optimizer_peak=planning["peak"] if not legacy else None,
            optimizing=planning["in_flight"] if not legacy else None,
            queued=len(queued),
            build_rejected=counts["BUILD_REJECT"],
            invalid=counts["INVALID"],
            measured=counts["PASS"] + counts["REJECT"],
            passed=counts["PASS"],
            rejected=counts["REJECT"],
        ),
        issues=dict(issues),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--samples",
        type=Path,
        help="optional nvidia-smi timestamp,index,utilization.gpu,memory.used CSV in host local time",
    )
    args = parser.parse_args()
    try:
        result = report(args.directory, samples=args.samples)
    except (ValueError, OSError):
        parser.error("council run unavailable")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
