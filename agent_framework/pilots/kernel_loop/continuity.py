"""C9 scheduling continuity from a root journal, without consulting a live device.

Work is the union of device job intervals, including startup and rollback. A
ready job is queued but not running. Closed preflight failures are excluded.
Only open snapshots can contain provisional queue entries. Endpoints are
half-open and gap offsets are measured from the first journal timestamp.
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from .resilience import opening_epoch
from .topup import extra_suffix
from .utilization import _SECOND, _during_jobs, _events, _handoffs, _read


def _check(ok):
    if not ok:
        raise ValueError("inconsistent scheduling journal")


def _s(value):
    return round(value / _SECOND, 6) if value is not None else None


def _series(records, end, sealed):
    marks = defaultdict(dict)
    cards = {}
    outcomes = {}
    for t, row in records:
        kind = row["event"]
        if kind == "queue.cancelled":
            for node in row["nodes"]:
                _check(node not in marks[kind])
                marks[kind][node] = t
            continue
        if kind not in (
            "queued",
            "reserved",
            "node.finished",
            "planning.start",
            "planning.end",
            "device.start",
            "device.end",
            "api.start",
            "api.end",
        ):
            continue
        key = row["request" if kind.startswith("api.") else "node"]
        _check(isinstance(key, str) and key and key not in marks[kind])
        marks[kind][key] = t
        if kind.startswith("device."):
            card = row["device"]
            _check(isinstance(card, str) and card and cards.setdefault(key, card) == card)
        if kind == "node.finished":
            outcomes[key] = row["status"]

    changes = defaultdict(Counter)

    def spans(name, starts, finishes):
        _check(
            finishes.keys() <= starts.keys() and (not sealed or starts.keys() == finishes.keys())
        )
        pairs = {}
        for key, a in starts.items():
            b = finishes.get(key, end)
            _check(a <= b <= end)
            changes[a][name] += 1
            changes[b][name] -= 1
            pairs[key] = (a, b)
        return pairs

    calls = spans("api", marks["api.start"], marks["api.end"])
    jobs = spans("device", marks["device.start"], marks["device.end"])
    problems = Counter()
    _handoffs(jobs, cards, end, sealed, problems)
    _check(not problems)
    spans("planning", marks["planning.start"], marks["planning.end"])
    for key, status in outcomes.items():
        _check(status in ("PASS", "REJECT", "BUILD_REJECT", "INVALID"))
        if status in ("PASS", "REJECT"):
            _check(
                key in marks["device.end"]
                and marks["device.end"][key] <= marks["node.finished"][key]
            )
    ready, reserved = marks["queued"], marks["reserved"]
    pending = 0
    # The dispatcher records "queued" before testing whether a build was
    # rejected. Never infer usable reserve from those completed failures.
    for key in set(ready) - jobs.keys():
        if key in outcomes:
            _check(outcomes[key] in ("BUILD_REJECT", "INVALID"))
            del ready[key]
        else:
            pending += 1
    observed = jobs.keys() <= ready.keys()
    if observed:
        spans("ready", ready, marks["device.start"])
    complete = observed and ready.keys() <= marks["planning.start"].keys() <= reserved.keys()
    if complete:
        _check(marks["queue.cancelled"].keys().isdisjoint(marks["planning.start"]))
        spans("standby", reserved, marks["planning.start"] | marks["queue.cancelled"])
    return changes, calls, jobs, observed, complete, pending


def _gap(spans, origin):
    longest = max(spans, key=lambda pair: pair[1] - pair[0], default=None)
    return {
        "count": len(spans),
        "total_s": _s(sum(b - a for a, b in spans)),
        "max_s": _s(longest[1] - longest[0]) if longest else 0,
        "longest_from_s": _s(longest[0] - origin) if longest else None,
        "intervals_s": [[_s(a - origin), _s(b - origin)] for a, b in spans],
    }


class _Window:
    def __init__(self):
        self.first = self.last = None
        self.duration = self.low = self.covered = self.underfilled = 0
        self.api_slots = self.api_peak = 0
        self.idle, self.exposed = [], []

    def add(self, a, b, n, devices):
        if not n["device"] or a == b:
            return
        _check(n["device"] <= devices)
        if self.first is None:
            self.first = a
        self.last = b
        self.duration += b - a
        self.api_slots += (b - a) * n["api"]
        self.api_peak = max(self.api_peak, n["api"])
        if n["ready"]:
            self.covered += b - a
        if n["ready"] < devices:
            self.low += b - a
        if n["device"] < devices:
            self.underfilled += b - a
        for gaps, active in (
            (self.idle, n["api"]),
            (self.exposed, n["ready"] + n["planning"] + n["standby"]),
        ):
            if not active:
                if gaps and gaps[-1][1] == a:
                    gaps[-1][1] = b
                else:
                    gaps.append([a, b])

    def result(self, origin, ready, complete):
        return {
            "device_wall_s": _s(self.duration),
            "api_mean": round(self.api_slots / self.duration, 6) if self.duration else None,
            "api_peak": self.api_peak if self.duration else None,
            "api_idle": _gap(self.idle, origin),
            "underfilled_s": _s(self.underfilled),
            "ready_coverage_pct": round(100 * self.covered / self.duration, 6)
            if ready and self.duration
            else None,
            "below_one_ready_per_device_s": _s(self.low) if ready else None,
            "no_supply": _gap(self.exposed, origin) if complete else None,
        }


def _feedback(records, end, *, parents=False):
    """When a completed consultation could first use each strong receipt.

    Legacy supplements see aggregate feedback. A rolling consultation can
    explicitly disclose a subset of newly reviewed parents. Count at snapshot time, excluding failed or
    incomplete consultations and results that arrived during the request.
    """
    done = set()
    for _, row in records:
        if row["event"] in ("director.retry", "director.validation_retry"):
            # A failed paid attempt is incomplete until its replacement finishes.
            done.discard(f"director{row['epoch']}")
        elif row["event"] == "api.end" and row.get("role", "director") == "director":
            request = row["request"]
            match = re.fullmatch(r"(director[1-9][0-9]*)-attempt([1-9][0-9]*)", request)
            done.add(match[1] if match and match[2] != "1" else request)
    failed = {
        (r["epoch"], r.get("consultation", 0))
        for _, r in records
        if r["event"] in ("director.failed", "supplement.skipped", "director.unassigned")
    }
    queries = fresh = total = largest = 0
    pending, waits = [], []
    for t, row in records:
        kind = row["event"]
        if (kind == "node.finished" and row["status"] in ("PASS", "REJECT")
                and row.get("fast_rejected") is not True):
            pending.append((t, row.get("node")))
            total += 1
            largest = max(largest, len(pending))
        if kind == "director.request" or (kind == "director.supplement" and (not parents or "fresh_parents" in row)):
            epoch = row["epoch"]
            number = row.get("consultation", 1) if kind == "director.supplement" else 0
            _check(type(epoch) is int and epoch > 0 and type(number) is int and number >= 0)
            key = f"director{epoch}" + (extra_suffix(number) if number else "")
            if key not in done or (epoch, number) in failed:
                continue
            queries += 1
            exposed = pending
            if parents and number:
                visible = row["fresh_parents"]
                _check(type(visible) is list and all(type(n) is str for n in visible))
                exposed = [(at, node) for at, node in pending if node in visible]
                pending = [(at, node) for at, node in pending if node not in visible]
            else:
                pending = []
            if exposed:
                fresh += 1
                waits.append(t - exposed[0][0])
    return {
        "valid": total,
        "consultations": queries,
        "with_fresh_valid": fresh,
        "max_unseen": largest,
        "max_wait_s": _s(max(waits, default=None)),
        "pending": len(pending),
        "oldest_pending_s": _s(end - pending[0][0]) if pending else None,
    }


def report(directory, *, now_ns=None, devices=None):
    root = Path(directory)
    _check(root.is_dir() and not root.is_symlink())
    if devices is None:
        sites = _read(root / "sites.json")
        _check(
            isinstance(sites, list)
            and sites
            and all(
                isinstance(s, dict) and isinstance(s.get("device"), str) and s["device"]
                for s in sites
            )
        )
        devices = len(sites)
        _check(len({s["device"] for s in sites}) == devices)
    _check(type(devices) is int and devices > 0)
    now = time.time_ns() if now_ns is None else now_ns
    _check(type(now) is int and now >= 0)
    issues = Counter()
    records = sorted(
        ((t, row) for t, row in _events(root, issues) if t <= now), key=lambda item: item[0]
    )
    _check(records and not issues)
    origin = records[0][0]
    finishes = [t for t, row in records if row["event"] == "director.finished"]
    _check(not finishes or finishes == [records[-1][0]])
    end = finishes[0] if finishes else now
    try:
        changes, calls, jobs, ready, complete, pending = _series(records, end, bool(finishes))
        batches = [(t, r["epoch"]) for t, r in records if r["event"] == "director.request"]
        start = opening_epoch({}, (row for _, row in records))
        _check([k for t, k in batches] == list(range(start, start + len(batches))))
        boundaries = {t: i for i, (t, _) in enumerate(batches, 1)}
        _check(len(boundaries) == len(batches))
        windows = [_Window() for _ in range(len(batches) + 1)]
        total = _Window()
        current = Counter()
        epoch = 0
        previous = origin
        for t in sorted(set(changes) | set(boundaries) | {end}):
            for window in (total, windows[epoch]):
                window.add(previous, t, current, devices)
            epoch = boundaries.get(t, epoch)
            current.update(changes[t])
            previous = t
        waves = []
        last = None
        for i, window in enumerate(windows[1:], start):
            gap = window.first - last if last is not None and window.first is not None else None
            waves.append(
                dict(
                    epoch=i, previous_batch_gap_s=_s(gap), **window.result(origin, ready, complete)
                )
            )
            if window.last is not None:
                last = window.last
        return {
            "state": "finished" if finishes else "unsealed",
            "devices": devices,
            "provisional_queue": pending,
            "during_jobs": _during_jobs(calls, jobs, end),
            "overall": total.result(origin, ready, complete),
            "batches": waves,
            "feedback": _feedback(records, end),
            "new_parents": _feedback(records, end, parents=True),
        }
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("inconsistent scheduling journal") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--devices", type=int)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                report(args.directory, devices=args.devices), sort_keys=True, allow_nan=False
            )
        )
    except (ValueError, OSError):
        parser.error("scheduling evidence unavailable")


if __name__ == "__main__":
    main()
