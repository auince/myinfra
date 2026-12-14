"""Anonymous, read-only nvidia-smi samples for planning, never for a verdict.

The GPU and memory percentages describe kernel and DRAM activity over a
driver sampling period. They do not measure SM occupancy or memory bandwidth.
The site index follows the controller's site order, not nvidia-smi's order.
"""

import math
import os
import re
import subprocess
import threading
import time
from collections import deque

_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_QUERY = (
    "uuid,utilization.gpu,utilization.memory,memory.used,memory.total,"
    "power.draw,temperature.gpu,clocks.current.sm"
)
# Bounds reject malformed numbers and hardware sentinel values.
_LIMITS = {
    "gpu_pct": 100,
    "mem_active_pct": 100,
    "used_mib": 2**22,
    "total_mib": 2**22,
    "power_w": 10000,
    "temp_c": 200,
    "sm_mhz": 10000,
}
_OPTIONAL = {"mem_active_pct", "power_w", "temp_c", "sm_mhz"}


def _require(value):
    if not value:
        raise ValueError("invalid GPU resource sample")


def _cadence(interval, window):
    _require(
        type(interval) is int
        and type(window) is int
        and 1 <= interval <= 60
        and 3 * interval <= window <= 600
    )


def _number(value, limit):
    _require(type(value) in (int, float) and 0 <= value <= limit)


def _reading(columns):
    row = {}
    for (name, limit), raw in zip(_LIMITS.items(), columns, strict=True):
        if name in _OPTIONAL and raw in ("N/A", "[N/A]", "[Not Supported]"):
            row[name] = None
            continue
        value = float(raw) if name == "power_w" else int(raw)
        _number(value, limit)
        row[name] = value
    _require(0 < row["total_mib"] and row["used_mib"] <= row["total_mib"])
    return row


def _uuid(value):
    _require(_UUID.fullmatch(value))
    return "GPU-" + value[4:].lower()


def _query(devices):
    _require(devices)
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id=" + ",".join(devices),
            "--query-gpu=" + _QUERY,
            "--format=csv,noheader,nounits",
        ],
        env={"LC_ALL": "C", "PATH": os.defpath},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="ascii",
        timeout=2,
        check=True,
    )
    rows = {}
    for line in result.stdout.splitlines():
        uuid, *columns = [part.strip() for part in line.split(",")]
        uuid = _uuid(uuid)
        _require(uuid in devices and uuid not in rows)
        try:
            rows[uuid] = _reading(columns)
        except ValueError:
            rows[uuid] = None
    return tuple(rows.get(device) for device in devices)


def _stats(values):
    if None in values:
        return None
    return {
        "now": values[-1],
        "avg": round(sum(values) / len(values), 2),
        "p90": sorted(values)[math.ceil(0.9 * len(values)) - 1],
    }


def _site(index, polls, now, interval):
    samples = [rows[index] for _, rows in polls if rows[index] is not None]
    out = {
        "site": index,
        "state": "unavailable",
        "samples": len(samples),
        "missed": len(polls) - len(samples),
        "age_s": None,
    }
    if (
        not polls
        or polls[-1][1][index] is None
        or len({row["total_mib"] for row in samples}) != 1
    ):
        return out
    age = round(now - polls[-1][0], 3)
    if age > 3 * interval:
        return dict(out, state="stale", age_s=age)
    for name in _LIMITS:
        if name != "total_mib":
            out[name] = _stats([row[name] for row in samples])
    n = len(samples)
    return dict(
        out,
        state="ready",
        age_s=age,
        total_mib=samples[-1]["total_mib"],
        idle_pct=round(100 * sum(row["gpu_pct"] == 0 for row in samples) / n, 2),
        busy_pct=round(100 * sum(row["gpu_pct"] >= 90 for row in samples) / n, 2),
    )


def validate_snapshot(value, devices=None):
    """Fail closed on unknown keys, missing devices, invalid numbers or stale metrics."""
    _require(
        type(value) is dict
        and set(value) == {"ready", "window_s", "interval_s", "sites"}
    )
    sites, interval, window = value["sites"], value["interval_s"], value["window_s"]
    _cadence(interval, window)
    _require(type(sites) is list and 1 <= len(sites) <= 200)
    _require(devices is None or devices == len(sites))
    keys = {"site", "state", "samples", "missed", "age_s"}
    for index, site in enumerate(sites):
        _require(type(site) is dict and keys <= set(site))
        _require(type(site["site"]) is int and site["site"] == index)
        for field in ("samples", "missed"):
            _require(type(site[field]) is int and site[field] >= 0)
        _require(site["samples"] + site["missed"] <= math.ceil(window / interval) + 1)
        state, age = site["state"], site["age_s"]
        if state == "unavailable":
            _require(keys == set(site) and age is None)
            continue
        _number(age, window)
        _require(site["samples"] > 0)
        if state == "stale":
            _require(keys == set(site) and age > 3 * interval)
            continue
        _require(state == "ready" and age <= 3 * interval)
        _require(set(site) == keys | _LIMITS.keys() | {"idle_pct", "busy_pct"})
        total = site["total_mib"]
        _require(type(total) is int and 0 < total <= _LIMITS["total_mib"])
        _number(site["idle_pct"], 100)
        _number(site["busy_pct"], 100 - site["idle_pct"] + 1e-8)
        for name, limit in _LIMITS.items():
            if name == "total_mib":
                continue
            metric = site[name]
            if name in _OPTIONAL and metric is None:
                continue
            _require(type(metric) is dict and set(metric) == {"now", "avg", "p90"})
            for item in metric.values():
                _number(item, total if name == "used_mib" else limit)
    _require(value["ready"] is all(site["state"] == "ready" for site in sites))
    return value


class ResourceMonitor:
    """Poll only explicitly assigned GPU UUIDs. Reading a snapshot never launches a process."""

    def __init__(self, devices, *, interval_s=1, window_s=60):
        _cadence(interval_s, window_s)
        _require(type(devices) in (list, tuple) and 1 <= len(devices) <= 200)
        self._count = len(devices)
        # Synthetic or non-UUID sites must never turn into an unrestricted host query.
        self._devices = tuple(
            _uuid(d) for d in devices if type(d) is str and _UUID.fullmatch(d)
        )
        self._interval, self._window = interval_s, window_s
        self._polls = deque(maxlen=math.ceil(window_s / interval_s) + 1)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._opening = threading.Event()
        self._thread = None

    def _sample(self):
        start = time.monotonic()
        try:
            rows = _query(self._devices)
        except (OSError, ValueError, subprocess.SubprocessError):
            rows = (None,) * self._count
        with self._lock:
            self._polls.append((start, rows))
            if len(self._polls) >= 3:
                self._opening.set()
        return start

    def _loop(self, start):
        while not self._stop.wait(max(0, start + self._interval - time.monotonic())):
            start = self._sample()

    def __enter__(self):
        _require(self._thread is None and not self._stop.is_set())
        if len(set(self._devices)) == self._count:
            self._thread = threading.Thread(
                target=self._loop, args=(self._sample(),), daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def prime(self):
        """Give the first decision three actual polls, never wait on a broken sampler."""
        if self._thread is not None and not self._stop.is_set():
            self._opening.wait(timeout=min(2.5, 2 * self._interval + 0.5))

    def snapshot(self):
        with self._lock:
            now = time.monotonic()
            polls = [
                (t, rows) for t, rows in self._polls if now - self._window < t <= now
            ]
        if self._stop.is_set():
            polls = []
        sites = [_site(i, polls, now, self._interval) for i in range(self._count)]
        return {
            "ready": all(site["state"] == "ready" for site in sites),
            "window_s": self._window,
            "interval_s": self._interval,
            "sites": sites,
        }
