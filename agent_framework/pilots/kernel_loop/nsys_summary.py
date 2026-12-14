"""Bounded diagnostic evidence from a closed, single-device Nsight Systems export.

All times are relative to the export clock. GPU busy time is the union of
recorded kernel/copy/set intervals across streams, not SM utilization. Runtime
durations are sums across host threads and must not be added to GPU time.
"""

import heapq
import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from .profile import family

_TOP = 8
_LAUNCH = re.compile(
    r"^(?:cuda|cu)(?:GraphLaunch|Launch(?:Kernel(?:ExC?)?|CooperativeKernel(?:MultiDevice)?)?)(?:_|$)"
)
_KINDS_CAPTURED = ("kernel", "memcpy", "memset", "runtime")
_TABLE = "CUPTI_ACTIVITY_KIND_"
_LABEL = re.compile(r"[A-Za-z_$][A-Za-z0-9_$.:]{0,119}")
_TIMES = ("kernel_sum", "gpu_busy", "span", "gap", "max_gap")
_KINDS = ("memcpy", "memset", "runtime", "launch", "sync")
_FIELDS = (
    "gap_count",
    "num_kernels",
    "gpu_busy_pct",
    *(f"{key}_us" for key in _TIMES),
    *(f"{kind}_{unit}" for kind in _KINDS for unit in ("count", "us")),
)
_OPTIONAL = ("memcpy_bytes", "memset_bytes", "runtime_unnamed", "graph_kernels")


def _safe_name(value):
    from .planner import _check_disclosure

    if isinstance(value, str) and _LABEL.fullmatch(value):
        try:
            _check_disclosure(value)
        except PermissionError:
            return "redacted"
        return value
    return "redacted"


def public(summary):
    """Rebuild the wire schema after loading a local journal, never relay raw SQL values."""
    from .planner import _FAMILIES, _metrics

    if (
        type(summary) is not dict
        or summary.get("source") != "nsys"
        or summary.get("window") not in ("gpu_span", "clipped")
        or type(summary.get("top_kernels")) is not list
        or not 1 <= len(summary["top_kernels"]) <= _TOP
    ):
        raise ValueError("invalid Nsight Systems evidence")
    result = _metrics(summary, _FIELDS + _OPTIONAL)
    if (
        not set(_FIELDS).issubset(result)
        or result["num_kernels"] <= 0
        or not 0 < result["gpu_busy_us"] <= result["span_us"]
        or result["gpu_busy_pct"] > 100
    ):
        raise ValueError("invalid Nsight Systems metrics")
    rows = []
    for item in summary["top_kernels"]:
        row = _metrics(item, ("n", "us", "share"))
        if (
            len(row) != 3
            or row["n"] < 1
            or row["share"] > 100
            or item.get("family") not in _FAMILIES
        ):
            raise ValueError("invalid Nsight Systems kernel")
        rows.append(dict(row, family=item["family"], name=_safe_name(item.get("name"))))
    tables = summary.get("tables")
    if (
        type(tables) is not list
        or "kernel" not in tables
        or any(t not in _KINDS_CAPTURED for t in tables)
    ):
        raise ValueError("invalid Nsight Systems tables")
    return dict(
        result,
        source="nsys",
        window=summary["window"],
        top_kernels=rows,
        tables=[t for t in _KINDS_CAPTURED if t in tables],
    )


def _columns(db, name):
    # Only literal table names defined by this module. Refuse views.
    kind = db.execute("SELECT type FROM sqlite_master WHERE name=?", (name,)).fetchone()
    if not kind:
        return set()
    if kind != ("table",):
        raise ValueError("invalid Nsight Systems schema")
    return {r[1] for r in db.execute(f'PRAGMA table_info("{name}")')}


def _events(db, kind, columns, start_ns, end_ns):
    if not columns:
        return
    if not {"start", "end"} <= columns:
        raise ValueError("missing CUDA event timestamps")
    optional = {
        "kernel": ("deviceId", "shortName", "demangledName", "mangledName", "name", "graphNodeId"),
        "runtime": ("nameId", "name"),
        "memcpy": ("deviceId", "bytes"),
        "memset": ("deviceId", "bytes"),
    }
    fields = ", ".join(f'"{c}"' if c in columns else "NULL" for c in optional[kind])
    order = "" if kind == "runtime" else ' ORDER BY "start"'
    sql = f'SELECT "start","end",{fields} FROM "{_TABLE}{kind.upper()}"{order}'
    for begin, stop, *attrs in db.execute(sql):
        if type(begin) is not int or type(stop) is not int or stop < begin:
            raise ValueError("invalid CUDA event interval")
        left = begin if start_ns is None else max(begin, start_ns)
        right = stop if end_ns is None else min(stop, end_ns)
        if left < right:
            yield left, right, kind, attrs, (left, right) != (begin, stop)


def _summarize(db, start_ns, end_ns):
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    strings = {"id", "value"} <= _columns(db, "StringIds")

    @lru_cache(maxsize=8192)
    def symbol(key):
        if type(key) is str:
            return key
        if strings and type(key) is int:
            row = db.execute("SELECT value FROM StringIds WHERE id=?", (key,)).fetchone()
            if row and type(row[0]) is str:
                return row[0]
        return ""

    @lru_cache(maxsize=8192)
    def group(short, demangled, mangled, name):
        full = symbol(demangled) or symbol(name) or symbol(short) or symbol(mangled)
        return symbol(short) or full, family(full)

    columns = {k: _columns(db, _TABLE + k.upper()) for k in _KINDS_CAPTURED}

    def events(kind):
        return _events(db, kind, columns[kind], start_ns, end_ns)

    counts, times, hot = Counter(), Counter(), Counter()
    byte_counts = {k: 0 for k in ("memcpy", "memset") if "bytes" in columns[k]}
    devices = set()
    first = until = None
    gaps = longest = 0
    streams = (events(k) for k in ("kernel", "memcpy", "memset"))
    for left, right, kind, attrs, clipped in heapq.merge(*streams, key=lambda row: row[0]):
        if first is None:
            first = until = start_ns if start_ns is not None else left
        if left > until:
            gaps += 1
            longest = max(longest, left - until)
        times["gpu_busy"] += max(0, right - max(left, until))
        until = max(until, right)
        device = attrs[0]
        if "deviceId" in columns[kind]:
            if type(device) is not int or device < 0:
                raise ValueError("invalid CUDA device")
            devices.add(device)
            if len(devices) > 1:
                raise ValueError("mixed CUDA devices")
        counts[kind] += 1
        times[kind] += right - left
        if kind == "kernel":
            _, short, demangled, mangled, name, graph_node = attrs
            key = group(short, demangled, mangled, name)
            hot[key] += right - left
            counts[key] += 1
            if graph_node:
                counts["graph"] += 1
        elif kind in byte_counts:
            # The fraction of bytes in a clipped copy cannot be recovered from timestamps.
            size = attrs[1]
            if clipped or type(size) is not int or size < 0:
                del byte_counts[kind]
            else:
                byte_counts[kind] += size
    if not counts["kernel"]:
        raise ValueError("no CUDA kernel events in Nsight Systems window")
    if end_ns is not None and end_ns > until:
        gaps += 1
        longest = max(longest, end_ns - until)
        until = end_ns
    span = until - first
    for left, right, _, attrs, _ in events("runtime"):
        name = symbol(attrs[0]) or symbol(attrs[1])
        counts["runtime"] += 1
        times["runtime"] += right - left
        if not name:
            counts["unnamed"] += 1
        elif _LAUNCH.match(name):
            counts["launch"] += 1
            times["launch"] += right - left
        elif "Synchronize" in name:
            counts["sync"] += 1
            times["sync"] += right - left
    result = {
        "source": "nsys",
        "tables": [t for t in _KINDS_CAPTURED if columns[t]],
        "window": "gpu_span" if start_ns is None and end_ns is None else "clipped",
        "span_us": span / 1000,
        "gpu_busy_us": times["gpu_busy"] / 1000,
        "gpu_busy_pct": round(100 * times["gpu_busy"] / span, 4),
        "gap_count": gaps,
        "gap_us": (span - times["gpu_busy"]) / 1000,
        "max_gap_us": longest / 1000,
        "num_kernels": counts["kernel"],
        "kernel_sum_us": times["kernel"] / 1000,
        "runtime_unnamed": counts["unnamed"],
        "top_kernels": [
            {
                "name": key[0],
                "family": key[1],
                "n": counts[key],
                "us": total / 1000,
                "share": round(100 * total / times["kernel"], 4),
            }
            for key, total in sorted(hot.items(), key=lambda item: (-item[1], item[0]))[:_TOP]
        ],
    }
    if "graphNodeId" in columns["kernel"]:
        result["graph_kernels"] = counts["graph"]
    for kind in _KINDS:
        result[kind + "_count"] = counts[kind]
        result[kind + "_us"] = times[kind] / 1000
    for kind, size in byte_counts.items():
        result[kind + "_bytes"] = size
    return public(result)


def summarize(path, *, start_ns=None, end_ns=None):
    """Aggregate recorded CUDA activity, optionally clipped to [start_ns,end_ns).

    Without bounds the GPU denominator spans the first through last device
    activity. Host API counts cover the entire capture, including initial launches.
    No absolute timestamps, paths, process IDs or raw marker text are exported.
    """
    if any(v is not None and type(v) is not int for v in (start_ns, end_ns)) or (
        None not in (start_ns, end_ns) and end_ns <= start_ns
    ):
        raise ValueError("invalid Nsight Systems window")
    source = Path(path)
    if (
        source.is_symlink()
        or not source.is_file()
        or any(source.with_name(source.name + suffix).exists() for suffix in ("-wal", "-journal"))
    ):
        raise ValueError("expected closed Nsight Systems SQLite file")
    try:
        uri = source.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return _summarize(db, start_ns, end_ns)
    except sqlite3.Error:
        raise ValueError("invalid Nsight Systems SQLite export") from None
