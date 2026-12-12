#!/usr/bin/env python3
"""GPU kernel utilization, SM coverage, roofline bandwidth, and short-chain analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import zlib
import sys
from typing import Any, Optional


# Longest substring match is applied at lookup time so L40S does not collide with L40.
DEVICE_SPECS: tuple[tuple[str, int, float], ...] = (
    ("L40S", 142, 864.0),
    ("L40", 142, 864.0),
    ("B300", 0, 8000.0),
    ("B200", 160, 8000.0),
    ("H200", 132, 4800.0),
    ("H100 PCIe", 114, 2039.0),
    ("H100 SXM", 132, 3350.0),
    ("H100", 132, 3350.0),
    ("A100-SXM4-80GB", 108, 2039.0),
    ("A100-SXM4-40GB", 108, 1555.0),
    ("A100", 108, 2039.0),
    ("RTX 4090", 128, 1008.0),
    ("RTX 3090", 82, 936.2),
    ("A10G", 80, 600.0),
    ("A10", 72, 600.0),
    ("V100", 80, 900.0),
    ("T4", 40, 300.0),
)

KERNEL_CATEGORIES = frozenset({"kernel", "gpu_kernel"})


@dataclass(slots=True)
class KernelEvent:
    name: str
    start_us: float
    end_us: float
    dur_us: float
    stream: str
    device_id: Optional[int] = None
    blocks: Optional[int] = None
    threads_per_block: Optional[int] = None
    regs_per_thread: Optional[int] = None
    shared_mem_bytes: Optional[int] = None
    queued: Optional[int] = None
    cbid: Optional[int] = None
    graph_id: Optional[int] = None
    graph_node_id: Optional[int] = None
    stream_position: int | None = None
    grid: tuple[int, ...] | None = None
    stage: str | None = None
    module: str | None = None
    op: str | None = None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _to_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value)
    return None


def _grid(value: Any) -> tuple[int, ...] | None:
    if isinstance(value, str):
        value = re.split(r"[\s,xX*]+", value.strip())
    if not isinstance(value, (list, tuple)):
        value = [value]
    dims = [_to_int(d) for d in value]
    if not 1 <= len(dims) <= 3 or any(d is None or d <= 0 for d in dims):
        return None
    return tuple(dims + [1] * (3 - len(dims)))


def _label(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _select_device(events, properties, device, missing_device):
    seen = {e.device_id for e in events}
    if device is None and len(seen) > 1:
        raise TraceProblem("ambiguous_device")
    if not seen:
        raise TraceProblem("missing_device" if missing_device else "no_kernel_events")
    if device is None:
        device = next(iter(seen))
    if device not in seen:
        raise TraceProblem("device_not_found")
    return [e for e in events if e.device_id == device], {
        **properties.get(device, {}), "id": device, "excluded_missing_device": missing_device
    }


class TraceProblem(ValueError):
    """Stable, path-free reason for an unusable diagnostic."""


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def lookup_device_spec(device_name: Optional[str]) -> Optional[tuple[str, int, float]]:
    """Match device_name against DEVICE_SPECS, checking longest patterns first."""
    if not device_name:
        return None
    lowered = device_name.lower()
    for pattern, sm_count, peak_bw_gbs in sorted(
        DEVICE_SPECS, key=lambda item: len(item[0]), reverse=True
    ):
        if pattern.lower() in lowered:
            return (pattern, sm_count, peak_bw_gbs)
    return None


def _detect_trace_format(path: Path) -> str:
    with path.open("rb") as handle:
        header = handle.read(16)
    if header.startswith(b"SQLite format 3\x00"):
        return "nsys_sqlite"
    if header.startswith(b"\x1f\x8b") or path.suffix.lower() == ".gz":
        return "kineto_json_gz"
    return "kineto_json"


def _load_kineto_trace(
    path: Path, *, compressed: bool, device: Optional[int]
) -> tuple[list[KernelEvent], dict[str, Any]]:
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        raw_events = payload
        device_props: list[dict[str, Any]] = []
    elif isinstance(payload, dict):
        raw_events = payload.get("traceEvents") or []
        device_props = payload.get("deviceProperties") or []
    else:
        raise ValueError(f"Unsupported Kineto trace format in {path}")

    events: list[KernelEvent] = []
    if not isinstance(raw_events, list) or not isinstance(device_props, list):
        raise TraceProblem("malformed_trace")
    missing_device = 0
    # Only unambiguous external IDs can link asynchronous launches to CPU ops.
    cpu_ops = {}
    for ev in raw_events:
        if not isinstance(ev, dict) or ev.get("cat") != "cpu_op" or ev.get("ph") != "X":
            continue
        args = ev.get("args") or {}
        key = _to_int(args.get("External id"))
        if key is not None and key > 0:
            cpu_ops[key] = None if key in cpu_ops else {**args, "op": ev.get("name")}

    for ev in raw_events:
        if not isinstance(ev, dict):
            raise TraceProblem("malformed_trace")
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat") or "").strip().lower()
        if cat not in KERNEL_CATEGORIES:
            continue
        ts = ev.get("ts")
        dur = ev.get("dur")
        if (not _is_number(ts) or not _is_number(dur) or dur <= 0
                or not math.isfinite(ts + dur) or ts + dur <= ts):
            raise TraceProblem("invalid_kernel_interval")

        args = ev.get("args")
        if not isinstance(args, dict):
            args = {}

        ev_dev = _to_int(args.get("device"))
        if ev_dev is None:
            ev_dev = _to_int(args.get("deviceId"))
        elif "deviceId" in args and _to_int(args["deviceId"]) != ev_dev:
            raise TraceProblem("ambiguous_device")
        if ev_dev is None or ev_dev < 0:
            missing_device += 1
            continue
        stream_val = args.get("stream", ev.get("tid"))
        linked = cpu_ops.get(_to_int(args.get("External id"))) or {}
        grid = _grid(args.get("grid"))
        block = _grid(args.get("block"))

        regs = _to_int(args.get("registers per thread"))
        if regs is None:
            regs = _to_int(args.get("registers_per_thread"))
        if regs is None:
            regs = _to_int(args.get("regs"))

        smem = _to_int(args.get("shared memory"))
        if smem is None:
            smem = _to_int(args.get("shared_memory"))
        if smem is None:
            smem = _to_int(args.get("smem"))

        graph_id = _to_int(args.get("graphId"))
        if graph_id is None:
            graph_id = _to_int(args.get("graph_id"))
        if graph_id is None:
            graph_id = _to_int(args.get("cuda graph"))
        if graph_id is None:
            graph_id = _to_int(args.get("cuda_graph_id"))

        graph_node_id = _to_int(args.get("graphNodeId"))
        if graph_node_id is None:
            graph_node_id = _to_int(args.get("graph_node_id"))
        if graph_node_id is None:
            graph_node_id = _to_int(args.get("graph node id"))

        start_us = float(ts)
        dur_us = float(dur)
        events.append(
            KernelEvent(
                name=_label(ev.get("name")) or "<unknown>",
                start_us=start_us,
                end_us=start_us + dur_us,
                dur_us=dur_us,
                stream="" if stream_val is None else str(stream_val),
                device_id=ev_dev,
                grid=grid,
                blocks=math.prod(grid) if grid else None,
                threads_per_block=math.prod(block) if block else None,
                stage=_label(args.get("stage", linked.get("stage"))),
                module=_label(args.get("module", linked.get("module"))),
                op=_label(args.get("op", linked.get("op"))),
                regs_per_thread=regs,
                shared_mem_bytes=smem,
                queued=_to_int(args.get("queued")),
                cbid=_to_int(args.get("cbid")),
                graph_id=graph_id,
                graph_node_id=graph_node_id,
            )
        )

    props_by_id: dict[int, dict[str, Any]] = {}
    for idx, prop in enumerate(device_props):
        if not isinstance(prop, dict):
            continue
        pid = _to_int(prop.get("id"))
        props_by_id[idx if pid is None else pid] = prop

    properties = {
        key: {"name": _label(prop.get("name")), "sm_count": _to_int(prop.get("multiProcessorCount"))}
        for key, prop in props_by_id.items()
    }
    return _select_device(events, properties, device, missing_device)


def _sqlite_table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def _sqlite_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return {str(row[1]) for row in rows}


def _load_nsys_sqlite(path: Path, *, device: Optional[int]) -> tuple[list[KernelEvent], dict[str, Any]]:
    # Only standalone, completed exports. Never create a DB, journal or WAL sidecars.
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        conn.execute("PRAGMA trusted_schema=OFF")
        if not _sqlite_table_exists(conn, "CUPTI_ACTIVITY_KIND_KERNEL"):
            raise ValueError(f"Missing CUPTI_ACTIVITY_KIND_KERNEL table in {path}")

        k_cols = _sqlite_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
        if "start" not in k_cols or "end" not in k_cols:
            raise ValueError(f"CUPTI_ACTIVITY_KIND_KERNEL missing start/end columns in {path}")

        has_strings = _sqlite_table_exists(conn, "StringIds")
        s_cols = _sqlite_columns(conn, "StringIds") if has_strings else set()
        use_strings = has_strings and {"id", "value"}.issubset(s_cols)

        select_cols = ["k.start", "k.end"]
        joins: list[str] = []

        if use_strings and "demangledName" in k_cols:
            select_cols.append("d_str.value AS demangled_name")
            joins.append("LEFT JOIN StringIds d_str ON k.demangledName = d_str.id")
        else:
            select_cols.append("NULL AS demangled_name")

        if use_strings and "shortName" in k_cols:
            select_cols.append("s_str.value AS short_name")
            joins.append("LEFT JOIN StringIds s_str ON k.shortName = s_str.id")
        else:
            select_cols.append("NULL AS short_name")

        if use_strings and "mangledName" in k_cols:
            select_cols.append("m_str.value AS mangled_name")
            joins.append("LEFT JOIN StringIds m_str ON k.mangledName = m_str.id")
        else:
            select_cols.append("NULL AS mangled_name")

        optional_cols = (
            "deviceId",
            "streamId",
            "gridX",
            "gridY",
            "gridZ",
            "blockX",
            "blockY",
            "blockZ",
            "registersPerThread",
            "staticSharedMemory",
            "dynamicSharedMemory",
            "sharedMemoryExecuted",
            "graphId",
            "graphNodeId",
            "stage",
            "module",
            "op",
            "name",
        )
        for col in optional_cols:
            select_cols.append(f"k.{col}" if col in k_cols else f"NULL AS {col}")

        query = (
            f"SELECT {', '.join(select_cols)} "
            f"FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            f"{' '.join(joins)} "
            f"ORDER BY k.start ASC"
        )

        events: list[KernelEvent] = []
        missing_device = 0
        for row in conn.execute(query):
            (
                start_ns,
                end_ns,
                demangled_name,
                short_name,
                mangled_name,
                dev_id,
                stream_id,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                regs,
                static_smem,
                dyn_smem,
                exec_smem,
                graph_id,
                graph_node_id,
                stage,
                module,
                op,
                direct_name,
            ) = row

            if not _is_number(start_ns) or not _is_number(end_ns) or end_ns <= start_ns:
                raise TraceProblem("invalid_kernel_interval")
            ev_dev = _to_int(dev_id)
            if ev_dev is None or ev_dev < 0:
                missing_device += 1
                continue
            name = _label(demangled_name or short_name or mangled_name or direct_name) or "<unknown>"
            grid = _grid([gx, 1 if gy is None else gy, 1 if gz is None else gz])
            blocks = math.prod(grid) if grid else None

            threads_per_block = None
            if bx is not None:
                threads_per_block = int(bx) * int(1 if by is None else by) * int(1 if bz is None else bz)

            smem = None
            if static_smem is not None or dyn_smem is not None:
                smem = int(static_smem or 0) + int(dyn_smem or 0)
            elif exec_smem is not None:
                smem = int(exec_smem)

            start_us = float(start_ns) / 1000.0
            end_us = float(end_ns) / 1000.0
            events.append(
                KernelEvent(
                    name=str(name),
                    start_us=start_us,
                    end_us=end_us,
                    dur_us=(end_ns - start_ns) / 1000.0,
                    stream="" if stream_id is None else str(stream_id),
                    grid=grid,
                    stage=_label(stage),
                    module=_label(module),
                    op=_label(op),
                    device_id=ev_dev,
                    blocks=blocks,
                    threads_per_block=threads_per_block,
                    regs_per_thread=_to_int(regs),
                    shared_mem_bytes=smem,
                    graph_id=_to_int(graph_id),
                    graph_node_id=_to_int(graph_node_id),
                )
            )

        gpu_props: dict[int, dict[str, Any]] = {}
        if _sqlite_table_exists(conn, "TARGET_INFO_GPU"):
            t_cols = _sqlite_columns(conn, "TARGET_INFO_GPU")
            id_col = "id" if "id" in t_cols else ("deviceId" if "deviceId" in t_cols else None)
            name_expr = "name" if "name" in t_cols else "NULL AS name"
            sm_expr = "smCount" if "smCount" in t_cols else "NULL AS smCount"
            id_expr = id_col if id_col else "NULL AS gpu_id"
            for idx, (gid, gname, gsm) in enumerate(
                conn.execute(f"SELECT {id_expr}, {name_expr}, {sm_expr} FROM TARGET_INFO_GPU")
            ):
                key = idx if gid is None else int(gid)
                gpu_props[key] = {"name": gname, "sm_count": _to_int(gsm)}

        return _select_device(events, gpu_props, device, missing_device)
    finally:
        conn.close()


def load_trace(path: str | Path, *, device: Optional[int] = None) -> tuple[list[KernelEvent], dict[str, Any], str]:
    """Load kernel events and device metadata from Kineto JSON/JSON.GZ or nsys SQLite."""
    trace_path = Path(path)
    if not trace_path.is_file():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    fmt = _detect_trace_format(trace_path)
    if fmt == "nsys_sqlite":
        events, meta = _load_nsys_sqlite(trace_path, device=device)
    elif fmt == "kineto_json_gz":
        events, meta = _load_kineto_trace(trace_path, compressed=True, device=device)
    else:
        events, meta = _load_kineto_trace(trace_path, compressed=False, device=device)
    return events, meta, fmt


def load_bytes_model(path: Optional[str | Path]) -> list[dict[str, Any]]:
    """Load bytes-model regex rules from JSON."""
    if not path:
        return []
    model_path = Path(path)
    raw = json.loads(model_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("rules") or raw.get("kernels") or []
    if not isinstance(raw, list):
        raise ValueError(f"Bytes model in {model_path} must be a JSON list of rule objects")
    rules: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict) or "match" not in entry or "bytes" not in entry:
            raise ValueError(f"Invalid bytes-model rule: {entry!r}")
        if any(not _is_number(entry[k]) or entry[k] < 0 for k in ("bytes", "flops")
               if entry.get(k) is not None):
            raise TraceProblem("invalid_bytes_model")
        rules.append(
            {
                "regex": re.compile(str(entry["match"])),
                "bytes": float(entry["bytes"]),
                "flops": float(entry["flops"]) if entry.get("flops") is not None else None,
                "note": str(entry["note"]) if entry.get("note") is not None else None,
            }
        )
    return rules


def _compute_gpu_busy_us(events: list[KernelEvent]) -> float:
    if not events:
        return 0.0
    intervals = sorted((ev.start_us, ev.end_us) for ev in events if ev.end_us > ev.start_us)
    if not intervals:
        return 0.0
    total = 0.0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


Pattern = tuple[tuple[str, tuple[int, ...]], ...]


def _primitive_period(seq: Pattern) -> Pattern:
    n = len(seq)
    for period in range(1, n + 1):
        if n % period == 0 and seq == seq[:period] * (n // period):
            return seq[:period]
    return seq


def _is_cyclic_rotation(a: Pattern, b: Pattern) -> bool:
    if len(a) != len(b):
        return False
    doubled = b + b
    n = len(a)
    return any(doubled[i : i + n] == a for i in range(n))


def _is_strict_subsequence(small: Pattern, big: Pattern) -> bool:
    if len(small) >= len(big):
        return False
    n = len(small)
    return any(big[i : i + n] == small for i in range(len(big) - n + 1))


def _format_stream_label(stream: str) -> int | str:
    try:
        return int(stream)
    except ValueError:
        return stream


def mine_chains(
    events: list[KernelEvent],
    *,
    total_kernel_us: float,
    chain_kernel_us: float = 20.0,
    chain_gap_us: float = 10.0,
    min_chain: int = 3,
    max_chain: int = 16,
) -> tuple[list[dict[str, Any]], float]:
    """Mine recurring contiguous short-kernel chains grouped by stream."""
    if not events or min_chain < 1 or max_chain < min_chain:
        return [], 0.0

    by_stream: dict[tuple[int | None, str], list[KernelEvent]] = {}
    for ev in events:
        if ev.stream != "":
            by_stream.setdefault((ev.device_id, ev.stream), []).append(ev)

    runs: list[list[KernelEvent]] = []
    for stream_events in by_stream.values():
        ordered = sorted(stream_events, key=lambda e: (e.start_us, e.end_us))
        current: list[KernelEvent] = []
        for ev in ordered:
            if ev.dur_us > chain_kernel_us or ev.name == "<unknown>":
                if len(current) >= min_chain:
                    runs.append(current)
                current = []
                continue
            if current and (ev.start_us - current[-1].end_us > chain_gap_us
                            or (ev.stream_position is not None
                                and current[-1].stream_position != ev.stream_position - 1)):
                if len(current) >= min_chain:
                    runs.append(current)
                current = [ev]
            else:
                current.append(ev)
        if len(current) >= min_chain:
            runs.append(current)

    occ_by_pattern: dict[Pattern, list[tuple[int, int, int, float, str]]] = {}
    for run_idx, run in enumerate(runs):
        prefix = [0.0]
        for ev in run:
            prefix.append(prefix[-1] + ev.dur_us)
        max_len = min(max_chain, len(run))
        for length in range(min_chain, max_len + 1):
            for start_idx in range(0, len(run) - length + 1):
                end_idx = start_idx + length
                pattern = tuple((ev.name, ev.grid or ()) for ev in run[start_idx:end_idx])
                dur = prefix[end_idx] - prefix[start_idx]
                occ_by_pattern.setdefault(pattern, []).append(
                    (run_idx, start_idx, end_idx, dur, run[start_idx].stream)
                )

    candidates: list[dict[str, Any]] = []
    for pattern, occs in occ_by_pattern.items():
        non_overlap: list[tuple[int, int, int, float, str]] = []
        last_run = -1
        last_end = -1
        for occ in occs:
            run_idx, start_idx, end_idx, _, _ = occ
            if run_idx != last_run or start_idx >= last_end:
                non_overlap.append(occ)
                last_run = run_idx
                last_end = end_idx
        if len(non_overlap) < 2:
            continue
        chain_total_us = sum(item[3] for item in non_overlap)
        candidates.append(
            {
                "pattern": pattern,
                "primitive": _primitive_period(pattern),
                "occurrences": len(non_overlap),
                "total_us": chain_total_us,
                "non_overlap": non_overlap,
            }
        )

    candidates.sort(
        key=lambda item: (
            -item["total_us"],
            -item["occurrences"],
            len(item["pattern"]),
            item["pattern"],
        )
    )

    accepted: list[dict[str, Any]] = []
    covered_positions: set[tuple[int, int]] = set()
    for cand in candidates:
        pat = cand["pattern"]
        prim = cand["primitive"]
        if any(
            _is_strict_subsequence(pat, existing["pattern"])
            or _is_cyclic_rotation(prim, existing["primitive"])
            for existing in accepted
        ):
            continue
        accepted.append(cand)
        for run_idx, start_idx, end_idx, _, _ in cand["non_overlap"]:
            for pos in range(start_idx, end_idx):
                covered_positions.add((run_idx, pos))

    formatted: list[dict[str, Any]] = []
    for item in accepted:
        streams = sorted(
            {_format_stream_label(occ[4]) for occ in item["non_overlap"]},
            key=lambda s: (isinstance(s, str), str(s)),
        )
        total_us = item["total_us"]
        occurrences = item["occurrences"]
        pct_total = (100.0 * total_us / total_kernel_us) if total_kernel_us > 0 else 0.0
        formatted.append(
            {
                "kernels": [name for name, _ in item["pattern"]],
                "grids": [list(grid) if grid else None for _, grid in item["pattern"]],
                "length": len(item["pattern"]),
                "occurrences": occurrences,
                "total_us": round(total_us, 3),
                "mean_us": round(total_us / occurrences, 3),
                "pct_total": pct_total,
                "streams": streams,
            }
        )

    covered_us = sum(runs[run_idx][pos].dur_us for run_idx, pos in covered_positions)
    covered_pct = (100.0 * covered_us / total_kernel_us) if total_kernel_us > 0 else 0.0
    return formatted, covered_pct


def compute_plateau_veto(
    kernel_classes: list[dict[str, Any]],
    chains: list[dict[str, Any]],
    *,
    total_kernel_us: float,
    short_us: float,
    chains_time_pct: float,
) -> dict[str, Any]:
    """Report warnings only. Attempt history belongs to the caller."""
    if total_kernel_us <= 0.0 or not kernel_classes:
        raise TraceProblem("no_kernel_events")

    def share(field):
        return 100 * sum(k[field] for k in kernel_classes) / total_kernel_us

    short_time_pct = share("short_us")
    short_major_classes = sum(100 * k["short_us"] >= total_kernel_us for k in kernel_classes)
    unknown_pct = share("unknown_grid_us")
    under_filled_time_pct = share("under_filled_us")
    top_chains_count = len(chains)
    reasons: list[str] = []

    if short_time_pct >= 10.0:
        reasons.append(
            f"short kernels (duration < {short_us:g} us) consume {short_time_pct:.1f}% (>= 10.0%) of kernel time"
        )
    elif short_major_classes >= 3:
        reasons.append(
            f"{short_major_classes} major short kernel classes (duration < {short_us:g} us, >= 1.0% each) observed"
        )

    if under_filled_time_pct >= 15.0:
        reasons.append(
            f"under-filled kernels (estimated SM coverage < 50%) consume {under_filled_time_pct:.1f}% (>= 15.0%) of kernel time"
        )

    major_chains = [c for c in chains if c["pct_total"] >= 5.0]
    if major_chains:
        reasons.append(
            f"{len(major_chains)} repeated short-kernel chain(s) >= 5.0% of kernel time "
            f"(top chain {major_chains[0]['pct_total']:.1f}%, {chains_time_pct:.1f}% total)"
        )
    elif top_chains_count >= 2:
        reasons.append(
            f"{top_chains_count} recurring short-kernel chains (>= 2) account for {chains_time_pct:.1f}% of kernel time"
        )

    return {
        "status": "vetoed" if reasons else "unverified",
        "attempt_history": "unverified",
        "vetoed": True if reasons else None,
        "short_time_pct": round(short_time_pct, 2),
        "unknown_coverage_time_pct": round(unknown_pct, 2),
        "short_major_classes": short_major_classes,
        "under_filled_time_pct": (round(under_filled_time_pct, 2)
                                  if any(k["sm_coverage"] is not None for k in kernel_classes) else None),
        "top_chains_count": top_chains_count,
        "top_chains_time_pct": chains_time_pct,
        "reasons": reasons or ["attempt_history_unverified"],
    }


def _hierarchy(events: list[KernelEvent], top: int) -> dict:
    """Aggregate kernel duration by explicit ancestry, retaining missing levels."""
    totals = {}
    missing = dict.fromkeys(("stage", "module", "op", "kernel"), 0)
    for e in events:
        key = e.stage, e.module, e.op, e.name if e.name != "<unknown>" else None
        for layer, label in zip(missing, key):
            if not label:
                missing[layer] += 1
        totals[key] = totals.get(key, 0.0) + e.dur_us
    rows = sorted(totals.items(), key=lambda row: -row[1])
    return {
        "missing_calls": missing,
        "paths": [{**dict(zip(missing, key)), "kernel_us": round(us, 3)}
                  for key, us in rows[:top or None]],
    }


def _analyze(
    trace_path: str | Path,
    *,
    device: Optional[int] = None,
    sm_count: Optional[int] = None,
    start_ms: Optional[float] = None,
    end_ms: Optional[float] = None,
    peak_bw_gbs: Optional[float] = None,
    bytes_model_path: Optional[str | Path] = None,
    short_us: float = 5.0,
    chain_kernel_us: float = 20.0,
    chain_gap_us: float = 10.0,
    min_chain: int = 3,
    max_chain: int = 16,
    top: int = 40,
    top_chains: int | None = None,
    stream: str | int | None = None,
    graph_id: int | None = None,
    graph_node_id: int | None = None,
) -> dict[str, Any]:
    """Load, filter, aggregate, mine chains, and evaluate plateau veto for a GPU trace."""
    if (any(v is not None and (not _is_number(v) or v < 0) for v in (start_ms, end_ms))
            or (end_ms is not None and end_ms <= (start_ms or 0))):
        raise TraceProblem("invalid_window")
    if (any(v is not None and (type(v) is not int or v < 0)
            for v in (device, graph_id, graph_node_id, top, top_chains))
            or (sm_count is not None and (type(sm_count) is not int or sm_count < 1))
            or any(not _is_number(v) or v <= 0 for v in (short_us, chain_kernel_us))
            or not _is_number(chain_gap_us) or chain_gap_us < 0
            or (peak_bw_gbs is not None and (not _is_number(peak_bw_gbs) or peak_bw_gbs <= 0))
            or not 1 <= min_chain <= max_chain):
        raise TraceProblem("invalid_options")
    events, device_meta, fmt = load_trace(trace_path, device=device)
    total_before_window = len(events)

    device_name = device_meta.get("name")
    spec = lookup_device_spec(device_name)

    resolved_sm = sm_count if (sm_count is not None and sm_count > 0) else device_meta.get("sm_count")
    if (resolved_sm is None or resolved_sm <= 0) and spec is not None and spec[1] > 0:
        resolved_sm = spec[1]
    if resolved_sm is not None and resolved_sm <= 0:
        resolved_sm = None

    resolved_bw = peak_bw_gbs
    if resolved_bw is None and spec is not None and spec[2] > 0:
        resolved_bw = spec[2]

    trace_start_us = min((ev.start_us for ev in events), default=0.0)
    filtered: list[KernelEvent] = []
    positions = {}
    for ev in sorted(events, key=lambda e: (e.start_us, e.end_us)):
        # A node filter must not create new adjacency within a stream.
        positions[ev.stream] = positions.get(ev.stream, 0) + 1
        ev.stream_position = positions[ev.stream]
        if stream is not None and ev.stream != str(stream):
            continue
        if graph_id is not None and ev.graph_id != graph_id:
            continue
        if graph_node_id is not None and ev.graph_node_id != graph_node_id:
            continue
        rel_start_ms = (ev.start_us - trace_start_us) / 1000.0
        if start_ms is not None and rel_start_ms < start_ms:
            continue
        if end_ms is not None and rel_start_ms >= end_ms:
            continue
        filtered.append(ev)

    if not filtered:
        raise TraceProblem("no_events_in_selection")
    bytes_rules = load_bytes_model(bytes_model_path)
    total_kernel_us = sum(ev.dur_us for ev in filtered)
    if not math.isfinite(total_kernel_us) or total_kernel_us <= 0:
        raise TraceProblem("invalid_kernel_interval")
    gpu_busy_us = _compute_gpu_busy_us(filtered)
    wall_span_us = (
        max(ev.end_us for ev in filtered) - min(ev.start_us for ev in filtered)
        if filtered
        else 0.0
    )

    by_class: dict[tuple[str, tuple | None], list[KernelEvent]] = {}
    graph_ids: set[int] = set()
    graph_nodes: set[tuple[Optional[int], Optional[int]]] = set()
    graph_kernel_calls = 0

    for ev in filtered:
        by_class.setdefault((ev.name, ev.grid), []).append(ev)
        in_graph = (ev.graph_id is not None and ev.graph_id != 0) or (
            ev.graph_node_id is not None and ev.graph_node_id != 0
        )
        if in_graph:
            graph_kernel_calls += 1
            if ev.graph_id is not None and ev.graph_id != 0:
                graph_ids.add(ev.graph_id)
            if ev.graph_node_id:
                graph_nodes.add((ev.graph_id, ev.graph_node_id))

    all_classes: list[dict[str, Any]] = []
    for (name, grid), group in by_class.items():
        durs = sorted(ev.dur_us for ev in group)
        class_total_us = sum(durs)
        pct_total = (100.0 * class_total_us / total_kernel_us) if total_kernel_us > 0 else 0.0
        median_us = float(statistics.median(durs))
        p90_us = _percentile(durs, 90.0)

        median_blocks = group[0].blocks
        sm_coverage = median_blocks / resolved_sm if median_blocks and resolved_sm else None
        waves = math.ceil(sm_coverage) if sm_coverage is not None else None

        regs_vals = [ev.regs_per_thread for ev in group if ev.regs_per_thread is not None]
        smem_vals = [ev.shared_mem_bytes for ev in group if ev.shared_mem_bytes is not None]
        regs = max(regs_vals) if regs_vals else None
        smem = max(smem_vals) if smem_vals else None

        flags: list[str] = []
        if median_us < short_us:
            flags.append("short")
        if sm_coverage is not None and sm_coverage < 0.5:
            flags.append("under-filled")
        if sm_coverage is not None and 1.0 < sm_coverage < 1.5:
            flags.append("tail")

        estimated_bw_gbs: Optional[float] = None
        bw_pct_peak: Optional[float] = None
        estimated_tflops: Optional[float] = None
        bytes_note: Optional[str] = None
        for rule in bytes_rules:
            if rule["regex"].search(name):
                bytes_note = rule["note"]
                if median_us > 0 and rule["bytes"] > 0:
                    estimated_bw_gbs = round(rule["bytes"] / (median_us * 1000.0), 3)
                    if resolved_bw and resolved_bw > 0:
                        bw_pct_peak = round(100.0 * estimated_bw_gbs / resolved_bw, 2)
                        if estimated_bw_gbs < 0.30 * resolved_bw:
                            flags.append("bw-poor")
                if median_us > 0 and rule["flops"] is not None and rule["flops"] > 0:
                    estimated_tflops = round(rule["flops"] / (median_us * 1e6), 4)
                break

        class_graph_calls = sum(
            1
            for ev in group
            if (ev.graph_id is not None and ev.graph_id != 0)
            or (ev.graph_node_id is not None and ev.graph_node_id != 0)
        )

        all_classes.append(
            {
                "name": name,
                "grid": list(grid) if grid else None,
                "calls": len(group),
                "short_us": sum(d for d in durs if d < short_us),
                "under_filled_us": class_total_us if "under-filled" in flags else 0.0,
                "unknown_grid_us": class_total_us if sm_coverage is None else 0.0,
                "total_us": round(class_total_us, 3),
                "pct_total": round(pct_total, 2),
                "median_us": round(median_us, 3),
                "p90_us": round(p90_us, 3),
                "median_blocks": median_blocks,
                "sm_coverage": round(sm_coverage, 4) if sm_coverage is not None else None,
                "waves": waves,
                "regs": regs,
                "smem": smem,
                "flags": flags,
                "estimated_bw_gbs": estimated_bw_gbs,
                "bw_pct_peak": bw_pct_peak,
                "estimated_tflops": estimated_tflops,
                "bytes_model_note": bytes_note,
                "graph_calls": class_graph_calls,
            }
        )

    all_classes.sort(key=lambda item: (-item["total_us"], -item["calls"], item["name"]))
    displayed_classes = all_classes[:top] if top > 0 else all_classes

    chains, chains_time_pct = mine_chains(
        filtered,
        total_kernel_us=total_kernel_us,
        chain_kernel_us=chain_kernel_us,
        chain_gap_us=chain_gap_us,
        min_chain=min_chain,
        max_chain=max_chain,
    )
    veto = compute_plateau_veto(
        all_classes,
        chains,
        total_kernel_us=total_kernel_us,
        short_us=short_us,
        chains_time_pct=chains_time_pct,
    )

    return {
        "status": "diagnostic",
        "estimates": ["sm_coverage", "waves", "estimated_bw_gbs", "bw_pct_peak", "estimated_tflops"],
        "hierarchy": _hierarchy(filtered, top),
        "trace_path": Path(trace_path).name,
        "format": fmt,
        "device": {
            "id": device_meta.get("id"),
            "name": device_name,
            "sm_count": resolved_sm,
            "peak_bw_gbs": resolved_bw,
        },
        "window": {
            "stream": stream,
            "graph_id": graph_id,
            "graph_node_id": graph_node_id,
            "excluded_missing_device": device_meta["excluded_missing_device"],
            "start_ms": start_ms,
            "end_ms": end_ms,
            "trace_start_us": round(trace_start_us, 3),
            "filtered_events": len(filtered),
            "total_events_before_window": total_before_window,
        },
        "summary": {
            "total_calls": len(filtered),
            "total_kernel_classes": len(all_classes),
            "total_kernel_us": round(total_kernel_us, 3),
            "gpu_busy_us": round(gpu_busy_us, 3),
            "wall_span_us": round(wall_span_us, 3),
            "cuda_graph": {
                "graph_kernel_calls": graph_kernel_calls,
                "distinct_graph_ids": sorted(graph_ids),
                "distinct_graph_nodes": len(graph_nodes),
            },
        },
        "kernels": displayed_classes,
        "chains": chains[:(top if top_chains is None else top_chains) or None],
        "plateau_veto": veto,
    }


def analyze_trace(trace_path: str | Path, **options) -> dict[str, Any]:
    """Turn unusable evidence into an explicit non-verdict, including in the CLI."""
    try:
        report = _analyze(trace_path, **options)
        json.dumps(report, allow_nan=False)
        return report
    except TraceProblem as exc:
        reason = str(exc)
    except FileNotFoundError:
        reason = "missing_input"
    except sqlite3.Error:
        reason = "unreadable_sqlite"
    except (OSError, EOFError, zlib.error, ValueError, OverflowError, TypeError,
            AttributeError, RecursionError, re.error):
        reason = "malformed_input"
    return {
        "status": "unverified", "reason": reason,
        "plateau_veto": {"status": "unverified", "vetoed": None, "reasons": [reason]},
    }


class KernelBackend:
    """Inject a trusted evidence resolver per attempt. No client paths or options."""

    def __init__(self, resolve_profile):
        self.resolve_profile = resolve_profile

    def call(self, name, arguments):
        if (name != "kernel_util_analyze" or not isinstance(arguments, dict)
                or arguments.keys() != {"request_id", "evidence_id"}
                or not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][\w.:@-]{0,159}", v, re.ASCII)
                           for v in arguments.values())):
            return {"ok": False, "error": {"code": "invalid_arguments"}}
        try:
            options = self.resolve_profile(arguments["evidence_id"])
            if (not isinstance(options, dict) or type(options.get("device")) is not int
                    or not options.get("trace_path")):
                return {"ok": False, "error": {"code": "invalid_evidence"}}
            report = analyze_trace(**options)
        except Exception:
            return {"ok": False, "error": {"code": "backend_error"}}
        if report["status"] != "diagnostic":
            return {"ok": False, "error": {"code": "invalid_evidence", "reason": report["reason"]}}
        veto = report["plateau_veto"]
        summary = {k: report["summary"][k] for k in
                   ("total_calls", "total_kernel_us", "gpu_busy_us", "wall_span_us")}
        summary.update({k: veto[k] for k in ("short_time_pct", "under_filled_time_pct",
                        "unknown_coverage_time_pct", "top_chains_count", "top_chains_time_pct")
                        if veto[k] is not None})
        summary.update({f"missing_{k}_calls": v for k, v in report["hierarchy"]["missing_calls"].items()})
        summary["excluded_missing_device"] = report["window"]["excluded_missing_device"]
        summary["grid_coverage_estimated"] = True
        summary["plateau_unverified"] = True
        summary["has_trace_warning"] = veto["vetoed"] is True
        return {"ok": True, "data": {"summary": summary}}


def _truncate_name(name: str, width: int = 48) -> str:
    if len(name) <= width:
        return name
    return name[: width - 3] + "..."


def format_markdown(report: dict[str, Any]) -> str:
    """Render analysis dictionary as a readable Markdown report."""
    if report["status"] == "unverified":
        return f"# Kernel diagnostic unverified\n\nReason: {report['reason']}\n"
    dev = report["device"]
    win = report["window"]
    summary = report["summary"]
    veto = report["plateau_veto"]
    cg = summary["cuda_graph"]

    lines: list[str] = [
        "# Kernel Utilization Report",
        "",
        f"- **Trace**: `{report['trace_path']}` (`{report['format']}`)",
        (
            f"- **Device**: `{dev.get('name') or 'unknown'}` "
            f"(id={dev.get('id')}, SMs={dev.get('sm_count') or 'unknown'}, "
            f"peak_bw={dev.get('peak_bw_gbs') or 'unknown'} GB/s)"
        ),
        (
            f"- **Window**: start_ms={win['start_ms']}, end_ms={win['end_ms']} | "
            f"calls={summary['total_calls']} / {win['total_events_before_window']} "
            f"({summary['total_kernel_classes']} classes)"
        ),
        (
            f"- **Time**: total_kernel={summary['total_kernel_us']:.2f} us | "
            f"gpu_busy={summary['gpu_busy_us']:.2f} us | "
            f"wall_span={summary['wall_span_us']:.2f} us"
        ),
        (
            f"- **CUDA Graph**: graph_calls={cg['graph_kernel_calls']} | "
            f"graphs={len(cg['distinct_graph_ids'])} | nodes={cg['distinct_graph_nodes']}"
        ),
        "",
        "## Plateau Veto Diagnostic",
        "",
        f"- **Plateau status**: {veto['status']}. Attempt history unverified.",
        "- Grid coverage, waves and bandwidth are model estimates.",
        f"- Missing labels by tier: {report['hierarchy']['missing_calls']}",
        f"- **Short Kernel Time**: {veto['short_time_pct']:.2f}% ({veto['short_major_classes']} major classes)",
        f"- **Under-Filled Kernel Time (%)**: {veto['under_filled_time_pct']}",
        f"- **Unknown coverage time (%)**: {veto['unknown_coverage_time_pct']}",
        f"- **Repeated Short-Kernel Chains**: {veto['top_chains_count']} ({veto['top_chains_time_pct']:.2f}% total)",
    ]
    if veto["reasons"]:
        lines.append("- **Reasons**:")
        for reason in veto["reasons"]:
            lines.append(f"  - {reason}")
    lines.extend(["", "## Stage / Module / Op / Kernel (kernel time only)", ""])
    for path in report["hierarchy"]["paths"]:
        labels = [path[k] or "?" for k in ("stage", "module", "op", "kernel")]
        lines.append(f"- {' / '.join(labels)} ({path['kernel_us']} us)")

    lines.extend(
        [
            "",
            "## Top Kernel Classes",
            "",
            "| Kernel | Calls | Total (us) | % | Med (us) | P90 (us) | Blocks | SM Cov | Waves | Regs | Smem | GB/s | Flags |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for k in report["kernels"]:
        cov_str = f"{k['sm_coverage']:.2f}" if k["sm_coverage"] is not None else "-"
        blocks_str = str(k["median_blocks"]) if k["median_blocks"] is not None else "-"
        waves_str = str(k["waves"]) if k["waves"] is not None else "-"
        regs_str = str(k["regs"]) if k["regs"] is not None else "-"
        smem_str = str(k["smem"]) if k["smem"] is not None else "-"
        bw_str = f"{k['estimated_bw_gbs']:.1f}" if k["estimated_bw_gbs"] is not None else "-"
        flags_str = ", ".join(k["flags"]) if k["flags"] else "-"
        safe_name = _truncate_name(k["name"]).replace("|", "\\|")
        lines.append(
            f"| `{safe_name}` | {k['calls']} | {k['total_us']:.2f} | {k['pct_total']:.2f} | "
            f"{k['median_us']:.2f} | {k['p90_us']:.2f} | {blocks_str} | {cov_str} | "
            f"{waves_str} | {regs_str} | {smem_str} | {bw_str} | {flags_str} |"
        )

    lines.extend(["", "## Repeated Short-Kernel Chains", ""])
    if report["chains"]:
        lines.extend(
            [
                "| Len | Occs | Total (us) | % | Mean (us) | Streams | Chain |",
                "| ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for ch in report["chains"]:
            seq = " -> ".join(_truncate_name(name, 28) for name in ch["kernels"]).replace("|", "\\|")
            streams = ",".join(str(s) for s in ch["streams"])
            lines.append(
                f"| {ch['length']} | {ch['occurrences']} | {ch['total_us']:.2f} | "
                f"{ch['pct_total']:.2f} | {ch['mean_us']:.2f} | {streams} | `{seq}` |"
            )
    else:
        lines.append("No recurring short-kernel chains detected.")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze PyTorch Kineto (.json/.json.gz) or Nsight Systems SQLite GPU traces."
    )
    parser.add_argument("trace", help="Path to Kineto .json/.json.gz or nsys SQLite trace")
    parser.add_argument("--device", type=int, default=None, help="GPU device index to analyze")
    parser.add_argument("--stream")
    parser.add_argument("--graph-id", type=int)
    parser.add_argument("--graph-node-id", type=int)
    parser.add_argument("--top-chains", type=int, help="Chain limit, defaults to --top (0 shows all)")
    parser.add_argument("--sm-count", type=int, default=None, help="Override GPU SM count")
    parser.add_argument("--start-ms", type=float, default=None, help="Window start in ms from trace start")
    parser.add_argument("--end-ms", type=float, default=None, help="Window end in ms from trace start")
    parser.add_argument("--peak-bw-gbs", type=float, default=None, help="Override peak memory bandwidth (GB/s)")
    parser.add_argument("--bytes-model", type=str, default=None, help="JSON bytes-model file for roofline check")
    parser.add_argument("--short-us", type=float, default=5.0, help="Short kernel median threshold in us")
    parser.add_argument("--chain-kernel-us", type=float, default=20.0, help="Max kernel duration (us) inside chain")
    parser.add_argument("--chain-gap-us", type=float, default=10.0, help="Max inter-kernel gap (us) inside chain")
    parser.add_argument("--min-chain", type=int, default=3, help="Minimum chain length")
    parser.add_argument("--max-chain", type=int, default=16, help="Maximum chain length")
    parser.add_argument("--top", type=int, default=40, help="Maximum number of kernel classes to display")
    parser.add_argument("--out", type=str, default=None, help="Write Markdown report to file instead of stdout")
    parser.add_argument("--json", type=str, default=None, help="Write structured JSON report to file")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # Check aliases before attempting any output, including failure reports.
    protected = [Path(p) for p in (args.trace, args.bytes_model) if p]
    for output in (args.out, args.json):
        if not output:
            continue
        target = Path(output)
        if any(target.resolve() == p.resolve()
               or (target.exists() and p.exists() and target.samefile(p)) for p in protected):
            sys.stderr.write("Unverified: report paths must be distinct from inputs and each other.\n")
            return 2
        protected.append(target)
    report = analyze_trace(
        args.trace,
        device=args.device,
        sm_count=args.sm_count,
        start_ms=args.start_ms,
        end_ms=args.end_ms,
        peak_bw_gbs=args.peak_bw_gbs,
        bytes_model_path=args.bytes_model,
        short_us=args.short_us,
        chain_kernel_us=args.chain_kernel_us,
        chain_gap_us=args.chain_gap_us,
        min_chain=args.min_chain,
        max_chain=args.max_chain,
        top=args.top,
        top_chains=args.top_chains,
        stream=args.stream,
        graph_id=args.graph_id,
        graph_node_id=args.graph_node_id,
    )
    markdown = format_markdown(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return 2 if report["status"] == "unverified" else 0


if __name__ == "__main__":
    raise SystemExit(main())
