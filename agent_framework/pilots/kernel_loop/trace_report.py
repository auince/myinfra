"""Read a private trace_archive vault and emit aggregate counts and timings only.

Run with PRIVATE_DIR [--run C91]. File and timing checks establish consistency
with the local index, not authenticity against a rewrite of the entire vault.
"""

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from ..qwen3_loop import api_trace
from . import trace_archive as vault

_EVENTS = "api-trace/events.jsonl"
_SUMMARY = "api-trace/summary.json"
_ALLOWED = set(vault._FILES) | {"api-trace/" + name for name in vault._TRACE}
_JOURNAL = ("start_ns", "end_ns", "role")
_NODE = ("planning_start_ns", "device_start_ns", "device_end_ns", "node_finished_ns", "node_status")
_ROLES = ("director", "optimizer")
_USAGE = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")
_ERRORS = (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError, AttributeError)


class _Invalid(Exception):
    pass


def _check(ok, kind="index"):
    if not ok:
        raise _Invalid(kind)


def _integer(n):
    return type(n) is int and 0 <= n < 2**63


def _json(data):
    def unique(pairs):
        value = dict(pairs)
        _check(len(value) == len(pairs), "duplicate_field")
        return value

    record = json.loads(data, object_pairs_hook=unique)
    _check(type(record) is dict, "malformed")
    return record


def _private(fd):
    vault._private(os.fstat(fd), 0o700)
    return fd


def _read(root, parts, names):
    _check(set(names) <= _ALLOWED)
    files = {}
    with ExitStack() as stack:
        current = root
        for part in parts:
            current = _private(stack.enter_context(vault._directory(current, (part,))))
        found = set(os.listdir(current))
        _check(set(vault._FILES) & found == set(names) & set(vault._FILES), "file_set")
        trace = None
        if "api-trace" in found:
            trace = _private(stack.enter_context(vault._directory(current, ("api-trace",))))
            _check(
                {"api-trace/" + n for n in os.listdir(trace) if n in vault._TRACE}
                == set(names) - set(vault._FILES),
                "file_set",
            )
        for name in names:
            folder = trace if name.startswith("api-trace/") else current
            _check(folder is not None, "file_set")
            with vault._file(folder, name.split("/")[-1]) as f:
                info = os.fstat(f.fileno())
                vault._private(info, 0o600)
                _check(info.st_size <= vault._LIMIT, "size")
                files[name] = f.read(info.st_size)
    return files


def _timeline(raw, summary, prefixes):
    """Verify each indexed stream prefix at a complete event boundary."""
    h = hashlib.sha256()
    sizes = {h.hexdigest(): 0}
    pos = last = 0
    marks = {}
    terminal = None
    count = 0
    for line in io.BytesIO(raw):
        _check(line.endswith(b"\n") and terminal is None, "stream")
        event = _json(line)
        kind, t = event["kind"], event["elapsed_ns"]
        _check(
            _integer(event["seq"]) and event["seq"] == count and _integer(t) and t >= last, "timing"
        )
        _check((count == 0) == (kind == "post"), "stream")
        if kind == "headers":
            _check("headers_ns" not in marks, "stream")
            if summary is not None:
                _check(event.get("status") == summary.get("http_status"), "stream")
            marks["headers_ns"] = t
        elif kind in ("completed", "failed"):
            terminal = event
        elif kind != "post":
            _check("headers_ns" in marks, "stream")
            if kind != "heartbeat":
                _check(kind in api_trace._KINDS or kind == "other", "stream")
                marks.setdefault("first_event_ns", t)
                if kind == "response.output_text.delta":
                    marks.setdefault("first_text_ns", t)
        pos += len(line)
        h.update(line)
        if prefixes and h.hexdigest() in prefixes:
            sizes[h.hexdigest()] = pos
        last = t
        count += 1
    sizes[h.hexdigest()] = pos
    if summary is not None:
        _check(terminal and terminal["kind"] == summary["status"], "stream")
        _check(
            terminal.get("fault") == summary.get("fault")
            and terminal.get("reason") == summary.get("reason"),
            "stream",
        )
        _check(_integer(summary["events"]) and summary["events"] == count, "stream")
        _check(summary["events_sha256"] == h.hexdigest(), "digest")
        _check(_integer(summary["duration_ns"]) and summary["duration_ns"] == last, "timing")
        for k in ("headers_ns", "first_event_ns", "first_text_ns"):
            value = summary.get(k)
            _check((value is None or _integer(value)) and value == marks.get(k), "timing")
    return sizes, marks


def _verify(root, path, history):
    row = history[-1]
    parts = path.split("/")
    rel = parts[2:]
    if (
        len(rel) < 2
        or not re.fullmatch("[A-Z][0-9]{6,9}", rel[-2])
        or not re.fullmatch("round[0-9]+-call[0-9]+", rel[-1])
    ):
        rel = rel[-1:]
    else:
        rel = rel[-2:]
    files = _read(root, parts, row["files"])
    _check({k: vault._sha(v) for k, v in files.items()} == row["files"], "digest")
    objects = {k: _json(v) for k, v in files.items() if k != _EVENTS}
    summary = objects.get(_SUMMARY)
    sizes, marks = _timeline(
        files.get(_EVENTS, b""),
        summary if _EVENTS in files else None,
        {r["files"][_EVENTS] for r in history[:-1] if _EVENTS in r["files"]},
    )
    _check(vault._HASH.fullmatch(row["root_sha256"]))
    previous = {}
    offset = 0
    for r in history:
        signature = r["files"]
        _check(previous.get("files", {}).keys() <= signature.keys() <= files.keys())
        for field in previous.keys() - {
            "files",
            "pending_files",
            "missing_trace",
            "coverage",
            "status",
        }:
            _check(r.get(field) == previous[field], "changed_index")
        if previous.get("status") in ("completed", "failed"):
            _check(r["status"] == previous["status"], "changed_index")
        _check(set(r["pending_files"]) <= _ALLOWED)
        _check("request.json" in signature or "request.json" in r["pending_files"])
        data = {k: files[k] for k in signature}
        if _EVENTS in data:
            end = sizes.get(signature[_EVENTS])
            _check(end is not None and end >= offset, "prefix")
            data[_EVENTS] = data[_EVENTS][:end]
            offset = end
        journal = {r["request"]: {k: r[k] for k in _JOURNAL if k in r}}
        if "node" in r:
            journal[r["node"]] = {k: r[k] for k in _NODE if k in r}
        evidence = {k: objects[k] for k in signature if k != _EVENTS}
        expected = vault._record(path, rel, journal, data, evidence, r["pending_files"])
        expected["root_sha256"] = row["root_sha256"]
        _check(
            json.dumps(expected, sort_keys=True) == json.dumps(r, sort_keys=True),
            "index_projection",
        )
        _check(r["status"] != "inconsistent", "receipt")
        previous = r

    role = objects.get("role.json", {})
    _check("role" not in role or row.get("role") == role["role"], "role")
    _check(row.get("role", "director") in _ROLES, "role")
    if "prompt_sha256" in role and "request.json" in objects:
        _check(role["prompt_sha256"] == row.get("prompt_sha256"), "receipt")
    order = (
        "planning_start_ns",
        "start_ns",
        "trace_start_ns",
        "trace_end_ns",
        "end_ns",
        "device_start_ns",
        "device_end_ns",
        "node_finished_ns",
    )
    stamps = [row[k] for k in order if k in row]
    _check(all(_integer(t) for t in stamps) and stamps == sorted(stamps), "timing")
    _check("end_ns" not in row or "start_ns" in row, "timing")
    transport = objects.get("transport.json", {})
    if summary is not None:
        _check(summary.get("status") in ("completed", "failed"), "receipt")
        if "schema" in summary:
            _check(_integer(summary["schema"]) and summary["schema"] == 1, "receipt")
            _check(vault._HASH.fullmatch(summary["input_sha256"]), "receipt")
            if summary["status"] == "completed":
                _check(vault._HASH.fullmatch(summary["output_sha256"]), "receipt")
        _check(all(_integer(v) for v in row.get("usage", {}).values()), "receipt")
        if transport:
            _check(summary.get("reason") == transport.get("reason"), "receipt")
    status = "incomplete" if row["coverage"] == "partial" else row["status"]
    return dict(row, **marks, status=status, unconfirmed=transport.get("billing") == "unconfirmed")


def _error(row):
    # No user- or provider-controlled strings become labels in the output.
    if row.get("fault") in ("timeout", "network", "protocol"):
        if row["fault"] == "timeout":
            return "read_timeout" if "headers_ns" in row else "before_headers_timeout"
        return row["fault"]
    code = row.get("error_class", "")
    if re.fullmatch("http_[1-5][0-9]{2}", code):
        return code
    if code in (
        "provider_failed_upstream_failed",
        "provider_failed_upstream",
        "provider_failed_upstream_error",
        "provider_failed_upstream_timeout",
        "provider_failed_request_timeout",
        "provider_failed_timeout",
        "provider_failed_rate_limit_exceeded",
        "provider_failed_overloaded",
        "http_400_upstream_rejected",
        "http_400_invalid_request",
        "http_400_upstream_error",
        "unknown_transport_or_protocol",
        "incomplete_stream",
        "model_mismatch",
        "incomplete_response",
        "over_size",
        "unexpected_content_type",
    ):
        return code
    return "provider_other" if code.startswith("provider_failed") else "other"


def _phase(row):
    if row["status"] == "incomplete" and _SUMMARY in row["files"]:
        return "terminal_missing_evidence"
    if "first_text_ns" in row:
        return "after_text"
    if "first_event_ns" in row:
        return "after_frame_before_text"
    if "headers_ns" in row:
        return "awaiting_first_frame"
    return "before_headers" if _EVENTS in row["files"] else "unknown"


def _pct(n, d):
    return round(100 * n / d, 4) if d else None


def _times(values):
    data = sorted(v for v in values if v is not None)

    def percentile(p):
        if not data:
            return None
        i, f = divmod((len(data) - 1) * p, 100)
        return round((data[i] * (100 - f) + data[min(i + 1, len(data) - 1)] * f) / 1e8, 6)

    return {"n": len(data), "p50": percentile(50), "p95": percentile(95)}


def _stats(rows):
    closed = [r for r in rows if r["status"] != "incomplete"]
    failed = [r for r in closed if r["status"] == "failed"]
    pending = [r for r in rows if r["status"] == "incomplete"]
    errors = Counter(map(_error, failed))
    tokens = {}
    for key in _USAGE:
        values = [r["usage"][key] for r in closed if key in r.get("usage", {})]
        tokens[key] = {
            "known": sum(values) if values else None,
            "n": len(values),
            "missing_pct": _pct(len(closed) - len(values), len(closed)),
        }
    timings = {
        k.removesuffix("_ns"): _times(r.get(k) for r in closed)
        for k in ("headers_ns", "first_event_ns", "first_text_ns", "latency_ns", "duration_ns")
    }
    timings["request"] = _times(r.get("duration_ns", r.get("latency_ns")) for r in closed)
    timeouts = [r for r in failed if _error(r) == "read_timeout"]
    timings["read_timeout"] = _times(r.get("duration_ns") for r in timeouts)
    timings["timeout_waiting_first_frame"] = _times(
        r["duration_ns"] - r["headers_ns"]
        for r in timeouts
        if "first_event_ns" not in r and "duration_ns" in r
    )
    unconfirmed = sum(r["unconfirmed"] for r in rows)
    return {
        "requests": len(rows),
        "completed": len(closed) - len(failed),
        "failed": len(failed),
        "incomplete": len(pending),
        "error_pct": _pct(len(failed), len(closed)),
        "errors": {k: {"count": v, "pct_closed": _pct(v, len(closed))} for k, v in errors.items()},
        "failure_phase": dict(Counter(map(_phase, failed))),
        "incomplete_phase": dict(Counter(map(_phase, pending))),
        "read_timeouts": errors["read_timeout"],
        "read_timeout_phase": dict(Counter(map(_phase, timeouts))),
        "timing_ms": timings,
        "tokens": tokens,
        "billing": {
            "unconfirmed": unconfirmed,
            "unknown": len(rows) - unconfirmed,
            "known_cost": None,
        },
    }


def report(directory, *, run=None):
    """Count latest requests only. Exclude invalid entries from all API metrics."""
    if run is not None and not re.fullmatch("[A-Z][0-9]{1,8}", run):
        raise ValueError("invalid run selector")
    path = vault._path(directory)
    history = defaultdict(list)
    problems = Counter()
    groups = defaultdict(list)
    verified = []
    with (
        vault._directory(None, path.parts[1:]) as root,
        vault._file(_private(root), "index.jsonl") as index,
    ):
        vault._private(os.fstat(index.fileno()), 0o600)
        fcntl.flock(index, fcntl.LOCK_SH)
        invalid = 0
        for line in index:
            try:
                row = _json(line)
                parts = row["path"].split("/")
                _check(
                    line.endswith(b"\n")
                    and 2 <= len(parts) <= 5
                    and parts[0] == "requests"
                    and all(k not in ("", ".", "..") and "\0" not in k for k in parts)
                )
                if run is None or run in parts[1:3]:
                    history[row["path"]].append(row)
            except (*_ERRORS, _Invalid):
                invalid += 1
        for key, versions in history.items():
            try:
                row = _verify(root, key, versions)
            except _Invalid as exc:
                problems[exc.args[0]] += 1
            except _ERRORS:
                problems["malformed_or_unavailable"] += 1
            else:
                verified.append(row)
                coverage = "detailed" if row["coverage"] == "full" else row["coverage"]
                groups[row.get("role", "unknown"), coverage].append(row)
    return {
        "archive": {
            "requests": len(history),
            "index_rows": sum(map(len, history.values())),
            "verified": len(verified),
            "invalid_index_rows": invalid,
            "integrity_failed": sum(problems.values()),
            "issues": dict(problems),
        },
        "overall": _stats(verified),
        "groups": [
            {"role": role, "coverage": coverage, **_stats(rows)}
            for (role, coverage), rows in sorted(groups.items())
        ],
        "notes": [
            "仅核对本地索引和回执的一致性，未独立核对原始日志或外部签名。",
            "错误率与 token 缺失率按已结束请求计算。未结束记录可能是运行中或归档不完整。",
            "request 优先使用轨迹时长，缺失时使用日志时长。首帧不含心跳，读超时要求已收到响应头。",
            "token 为已知用量，无法据此确定实际费用。",
        ],
    }


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default diagnostics can echo private command arguments.
        self.exit(2, "invalid arguments or private trace vault unavailable\n")


def main():
    parser = _Parser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                report(args.directory, run=args.run),
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (*_ERRORS, _Invalid):
        parser.error("private trace vault unavailable")


if __name__ == "__main__":
    main()
