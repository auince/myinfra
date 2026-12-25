"""Archive local MyInfra receipts. Never contact a provider or execute a trial.

Run with --output PRIVATE_DIR ROOT [ROOT ...]. The private index.jsonl is
append-only. For each path use its last row. Repeating an unchanged scan adds
nothing. Only the live events stream may grow, by exact prefix extension.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

_FILES = ("request.json", "role.json", "memory.json", "proposal.json", "transport.json")
_TRACE = ("input.json", "events.jsonl", "summary.json")
_OPTIONAL_TRACE = ("reasoning.json", "output.json")
_SKIP = {
    "checkout",
    "checkouts",
    "vllm",
    "scratch",
    "build",
    "node_modules",
    "__pycache__",
    "api-trace",
}
_LIMIT = 64 * 1024 * 1024
_NOFOLLOW = os.O_NOFOLLOW | os.O_NONBLOCK
_HASH = re.compile("[0-9a-f]{64}")


def _require(ok):
    if not ok:
        raise ValueError("unsafe or inconsistent private archive")


def director_request(name, attempt):
    """Use the original request name for the first (zero-based) attempt."""
    return f"{name}-attempt{attempt + 1}" if attempt else name


def _request_path(relative, role):
    """Keep the same vault path even when a live director receipt is moved on retry."""
    if not relative or role.get("role") != "director" or "request" not in role:
        return relative
    request = role["request"]
    if request == relative[-1]:
        return relative
    _require(isinstance(request, str))
    match = re.fullmatch(r"(director[1-9][0-9]*)(?:-attempt([1-9][0-9]*))?", request)
    _require(match and match[2] != "1")
    _require(
        relative[-1] == match[1]
        or re.fullmatch(rf"failed-{match[1]}-(?:val)?[1-9][0-9]*", relative[-1])
    )
    return (*relative[:-1], request)


def _path(value):
    path = Path(value)
    _require(".." not in path.parts)
    path = path.absolute()
    _require(path.name and path.name not in (".", ".."))
    return path


def _private(info, mode):
    _require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == mode)


@contextmanager
def _directory(base, parts, *, create=False):
    # Resolve each component relative to the held parent, including ancestors
    # of user-provided paths. Never follow a swapped directory symlink.
    fd = os.dup(base) if base is not None else os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for i, name in enumerate(parts):
            _require(name not in (".", "..", "") and "/" not in name)
            if create:
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | _NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
            if create and (base is not None or i == len(parts) - 1):
                _private(os.fstat(fd), 0o700)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _file(folder, name, *, output=False):
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND if output else os.O_RDONLY
    fd = os.open(name, flags | _NOFOLLOW, 0o600, dir_fd=folder)
    with os.fdopen(fd, "a+b" if output else "rb") as stream:
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        if output:
            _private(info, 0o600)
        yield stream


def _read(folder, name):
    try:
        with _file(folder, name) as f:
            size = os.fstat(f.fileno()).st_size
            _require(size <= _LIMIT)
            data = f.read(size)
    except FileNotFoundError:
        return None
    return data


def _receipts(folder):
    files, objects, pending = {}, {}, []

    def add(base, name, prefix=""):
        raw = _read(base, name)
        if raw is None:
            return
        key = prefix + name
        if name == "events.jsonl":
            # A writer may be in the middle of its next event.
            if raw and not raw.endswith(b"\n"):
                pending.append(key)
                raw = raw[: raw.rfind(b"\n") + 1]
        else:
            try:
                obj = json.loads(raw)
            except (ValueError, UnicodeError):
                pending.append(key)
                return
            _require(isinstance(obj, dict))
            _require(
                not (
                    {"authorization", "api_key", "openai_api_key", "password", "headers"}
                    & {k.lower() for k in obj}
                )
            )
            objects[key] = obj
        files[key] = raw

    # The summary is written after both the last event and the final receipt.
    # Reading it first avoids freezing a prefix if a call ends during the scan.
    try:
        with _directory(folder, ("api-trace",)) as trace:
            for name in reversed(_TRACE):
                add(trace, name, "api-trace/")
            for name in _OPTIONAL_TRACE:
                add(trace, name, "api-trace/")
    except FileNotFoundError:
        pass
    for name in _FILES:
        add(folder, name)
    return files, objects, pending


def _jobs(fd, relative=(), only_run=None):
    if only_run is not None:
        with _directory(fd, (only_run,)) as child:
            yield from _jobs(child, (only_run,))
        return
    try:
        os.stat("request.json", dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        yield relative, _receipts(fd)
        return
    if len(relative) >= 3:
        return
    with os.scandir(fd) as scan:
        names = []
        for entry in scan:
            if relative and entry.name == ".git":
                return
            if (
                not entry.name.startswith(".")
                and entry.name not in _SKIP
                and entry.is_dir(follow_symlinks=False)
            ):
                names.append(entry.name)
    for name in sorted(names):
        try:
            with _directory(fd, (name,)) as child:
                yield from _jobs(child, (*relative, name))
        except FileNotFoundError:
            continue


def _journal(root, tree):
    # Project only timestamps, a bounded role and the node verdict. Never
    # archive journal lines, messages, hardware identifiers or free-form text.
    stats = defaultdict(dict)
    try:
        with _directory(root, tree) as folder, _file(folder, "journal.jsonl") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    if line.endswith(b"\n"):
                        raise
                    break
                _require(isinstance(row, dict))
                event, stamp = row.get("event"), row.get("ts_ns")
                if type(stamp) is not int or stamp <= 0:
                    continue
                if event in ("api.start", "api.end"):
                    key = row.get("request")
                    if not isinstance(key, str):
                        continue
                    info = stats[key]
                    info["start_ns" if event == "api.start" else "end_ns"] = stamp
                    if row.get("role") in ("director", "optimizer"):
                        info["role"] = row["role"]
                elif event in ("node.finished", "planning.start", "device.start", "device.end"):
                    key = row.get("node")
                    if not isinstance(key, str):
                        continue
                    info = stats[key]
                    info[event.replace(".", "_") + "_ns"] = stamp
                    if event == "node.finished" and row.get("status") in (
                        "PASS",
                        "REJECT",
                        "INVALID",
                        "BUILD_REJECT",
                    ):
                        info["node_status"] = row["status"]
    except FileNotFoundError:
        pass
    return stats


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _record(path, rel, journal, files, objects, pending):
    role = objects.get("role.json", {})
    summary = objects.get("api-trace/summary.json", {})
    trace = ["api-trace/" + n for n in _TRACE]
    missing = [n for n in trace if n not in files]
    coverage = "full" if not missing and not pending else "partial"
    if len(missing) == len(trace) and not pending:
        coverage = "legacy"
    request = "/".join(rel)
    info = dict(journal.get(request, {}))
    if len(rel) == 2 and (m := re.fullmatch(r"round([1-9][0-9]*)-call[0-9]+", rel[1])):
        candidate = rel[0].lower() + "r" + m[1]
        if candidate in journal or re.fullmatch("[A-Z][0-9]{6,9}", rel[0]):
            info.update(node=candidate, **journal.get(candidate, {}))
    if role.get("role") in ("director", "optimizer"):
        info.setdefault("role", role["role"])
    for obj, field in ((role, "skill_sha256"), (objects.get("request.json", {}), "prompt_sha256")):
        if isinstance(obj.get(field), str) and _HASH.fullmatch(obj[field]):
            info[field] = obj[field]
    start, end = info.get("start_ns"), info.get("end_ns")
    if start and end and end >= start:
        info["latency_ns"] = end - start
    for key in (
        "duration_ns",
        "first_text_ns",
        "first_event_ns",
        "headers_ns",
        "http_status",
        "request_bytes",
        "output_bytes",
        "events",
        "start_ns",
        "end_ns",
    ):
        if type(summary.get(key)) is int and summary[key] >= 0:
            info["trace_" + key if key in ("start_ns", "end_ns") else key] = summary[key]
    if summary.get("fault") in ("timeout", "network", "protocol"):
        info["fault"] = summary["fault"]
    if isinstance(summary.get("usage"), dict):
        info["usage"] = {
            k: v
            for k, v in summary["usage"].items()
            if k
            in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cached_tokens",
                "reasoning_tokens",
            )
            and type(v) is int
            and v >= 0
        }
    success, failed = "proposal.json" in objects, "transport.json" in objects
    if failed or summary.get("status") == "failed":
        code = objects.get("transport.json", {}).get("reason", summary.get("reason"))
        if isinstance(code, str) and re.fullmatch("[a-z][a-z0-9_]{0,79}", code):
            info["error_class"] = code
    status = "completed" if success else "failed" if failed else "incomplete"
    terminal = summary.get("status")
    if success and failed:
        status = "inconsistent"
    elif (
        pending
        or (start and not end)
        or (coverage != "legacy" and terminal not in ("completed", "failed"))
    ):
        status = "incomplete"
    elif terminal and status != "incomplete" and terminal != status:
        status = "inconsistent"
    digests = {name: _sha(raw) for name, raw in files.items()}
    for name, field in (
        ("api-trace/input.json", "input_sha256"),
        ("api-trace/events.jsonl", "events_sha256"),
        ("api-trace/reasoning.json", "reasoning_sha256"),
        ("api-trace/output.json", "output_json_sha256"),
    ):
        if name in digests and field in summary and summary[field] != digests[name]:
            status = "inconsistent"
    if success and "output_sha256" in summary:
        answer = objects["proposal.json"].get("text")
        if not isinstance(answer, str) or _sha(answer.encode()) != summary["output_sha256"]:
            status = "inconsistent"
    return {
        "path": path,
        "request": request,
        "coverage": coverage,
        "status": status,
        "missing_trace": missing,
        "pending_files": pending,
        "files": digests,
        **info,
    }


def _copy(folder, name, raw, grow):
    with _file(folder, name, output=True) as stream:
        stream.seek(0)
        old = stream.read(len(raw) + 1)
        if old == raw:
            return
        _require(not old or (grow and raw.startswith(old)))
        stream.write(raw[len(old) :])
        stream.flush()
        os.fsync(stream.fileno())


def archive(output, roots, *, only_run=None):
    """Synchronize trusted run parents into a disjoint private directory."""
    if only_run is not None:
        _require(isinstance(only_run, str) and re.fullmatch(r"[A-Z][0-9]{1,4}", only_run))
    output = _path(output)
    roots = [_path(p) for p in roots]
    _require(roots and len({r.name for r in roots}) == len(roots))
    _require(all(not output.is_relative_to(r) and not r.is_relative_to(output) for r in roots))
    counts = Counter(requests=0)
    with (
        _directory(None, output.parts[1:], create=True) as dest,
        _file(dest, "index.jsonl", output=True) as index,
    ):
        fcntl.flock(index, fcntl.LOCK_EX)
        index.seek(0)
        latest = {}
        for line in index:
            _require(line.endswith(b"\n"))
            record = json.loads(line)
            latest[record["path"]] = record
        for root in roots:
            journals = {}
            with _directory(None, root.parts[1:]) as src:
                for relative, (files, objects, pending) in _jobs(src, only_run=only_run):
                    relative = _request_path(relative, objects.get("role.json", {}))
                    # Optimizers live one level below the council. Standalone
                    # calls with no matching journal carry no invented timing.
                    depth = (
                        2
                        if len(relative) >= 2
                        and re.fullmatch("[A-Z][0-9]{6,9}", relative[-2])
                        and re.fullmatch("round[0-9]+-call[0-9]+", relative[-1])
                        else 1
                    )
                    tree, rel = relative[:-depth], relative[-depth:]
                    if tree not in journals:
                        journals[tree] = _journal(src, tree)
                    parts = ("requests", root.name, *relative)
                    path = "/".join(parts)
                    row = _record(path, rel, journals[tree], files, objects, pending)
                    row["root_sha256"] = _sha(os.fsencode(root))
                    old = latest.get(path)
                    if old:
                        _require(old["root_sha256"] == row["root_sha256"])
                        for name, digest in old["files"].items():
                            _require(name in files)
                            if (
                                name != "api-trace/events.jsonl"
                                or "api-trace/summary.json" in old["files"]
                            ):
                                _require(row["files"][name] == digest)
                    with _directory(dest, parts, create=True) as folder:
                        for name, raw in files.items():
                            if name.startswith("api-trace/"):
                                with _directory(folder, ("api-trace",), create=True) as trace:
                                    _copy(trace, name.split("/")[1], raw, name.endswith(".jsonl"))
                            else:
                                _copy(folder, name, raw, False)
                    counts["requests"] += 1
                    counts[row["status"]] += 1
                    counts[row["coverage"]] += 1
                    if old != row:
                        index.write((json.dumps(row, sort_keys=True) + "\n").encode())
                        index.flush()
                        os.fsync(index.fileno())
                        counts["updated" if old else "added"] += 1
                    else:
                        counts["unchanged"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(archive(args.output, args.roots), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        parser.error("archive refused unsafe, conflicting or malformed input")


if __name__ == "__main__":
    main()
