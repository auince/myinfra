"""Optional private Responses flight recorder; never record auth, raw errors or reasoning."""

import hashlib
import json
import os
import stat
import time
from pathlib import Path

_KINDS = frozenset(
    "response.created response.queued response.in_progress response.output_item.added "
    "response.content_part.added response.output_text.delta response.output_text.done "
    "response.content_part.done response.output_item.done response.completed "
    "response.incomplete response.failed error".split()
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    with path.open("xb") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    return _sha(data)


def _usage(record):
    out = {}
    if not isinstance(record, dict):
        return out
    for k in ("input_tokens", "output_tokens", "total_tokens"):
        n = record.get(k)
        if type(n) is int and n >= 0:
            out[k] = n
    for key, field in (
        ("input_tokens_details", "cached_tokens"),
        ("output_tokens_details", "reasoning_tokens"),
    ):
        inner = record.get(key)
        if isinstance(inner, dict) and type(inner.get(field)) is int and inner[field] >= 0:
            out[field] = inner[field]
    return out


def enabled(directory):
    """An explicit server-side marker opts in, never a field from a model or prompt."""
    flag = Path(directory) / "api-trace.enabled"
    if not os.path.lexists(flag):
        return False
    info = flag.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
        or info.st_size > 32
        or flag.read_bytes().strip() != b"private-v1"
    ):
        raise PermissionError("invalid private trace setting")
    return True


def begin(directory, work, body, endpoint, payload):
    if not enabled(directory):
        return None
    return Trace(Path(work) / "api-trace", body, endpoint, payload)


class Trace:
    def __init__(self, root, body, endpoint, payload):
        root.mkdir(mode=0o700)
        self.root = root
        self.meta = dict(
            schema=1,
            endpoint_sha256=_sha(endpoint.encode()),
            request_sha256=_sha(payload),
            request_bytes=len(payload),
            input_sha256=_write(root / "input.json", body),
            model=body["model"],
            service_tier=body.get("service_tier"),
            retry=False,
            first_event_ns=None,
            first_text_ns=None,
            usage={},
        )
        self.events = (root / "events.jsonl").open("xb", buffering=0)
        os.fchmod(self.events.fileno(), 0o600)
        self.digest = hashlib.sha256()
        self.count = 0
        self.origin = time.monotonic_ns()
        self.meta["start_ns"] = time.time_ns()
        self.event("post")

    def event(self, kind, **fields):
        elapsed = time.monotonic_ns() - self.origin
        data = (
            json.dumps(
                dict(seq=self.count, elapsed_ns=elapsed, kind=kind, **fields), sort_keys=True
            ).encode()
            + b"\n"
        )
        if self.events.write(data) != len(data):
            raise OSError("incomplete private trace")
        self.digest.update(data)
        self.count += 1
        return elapsed

    def headers(self, stream):
        status = getattr(stream, "status", None)
        mime = stream.headers.get_content_type()
        self.meta["http_status"] = status if type(status) is int else None
        self.meta["headers_ns"] = self.event(
            "headers",
            status=self.meta["http_status"],
            mime=mime if mime in ("text/event-stream", "application/json") else "other",
        )

    def frame(self, event, size):
        name = event.get("type") if isinstance(event, dict) else None
        kind = name if type(name) is str and name in _KINDS else "other"
        stamp = self.event(kind, bytes=size)
        if self.meta["first_event_ns"] is None:
            self.meta["first_event_ns"] = stamp
        if kind == "response.output_text.delta" and self.meta["first_text_ns"] is None:
            self.meta["first_text_ns"] = stamp
        response = event.get("response") if isinstance(event, dict) else None
        if isinstance(response, dict):
            self.meta["usage"].update(_usage(response.get("usage")))

    def finish(self, *, reason=None, answer=None, http=None, fault=None):
        # Use only local, classified labels. Completed text is already in proposal.json.
        if http is not None:
            self.meta["http_status"] = http
        if answer is not None:
            self.meta["output_sha256"] = _sha(answer.encode())
            self.meta["output_bytes"] = len(answer.encode())
        status = "failed" if reason else "completed"
        try:
            duration = self.event(status, reason=reason, fault=fault)
            os.fsync(self.events.fileno())
        finally:
            self.events.close()
        self.meta.update(
            status=status,
            reason=reason,
            fault=fault,
            duration_ns=duration,
            end_ns=time.time_ns(),
            events=self.count,
            events_sha256=self.digest.hexdigest(),
        )
        _write(self.root / "summary.json", self.meta)
