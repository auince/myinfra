"""Optional private Responses flight recorder; never record auth or raw errors.

private-v1 keeps metadata/events/input only.
private-v2 additionally records verbatim reasoning items (reasoning.json) and
sanitized completed response objects (output.json).
"""

import hashlib
import json
import os
import stat
import time
from pathlib import Path

_KINDS = frozenset(
    "response.created response.queued response.in_progress response.output_item.added "
    "response.content_part.added response.output_text.delta response.output_text.done "
    "response.reasoning_text.delta response.reasoning_text.done "
    "response.reasoning_summary_text.delta response.reasoning_summary_text.done "
    "response.content_part.done response.output_item.done response.completed "
    "response.incomplete response.failed error".split()
)
_MODES = frozenset({b"private-v1", b"private-v2"})
_RESPONSE_FIELDS = (
    "id",
    "object",
    "created_at",
    "model",
    "status",
    "output",
    "usage",
    "service_tier",
    "incomplete_details",
    "error",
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


def _mode(directory):
    """An explicit server-side marker opts in, never a field from a model or prompt."""
    flag = Path(directory) / "api-trace.enabled"
    if not os.path.lexists(flag):
        return None
    info = flag.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
        or info.st_size > 32
    ):
        raise PermissionError("invalid private trace setting")
    value = flag.read_bytes().strip()
    if value not in _MODES:
        raise PermissionError("invalid private trace setting")
    return value.decode("ascii")


def enabled(directory):
    """Return True when private-v1 or private-v2 tracing is enabled."""
    return _mode(directory) is not None


def capture_reasoning(directory):
    """Return True when verbatim reasoning/response capture (private-v2) is enabled."""
    return _mode(directory) == "private-v2"


def extract_reasoning(response):
    """Extract verbatim reasoning items and concatenated text from a Responses object."""
    items = []
    texts = []
    summary_texts = []
    for item in (response.get("output") or []) if isinstance(response, dict) else ():
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            continue
        content = []
        for part in item.get("content") or ():
            if isinstance(part, dict):
                txt = part.get("text")
                content.append(dict(type=part.get("type"), text=txt))
                if isinstance(txt, str) and txt:
                    texts.append(txt)
            elif isinstance(part, str):
                content.append(dict(type="reasoning_text", text=part))
                if part:
                    texts.append(part)
        summary = []
        for part in item.get("summary") or ():
            if isinstance(part, dict):
                txt = part.get("text")
                summary.append(dict(type=part.get("type"), text=txt))
                if isinstance(txt, str) and txt:
                    summary_texts.append(txt)
            elif isinstance(part, str):
                summary.append(dict(type="summary_text", text=part))
                if part:
                    summary_texts.append(part)
        items.append(
            dict(
                id=item.get("id"),
                status=item.get("status"),
                summary=summary,
                content=content,
            )
        )
    text = "\n\n".join(texts if texts else summary_texts)
    return dict(items=items, text=text, chars=len(text), item_count=len(items))


def _sanitize_response(response):
    if not isinstance(response, dict):
        return {}
    return {k: response[k] for k in _RESPONSE_FIELDS if k in response}


def begin(directory, work, body, endpoint, payload):
    mode = _mode(directory)
    if mode is None:
        return None
    return Trace(
        Path(work) / "api-trace",
        body,
        endpoint,
        payload,
        capture_reasoning=(mode == "private-v2"),
    )


class Trace:
    def __init__(self, root, body, endpoint, payload, *, capture_reasoning=False):
        root.mkdir(mode=0o700)
        self.root = root
        self.capture_reasoning = bool(capture_reasoning)
        self.meta = dict(
            schema=2 if self.capture_reasoning else 1,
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
        if self.capture_reasoning:
            self.meta["first_reasoning_ns"] = None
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
        if (
            self.capture_reasoning
            and kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta")
            and self.meta.get("first_reasoning_ns") is None
        ):
            self.meta["first_reasoning_ns"] = stamp
        if kind == "response.output_text.delta" and self.meta["first_text_ns"] is None:
            self.meta["first_text_ns"] = stamp
        response = event.get("response") if isinstance(event, dict) else None
        if isinstance(response, dict):
            self.meta["usage"].update(_usage(response.get("usage")))

    def finish(self, *, reason=None, answer=None, http=None, fault=None, response=None):
        # Use only local, classified labels. Completed text is already in proposal.json.
        if http is not None:
            self.meta["http_status"] = http
        if answer is not None:
            self.meta["output_sha256"] = _sha(answer.encode())
            self.meta["output_bytes"] = len(answer.encode())
        if self.capture_reasoning and isinstance(response, dict):
            extracted = extract_reasoning(response)
            reasoning_payload = dict(
                schema=1,
                response_id=response.get("id"),
                model=response.get("model"),
                status=response.get("status"),
                items=extracted["items"],
                text=extracted["text"],
                chars=extracted["chars"],
                item_count=extracted["item_count"],
                usage=_usage(response.get("usage")),
            )
            self.meta["reasoning_sha256"] = _write(self.root / "reasoning.json", reasoning_payload)
            self.meta["reasoning_chars"] = extracted["chars"]
            self.meta["has_reasoning"] = bool(extracted["chars"])
            self.meta["output_json_sha256"] = _write(
                self.root / "output.json", _sanitize_response(response)
            )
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
