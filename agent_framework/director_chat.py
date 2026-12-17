"""Task-local Director mailbox. A state change appends a new version of the same ID."""

import fcntl
import json
import math
import os
import re
import stat
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from .redaction import PRIVATE_KEY as _PRIVATE, PRIVATE_VALUE

_FILE = "director_chat.jsonl"
_LOCK = threading.RLock()
_SECRET = re.compile(
    PRIVATE_VALUE.pattern + r"|\b[\w+.-]+://[^\s]+|(?:api\.key|config\.toml)\b", re.I | re.S,
)
_PATH = re.compile(r"(?<![\w.])(?:[A-Za-z]:[\\/]|~?/|\.\.[\\/])[^\s\"'<>]+")
_ROLES = {"user", "director"}
_KINDS = {"guidance", "chat"}
_STATES = {"queued", "applied", "answered"}


def clean_text(text):
    if not isinstance(text, str):
        raise ValueError("expected text")
    text = "".join(c for c in text[:8192] if c in "\n\t" or not unicodedata.category(c).startswith("C"))
    return _PATH.sub("[path]", _SECRET.sub("[redacted]", text)).strip()[:2000]


def public_data(value, depth=0):
    """Filter untrusted metadata on both sides of the mailbox."""
    if depth > 10:
        return None
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {k: public_data(v, depth + 1) for k, v in value.items()
                if isinstance(k, str) and not _PRIVATE.search(k) and clean_text(k) == k}
    if isinstance(value, (list, tuple)):
        return [public_data(v, depth + 1) for v in value]
    if isinstance(value, (int, bool)) or isinstance(value, float) and math.isfinite(value):
        return value
    return None


def run_populated(directory):
    """Allow pre-run guidance without permitting an existing run to be reused."""
    return directory.exists() and any(
        p.name != _FILE or p.is_symlink() or not p.is_file() for p in directory.iterdir()
    )


@contextmanager
def _locked(directory, create=False):
    path = Path(directory) / _FILE
    with _LOCK:
        flags = os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
        if create:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags |= os.O_CREAT
        try:
            fd = os.open(path, flags, 0o600)
        except FileNotFoundError:
            yield None
            return
        with os.fdopen(fd, "a+b") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("unsafe mailbox")
            fcntl.flock(fd, fcntl.LOCK_EX)
            if stat.S_IMODE(info.st_mode) != 0o600:
                os.fchmod(fd, 0o600)
            stream.seek(0)
            yield stream
            stream.flush()


def _messages(stream):
    rows = {}
    if stream is not None:
        for line in stream:
            try:
                row = json.loads(line)
                if row["role"] in _ROLES and row["kind"] in _KINDS and row["status"] in _STATES:
                    item = {k: row[k] for k in ("id", "ts", "role", "kind", "text", "status",
                                                "applied_round", "applied_node", "meta")}
                    if (isinstance(item["id"], str) and isinstance(item["text"], str)
                            and isinstance(item["ts"], (float, int)) and isinstance(item["meta"], dict)):
                        if isinstance(row.get("adoptions"), list):
                            item["adoptions"] = [
                                dict(node_id=ref["node_id"], round=ref["round"])
                                for ref in row["adoptions"] if isinstance(ref, dict)
                                and isinstance(ref.get("node_id"), str)
                                and type(ref.get("round")) is int and ref["round"] > 0
                            ]
                        rows[item["id"]] = public_data(item)
            except (ValueError, KeyError, TypeError, RecursionError):
                continue
    return list(rows.values())


def _write(stream, entry):
    stream.seek(0, os.SEEK_END)
    if stream.tell():
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":  # Leave a torn last record isolated.
            stream.write(b"\n")
    stream.write((json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode())


def append_message(task_dir, role, text, *, kind="guidance", status="queued", meta=None) -> dict:
    text = clean_text(text)
    if not text or role not in _ROLES or kind not in _KINDS or status not in _STATES:
        raise ValueError("invalid message")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("expected metadata object")
    with _locked(task_dir, create=True) as stream:
        entry = dict(id=uuid.uuid4().hex, ts=time.time(), role=role, kind=kind, text=text,
                     status=status, applied_round=None, applied_node=None, meta=public_data(meta or {}))
        _write(stream, entry)
        return entry


def list_messages(task_dir) -> list[dict]:
    with _locked(task_dir) as stream:
        return _messages(stream)


def _queued(row):
    return row["role"] == "user" and row["kind"] == "guidance" and row["status"] == "queued"


def pending_guidance(task_dir, *, limit=8) -> list[dict]:
    return [m for m in list_messages(task_dir) if _queued(m)][:max(0, limit)]


def mark_guidance_applied(task_dir, message_ids, *, round_idx=None, node_id=None) -> int:
    if round_idx is not None and type(round_idx) is not int:
        raise ValueError("expected round index")
    ids = set(message_ids)
    count = 0
    with _locked(task_dir) as stream:
        for row in _messages(stream):
            if _queued(row) and row["id"] in ids:
                row.update(status="applied", applied_round=round_idx,
                           applied_node=clean_text(node_id) if node_id else None)
                _write(stream, row)
                count += 1
    return count


def peek_guidance(work, context):
    """Attach queued messages once, retaining wave guidance across turns."""
    messages = pending_guidance(work)
    if messages:
        existing = context.get("user_guidance", [])
        seen = {m["id"] for m in existing}
        context["user_guidance"] = [*existing, *(m for m in messages if m["id"] not in seen)]
    return [m["id"] for m in messages]


def ack_guidance(work, ids, round_idx, node_id):
    """Acknowledge exactly the messages delivered by a successful request."""
    return mark_guidance_applied(work, ids, round_idx=round_idx, node_id=node_id) if ids else 0


class _GuidanceReceipt(NamedTuple):
    node_id: str
    round_idx: int
    sent: tuple
    adopted: tuple


def guidance_receipt(context, adopted_ids):
    """Freeze only IDs visible in this optimizer request. A later arrival is ineligible."""
    sent = tuple(item["id"] for item in context.get("user_guidance", ())
                 if item.get("role") == "user" and item.get("kind") == "guidance")
    if (not isinstance(adopted_ids, list)
            or not all(isinstance(key, str) and key in sent for key in adopted_ids)
            or len(set(adopted_ids)) != len(adopted_ids)):
        raise ValueError("adopted_guidance_ids must be distinct IDs from this request's user_guidance")
    if sent:
        return _GuidanceReceipt(context.get("node_id"), context.get("round"), sent, tuple(adopted_ids))


def commit_guidance(work, row, receipt):
    """After overlay validation, atomically bind an explicit adoption to this candidate."""
    if not receipt:
        return
    node, idx = row["node_id"], row["round"]
    if (not isinstance(node, str) or not node or type(idx) is not int or idx < 1
            or receipt.node_id != node or type(receipt.round_idx) is not int or receipt.round_idx != idx):
        raise ValueError("guidance receipt belongs to a different candidate")
    binding = dict(node_id=node, round=idx)
    adopted = []
    with _locked(work) as stream:
        for message in _messages(stream):
            key = message["id"]
            if (key not in receipt.sent or message["role"] != "user" or message["kind"] != "guidance"
                    or message["status"] not in ("queued", "applied")):
                continue
            changed = _queued(message)
            if changed:
                message.update(status="applied", applied_round=idx, applied_node=node)
            if key in receipt.adopted:
                adopted.append(key)
                refs = message.setdefault("adoptions", [])
                if binding not in refs:
                    refs.append(binding)
                    changed = True
            if changed:
                _write(stream, message)
    if adopted:
        row["adopted_guidance_ids"] = adopted
