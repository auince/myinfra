"""Common host invariants. Importing them never loads an execution backend."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCOPES = {"read", "propose", "analyze"}
ALLOWED = ("tree_status", "tree_propose", "tree_claim_analysis", "tree_submit_analysis")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def checked(backend, tool, **args):
    result = backend.call(tool, args)
    require(result.get("ok") is True, tool)
    return result["data"]
