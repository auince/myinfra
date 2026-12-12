"""Host-only bridge to optimization_tree. Never queue work or store a lease here."""

from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from threading import Event
import time
from typing import Protocol

from .config import IDENTITY
from .receipts import failure, success
from .registry import TREE_NAMES, valid_id, _valid_patch
from .tree_schema import ERRORS, TREE_TOOLS, VERSION


class Bound(Protocol):
    task_id: str
    tree_id: str
    actor_id: str
    scopes: set[str] | frozenset[str]

    def call(self, tool_name: str, arguments: dict) -> dict: ...


@dataclass(frozen=True, kw_only=True)
class TreeGrant:
    """An operator supplies an already scoped tree.bind handle for this attempt."""

    task_id: str
    run_id: str
    attempt_id: str
    state_dir: str
    tree_id: str
    bound: Bound = field(repr=False)
    _revoked: Event = field(default_factory=Event, init=False, repr=False, compare=False)

    def revoke(self):
        self._revoked.set()


def _valid_input(validator, args):
    if type(args) is not dict or not validator.is_valid(args):
        return False
    # Git paths in a patch follow source_apply. The core owns the actual
    # project allow-list, cost, duplicate, lease and evidence checks.
    for item in args.get("proposals", []):
        change = item["change"]
        if change["kind"] == "patch" and not _valid_patch(change["patch"]):
            return False
    return not (args.get("analysis", {}).get("decision") == "stop" and args.get("proposals"))


def _consistent(name, args, data):
    if name == "tree_status":
        cursor = args.get("cursor", 0)
        for event in data["events"]:
            if (event["task_id"] != data["task_id"] or event["tree_id"] != data["tree_id"]
                    or event["cursor"] <= cursor):
                return False
            cursor = event["cursor"]
        if "snapshot_cursor" in data or "has_more" in data:
            boundary = data.get("snapshot_cursor")
            if boundary is None or data.get("has_more") != (cursor < boundary):
                return False
        return (cursor == data["cursor"] and ("node_id" not in args or
                all(n["node_id"] == args["node_id"] for n in data["nodes"])))
    if name == "tree_claim_analysis" and data["claim"] is not None:
        claim = data["claim"]
        context = claim["context"]
        identity = {k: data[k] for k in ("version", "task_id", "tree_id")}
        parts = [identity, claim["node_id"], context["node"]["attempt_id"], context["result"]]
        digest = sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()
        return (digest == claim["result_digest"]
                and claim["node_id"] == context["node"]["node_id"] == context["path"][-1]["node_id"]
                and context["root"]["node_id"] == context["path"][0]["node_id"]
                and (context["result"]["status"] == "failed"
                     or context["result"]["revision_id"] == context["node"]["revision_id"]))
    if name == "tree_submit_analysis" and any(data[k] != args[k] for k in ("analysis_id", "node_id")):
        return False
    if "proposals" in args:
        return ([item["proposal_id"] for item in data["items"]]
                == [p["proposal_id"] for p in args["proposals"]])
    return True


class TreeAccess:
    def __init__(self, grant, config, error):
        # Keep the original 21-tool installation usable without the optional SDK.
        from jsonschema import Draft202012Validator, validators

        # JSON Schema treats 1.0 as an integer. The core expects JSON integer tokens.
        types = Draft202012Validator.TYPE_CHECKER.redefine("integer", lambda _, x: type(x) is int)
        validator = validators.extend(Draft202012Validator, type_checker=types)
        self.inputs = {k: validator(v.schema) for k, v in TREE_TOOLS.items()}
        self.outputs = {k: validator(v.data_schema) for k, v in TREE_TOOLS.items()}
        self.error = error
        self.grant = grant
        self.actor = grant.bound.actor_id
        self.scopes = frozenset(grant.bound.scopes)
        self.allowed = frozenset(config["allow_tools"])

    @classmethod
    def bind(cls, grant, config):
        if type(grant) is not TreeGrant or not set(TREE_NAMES).intersection(config["allow_tools"]):
            return None
        try:
            if (not valid_id(grant.tree_id) or not valid_id(grant.bound.actor_id)
                    or not callable(grant.bound.call)
                    or any(getattr(grant, key) != config[key] for key in IDENTITY)
                    or not Path(grant.state_dir).is_absolute()
                    or Path(grant.state_dir).resolve(strict=True) != Path(config["state_dir"])):
                return None
            error = import_module("agent_framework.optimization_tree").TreeError
            if not issubclass(error, Exception):
                return None
            access = cls(grant, config, error)
            if any(access.permitted(name) for name in TREE_NAMES):
                return access
        except Exception:
            # A missing or incompatible optional module must not disable legacy tools.
            return None
        return None

    def permitted(self, name):
        bound = self.grant.bound
        scope = TREE_TOOLS[name].scope
        try:
            return (not self.grant._revoked.is_set() and name in self.allowed
                    and bound.task_id == self.grant.task_id and bound.tree_id == self.grant.tree_id
                    and bound.actor_id == self.actor and scope in self.scopes and scope in bound.scopes)
        except Exception:
            return False

    def call(self, name, arguments, cancelled):
        def authorized():
            return self.permitted(name) and (name != "tree_submit_analysis"
                                             or not args.get("proposals") or self.permitted("tree_propose"))

        try:
            args = deepcopy(arguments)
            if not self.permitted(name):
                return failure("unavailable")
            if not _valid_input(self.inputs[name], args):
                return failure("invalid_arguments")
            if not authorized():
                return failure("unavailable")
            if cancelled():
                return failure("cancelled")
            # One core call even on retry. Only the core can resolve the original
            # intent atomically, including lease expiry and stop/resume races.
            data = deepcopy(self.grant.bound.call(name, deepcopy(args)))
            if not authorized():
                return failure("unavailable")
            if not TREE_TOOLS[name].writes and cancelled():
                return failure("cancelled")
            if not self.outputs[name].is_valid(data):
                return failure("backend_error")
            if (data["version"] != VERSION or data["task_id"] != self.grant.task_id
                    or data["tree_id"] != self.grant.tree_id or not _consistent(name, args, data)):
                return failure("invalid_evidence")
            # No NaN/Inf, malformed Unicode or unprojected backend values on stdout.
            json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
            if name == "tree_claim_analysis" and data["claim"] is not None:
                if data["claim"]["expires_at"] <= time.time():
                    return failure("stale_lease", ERRORS["stale_lease"])
            return success(**data)
        except self.error as exc:
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code in ERRORS:
                return failure(code, ERRORS[code])
            return failure("backend_error")
        except Exception:
            return failure("backend_error")
