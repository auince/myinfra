"""Host-only bridge to optimization_tree. Never queue work or store a lease here."""

from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from threading import Event
import time
from typing import Protocol

from .config import IDENTITY
from .receipts import failure, project, success
from .registry import TOOLS, TREE_NAMES, valid_id, _valid_patch
from .tree_schema import ERRORS, LOOP_TOOLS, TREE_TOOLS, VERSION


API_WRITES = frozenset({"tree_propose", "tree_claim_analysis", "tree_submit_analysis"})
READ_KEYS = ("continue_id", "repo_id", "revision_id")
LOOP_READS = {
    name: replace(TOOLS[name], required=(*TOOLS[name].required, "continue_id"),
                  outputs=(*TOOLS[name].outputs, *READ_KEYS))
    for name in ("source_list", "source_read")
}


class Reader(Protocol):
    def call(self, tool_name: str, arguments: dict) -> dict: ...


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
    # Host verification of the private API channel is separate from the
    # scheduler's verification that this actor owns the continuous tree.
    api_actor_id: str | None = None
    source_reader: Reader | None = field(default=None, repr=False)
    _revoked: Event = field(default_factory=Event, init=False, repr=False, compare=False)

    def revoke(self):
        self._revoked.set()

    @property
    def continuous(self):
        return (getattr(self.bound, "continuous", False) is not False
                or self.api_actor_id is not None or self.source_reader is not None)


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


def _digest(parts):
    return sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _consistent(name, args, data):
    if name == "tree_status":
        cursor = args.get("cursor", 0)
        for event in data["events"]:
            if (event["task_id"] != data["task_id"] or event["tree_id"] != data["tree_id"]
                    or event["cursor"] <= cursor):
                return False
            if event["kind"].startswith("planning_") and any(
                    event[key] is not None for key in ("node_id", "parent_node_id", "run_id", "attempt_id")):
                return False
            cursor = event["cursor"]
        if "snapshot_cursor" in data or "has_more" in data:
            boundary = data.get("snapshot_cursor")
            if boundary is None or data.get("has_more") != (cursor < boundary):
                return False
        return (cursor == data["cursor"] and ("node_id" not in args or
                all(n["node_id"] == args["node_id"] for n in data["nodes"])))
    if name == "tree_claim_analysis":
        if "continuation" in data or "continue_id" in args:
            reserve = data.get("continuation")
            return (data["claim"] is None and reserve is not None
                    and all(reserve[k] == args.get(k) for k in ("continue_id", "call_index")))
        claim = data["claim"]
        if claim is None:
            return True
        context = claim["context"]
        identity = {k: data[k] for k in ("version", "task_id", "tree_id")}
        if claim.get("kind") == "planning":
            parts = [identity, claim["planning_id"], claim["round"], context]
            return (claim["context_digest"] == _digest(parts) and
                    all(n["execution_state"] == "succeeded" and n["revision_id"]
                        for n in context["parents"]))
        parts = [identity, claim["node_id"], context["node"]["attempt_id"], context["result"]]
        return (_digest(parts) == claim["result_digest"]
                and claim["node_id"] == context["node"]["node_id"] == context["path"][-1]["node_id"]
                and context["root"]["node_id"] == context["path"][0]["node_id"]
                and (context["result"]["status"] == "failed"
                     or context["result"]["revision_id"] == context["node"]["revision_id"]))
    if name == "tree_submit_analysis" and any(data[k] != args[k] for k in ("analysis_id", "node_id")):
        return False
    if name == "tree_propose" and data.get("planning_id") != args.get("planning_id"):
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
        self.continuous = grant.continuous
        self.tools = LOOP_TOOLS if self.continuous else TREE_TOOLS
        self.inputs = {k: validator(v.schema) for k, v in self.tools.items()}
        self.outputs = {k: validator(v.data_schema) for k, v in self.tools.items()}
        self.error = error
        self.grant = grant
        self.actor = grant.bound.actor_id
        self.api = self.continuous and grant.bound.api_authorized is True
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
            module = import_module("agent_framework.optimization_tree")
            if grant.continuous and (type(grant.bound) is not module.BoundTree
                                     or grant.bound.continuous is not True):
                return None
            error = module.TreeError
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
        try:
            if (self.grant._revoked.is_set() or name not in self.allowed
                    or bound.task_id != self.grant.task_id or bound.tree_id != self.grant.tree_id
                    or bound.actor_id != self.actor or getattr(bound, "continuous", False) is not self.continuous):
                return False
            live = self.scopes.intersection(bound.scopes)
            if self.continuous:
                if name == "tree_control":
                    return bound.api_authorized is False and "control" in live
                if name in API_WRITES or name in LOOP_READS:
                    if not (self.api and self.grant.api_actor_id == self.actor and bound.api_authorized is True
                            and {"propose", "analyze"} <= live and API_WRITES <= self.allowed):
                        return False
                    if name in LOOP_READS:
                        return ("read" in live and "tree_status" in self.allowed
                                and callable(getattr(self.grant.source_reader, "call", None)))
            return self.tools[name].scope in live
        except Exception:
            return False

    def read(self, name, args, repos):
        # The host resolves a *live* lease to a permitted parent before opening
        # that node's source backend. Never fall back to the attempt's checkout.
        if name not in LOOP_READS or not self.permitted(name):
            return failure("unavailable")
        try:
            raw = self.grant.source_reader.call(name, deepcopy(args))
            if not self.permitted(name):
                return failure("unavailable")
            if raw["ok"] is False:
                code = raw["error"]["code"]
                return failure(code, ERRORS[code]) if code in ERRORS else failure("backend_error")
            if any(raw["data"].get(k) != args[k] for k in READ_KEYS):
                return failure("invalid_evidence")
            result = project(name, args, raw, repos)
            result["data"].update({k: args[k] for k in READ_KEYS})
            return result
        except Exception:
            return failure("backend_error")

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
            if not self.tools[name].writes and cancelled():
                return failure("cancelled")
            if not self.outputs[name].is_valid(data):
                return failure("backend_error")
            if (data["version"] != VERSION or data["task_id"] != self.grant.task_id
                    or data["tree_id"] != self.grant.tree_id or not _consistent(name, args, data)):
                return failure("invalid_evidence")
            # No NaN/Inf, malformed Unicode or unprojected backend values on stdout.
            json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
            if name == "tree_claim_analysis":
                lease = data["claim"] or data.get("continuation")
                if lease and lease["expires_at"] <= time.time():
                    return failure("stale_lease", ERRORS["stale_lease"])
            return success(**data)
        except self.error as exc:
            code = getattr(exc, "code", None)
            if isinstance(code, str) and code in ERRORS:
                return failure(code, ERRORS[code])
            return failure("backend_error")
        except Exception:
            return failure("backend_error")
