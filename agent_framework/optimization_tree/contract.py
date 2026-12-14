"""Public input vocabulary. The host alone supplies plans, resources and results."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re

VERSION = "optimization-tree-v1"
ROOT_NODE_ID = "root"
SCOPES = {
    "tree_status": "read",
    "tree_propose": "propose",
    "tree_claim_analysis": "analyze",
    "tree_submit_analysis": "analyze",
    "tree_control": "control",
}
PARENT = {"parent_node_id", "parent_revision_id"}
PROPOSAL = {"proposal_id", "hypothesis", "change", "expected", "risk", "validation", "priority"}


class TreeError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def require(condition, code="invalid_arguments"):
    if not condition:
        raise TreeError(code)


def encode(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError):
        raise TreeError("invalid_arguments") from None


def digest(obj):
    return sha256(encode(obj).encode()).hexdigest()


def identifier(value):
    require(type(value) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}", value))


def integer(value, low, high=2**53 - 1):
    require(type(value) is int and low <= value <= high)


def number(value, *, positive=False):
    require(type(value) in (int, float) and 0 <= value <= 1e100 and math.isfinite(value))
    if positive:
        require(value >= 1e-100)


def text(value, limit=2048):
    require(type(value) is str and 0 < len(value) <= limit and value.strip()
            and not re.search(r"[\0\ud800-\udfff]", value))


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == names)


def scalar(value):
    if type(value) is str:
        text(value)
    elif type(value) is not bool:
        integer(value, -(2**53 - 1))


def evidence(ids):
    require(type(ids) is list and len(ids) <= 32)
    for key in ids:
        identifier(key)
    require(len(ids) == len(set(ids)))


def patch_headers(patch):
    """Reject host paths early. The revision backend still verifies the entire patch."""
    text(patch, 262144)
    require(patch.startswith(("diff --git ", "--- a/")))

    def relative(path):
        require(not re.search(r"[\x00-\x1f\x7f\\:]", path)
                and all(p.casefold() not in {"", ".", "..", ".git"} for p in path.split("/")))

    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            old, sep, new = line[11:].partition(" b/")
            require(sep and old.startswith("a/"))
            relative(old[2:])
            relative(new)
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0]
            if path != "/dev/null":
                require(path.startswith(("a/", "b/")))
                relative(path[2:])
        if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            relative(line.split(" ", 2)[2])


def validate_parent(obj):
    for key in PARENT:
        identifier(obj[key])


def validate_proposal(item, child=False):
    fields(item, PROPOSAL | PARENT if child else PROPOSAL)
    if child:
        validate_parent(item)
    identifier(item["proposal_id"])
    integer(item["priority"], 0, 100)
    for key in ("hypothesis", "expected", "risk", "validation"):
        text(item[key])
    change = item["change"]
    require(type(change) is dict)
    if change.get("kind") == "patch":
        fields(change, {"kind", "repo_id", "patch"})
        identifier(change["repo_id"])
        patch_headers(change["patch"])
    else:
        fields(change, {"kind", "key", "value"})
        require(change["kind"] == "config")
        identifier(change["key"])
        scalar(change["value"])


def validate_analysis(obj):
    fields(obj, {"findings", "decision", "next_steps", "evidence_ids"})
    text(obj["findings"])
    text(obj["next_steps"])
    require(obj["decision"] in ("stop", "explore", "diagnose"))
    evidence(obj["evidence_ids"])


@dataclass(frozen=True)
class Continuous:
    api_actor_id: str
    backoff_seconds: float = 1.0

    def __post_init__(self):
        identifier(self.api_actor_id)
        number(self.backoff_seconds, positive=True)


def validate_digest(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def validate(tool, args, scopes, *, continuous=False):
    require(type(tool) is str and tool in SCOPES and SCOPES[tool] in scopes, "unavailable")
    require(type(args) is dict)
    if tool == "tree_status":
        require(args.keys() <= {"node_id", "cursor", "wait_ms"})
        if "node_id" in args:
            identifier(args["node_id"])
        integer(args.get("cursor", 0), 0)
        integer(args.get("wait_ms", 0), 0, 5000)
        return
    identifier(args.get("request_id"))
    if tool == "tree_control":
        fields(args, {"request_id", "action"})
        require(args["action"] in ("stop", "resume"))
        return
    if tool == "tree_claim_analysis":
        if continuous and "continue_id" in args:
            fields(args, {"request_id", "continue_id", "call_index"})
            identifier(args["continue_id"])
            integer(args["call_index"], 2)
        else:
            fields(args, {"request_id"})
        return
    common = {"request_id", "proposals"}
    if continuous and "call_index" in args:
        integer(args["call_index"], 2)
        common.add("call_index")
    child = tool == "tree_submit_analysis"
    proposals = args.get("proposals")
    require(type(proposals) is list and len(proposals) <= 16)
    failure = continuous and args.get("outcome") in ("empty", "invalid", "temporary")
    require(not failure or not proposals)
    if child:
        fields(args, common | {"analysis_id", "node_id", "result_digest",
                               "outcome" if failure else "analysis"})
        identifier(args["analysis_id"])
        identifier(args["node_id"])
        validate_digest(args["result_digest"])
        if not failure:
            validate_analysis(args["analysis"])
            require(not proposals or args["analysis"]["decision"] != "stop")
        require(not proposals or "propose" in scopes, "unavailable")
    else:
        if continuous:
            require("planning_id" in args, "unavailable")
            fields(args, common | PARENT | {"planning_id", "context_digest", "outcome"})
            identifier(args["planning_id"])
            validate_digest(args["context_digest"])
            require(failure or (args["outcome"] == "proposed" and proposals))
        else:
            fields(args, common | PARENT)
            require(proposals)
        validate_parent(args)
    for proposal in proposals:
        validate_proposal(proposal, child)


def validate_result(result):
    fields(result, {"status", "revision_id", "score", "summary", "evidence_ids", "gpu_seconds"})
    number(result["gpu_seconds"])
    evidence(result["evidence_ids"])
    text(result["summary"])
    if result["status"] == "succeeded":
        identifier(result["revision_id"])
        number(result["score"], positive=True)
        require(result["evidence_ids"], "invalid_evidence")
    else:
        require(result["status"] == "failed" and result["score"] is None
                and result["revision_id"] is None)


@dataclass(frozen=True)
class Budget:
    nodes: int
    depth: int
    parallel: int
    analyses: int
    wall_seconds: float
    gpu_seconds: float
    model_calls: int

    def __post_init__(self):
        integer(self.nodes, 1)
        integer(self.depth, 1)
        integer(self.parallel, 1)
        integer(self.analyses, 1)
        number(self.wall_seconds, positive=True)
        number(self.gpu_seconds)
        integer(self.model_calls, 0)


def validate_projection(projection, result, ancestors):
    rollback = {"rollback_node_id", "rollback_revision_id", "rollback_evidence_ids"}
    require(type(projection) is dict and projection.keys() <= rollback | {"change_summary", "failure_reason"})
    if "change_summary" in projection:
        text(projection["change_summary"])
    if "failure_reason" in projection:
        require(result["status"] == "failed")
        text(projection["failure_reason"])
    if projection.keys() & rollback:
        require(rollback <= projection.keys() and result["status"] == "failed")
        ids = projection["rollback_evidence_ids"]
        evidence(ids)
        require(ids and set(ids) <= set(result["evidence_ids"]), "invalid_evidence")
        require(any(p["node_id"] == projection["rollback_node_id"]
                    and p["revision_id"] == projection["rollback_revision_id"]
                    and p["execution_state"] == "succeeded" for p in ancestors), "stale_revision")
