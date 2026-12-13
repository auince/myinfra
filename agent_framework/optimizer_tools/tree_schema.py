"""Wire shape for optimization-tree-v1. Scheduling and evidence ownership belong to the core."""

from dataclasses import dataclass, replace

from .registry import DIGEST, FIELDS, ID, MESSAGES, receipt_schema


VERSION = "optimization-tree-v1"
LOOP_VERSION = "continuous-v1"
ERRORS = {**MESSAGES, "stale_lease": "The lease is no longer current.",
          "stopped": "The optimization tree is not running."}


def obj(*, optional=(), **properties):
    return {"type": "object", "additionalProperties": False, "properties": properties,
            "required": [k for k in properties if k not in optional]}


def array(items, minimum=0, maximum=None):
    spec = {"type": "array", "items": items, "minItems": minimum}
    if maximum is not None:
        spec["maxItems"] = maximum
    return spec


def nullable(spec):
    return {"anyOf": [spec, {"type": "null"}]}


def choice(*values):
    return {"type": "string", "enum": list(values)}


COUNT = {"type": "integer", "minimum": 0}
NUMBER = {"type": "number"}
PUBLIC = {"type": "string"}
TEXT = {**PUBLIC, "maxLength": 2048, "pattern": r"\S"}
PRIORITY = {**COUNT, "maximum": 100}
STATE = choice("running", "stopped", "completed", "exhausted")
PARENT = {"parent_node_id": ID, "parent_revision_id": ID}
CHANGE = {"oneOf": [
    obj(kind=choice("patch"), repo_id=ID, patch=FIELDS["patch"]),
    obj(kind=choice("config"), key=ID, value={"type": ["string", "integer", "boolean"]}),
]}
PROPOSAL = dict(proposal_id=ID, hypothesis=TEXT, change=CHANGE, expected=TEXT,
                risk=TEXT, validation=TEXT, priority=PRIORITY)
ANALYSIS = obj(findings=TEXT, evidence_ids={**array(ID, 0, 32), "uniqueItems": True},
               decision=choice("explore", "diagnose", "stop"), next_steps=TEXT)
ITEMS = array(obj(proposal_id=ID, node_id=nullable(ID), status=choice("queued", "duplicate", "rejected"),
                  reason=nullable(ID)), 0, 16)
BUDGET = obj(nodes=COUNT, depth=COUNT, parallel=COUNT, analyses=COUNT,
             wall_seconds=NUMBER, gpu_seconds=NUMBER, model_calls=COUNT)
LINEAGE = dict(parent_node_id=nullable(ID), run_id=nullable(ID), attempt_id=nullable(ID))
PROJECTION = dict(change_summary=PUBLIC, failure_reason=PUBLIC, rollback_node_id=ID,
                  rollback_revision_id=ID, rollback_evidence_ids=array(ID, 1))
NODE = obj(optional=PROJECTION, **PROJECTION, node_id=ID, **LINEAGE,
           parent_revision_id=nullable(ID), source_node_id=nullable(ID),
           revision_id=nullable(ID), proposal_id=nullable(ID), hypothesis=nullable(PUBLIC),
           depth=COUNT, priority=nullable(PRIORITY),
           execution_state=choice("queued", "running", "unknown", "succeeded", "failed", "cancelled"),
           analysis_state=choice("none", "pending", "claimed", "unknown", "submitted", "skipped"),
           adoption=choice("baseline", "trial"), score=nullable(NUMBER), gain_vs_root=nullable(NUMBER),
           gain_vs_parent=nullable(NUMBER), analysis=nullable(ANALYSIS), created_at=NUMBER, updated_at=NUMBER)
EVENT = obj(cursor=COUNT, at=NUMBER, kind=ID, task_id=ID, tree_id=ID, node_id=nullable(ID), **LINEAGE)
RESULT = obj(status=choice("succeeded", "failed"), revision_id=nullable(ID),
             score=nullable(NUMBER), evidence_ids=array(ID), summary=PUBLIC)
COMMON = dict(goal=PUBLIC, rules=PUBLIC, workload=PUBLIC, acceptance=PUBLIC,
              policy_version=ID, budget=BUDGET, root=NODE, best=NODE)
CONTEXT = obj(**COMMON, path=array(NODE, 1),
              node=NODE, proposal={"oneOf": [obj(**PROPOSAL), obj(**PROPOSAL, **PARENT)]},
              result=RESULT, **PARENT)
LEASE = dict(analysis_id=ID, node_id=ID, result_digest=DIGEST)
CLAIM = obj(**LEASE, expires_at=NUMBER, context=CONTEXT)


@dataclass(frozen=True)
class TreeTool:
    scope: str
    description: str
    schema: dict
    outputs: dict
    optional_outputs: tuple[str, ...] = ()
    backend = "tree"
    operation = VERSION

    @property
    def writes(self):
        return self.scope != "read"

    @property
    def data_schema(self):
        return obj(optional=self.optional_outputs, version={"const": VERSION}, task_id=ID,
                   tree_id=ID, **self.outputs)

    @property
    def output_schema(self):
        return receipt_schema(self.data_schema, ERRORS)


TREE_TOOLS = {
    "tree_status": TreeTool(
        "read", "Read current trial summaries and events after cursor. Poll with the returned cursor.",
        obj(node_id=ID, cursor=COUNT, wait_ms={**COUNT, "maximum": 5000},
            optional=("node_id", "cursor", "wait_ms")),
        dict(root_node_id=ID, best_node_id=ID, state=STATE, budget=BUDGET, nodes=array(NODE),
             events=array(EVENT, 0, 100), cursor=COUNT, snapshot_cursor=COUNT, has_more={"type": "boolean"}),
        ("snapshot_cursor", "has_more")),
    "tree_propose": TreeTool(
        "propose", "Queue sibling hypotheses against an immutable parent. No device or execution grants.",
        obj(request_id=ID, **PARENT, proposals=array(obj(**PROPOSAL), 1, 16)), dict(items=ITEMS)),
    "tree_claim_analysis": TreeTool(
        "analyze", "Lease one sealed result. After a null claim, poll and use a new request ID.",
        obj(request_id=ID), dict(claim=nullable(CLAIM))),
    "tree_submit_analysis": TreeTool(
        "analyze", "Submit advice and optional children atomically. Use the claimed context's parent "
        "and cite only its evidence. A decision is advisory.",
        obj(request_id=ID, **LEASE, analysis=ANALYSIS, proposals=array(obj(**PROPOSAL, **PARENT), 0, 16)),
        dict(analysis_id=ID, node_id=ID, items=ITEMS)),
    "tree_control": TreeTool(
        "control", "Stop or resume under host authority. Existing budgets and reconciliation still apply.",
        obj(request_id=ID, action=choice("stop", "resume")), dict(state=STATE)),
}


# The host selects a dialect once. A legacy shape must not be an alternative
# for an unleased planning submission on a continuous tree.
ROUND = {"type": "integer", "minimum": 1}
INDEX = {"type": "integer", "minimum": 2, "maximum": 2**53 - 1}
LOOP = obj(version={"const": LOOP_VERSION}, round=ROUND, retry_at=nullable(NUMBER),
           unresolved_runs=COUNT, unresolved_model_calls=COUNT,
           phase=choice("planning_pending", "planning_claimed", "backoff", "working",
                        "reconcile", "stopped", "completed", "exhausted"),
           reason=nullable(choice("initial", "drained", "empty", "invalid", "temporary",
                                  "rejected", "duplicate", "unknown", "stopped", "target",
                                  "node_limit", "model_limit", "gpu_limit", "wall_limit", "baseline_failed")))
HISTORY = obj(node_id=ID, **PARENT, proposal_id=ID, change_digest=DIGEST,
              execution_state=NODE["properties"]["execution_state"])
FEEDBACK = obj(proposal_id=ID, status=ITEMS["items"]["properties"]["status"],
               reason=nullable(ID), change_digest=DIGEST)
PLAN = dict(planning_id=ID, context_digest=DIGEST)
PLANNING = obj(kind=choice("planning"), **PLAN, round=ROUND, expires_at=NUMBER,
               context=obj(**COMMON, parents=array(NODE, 1), history=array(HISTORY, 0, 32),
                           feedback=array(FEEDBACK, 0, 32)))
ANALYZING = obj(kind=choice("analysis"), **CLAIM["properties"])
CONTINUE = dict(continue_id=ID, call_index=INDEX)
CONTINUATION = obj(**CONTINUE, granted={"type": "boolean"}, expires_at=NUMBER)
FAILURES = ("empty", "invalid", "temporary")

LOOP_TOOLS = {
    **TREE_TOOLS,
    "tree_status": replace(
        TREE_TOOLS["tree_status"], outputs={**TREE_TOOLS["tree_status"].outputs, "loop": LOOP}),
    "tree_claim_analysis": TreeTool(
        "analyze", "API controller only. Lease analysis or planning, or reserve the next call on a live lease.",
        {**obj(request_id=ID, **CONTINUE, optional=CONTINUE),
         "oneOf": [{"maxProperties": 1}, {"required": list(CONTINUE)}]},
        dict(claim=nullable({"oneOf": [PLANNING, ANALYZING]}), continuation=CONTINUATION),
        ("continuation",)),
    "tree_propose": TreeTool(
        "propose", "Settle a planning lease against an allowed parent. Echo the digest and last reserved index.",
        {**obj(request_id=ID, **PLAN, **PARENT, call_index=INDEX, optional=("call_index",),
               outcome=choice("proposed", *FAILURES), proposals=array(obj(**PROPOSAL), 0, 16)),
         "oneOf": [{"properties": {"outcome": choice("proposed"), "proposals": {"minItems": 1}}},
                   {"properties": {"outcome": choice(*FAILURES), "proposals": {"maxItems": 0}}}]},
        dict(planning_id=ID, round=ROUND, items=ITEMS)),
    "tree_submit_analysis": replace(
        TREE_TOOLS["tree_submit_analysis"],
        schema={**obj(**TREE_TOOLS["tree_submit_analysis"].schema["properties"],
                      call_index=INDEX, outcome=choice(*FAILURES), optional=("analysis", "outcome", "call_index")),
                "oneOf": [{"required": ["analysis"]}, {"required": ["outcome"]}],
                "if": {"required": ["outcome"]}, "then": {"properties": {"proposals": {"maxItems": 0}}}}),
}
