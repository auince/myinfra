"""Host-side policy for publishing a single independently registered trial score."""

import hashlib
import re
import sqlite3

from . import details, schema, tree


VERSION = "monitor-trial-score-approval-v1"
SITE_VERSION = "site-verified-v1"
BINDING_KEYS = {"source", "detail_source", "task_id", "tree_id", "snapshot_cursor", "node_id", *details.NODE_BINDING}
APPROVAL_KEYS = {"version", "binding_sha256", "site_record_sha256", "detail"}
DIGEST = re.compile(r"[0-9a-f]{64}")
UNAVAILABLE = (schema.MonitorError, OSError, sqlite3.Error, ValueError, TypeError)


def canonical_sha256(value):
    return hashlib.sha256(schema.dumps(value).encode("utf-8")).hexdigest()


def trial_score(value):
    value = details.fields(value, {"value", "unit"}, exact=True)
    amount = schema.number(value["value"])
    schema.require(value["unit"] == "token/s" and amount > 0, "ineligible_trial_score")
    return amount


class _BoundFrame:
    """Check both dispatch identities against the trusted, unchanged snapshot."""

    def __init__(self, frame, *, source, detail_source, read_registration):
        self._source = schema.identifier(source)
        self._detail_source = schema.identifier(detail_source)
        schema.require(self._source != self._detail_source, "tree_detail_source_mismatch")
        schema.require(callable(read_registration), "missing_detail_approval_source")
        self._read_registration = read_registration
        self._task_id, self._tree = tree.snapshot(frame)
        self._nodes = {node["node_id"]: node for node in self._tree["nodes"]}

    def _bound_node(self, binding):
        binding = details.fields(binding, BINDING_KEYS, exact=True)
        node = self._nodes.get(tree.tree_id(binding["node_id"]))
        expected_snapshot = (self._source, self._detail_source, self._task_id, self._tree["tree_id"],
                             self._tree["snapshot_cursor"])
        supplied_snapshot = (binding["source"], binding["detail_source"], binding["task_id"], binding["tree_id"],
                             schema.integer(binding["snapshot_cursor"]))
        schema.require(supplied_snapshot == expected_snapshot and node is not None, "trial_approval_binding_mismatch")
        schema.require(all(binding[key] == node[key] for key in details.NODE_BINDING),
                       "trial_approval_binding_mismatch")
        return node


class TrialScoreApproval(_BoundFrame):
    """Verify a registered trial score in the trusted exporter."""

    def _read_approval(self, binding):
        node = self._bound_node(binding)
        schema.require(node["execution_state"] == "succeeded" and
                       all(node[key] is not None for key in ("revision_id", "run_id", "attempt_id", "score")),
                       "ineligible_trial_score")
        key = canonical_sha256(binding)
        registration = self._read_registration(key)
        if registration is None:
            return None
        registration = details.fields(registration, APPROVAL_KEYS, exact=True)
        site_digest = registration["site_record_sha256"]
        schema.require(registration["version"] == VERSION and registration["binding_sha256"] == key and
                       isinstance(site_digest, str) and DIGEST.fullmatch(site_digest), "invalid_trial_approval")
        detail = details.fields(registration["detail"], {"score"}, exact=True)
        schema.require(trial_score(detail["score"]) == node["score"], "ineligible_trial_score")
        # Return a new object containing only the checked policy fields.
        return {"version": VERSION, "binding_sha256": key, "site_record_sha256": site_digest,
                "detail": {"score": dict(detail["score"])}}

    def read_approval(self, binding):
        try:
            return self._read_approval(binding)
        except UNAVAILABLE:
            return None

    def verify_approval(self, binding, record, approval):
        try:
            current = self._read_approval(binding)
            if current is None or canonical_sha256(approval) != canonical_sha256(current):
                return False
            value = schema.object_value(record)
            if (value.get("version") != SITE_VERSION or value.get("binding_sha256") != current["binding_sha256"] or
                    canonical_sha256(value) != current["site_record_sha256"]):
                return False
            node = self._bound_node(binding)
            facts = schema.object_value(value.get("facts"))
            root = node["parent_node_id"] is None
            expected_scope = "original" if root else "trl_single_module"
            build = facts.get("build_verified")
            return (facts.get("status") == "succeeded" and facts.get("trial_only") is True and
                    facts.get("formal") is False and facts.get("scope") == expected_scope and
                    facts.get("load_verified") is True and (build is True or root and build is None) and
                    "failure_stage" in facts and facts["failure_stage"] is None and
                    trial_score(facts.get("score")) == trial_score(current["detail"]["score"]))
        except UNAVAILABLE:
            return False

PLAN_VERSION = "monitor-plan-approval-v1"
API_PLAN_VERSION = "api-proposal-plan-v1"
PLAN_BINDING_IDS = (
    "task_id", "task_run_id", "task_attempt_id", "tree_id", "kind", "continue_id",
    "claim_request_id", "submit_request_id", "parent_node_id", "parent_revision_id", "proposal_id", "node_id",
)
PLAN_BINDING_KEYS = {*PLAN_BINDING_IDS, "call_index", "continuation_request_ids"}
PLAN_APPROVAL_KEYS = {"version", "binding_sha256", "plan_binding_sha256", "api_record_sha256", "detail"}


class ProposalPlanApproval(_BoundFrame):
    """Verify the independently registered display plan, separate from execution facts."""

    def __init__(self, frame, *, source, detail_source, read_registration):
        super().__init__(frame, source=source, detail_source=detail_source, read_registration=read_registration)
        self._proposal_ids = {node["node_id"]: node.get("proposal_id") for node in frame["nodes"]}

    def _binding_keys(self, binding, plan_binding):
        node = self._bound_node(binding)
        schema.require(node["parent_node_id"] is not None, "ineligible_plan_node")
        plan_binding = details.fields(plan_binding, PLAN_BINDING_KEYS, exact=True)
        for key in PLAN_BINDING_IDS:
            tree.tree_id(plan_binding[key])
        schema.choice(plan_binding["kind"], {"planning", "analysis"})
        call_index = schema.integer(plan_binding["call_index"], minimum=1, maximum=2**53 - 1)
        renewals = schema.array(plan_binding["continuation_request_ids"])
        schema.require(len(renewals) == call_index - 1, "invalid_trial_plan_binding")
        for request_id in renewals:
            tree.tree_id(request_id)
        expected = {
            "task_id": binding["task_id"], "tree_id": binding["tree_id"], "node_id": node["node_id"],
            "parent_node_id": node["parent_node_id"], "parent_revision_id": node["parent_revision_id"],
            "proposal_id": self._proposal_ids[node["node_id"]],
        }
        schema.require(all(plan_binding[key] == value for key, value in expected.items()), "trial_plan_binding_mismatch")
        return canonical_sha256(binding), canonical_sha256(plan_binding)

    def _read_plan_approval(self, binding, plan_binding):
        key, plan_key = self._binding_keys(binding, plan_binding)
        registration = self._read_registration(key, plan_key)
        if registration is None:
            return None
        registration = details.fields(registration, PLAN_APPROVAL_KEYS, exact=True)
        api_digest = registration["api_record_sha256"]
        schema.require(registration["version"] == PLAN_VERSION and registration["binding_sha256"] == key and
                       registration["plan_binding_sha256"] == plan_key and
                       isinstance(api_digest, str) and DIGEST.fullmatch(api_digest), "invalid_plan_approval")
        detail = details.fields(registration["detail"], {"plan"}, exact=True)
        return {"version": PLAN_VERSION, "binding_sha256": key, "plan_binding_sha256": plan_key,
                "api_record_sha256": api_digest, "detail": {"plan": dict(details.public_plan(detail["plan"]))}}

    def read_plan_approval(self, binding, plan_binding):
        try:
            return self._read_plan_approval(binding, plan_binding)
        except UNAVAILABLE:
            return None

    def verify_plan_approval(self, binding, plan_binding, record, approval):
        try:
            current = self._read_plan_approval(binding, plan_binding)
            if current is None or canonical_sha256(approval) != canonical_sha256(current):
                return False
            record = details.fields(record, {"version", "binding_sha256", "phase", "plan"}, exact=True)
            if (record["version"] != API_PLAN_VERSION or record["binding_sha256"] != current["plan_binding_sha256"] or
                    canonical_sha256(record) != current["api_record_sha256"]):
                return False
            words = details.fields(record["plan"], details.PLAN_KEYS - {"phase"}, exact=True)
            return details.public_plan(dict(words, phase=record["phase"])) == current["detail"]["plan"]
        except UNAVAILABLE:
            return False
