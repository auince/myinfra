"""Read-only projection of a sanitized optimization-tree-v1 status response."""

import re

from . import schema, store


VERSION = "optimization-tree-v1"
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024
EVENT_LIMIT = 100
TREE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,159}")
EXECUTION_STATES = {"queued", "running", "unknown", "succeeded", "failed", "cancelled"}
ANALYSIS_STATES = {"none", "pending", "claimed", "unknown", "submitted", "skipped"}
TREE_STATES = {"running", "stopped", "completed", "exhausted"}
LOOP_VERSION = "continuous-v1"
LOOP_PHASES = {"planning_pending", "planning_claimed", "backoff", "working", "reconcile",
               "stopped", "completed", "exhausted"}
LOOP_REASONS = {"initial", "drained", "empty", "invalid", "temporary", "rejected", "duplicate", "unknown",
                "stopped", "target", "node_limit", "model_limit", "gpu_limit", "wall_limit", "baseline_failed"}
PLANNING_EVENTS = {"planning_pending", "planning_claimed", "planning_submitted", "planning_backoff",
                   "planning_unknown"}
BUDGET_SLOTS = ("nodes", "depth", "parallel", "analyses", "model_calls")
BUDGET_SECONDS = ("wall_seconds", "gpu_seconds")
NODE_REFERENCES = ("parent_node_id", "source_node_id")
IDENTIFIERS = NODE_REFERENCES + ("parent_revision_id", "revision_id", "run_id", "attempt_id")


def tree_id(value):
    schema.require(isinstance(value, str) and TREE_ID.fullmatch(value) and not schema.PRIVATE_ID.match(value),
                   "invalid_tree_id")
    return value


def nonnegative_seconds(value):
    value = schema.number(value)
    schema.require(value >= 0, "invalid_tree_time")
    return value


def public_analysis(value):
    if value is None:
        return None
    value = schema.object_value(value)
    return {"findings": None, "next_steps": None, "decision": "stop" if value.get("decision") == "stop" else None}


def public_loop(value):
    value = schema.object_value(value)
    schema.require(value.get("version") == LOOP_VERSION, "unsupported_tree_loop_version")
    return {
        "version": LOOP_VERSION,
        "phase": schema.choice(value.get("phase"), LOOP_PHASES),
        "reason": schema.optional(value.get("reason"), lambda item: schema.choice(item, LOOP_REASONS)),
        "round": schema.integer(value.get("round"), 1),
        "retry_at": schema.optional(value.get("retry_at"), nonnegative_seconds),
        "unresolved_runs": schema.optional(value.get("unresolved_runs"), schema.integer),
        "unresolved_model_calls": schema.optional(value.get("unresolved_model_calls"), schema.integer),
    }


def public_budget(value):
    if value is None:
        return None
    value = schema.object_value(value)
    return {
        **{key: schema.optional(value.get(key), schema.integer) for key in BUDGET_SLOTS},
        **{key: schema.optional(value.get(key), nonnegative_seconds) for key in BUDGET_SECONDS},
    }


def public_node(value):
    value = schema.object_value(value)
    node = {field: schema.optional(value.get(field), tree_id) for field in IDENTIFIERS}
    node.update(
        node_id=tree_id(value.get("node_id")),
        depth=schema.integer(value.get("depth")),
        priority=schema.optional(value.get("priority"), lambda item: schema.integer(item, 0, 100)),
        proposal_id=None,
        hypothesis=None,
        execution_state=schema.choice(value.get("execution_state"), EXECUTION_STATES),
        analysis_state=schema.choice(value.get("analysis_state"), ANALYSIS_STATES),
        adoption=schema.choice(value.get("adoption"), {"baseline", "trial"}),
        analysis=public_analysis(value.get("analysis")),
        score=schema.optional(value.get("score"), schema.number),
        created_at=schema.optional(value.get("created_at"), nonnegative_seconds),
        updated_at=schema.optional(value.get("updated_at"), nonnegative_seconds),
        change_summary=None,
        failure_reason=None,
        rollback=None,
        score_unit=None,
        gain_unit="ratio",
    )
    schema.require(node["score"] is None or node["score"] > 0, "invalid_tree_score")
    for key in ("gain_vs_root", "gain_vs_parent"):
        node[key] = schema.optional(value.get(key), schema.number)
    return node


def public_rollback(raw, node, nodes):
    fields = ("rollback_node_id", "rollback_revision_id", "rollback_evidence_ids")
    if not any(raw.get(field) is not None for field in fields):
        return None
    destination, revision = tree_id(raw.get(fields[0])), tree_id(raw.get(fields[1]))
    evidence = [tree_id(item) for item in schema.array(raw.get(fields[2]))]
    schema.require(0 < len(evidence) <= 32 and len(evidence) == len(set(evidence)), "invalid_tree_rollback")
    ancestor = node["parent_node_id"]
    while ancestor is not None and ancestor != destination:
        ancestor = nodes[ancestor]["parent_node_id"]
    schema.require(ancestor is not None and nodes[ancestor]["revision_id"] == revision
                   and nodes[ancestor]["execution_state"] == "succeeded", "invalid_tree_rollback")
    return {"node_id": destination, "revision_id": revision}


def snapshot(value):
    value = schema.object_value(value)
    schema.require(value.get("version") == VERSION, "unsupported_tree_version")
    source_task_id = tree_id(value.get("task_id"))
    identifier = tree_id(value.get("tree_id"))
    schema.require(value.get("snapshot_cursor") is not None, "tree_snapshot_version_missing")
    version = schema.integer(value["snapshot_cursor"])
    cursor = schema.integer(value.get("cursor"), maximum=version)
    schema.require(schema.flag(value.get("has_more")) == (cursor < version), "invalid_tree_events")
    events = schema.array(value.get("events"))
    schema.require(len(events) <= EVENT_LIMIT, "invalid_tree_events")
    previous = 0
    for event in events:
        event = schema.object_value(event)
        sequence = schema.integer(event.get("cursor"), 1)
        schema.require(previous < sequence <= cursor and event.get("task_id") == source_task_id
                       and event.get("tree_id") == identifier, "invalid_tree_events")
        if event.get("kind") in PLANNING_EVENTS:
            schema.require(all(event.get(field) is None for field in
                               ("node_id", "parent_node_id", "run_id", "attempt_id")), "invalid_tree_events")
        previous = sequence
    schema.require(not events or previous == cursor, "invalid_tree_events")

    root = tree_id(value.get("root_node_id"))
    best = schema.optional(value.get("best_node_id"), tree_id)
    nodes, raw_nodes = {}, {}
    for item in schema.array(value.get("nodes")):
        node = public_node(item)
        node_id = node["node_id"]
        schema.require(node_id not in nodes, "duplicate_tree_node")
        nodes[node_id] = node
        raw_nodes[node_id] = item
    schema.require(root in nodes and nodes[root]["depth"] == 0 and nodes[root]["parent_node_id"] is None,
                   "invalid_tree_root")
    schema.require(best is None or best in nodes, "invalid_tree_best")
    for node in nodes.values():
        parent = nodes.get(node["parent_node_id"])
        if node["node_id"] != root:
            schema.require(parent is not None and node["depth"] == parent["depth"] + 1, "invalid_tree_parent")
        source = node["source_node_id"]
        schema.require(source is None or source in nodes and source != node["node_id"], "invalid_tree_source")
    for node in nodes.values():
        node["rollback"] = public_rollback(raw_nodes[node["node_id"]], node, nodes)
    body = {
        "version": VERSION,
        "tree_id": identifier,
        "snapshot_cursor": version,
        "root_node_id": root,
        "best_node_id": best,
        "state": schema.choice(value.get("state"), TREE_STATES),
        "nodes": sorted(nodes.values(), key=lambda node: (node["depth"], node["node_id"])),
    }
    if value.get("loop") is not None:
        body["loop"] = public_loop(value["loop"])
        body["budget"] = public_budget(value.get("budget"))
        if best is not None and (nodes[best]["execution_state"] != "succeeded" or nodes[best]["score"] is None):
            body["best_node_id"] = None
    return source_task_id, body


def status_only(body):
    # Old databases can contain reviewed prose from prior versions. Project at
    # read time too, without rewriting their stored snapshots.
    nodes = []
    for node in body["nodes"]:
        node = dict(node, proposal_id=None, hypothesis=None, analysis=public_analysis(node.get("analysis")),
                    change_summary=None, failure_reason=None)
        node.pop("detail", None)
        nodes.append(node)
    clean = dict(body, nodes=nodes)
    clean.pop("detail_revision", None)
    return clean


def snapshot_signature(body):
    projection = status_only(body)
    if projection.get("budget") is not None:
        # A wall-clock observation may change without an event. Keep the first
        # observation for a revision while detecting changes in reserved balances.
        projection["budget"] = {key: value for key, value in projection["budget"].items() if key != "wall_seconds"}
    return projection


def import_snapshot(db_path, path, data_kind, task_id, origin, expected_tree_id, *,
                    reviewed_text=False, register_task=False):
    """Import a trusted read response. reviewed_text is accepted for prior callers."""
    task_id = schema.task_handle(task_id)
    origin = schema.identifier(origin)
    expected_tree_id = tree_id(expected_tree_id)
    with open(path, "rb") as handle:
        raw = handle.read(MAX_SNAPSHOT_BYTES + 1)
    schema.require(len(raw) <= MAX_SNAPSHOT_BYTES, "tree_snapshot_too_large")
    source_task_id, body = snapshot(schema.loads(raw))
    schema.require(body["tree_id"] == expected_tree_id, "tree_identity_mismatch")
    with store.database(db_path, data_kind) as (db, _):
        if register_task:
            expected_task = store.qualified_task_id(db, schema.identifier(source_task_id), origin)
            schema.require(task_id == expected_task, "tree_task_mismatch")
        else:
            task = store.monitor_task(db, task_id)
            schema.require(task is not None and task["source_task_id"] == source_task_id and task["origin"] == origin,
                           "tree_task_mismatch")
        accepted = store.save_tree_snapshot(db, task_id, origin, source_task_id, body, signature=snapshot_signature)
    return {"accepted": accepted, "task_id": task_id, "tree_id": expected_tree_id,
            "snapshot_cursor": body["snapshot_cursor"]}


def public_tree(db, task_id):
    task = store.monitor_task(db, task_id)
    saved = store.tree_snapshot(db, task_id)
    if saved is not None:
        saved = status_only(saved)
        revision = store.tree_detail_revision(db, task_id)
        if revision:
            saved["detail_revision"] = revision
        links = store.task_attempt_links(db, task_id)
        details = store.tree_details(db, task_id, saved["tree_id"], saved["snapshot_cursor"])
        plans = store.tree_details(db, task_id, saved["tree_id"], saved["snapshot_cursor"], plans=True)
        for node in saved["nodes"]:
            detail = details.get(node["node_id"])
            plan = plans.get(node["node_id"])
            if plan is not None:
                detail = dict(detail or {}, plan=plan)
            node["detail"] = detail
            if (node["run_id"], node["attempt_id"]) not in links:
                node["run_id"] = node["attempt_id"] = None
    return {
        "task_id": task_id,
        "source_task_id": task["source_task_id"] if task is not None else None,
        "has_tree": saved is not None,
        "tree": saved,
    }
