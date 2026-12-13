"""Offline import of independently approved, revision-bound public tree details."""

import re
from contextlib import contextmanager

from . import schema, store, tree


VERSION = "monitor-tree-detail-v1"
WITHDRAWAL_VERSION = "monitor-tree-detail-withdrawal-v1"
PACKET_KEYS = {"version", "tree_version", "task_id", "tree_id", "snapshot_cursor", "detail_source", "nodes"}
NODE_BINDING = ("revision_id", "parent_revision_id", "run_id", "attempt_id")
NODE_KEYS = {"node_id", "detail", *NODE_BINDING}
QUANTITIES = ("score", "measurement", "change_vs_parent", "change_vs_root")
DETAIL_KEYS = {"optimization_point", "change_summary", "conclusion", "failure_reason", "rollback", *QUANTITIES}
PLAN_KEYS = {"phase", "stage", "change", "purpose"}
PLAN_TERMS = {
    "stage": {
        "输入整理", "输出整理", "数据加载", "批次构建", "任务调度",
        "内存管理", "设备传输", "采样", "前向计算", "反向计算",
        "梯度同步", "参数更新", "结果汇总",
    },
    "change": {
        "调整顺序", "调整粒度", "调整布局", "调整批次", "合并操作",
        "拆分操作", "复用缓冲区", "减少复制", "调整并发", "调整同步",
        "调整计算方式",
    },
    "purpose": {
        "减少等待", "减少重复工作", "降低内存占用", "减少数据传输", "降低调度开销",
        "降低延迟", "提高吞吐",
    },
}
UNITS = {"ratio", "s"}.union(*schema.METRIC_UNITS.values())
FAILURE_REASONS = {"进程退出", "process_exit", "timeout", "out_of_memory", "preempted", "node_failure", "invalid_input"}
PUBLIC_LABEL = re.compile(r"[\w][\w .,%+()\-，。；、！（）]{0,159}")
PRIVATE_LABEL = re.compile(
    r"\b(?:sk-[\w-]{8,}|gh[pousr]_[\w-]{8,}|github_pat_[\w-]{8,}|AKIA[\w-]{8,}|"
    r"eyJ[\w-]{8,}|bearer\s|(?:evidence|evd|ev)[_-][\w-]+|diff\s+--git\b|"
    r"(?:begin|end)\s+.*private key\b)", re.IGNORECASE
)


def fields(value, allowed, *, exact=False):
    value = schema.object_value(value)
    keys = value.keys()
    schema.require(keys == allowed if exact else keys <= allowed, "invalid_tree_detail_fields")
    return value


def public_label(value):
    if value is None:
        return None
    schema.require(isinstance(value, str), "invalid_tree_detail_text")
    if value.strip().casefold() in {"withheld", "[withheld]", "<withheld>"}:
        return None
    schema.require(PUBLIC_LABEL.fullmatch(value) and not PRIVATE_LABEL.search(value), "invalid_tree_detail_text")
    return value


def public_plan(value):
    value = fields(value, PLAN_KEYS, exact=True)
    schema.require(value["phase"] == "planned" and all(
        isinstance(value[key], str) and value[key] in allowed for key, allowed in PLAN_TERMS.items()
    ), "invalid_public_plan")
    return value


def quantity(value):
    if value is None:
        return None
    value = fields(value, {"value", "unit"})
    amount = schema.optional(value.get("value"), schema.number)
    unit = schema.optional(value.get("unit"), lambda item: schema.choice(item, UNITS))
    return {"value": amount, "unit": unit} if amount is not None and unit is not None else None


def public_detail(value, node):
    value = fields(value, DETAIL_KEYS)
    result = {field: quantity(value.get(field)) for field in QUANTITIES}
    # Check any supplied score even when its unit is unavailable.
    score = value.get("score")
    if score is not None and score.get("value") is not None:
        schema.require(score["value"] == node.get("score"), "tree_detail_score_mismatch")
        if result["score"] is not None:
            result["score"]["value"] = node["score"]
    failure = schema.optional(value.get("failure_reason"), lambda item: schema.choice(item, FAILURE_REASONS))
    schema.require(failure is None or node["execution_state"] == "failed", "tree_detail_failure_mismatch")
    rollback = value.get("rollback")
    if rollback is not None:
        rollback = fields(rollback, {"node_id", "revision_id"}, exact=True)
        schema.require(rollback == node.get("rollback"), "tree_detail_rollback_mismatch")
    result.update(
        optimization_point=public_label(value.get("optimization_point")),
        change_summary=public_label(value.get("change_summary")),
        conclusion=schema.optional(value.get("conclusion"), lambda item: schema.choice(item, schema.OPTIMIZATION)),
        failure_reason=failure,
        rollback=rollback,
    )
    return result if any(item is not None for item in result.values()) else None


@contextmanager
def bound_packet(db_path, path, data_kind, task_id, task_source, tree_id, detail_source, *, withdrawal=False):
    task_id = schema.task_handle(task_id)
    task_source = schema.identifier(task_source)
    detail_source = schema.identifier(detail_source)
    tree_id = tree.tree_id(tree_id)
    schema.require(detail_source != task_source, "tree_detail_source_mismatch")
    with open(path, "rb") as handle:
        raw = handle.read(tree.MAX_SNAPSHOT_BYTES + 1)
    schema.require(len(raw) <= tree.MAX_SNAPSHOT_BYTES, "tree_detail_too_large")
    expected_fields = PACKET_KEYS | {"channel"} if withdrawal else PACKET_KEYS
    packet = fields(schema.loads(raw), expected_fields, exact=True)
    expected_version = WITHDRAWAL_VERSION if withdrawal else VERSION
    schema.require(packet["version"] == expected_version and packet["tree_version"] == tree.VERSION,
                   "unsupported_tree_detail_version")
    schema.require(packet["detail_source"] == detail_source, "tree_detail_source_mismatch")
    schema.require(packet["tree_id"] == tree_id, "tree_detail_identity_mismatch")
    cursor = schema.integer(packet["snapshot_cursor"])
    with store.database(db_path, data_kind) as (db, _):
        row = store.tree_row(db, task_id)
        schema.require(row is not None, "tree_detail_tree_missing")
        schema.require((row["origin"], row["source_task_id"]) == (task_source, packet["task_id"]),
                       "tree_detail_task_mismatch")
        schema.require(row["tree_id"] == tree_id, "tree_detail_identity_mismatch")
        schema.require(row["snapshot_cursor"] == cursor, "tree_detail_snapshot_mismatch")
        body = schema.loads(row["payload"])
        schema.require(body["version"] == packet["tree_version"], "unsupported_tree_detail_version")
        yield db, packet, cursor, {node["node_id"]: node for node in body["nodes"]}


def bound_nodes(packet, nodes, node_keys):
    seen = set()
    for value in schema.array(packet["nodes"]):
        value = fields(value, node_keys, exact=True)
        node_id = tree.tree_id(value["node_id"])
        node = nodes.get(node_id)
        schema.require(node is not None and node_id not in seen, "tree_detail_node_mismatch")
        seen.add(node_id)
        binding = tuple(schema.optional(value[key], tree.tree_id) for key in NODE_BINDING)
        schema.require(any(item is not None for item in binding[:2]) and
                       binding == tuple(node.get(key) for key in NODE_BINDING), "tree_detail_binding_mismatch")
        yield node_id, value, node


def import_details(db_path, path, data_kind, task_id, task_source, tree_id, detail_source):
    """Import an approved file for a single stored snapshot; never accept it over HTTP."""
    with bound_packet(db_path, path, data_kind, task_id, task_source, tree_id, detail_source) as bound:
        db, packet, cursor, nodes = bound
        reviewed = {}
        plan_packet = None
        for node_id, value, node in bound_nodes(packet, nodes, NODE_KEYS):
            detail = schema.object_value(value["detail"])
            includes_plan = "plan" in detail
            schema.require(plan_packet is None or plan_packet == includes_plan, "mixed_tree_detail_packet")
            plan_packet = includes_plan
            if includes_plan:
                fields(detail, {"plan"}, exact=True)
                schema.require(node["parent_node_id"] is not None, "tree_detail_plan_mismatch")
                reviewed[node_id] = public_plan(detail["plan"])
            else:
                reviewed[node_id] = public_detail(detail, node)
        accepted = bool(reviewed) and store.save_tree_details(
            db, task_id, tree_id, cursor, detail_source, reviewed, plans=bool(plan_packet)
        )
    return {"accepted": accepted, "task_id": task_id, "tree_id": tree_id, "snapshot_cursor": cursor}


def withdraw_details(db_path, path, data_kind, task_id, task_source, tree_id, detail_source):
    """Remove published values and block delayed packets for this channel and cursor."""
    with bound_packet(db_path, path, data_kind, task_id, task_source, tree_id, detail_source,
                      withdrawal=True) as bound:
        db, packet, cursor, nodes = bound
        channel = schema.choice(packet["channel"], {"plan", "score"})
        node_ids = []
        for node_id, _, node in bound_nodes(packet, nodes, NODE_KEYS - {"detail"}):
            schema.require(channel != "plan" or node["parent_node_id"] is not None, "tree_detail_plan_mismatch")
            node_ids.append(node_id)
        removed, blocked = store.withdraw_tree_details(db, task_id, tree_id, cursor, detail_source, node_ids,
                                                       channel=channel)
        revision = store.tree_detail_revision(db, task_id)
    return {"accepted": blocked > 0, "withdrawn_count": removed, "blocked_count": blocked, "detail_revision": revision,
            "task_id": task_id, "tree_id": tree_id, "snapshot_cursor": cursor}
