"""Ordered exploration. The director chooses when to advance, the host verifies scope."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    key: str
    title: str
    focus: str
    prefixes: tuple[str, ...]


_MODELS = "vllm/model_executor/models/"
_OPS = "vllm/model_executor/layers/"
_COMPILE = "vllm/compilation/"
_WORKER = "vllm/v1/worker/"
_SAMPLE = "vllm/v1/sample/"

LAYERS = (
    Layer(
        "logic",
        "运行时逻辑",
        "请求调度、执行路径与缓存生命周期。保持输入、请求次序约束、采样语义、资源和服务配置不变。",
        (
            "vllm/v1/core/sched/",
            "vllm/v1/core/kv_cache_manager.",
            "vllm/v1/core/block_pool.",
            _WORKER,
        ),
    ),
    Layer(
        "semantics",
        "计算语义",
        "检查计算等价性、冗余和状态复用条件。保持模型、数据依赖、精度及输出语义，不引入近似。",
        (_MODELS, _SAMPLE),
    ),
    Layer(
        "graph",
        "全图规划",
        "跨模块的执行计划、布局、动态形状、缓冲区生命周期及数据移动。不得变更启动策略。",
        (_MODELS, _COMPILE, _WORKER),
    ),
    Layer(
        "subgraph",
        "子图优化",
        "在局部数据流中做有等价依据的模式替换、跨算子融合与中间结果管理。",
        (_MODELS, _COMPILE, _OPS),
    ),
    Layer(
        "operator",
        "算子算法",
        "选择或实现单个算子的等价算法，核对边界条件和舍入行为。",
        (_OPS, _SAMPLE, _MODELS),
    ),
    Layer(
        "hardware",
        "硬件映射",
        "将已确定的计算映射到设备，优化线程、分块、访存和指令调度。",
        (_OPS, _SAMPLE, _MODELS, _WORKER),
    ),
)


LAYER_KEYS = tuple(layer.key for layer in LAYERS)


def layer_index(key: str) -> int:
    try:
        return LAYER_KEYS.index(key)
    except ValueError:
        raise ValueError(f"unknown layer: {key}") from None


def annotate(data, *, start_layer: str | None = None):
    """Reconstruct layer lineage from the starting layer and sealed decisions, also after reopening SQLite."""
    closed = [] if start_layer is None else list(LAYER_KEYS[:layer_index(start_layer)])
    assigned = {}
    for decision in data["decisions"]:
        current = LAYERS[len(closed)]
        assigned[decision["decision_id"]] = current.key
        decision["layer"] = current.key
        if decision["action"] == "advance":
            if len(closed) + 1 >= len(LAYERS):
                raise ValueError("past final layer")
            closed.append(current.key)
    for row in data["nodes"]:
        row["layer"] = assigned.get(
            row["decision_id"], "baseline" if row["node_id"] == "root" else "history"
        )
    return dict(data, current_layer=LAYERS[len(closed)].key, closed_layers=closed)


def stage_view(data, index, *, start_layer: str | None = None):
    state = annotate(data, start_layer=start_layer)
    pos = len(state["closed_layers"])
    current = LAYERS[pos]
    eligible = sorted(k for k in index if k.startswith(current.prefixes))
    local = [r for r in state["nodes"] if r["layer"] == current.key]
    if any(r["status"] == "UNTESTED" for r in local):
        raise ValueError("pending measurements")
    good = [
        r
        for r in local
        if r["status"] in ("PASS", "REJECT")
        and r.get("review")
        and r["review"].get("status") == r["status"]
        and (
            r["review"].get("replayed") is True
            or (r["status"] == "REJECT" and r["review"].get("fast_rejected") is True)
        )
    ]
    # Queue order may differ from completion order on parallel devices.
    good.sort(key=lambda row: row.get("outcome_seq", 0))
    measured = [r["node_id"] for r in good]
    failed = [r["node_id"] for r in local if r["node_id"] not in measured]
    streak = 0
    for row in good:
        streak = 0 if row["status"] == "PASS" else streak + 1
    return dict(
        key=current.key,
        title=current.title,
        focus=current.focus,
        position=pos + 1,
        total=len(LAYERS),
        eligible_files=eligible,
        measured=measured,
        failed=failed,
        streak=streak,
        next=LAYERS[pos + 1].key if pos + 1 < len(LAYERS) else "",
        closed=state["closed_layers"],
    )


def gate(stage, action, *, allow_early_stop: bool = False):
    """Require reviewed local evidence unless an explicit transition exception applies."""
    kind = action["action"]
    if kind not in ("advance", "stop"):
        if not stage["eligible_files"]:
            raise ValueError("layer has no attested targets")
        return
    early_stop = allow_early_stop and kind == "stop"
    if not early_stop and (kind == "advance") != bool(stage["next"]):
        raise ValueError("wrong transition")
    evidence = action.get("evidence") or []
    if not stage["eligible_files"]:
        if evidence != ["scope"]:
            raise ValueError("scope required")
    elif kind == "advance" and evidence == ["low_headroom"]:
        return
    elif early_stop and not stage["measured"]:
        if evidence != ["time_budget"]:
            raise ValueError("time budget evidence required")
    elif not evidence or not set(evidence) <= set(stage["measured"]):
        raise ValueError("current layer needs reviewed evidence")
