"""Validation and public projections for the v0 monitoring data."""

import json
import math
import re
from datetime import datetime, timezone


DATA_KINDS = {"simulated", "replay", "live"}
TYPES = {"inference", "training"}
STATUSES = {"queued", "running", "succeeded", "failed", "cancelled", "blocked", "invalid", "unknown"}
TERMINAL = {"succeeded", "failed", "cancelled", "blocked", "invalid"}
FRESHNESS = {"fresh", "stale", "disconnected", "no_telemetry", "unknown", "ended"}
OPTIMIZATION = {"unevaluated", "passed", "failed", "inconclusive"}
RAW_STATUSES = {
    "PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OOM",
    "OUT_OF_MEMORY", "PREEMPTED", "NODE_FAIL", "BLOCKED", "INVALID", "EXIT_NONZERO",
}
RAW_VERDICTS = {"PASS", "PASSED", "REJECT", "FAIL", "FAILED", "INCONCLUSIVE", "INVALID", "UNEVALUATED"}
REASONS = {
    "未采集", "未报告", "未知", "进程退出", "采集断开", "未达到加速门槛",
    "not_collected", "not_reported", "not_applicable", "unknown", "process_exit",
    "timeout", "out_of_memory", "preempted", "node_failure", "invalid_input",
    "not_collected_in_offline_batch_trial", "collector_disconnected", "buffer_overflow",
    "below_speedup_threshold", "insufficient_evidence", "outputs_mismatch",
}
METRIC_UNITS = {
    "batch_latency_ms": {"ms"},
    "output_tok_s": {"token/s"},
    "ttft_ms": {"ms"},
    "failed_requests": {"requests"},
    "timed_out_requests": {"requests"},
    "image_count": {"images"},
    "images_s": {"images/s"},
    "batch_size": {"images", "requests", "samples"},
    "loss": {"1"},
    "learning_rate": {"1"},
    "training_throughput": {"token/s", "samples/s", "steps/s", "examples/s"},
    "gpu_utilization": {"%"},
    "gpu_memory_used": {"MiB", "bytes"},
    "gpu_power": {"W"},
    "gpu_temperature": {"°C"},
}
SCOPES = {"offline_batch", "online_request", "gpu_forward", "end_to_end"}
TIMED = {
    "batch_latency_ms", "output_tok_s", "ttft_ms", "failed_requests", "timed_out_requests",
    "image_count", "images_s", "batch_size",
}
MAX_INTEGER = 2**63 - 1
SAFE_ID = re.compile(r"[\w][\w.@+\-]{0,159}")
SAFE_LABEL = re.compile(r"[\w][\w .@+()\-]{0,119}")
PRIVATE_ID = re.compile(r"(?i)^(?:sk-(?:proj-|live-|test-)?|gh[pousr]_|github_pat_|AKIA|eyJ)[\w-]{8,}")
TASK_NAMESPACE = re.compile(r"~(?:run\.|source\.[a-f0-9]{64}\.)([\w][\w.@+\-]{0,159})")
UTC = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z")
SPEEDUP_REASON = re.compile(r"speedup [0-9]+(?:\.[0-9]+)? must exceed [0-9]+(?:\.[0-9]+)?")


class MonitorError(Exception):
    def __init__(self, code, status=400, **details):
        super().__init__(code)
        self.code = code
        self.status = status
        self.details = details


def require(condition, code="invalid_input"):
    if not condition:
        raise MonitorError(code)


def object_value(value):
    require(isinstance(value, dict))
    return value


def array(value):
    require(isinstance(value, list))
    return value


def choice(value, options):
    require(isinstance(value, str) and value in options)
    return value


def identifier(value):
    require(isinstance(value, str) and SAFE_ID.fullmatch(value) and not PRIVATE_ID.match(value))
    return value


def label(value):
    require(isinstance(value, str) and SAFE_LABEL.fullmatch(value) and not PRIVATE_ID.match(value))
    return value


def task_handle(value):
    match = TASK_NAMESPACE.fullmatch(value)
    if match is None:
        return identifier(value)
    identifier(match[1])
    return value


def integer(value, minimum=0, maximum=MAX_INTEGER):
    require(type(value) is int and minimum <= value <= maximum)
    return value


def flag(value):
    require(type(value) is bool)
    return value


def number(value):
    require(type(value) in (float, int) and -MAX_INTEGER <= value <= MAX_INTEGER and math.isfinite(value))
    return value


def optional(value, normalize):
    return None if value is None else normalize(value)


def timestamp(value):
    require(isinstance(value, str) and UTC.fullmatch(value))
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        raise MonitorError("invalid_input") from None
    return parsed.isoformat().replace("+00:00", "Z")


def time_key(value):
    if value is None:
        return -1
    # Canonical fixed-width form sorts subsecond and whole-second timestamps together.
    whole, _, fraction = value[:-1].partition(".")
    return int(whole.replace("-", "").replace("T", "").replace(":", "") + fraction.ljust(6, "0"))


def seconds_between(later, earlier):
    return (datetime.fromisoformat(later[:-1] + "+00:00") -
            datetime.fromisoformat(earlier[:-1] + "+00:00")).total_seconds()


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def reason(value):
    return value if isinstance(value, str) and value in REASONS else "未报告"


def progress(value):
    value = object_value(value)
    current = optional(value.get("current"), integer)
    total = optional(value.get("total"), integer)
    result = {"current": current, "total": total, "unit": optional(value.get("unit"), identifier)}
    for field in ("current", "total"):
        if result[field] is None:
            result[field + "_missing_reason"] = reason(value.get(field + "_missing_reason"))
    return result


def status_fields(value):
    status = choice(value.get("status", "unknown"), STATUSES)
    raw = value.get("raw_status")
    fields = {"status": status, "failure_reason": None}
    if isinstance(raw, str) and raw in RAW_STATUSES:
        fields["raw_status"] = raw
    if value.get("retryable") is not None:
        fields["retryable"] = flag(value["retryable"])
    if status in {"failed", "blocked", "invalid", "cancelled"} and value.get("failure_reason") is not None:
        fields["failure_reason"] = reason(value["failure_reason"])
    return fields


def summary(value, run_id, attempt_id, timestamp_default=None, strip_device_ids=False):
    value = object_value(value)
    gpu_ids = array(value["gpu_ids"]) if value.get("gpu_ids") is not None else []
    if strip_device_ids:
        gpu_ids = [gpu for gpu in gpu_ids if type(gpu) is int]
    updated_at = value.get("updated_at", timestamp_default or value.get("started_at"))
    raw_progress = value.get("progress")
    result = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "type": optional(value.get("type"), lambda item: choice(item, TYPES)),
        "model": optional(value.get("model"), label),
        "modality": optional(value.get("modality"), lambda item: choice(item, {"text", "vision"})),
        "mode": optional(value.get("mode"), lambda item: choice(
            item, {"trial_batch", "formal_serving", "training", "final_judge"})),
        "phase": optional(value.get("phase"), identifier),
        "gpu_ids": [integer(gpu) for gpu in gpu_ids],
        "started_at": optional(value.get("started_at"), timestamp),
        "updated_at": optional(updated_at, timestamp),
        "finished_at": optional(value.get("finished_at"), timestamp),
        "progress": progress({} if raw_progress is None else raw_progress),
        "last_sample_at": optional(value.get("last_sample_at"), timestamp),
        "last_heartbeat_at": optional(value.get("last_heartbeat_at"), timestamp),
        "optimization_result": "unevaluated",
    }
    result.update(status_fields(value))
    return result


def resume(value):
    value = object_value(value)
    return {"attempt_id": identifier(value.get("attempt_id")),
            "global_step": integer(value.get("global_step"))}


def event(value, run_id, attempt_id):
    value = object_value(value)
    kind = choice(value.get("kind"), {"status", "heartbeat", "progress", "metric", "gap", "resume"})
    result = {
        "run_id": run_id, "attempt_id": attempt_id, "kind": kind,
        "timestamp_utc": timestamp(value.get("timestamp_utc")),
        "source": identifier(value.get("source")),
    }
    if value.get("phase") is not None:
        result["phase"] = identifier(value["phase"])
    if value.get("global_step") is not None:
        result["global_step"] = integer(value["global_step"])

    if kind == "status":
        require("status" in value)
        result.update(status_fields(value))
    elif kind == "progress":
        result["progress"] = progress(value.get("progress"))
    elif kind == "resume":
        result["resumed_from"] = resume(value.get("resumed_from"))
    elif kind == "metric" or (kind == "gap" and value.get("metric") is not None):
        metric = choice(value.get("metric"), METRIC_UNITS)
        result["metric"] = metric
        raw_value = value.get("value")
        require(kind == "metric" or raw_value is None)
        result["value"] = optional(raw_value, number)
        result["unit"] = choice(value.get("unit"), METRIC_UNITS[metric])
        result["phase"] = optional(value.get("phase"), identifier)
        if metric in {"loss", "learning_rate", "training_throughput"}:
            choice(result["phase"], {"train", "eval"})
        if metric in TIMED or value.get("timing_scope") is not None:
            scope = choice(value.get("timing_scope"), SCOPES)
            require(metric != "ttft_ms" or raw_value is None or scope == "online_request")
            require(metric not in {"failed_requests", "timed_out_requests"} or scope == "online_request")
            require(metric != "batch_latency_ms" or scope != "online_request")
            result["timing_scope"] = scope
        if metric == "training_throughput":
            result["stat_object"] = identifier(value.get("stat_object"))
            result["denominator"] = choice(value.get("denominator"), {"second"})
        if value.get("stat") is not None:
            result["stat"] = identifier(value["stat"])
        for field in ("sample_count", "gpu_id"):
            if value.get(field) is not None:
                result[field] = integer(value[field])
        if value.get("window") is not None:
            window = object_value(value["window"])
            start, end = timestamp(window.get("start")), timestamp(window.get("end"))
            require(time_key(start) <= time_key(end))
            result["window"] = {"start": start, "end": end}
        if raw_value is None:
            result["missing_reason"] = reason(value.get("missing_reason"))
    elif kind == "gap":
        result["missing_reason"] = reason(value.get("missing_reason"))
    return result


def verdict(value, legacy=False):
    if value is None:
        return None
    value = object_value(value)
    outcome = choice(value.get("optimization_result"), OPTIMIZATION)
    result = {"optimization_result": outcome}
    raw = value.get("raw_verdict")
    if legacy:
        old = value.get("verdict")
        for candidate in (raw, old):
            require(candidate is None or isinstance(candidate, str), "invalid_verdict")
        require(not raw or not old or raw == old, "verdict_conflict")
        raw = raw or old
    if isinstance(raw, str) and raw in RAW_VERDICTS:
        result["raw_verdict"] = raw
    for field in ("result_id", "evidence_ref"):
        candidate = value.get(field)
        if isinstance(candidate, str) and SAFE_ID.fullmatch(candidate) and not PRIVATE_ID.match(candidate):
            result[field] = candidate
    version = value.get("version")
    if type(version) is int:
        result["version"] = integer(version)
    elif isinstance(version, str) and SAFE_ID.fullmatch(version) and not PRIVATE_ID.match(version):
        result["version"] = version
    for field in ("reference_ms", "reference_spread", "speedup", "required_speedup"):
        if value.get(field) is not None:
            result[field] = number(value[field])
    if value.get("outputs_exact_match") is not None:
        result["outputs_exact_match"] = flag(value["outputs_exact_match"])
    for field in ("summary", "reason"):
        if isinstance(value.get(field), str) and value[field] in REASONS:
            result[field] = value[field]
    if outcome == "failed" and {"speedup", "required_speedup"} <= result.keys():
        if result["speedup"] <= result["required_speedup"]:
            result["reason"] = "未达到加速门槛"
    return result


def valid_speedup(value):
    # This also excludes bool, non-finite values and out-of-range numbers.
    return type(value) in (float, int) and 0 < value <= MAX_INTEGER


def result_summary(result):
    if not result or not valid_speedup(result.get("speedup")):
        return {}
    fields = {"speedup": result["speedup"]}
    scope = result.get("timing_scope")
    if isinstance(scope, str) and scope in SCOPES:
        fields["timing_scope"] = scope
    return fields


def replay_optimization_reason(result, value):
    if result is None or result["optimization_result"] != "failed" or value.get("status") != "succeeded":
        return result
    explanation = value.get("failure_reason")
    if isinstance(explanation, str) and (
        explanation in {"未达到加速门槛", "below_speedup_threshold"} or SPEEDUP_REASON.fullmatch(explanation)
    ):
        return dict(result, reason=result.get("reason", "未达到加速门槛"))
    return result


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def loads(value):
    def pairs(items):
        result = {}
        for key, item in items:
            require(key not in result, "invalid_json")
            result[key] = item
        return result

    def reject_constant(_value):
        raise MonitorError("invalid_json")

    try:
        return json.loads(value, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (ValueError, RecursionError, UnicodeError):
        raise MonitorError("invalid_json") from None
