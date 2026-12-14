"""Contract, 3-state, unit/scope, conservation, and anti-leakage validators for myInfra v0 monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


SCHEMA_VERSION = "v0"
VALID_DATA_KINDS = frozenset({"simulated", "replay", "live"})
NON_FORMAL_DATA_KINDS = frozenset({"simulated", "replay"})

VALID_TYPES = frozenset({"inference", "training"})
VALID_MODALITIES = frozenset({"text", "vision"})
VALID_MODES = frozenset({"trial_batch", "formal_serving", "training", "final_judge"})
VALID_STATUSES = frozenset(
    {"queued", "running", "succeeded", "failed", "cancelled", "blocked", "invalid", "unknown"}
)
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "invalid"})
VALID_FRESHNESS = frozenset(
    {"fresh", "stale", "disconnected", "no_telemetry", "unknown", "ended"}
)
VALID_OPTIMIZATION_RESULTS = frozenset({"unevaluated", "passed", "failed", "inconclusive"})

VALID_EVENT_KINDS = frozenset({"status", "heartbeat", "progress", "metric", "gap", "resume"})
VALID_TIMING_SCOPES = frozenset({"offline_batch", "online_request", "gpu_forward", "end_to_end"})
VALID_TRAIN_PHASES = frozenset({"train", "eval"})

REQUIRED_SUMMARY_FIELDS = (
    "run_id",
    "attempt_id",
    "type",
    "model",
    "modality",
    "mode",
    "status",
    "phase",
    "gpu_ids",
    "started_at",
    "updated_at",
    "finished_at",
    "progress",
    "freshness",
    "last_sample_at",
    "optimization_result",
    "failure_reason",
)

REQUIRED_EVENT_FIELDS = (
    "run_id",
    "attempt_id",
    "seq",
    "timestamp_utc",
    "source",
    "kind",
)

METRIC_UNITS: Dict[str, str] = {
    "batch_latency_ms": "ms",
    "output_tok_s": "token/s",
    "ttft_ms": "ms",
    "ttft_p50_ms": "ms",
    "ttft_p95_ms": "ms",
    "ttft_p99_ms": "ms",
    "tpot_p50_ms": "ms",
    "tpot_p95_ms": "ms",
    "tpot_p99_ms": "ms",
    "itl_p95_ms": "ms",
    "wall_s": "s",
    "step_mean_s": "s",
    "step_p90_s": "s",
    "window_s": "s",
    "memory_by_gpu_mib": "MiB",
    "gpu_memory_mib": "MiB",
    "offered_requests": "requests",
    "successful_requests": "requests",
    "failed_requests": "requests",
    "timed_out_requests": "requests",
    "zero_token_requests": "requests",
    "image_count": "images",
    "batch_size": "images",
    "images_s": "images/s",
    "loss": "1",
    "learning_rate": "1",
}

TEXT_ONLY_METRICS = frozenset(
    {
        "output_tok_s",
        "ttft_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
        "itl_p95_ms",
        "offered_requests",
        "successful_requests",
        "failed_requests",
        "timed_out_requests",
        "zero_token_requests",
    }
)

VISION_ONLY_METRICS = frozenset({"image_count", "batch_size", "images_s"})

INFERENCE_SCOPED_METRICS = frozenset(
    {
        "batch_latency_ms",
        "output_tok_s",
        "ttft_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
        "tpot_p50_ms",
        "tpot_p95_ms",
        "tpot_p99_ms",
        "itl_p95_ms",
        "offered_requests",
        "successful_requests",
        "failed_requests",
        "timed_out_requests",
        "zero_token_requests",
        "image_count",
        "batch_size",
        "images_s",
    }
)

TRAINING_THROUGHPUT_METRICS = frozenset(
    {
        "effective_completion_tok_s",
        "train_throughput",
        "throughput",
        "rollouts_per_s",
        "samples_per_s",
        "tokens_per_s",
    }
)

_TRAINING_THROUGHPUT_UNIT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*\/s$")
_ISO8601_UTC_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?Z$"
)

_TELEMETRY_REASON_KEYWORDS = (
    "stale",
    "disconnected",
    "telemetry_timeout",
    "heartbeat_timeout",
    "断采",
    "心跳超时",
    "采集超时",
)

_VERDICT_TO_OPTIMIZATION_RESULT = {
    "pending": "unevaluated",
    "unevaluated": "unevaluated",
    "PASS": "passed",
    "passed": "passed",
    "INCORRECT": "failed",
    "INVALID": "failed",
    "ERROR": "failed",
    "REJECT": "failed",
    "no_benefit": "failed",
    "failed": "failed",
    "inconclusive": "inconclusive",
}

_PROTECTED_GPU_STRINGS = frozenset({"2", "3", "gpu-2", "gpu-3", "gpu2", "gpu3", "gpu_2", "gpu_3"})
_PROTECTED_SERVICE_PATTERNS = (
    re.compile(r"gpu[-_]?2[-_]?3[-_]?sglang", re.IGNORECASE),
    re.compile(r"\bsglang\b", re.IGNORECASE),
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bHF_TOKEN\b", re.IGNORECASE),
    re.compile(r"\bOPENAI_API_KEY\b", re.IGNORECASE),
    re.compile(r"\bSSH_AUTH_SOCK\b", re.IGNORECASE),
    re.compile(r"\bAWS_SECRET_ACCESS_KEY\b", re.IGNORECASE),
    re.compile(r"\bANTHROPIC_API_KEY\b", re.IGNORECASE),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{12,}\b"),
    re.compile(r"-----BEGIN\s+[A-Z0-9\s]*PRIVATE KEY-----"),
)
_SECRET_KEY_NAMES = frozenset(
    {
        "hf_token",
        "openai_api_key",
        "ssh_auth_sock",
        "aws_secret_access_key",
        "anthropic_api_key",
        "api_key",
        "secret_key",
        "private_key",
        "auth_token",
    }
)
_SENSITIVE_CONTENT_KEYS = frozenset(
    {
        "raw_prompt",
        "prompt_text",
        "user_prompt",
        "system_prompt",
        "messages",
        "ground_truth",
        "ground_truth_answer",
        "reference_answer",
        "cross_task_opt_flag",
        "cross_task_optimization_switch",
    }
)
_PATH_TRAVERSAL_PATTERNS = (
    re.compile(r"(^|[\\/])\.\.([\\/]|$)"),
    re.compile(r"%2e%2e", re.IGNORECASE),
    re.compile(r"^/(etc|root)/"),
)


class VerdictConflictError(ValueError):
    """Raised when final_result.raw_verdict and legacy final_result.verdict disagree."""


@dataclass(frozen=True)
class ValidationIssue:
    """Structured contract or safety validation finding."""

    code: str
    path: str
    message: str


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _reject_non_finite_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def loads_strict_json(raw_text: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(raw_text, parse_constant=_reject_non_finite_constant)


def dumps_strict_json(obj: Any) -> str:
    """Serialize JSON while strictly forbidding non-finite numbers."""
    return json.dumps(obj, allow_nan=False, ensure_ascii=False)


def parse_iso8601_utc(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string ending with 'Z' (Python 3.9 compatible)."""
    if not isinstance(value, str):
        raise ValueError("Timestamp must be a string")
    match = _ISO8601_UTC_RE.match(value)
    if not match:
        raise ValueError(f"Timestamp must be ISO-8601 UTC ending with 'Z': {value!r}")
    year, month, day, hour, minute, second, frac = match.groups()
    microsecond = 0
    if frac:
        padded = (frac + "000000")[:6]
        microsecond = int(padded)
    return datetime(
        int(year),
        int(month),
        int(day),
        int(hour),
        int(minute),
        int(second),
        microsecond,
        tzinfo=timezone.utc,
    )


def check_finite_numbers(obj: Any, path: str = "$") -> List[ValidationIssue]:
    """Recursively ensure no NaN, Inf, or -Inf float values appear in a decoded object."""
    issues: List[ValidationIssue] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(
                ValidationIssue(
                    code="NON_FINITE_NUMBER",
                    path=path,
                    message=f"Non-finite float value {obj!r} is forbidden",
                )
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(check_finite_numbers(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            issues.extend(check_finite_numbers(item, f"{path}[{idx}]"))
    return issues


def validate_opaque_id(value: Any, path: str) -> List[ValidationIssue]:
    """Validate an opaque non-empty ID string without restricting to UUIDv4."""
    issues: List[ValidationIssue] = []
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        issues.append(
            ValidationIssue(
                code="INVALID_OPAQUE_ID",
                path=path,
                message=f"ID must be a non-empty trimmed string, got {value!r}",
            )
        )
        return issues
    if any(ord(ch) < 32 for ch in value) or "\x00" in value:
        issues.append(
            ValidationIssue(
                code="INVALID_OPAQUE_ID",
                path=path,
                message="ID contains control characters",
            )
        )
    if ".." in value or "/" in value or "\\" in value or "%2e%2e" in value.lower():
        issues.append(
            ValidationIssue(
                code="PATH_TRAVERSAL_LEAKAGE",
                path=path,
                message=f"ID contains path traversal or separator characters: {value!r}",
            )
        )
    return issues


def validate_iso8601_utc(
    value: Any, path: str, *, allow_none: bool = False
) -> List[ValidationIssue]:
    """Validate an ISO-8601 UTC timestamp string ending in 'Z'."""
    if value is None:
        if allow_none:
            return []
        return [
            ValidationIssue(
                code="INVALID_UTC_TIMESTAMP",
                path=path,
                message="Timestamp cannot be null",
            )
        ]
    try:
        parse_iso8601_utc(value)
    except ValueError as exc:
        return [
            ValidationIssue(
                code="INVALID_UTC_TIMESTAMP",
                path=path,
                message=str(exc),
            )
        ]
    return []


def validate_envelope(payload: Any, path: str = "$") -> List[ValidationIssue]:
    """Validate top-level response envelope fields (schema_version, data_kind, finite numbers)."""
    issues: List[ValidationIssue] = []
    if not isinstance(payload, dict):
        return [
            ValidationIssue(
                code="INVALID_PAYLOAD_TYPE",
                path=path,
                message="Payload must be a JSON object",
            )
        ]
    if payload.get("schema_version") != SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                code="INVALID_SCHEMA_VERSION",
                path=f"{path}.schema_version",
                message=f"Expected schema_version={SCHEMA_VERSION!r}, got {payload.get('schema_version')!r}",
            )
        )
    data_kind = payload.get("data_kind")
    if data_kind not in VALID_DATA_KINDS:
        issues.append(
            ValidationIssue(
                code="INVALID_DATA_KIND",
                path=f"{path}.data_kind",
                message=f"data_kind must be one of {sorted(VALID_DATA_KINDS)}, got {data_kind!r}",
            )
        )
    issues.extend(check_finite_numbers(payload, path=path))
    return issues


def validate_progress(progress: Any, path: str) -> List[ValidationIssue]:
    """Keep missing counters distinct from zero and reject undefined percentages."""
    issues: List[ValidationIssue] = []
    if not isinstance(progress, dict):
        return [
            ValidationIssue(
                code="INVALID_PROGRESS",
                path=path,
                message="progress must be an object",
            )
        ]
    for req_key in ("current", "total", "unit"):
        if req_key not in progress:
            issues.append(
                ValidationIssue(
                    code="MISSING_PROGRESS_FIELD",
                    path=f"{path}.{req_key}",
                    message=f"Missing required progress field {req_key!r}",
                )
            )
    current = progress.get("current")
    total = progress.get("total")
    unit = progress.get("unit")
    # The API supplies explicit provenance for unreported counters. Never
    # infer zero from a missing counter or silently accept a missing key.
    unknown = current is None and total is None
    for field, value in (("current", current), ("total", total)):
        reason = progress.get(f"{field}_missing_reason")
        if value is not None:
            valid = _is_number(value) and math.isfinite(value) and value >= 0 and reason is None
        elif unknown:
            valid = isinstance(reason, str) and bool(reason.strip())
        else:
            valid = field == "total" and (reason is None or (isinstance(reason, str) and bool(reason.strip())))
        if not valid:
            issues.append(
                ValidationIssue(
                    code="INVALID_PROGRESS",
                    path=f"{path}.{field}",
                    message=f"Invalid {field} value or missing-data reason",
                )
            )
    if total == 0 and current != 0:
        issues.append(
            ValidationIssue(
                code="INVALID_PROGRESS",
                path=f"{path}.total",
                message="Zero progress.total requires zero progress.current",
            )
        )
    if total is None or total == 0:
        for pct_key in ("percent", "percentage", "ratio", "progress_pct"):
            if pct_key in progress and progress[pct_key] is not None:
                issues.append(
                    ValidationIssue(
                        code=("FAKE_PERCENT_WITH_NULL_TOTAL" if total is None
                              else "FAKE_PERCENT_WITH_ZERO_TOTAL"),
                        path=f"{path}.{pct_key}",
                        message=f"No percentage can be reported with total={total!r}",
                    )
                )
    if not (unknown and unit is None) and (not isinstance(unit, str) or not unit.strip()):
        issues.append(
            ValidationIssue(
                code="INVALID_PROGRESS",
                path=f"{path}.unit",
                message=f"progress.unit must be a non-empty string, got {unit!r}",
            )
        )
    return issues


def validate_three_state_invariants(summary: Dict[str, Any], path: str = "$") -> List[ValidationIssue]:
    """Validate strict 3-state decoupling invariants across status, freshness, and optimization_result."""
    issues: List[ValidationIssue] = []
    status = summary.get("status")
    freshness = summary.get("freshness")
    opt_result = summary.get("optimization_result")
    mode = summary.get("mode")
    failure_reason = summary.get("failure_reason")
    failure_category = summary.get("failure_category")
    retryable = summary.get("retryable")

    if status != "succeeded" and opt_result == "passed":
        issues.append(
            ValidationIssue(
                code="THREE_STATE_NON_SUCCEEDED_PASSED",
                path=f"{path}.optimization_result",
                message=(
                    f"Non-succeeded run (status={status!r}) cannot have "
                    "optimization_result='passed'"
                ),
            )
        )

    if mode == "trial_batch" and opt_result == "passed" and (
        summary.get("formal_acceptance") is True or summary.get("acceptance_eligible") is True
    ):
        issues.append(
            ValidationIssue(
                code="THREE_STATE_TRIAL_SUBSTITUTED_FOR_FORMAL_PASS",
                path=f"{path}.optimization_result",
                message="trial_batch run cannot declare formal acceptance eligibility on passed verdict",
            )
        )

    if (
        status == "succeeded"
        and opt_result == "passed"
        and isinstance(failure_reason, str)
        and failure_reason.strip()
    ):
        issues.append(
            ValidationIssue(
                code="THREE_STATE_PASSED_WITH_FAILURE_REASON",
                path=f"{path}.failure_reason",
                message=(
                    f"Run with status='succeeded' and optimization_result='passed' "
                    f"must not carry non-empty failure_reason={failure_reason!r}"
                ),
            )
        )

    if status == "running" and freshness == "ended":
        issues.append(
            ValidationIssue(
                code="THREE_STATE_RUNNING_ENDED_FRESHNESS",
                path=f"{path}.freshness",
                message="Running task cannot have freshness='ended'",
            )
        )

    if status == "failed":
        if not isinstance(failure_reason, str) or not failure_reason.strip():
            issues.append(
                ValidationIssue(
                    code="MISSING_FAILURE_REASON",
                    path=f"{path}.failure_reason",
                    message="Failed run must provide a non-empty failure_reason",
                )
            )
        else:
            reason_lower = failure_reason.lower()
            is_telemetry_fault = (
                failure_category == "telemetry"
                or (
                    freshness in {"stale", "disconnected"}
                    and any(kw in reason_lower for kw in _TELEMETRY_REASON_KEYWORDS)
                )
            )
            if is_telemetry_fault:
                issues.append(
                    ValidationIssue(
                        code="THREE_STATE_TELEMETRY_MISCLASSIFIED_AS_FAILED",
                        path=f"{path}.status",
                        message=(
                            "Telemetry stale/disconnected fault must not flip status to 'failed': "
                            f"failure_reason={failure_reason!r}"
                        ),
                    )
                )

    if "retryable" in summary and summary["retryable"] is not None:
        if not isinstance(retryable, bool):
            issues.append(
                ValidationIssue(
                    code="INVALID_RETRYABLE_FLAG",
                    path=f"{path}.retryable",
                    message=f"retryable must be boolean when present, got {retryable!r}",
                )
            )

    return issues


def validate_anti_leakage(
    obj: Any,
    path: str = "$",
    *,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Detect GPU 2/3 leakage, protected sglang service, secrets, raw prompts, path traversal, cross-site leaks."""
    issues: List[ValidationIssue] = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            key_lower = key_str.lower()
            child_path = f"{path}.{key_str}"

            if key_lower in _SECRET_KEY_NAMES and value is not None and str(value).strip():
                issues.append(
                    ValidationIssue(
                        code="SECRET_LEAKAGE",
                        path=child_path,
                        message=f"Forbidden secret field {key_str!r} exposed",
                    )
                )

            if key_lower in _SENSITIVE_CONTENT_KEYS and value is not None:
                issues.append(
                    ValidationIssue(
                        code="SENSITIVE_CONTENT_LEAKAGE",
                        path=child_path,
                        message=f"Forbidden raw prompt/answer/optimization-switch field {key_str!r} exposed",
                    )
                )

            if key_lower == "gpu_ids" and isinstance(value, list):
                for idx, gid in enumerate(value):
                    gid_norm = str(gid).strip().lower()
                    if gid in (2, 3) or gid_norm in _PROTECTED_GPU_STRINGS:
                        issues.append(
                            ValidationIssue(
                                code="PROTECTED_GPU_LEAKAGE",
                                path=f"{child_path}[{idx}]",
                                message=f"Protected GPU {gid!r} (GPU 2/3) must never be exposed",
                            )
                        )

            if key_lower == "memory_by_gpu_mib" and isinstance(value, dict):
                for gk in value.keys():
                    if str(gk).strip().lower() in _PROTECTED_GPU_STRINGS:
                        issues.append(
                            ValidationIssue(
                                code="PROTECTED_GPU_LEAKAGE",
                                path=f"{child_path}.{gk}",
                                message=f"Protected GPU {gk!r} memory telemetry must never be exposed",
                            )
                        )

            if key_lower == "site_ref" and isinstance(value, str) and allowed_site_refs is not None:
                if value not in allowed_site_refs:
                    issues.append(
                        ValidationIssue(
                            code="CROSS_SITE_REF_LEAKAGE",
                            path=child_path,
                            message=(
                                f"site_ref={value!r} outside allowed single-site set "
                                f"{sorted(allowed_site_refs)}"
                            ),
                        )
                    )

            issues.extend(
                validate_anti_leakage(value, child_path, allowed_site_refs=allowed_site_refs)
            )
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            issues.extend(
                validate_anti_leakage(item, f"{path}[{idx}]", allowed_site_refs=allowed_site_refs)
            )
    elif isinstance(obj, str):
        for pat in _PROTECTED_SERVICE_PATTERNS:
            if pat.search(obj):
                issues.append(
                    ValidationIssue(
                        code="PROTECTED_SERVICE_LEAKAGE",
                        path=path,
                        message=f"Protected GPU 2/3 service reference detected in {obj!r}",
                    )
                )
                break
        for pat in _SECRET_VALUE_PATTERNS:
            if pat.search(obj):
                issues.append(
                    ValidationIssue(
                        code="SECRET_LEAKAGE",
                        path=path,
                        message="Credential/token pattern detected in output",
                    )
                )
                break
        if "\x00" in obj or any(pat.search(obj) for pat in _PATH_TRAVERSAL_PATTERNS):
            issues.append(
                ValidationIssue(
                    code="PATH_TRAVERSAL_LEAKAGE",
                    path=path,
                    message=f"Path traversal or restricted filesystem path detected in {obj!r}",
                )
            )

    return issues


def validate_summary(
    summary: Any,
    path: str = "$",
    *,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate a run/attempt summary object against the v0 contract."""
    issues: List[ValidationIssue] = []
    if not isinstance(summary, dict):
        return [
            ValidationIssue(
                code="INVALID_SUMMARY_TYPE",
                path=path,
                message="Summary must be an object",
            )
        ]

    issues.extend(check_finite_numbers(summary, path=path))

    for field in REQUIRED_SUMMARY_FIELDS:
        if field not in summary:
            issues.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    path=f"{path}.{field}",
                    message=f"Missing required summary field {field!r}",
                )
            )

    if "run_id" in summary:
        issues.extend(validate_opaque_id(summary["run_id"], f"{path}.run_id"))
    if "attempt_id" in summary:
        issues.extend(validate_opaque_id(summary["attempt_id"], f"{path}.attempt_id"))

    enum_checks = (
        ("type", VALID_TYPES, "INVALID_RUN_TYPE"),
        ("modality", VALID_MODALITIES, "INVALID_MODALITY"),
        ("mode", VALID_MODES, "INVALID_MODE"),
        ("status", VALID_STATUSES, "INVALID_STATUS"),
        ("freshness", VALID_FRESHNESS, "INVALID_FRESHNESS"),
        ("optimization_result", VALID_OPTIMIZATION_RESULTS, "INVALID_OPTIMIZATION_RESULT"),
    )
    for field, allowed, code in enum_checks:
        if field in summary and summary[field] not in allowed:
            issues.append(
                ValidationIssue(
                    code=code,
                    path=f"{path}.{field}",
                    message=f"{field}={summary[field]!r} not in {sorted(allowed)}",
                )
            )

    counters = summary.get("progress")
    not_started = (
        summary.get("status") in ("queued", "cancelled")
        and summary.get("started_at") is None
        and summary.get("last_sample_at") is None
        and summary.get("last_heartbeat_at") is None
        and isinstance(counters, dict)
        and counters.get("current") in (None, 0)
    )
    for str_field in ("model", "phase"):
        if str_field in summary:
            val = summary[str_field]
            if str_field == "phase" and val is None and not_started:
                continue
            if not isinstance(val, str) or not val.strip():
                issues.append(
                    ValidationIssue(
                        code="INVALID_STRING_FIELD",
                        path=f"{path}.{str_field}",
                        message=f"{str_field} must be a non-empty string, got {val!r}",
                    )
                )

    if "gpu_ids" in summary:
        gpu_ids = summary["gpu_ids"]
        if not isinstance(gpu_ids, list):
            issues.append(
                ValidationIssue(
                    code="INVALID_GPU_IDS",
                    path=f"{path}.gpu_ids",
                    message="gpu_ids must be a list",
                )
            )
        else:
            for idx, gid in enumerate(gpu_ids):
                is_valid_int = _is_int(gid) and gid >= 0
                is_valid_str = isinstance(gid, str) and bool(gid.strip())
                if not is_valid_int and not is_valid_str:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_GPU_IDS",
                            path=f"{path}.gpu_ids[{idx}]",
                            message=f"Invalid GPU ID entry {gid!r}",
                        )
                    )

    if "started_at" in summary:
        issues.extend(
            validate_iso8601_utc(summary["started_at"], f"{path}.started_at", allow_none=not_started)
        )
    if "updated_at" in summary:
        issues.extend(validate_iso8601_utc(summary["updated_at"], f"{path}.updated_at"))
    if "finished_at" in summary:
        issues.extend(
            validate_iso8601_utc(summary["finished_at"], f"{path}.finished_at", allow_none=True)
        )
    if "last_sample_at" in summary:
        issues.extend(
            validate_iso8601_utc(
                summary["last_sample_at"], f"{path}.last_sample_at", allow_none=True
            )
        )

    if "progress" in summary:
        issues.extend(validate_progress(summary["progress"], f"{path}.progress"))

    if summary.get("assumed_engine_without_manifest") is True:
        issues.append(
            ValidationIssue(
                code="ASSUMED_ENGINE_FORBIDDEN",
                path=f"{path}.assumed_engine_without_manifest",
                message="Inference engine must come from manifest, never hardcoded",
            )
        )

    issues.extend(validate_three_state_invariants(summary, path=path))
    issues.extend(
        validate_anti_leakage(summary, path=path, allowed_site_refs=allowed_site_refs)
    )
    return issues


def validate_request_conservation(counts: Any, path: str = "$") -> List[ValidationIssue]:
    """Validate online request conservation while preserving real measured zero counts."""
    issues: List[ValidationIssue] = []
    if not isinstance(counts, dict):
        return [
            ValidationIssue(
                code="INVALID_REQUEST_COUNTS",
                path=path,
                message="Request counts must be a dict",
            )
        ]

    required = ("offered_requests", "successful_requests", "failed_requests", "timed_out_requests")
    for field in required:
        val = counts.get(field)
        if not _is_int(val) or val < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_REQUEST_COUNT",
                    path=f"{path}.{field}",
                    message=f"{field} must be a non-negative integer, got {val!r}",
                )
            )

    if issues:
        return issues

    offered = counts["offered_requests"]
    successful = counts["successful_requests"]
    failed = counts["failed_requests"]
    timed_out = counts["timed_out_requests"]
    if offered != successful + failed + timed_out:
        issues.append(
            ValidationIssue(
                code="REQUEST_CONSERVATION_VIOLATION",
                path=path,
                message=(
                    f"offered_requests ({offered}) != successful ({successful}) + "
                    f"failed ({failed}) + timed_out ({timed_out})"
                ),
            )
        )

    if "zero_token_requests" in counts and counts["zero_token_requests"] is not None:
        zt = counts["zero_token_requests"]
        if not _is_int(zt) or zt < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_REQUEST_COUNT",
                    path=f"{path}.zero_token_requests",
                    message=f"zero_token_requests must be non-negative int, got {zt!r}",
                )
            )
        elif zt > offered:
            issues.append(
                ValidationIssue(
                    code="ZERO_TOKEN_CONSERVATION_VIOLATION",
                    path=f"{path}.zero_token_requests",
                    message=f"zero_token_requests ({zt}) exceeds offered_requests ({offered})",
                )
            )
    return issues


def validate_metric_comparison(metric_a: Dict[str, Any], metric_b: Dict[str, Any]) -> List[ValidationIssue]:
    """Disallow cross-scope or cross-unit metric comparisons."""
    issues: List[ValidationIssue] = []
    name_a = metric_a.get("metric")
    name_b = metric_b.get("metric")
    if name_a != name_b:
        issues.append(
            ValidationIssue(
                code="INCOMPATIBLE_METRIC_COMPARISON",
                path="$.compare",
                message=f"Cannot compare different metrics {name_a!r} vs {name_b!r}",
            )
        )
    unit_a = metric_a.get("unit")
    unit_b = metric_b.get("unit")
    if not unit_a or not unit_b or unit_a != unit_b:
        issues.append(
            ValidationIssue(
                code="CROSS_UNIT_COMPARISON",
                path="$.compare.unit",
                message=f"Cannot compare metrics with units {unit_a!r} vs {unit_b!r}",
            )
        )
    scope_a = metric_a.get("timing_scope")
    scope_b = metric_b.get("timing_scope")
    if scope_a not in VALID_TIMING_SCOPES or scope_b not in VALID_TIMING_SCOPES:
        issues.append(
            ValidationIssue(
                code="MISSING_TIMING_SCOPE",
                path="$.compare.timing_scope",
                message=f"Both compared metrics require valid timing_scope, got {scope_a!r}, {scope_b!r}",
            )
        )
    elif scope_a != scope_b:
        issues.append(
            ValidationIssue(
                code="CROSS_SCOPE_COMPARISON",
                path="$.compare.timing_scope",
                message=f"Cross-scope comparison forbidden: {scope_a!r} vs {scope_b!r}",
            )
        )
    return issues


def _validate_metric_payload(
    event: Dict[str, Any],
    *,
    modality: Optional[str],
    run_type: Optional[str],
    path: str,
) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    metric = event.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        issues.append(
            ValidationIssue(
                code="MISSING_METRIC_NAME",
                path=f"{path}.metric",
                message="metric event requires non-empty metric name",
            )
        )
        return issues

    unit = event.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        issues.append(
            ValidationIssue(
                code="MISSING_METRIC_UNIT",
                path=f"{path}.unit",
                message=f"metric {metric!r} missing required non-empty unit",
            )
        )

    if "value" not in event:
        issues.append(
            ValidationIssue(
                code="MISSING_METRIC_VALUE_FIELD",
                path=f"{path}.value",
                message="metric event must include 'value' field (number or null)",
            )
        )
    else:
        value = event["value"]
        missing_reason = event.get("missing_reason")
        has_reason = isinstance(missing_reason, str) and bool(missing_reason.strip())
        if value is None:
            if not has_reason:
                issues.append(
                    ValidationIssue(
                        code="MISSING_VALUE_WITHOUT_REASON",
                        path=f"{path}.missing_reason",
                        message="Null metric value must provide a non-empty missing_reason",
                    )
                )
        else:
            if not _is_number(value):
                issues.append(
                    ValidationIssue(
                        code="INVALID_METRIC_VALUE",
                        path=f"{path}.value",
                        message=f"Metric value must be finite number or null, got {value!r}",
                    )
                )
            elif not math.isfinite(float(value)):
                issues.append(
                    ValidationIssue(
                        code="NON_FINITE_NUMBER",
                        path=f"{path}.value",
                        message=f"Non-finite metric value {value!r} is forbidden",
                    )
                )
            if has_reason:
                issues.append(
                    ValidationIssue(
                        code="ZERO_OR_VALUE_FILLED_ON_MISSING",
                        path=f"{path}.value",
                        message=(
                            f"Metric with missing_reason={missing_reason!r} must have value=null, "
                            f"not {value!r}"
                        ),
                    )
                )

    phase = event.get("phase")
    if not isinstance(phase, str) or not phase.strip():
        issues.append(
            ValidationIssue(
                code="MISSING_METRIC_PHASE",
                path=f"{path}.phase",
                message="metric event requires non-empty phase",
            )
        )

    expected_unit = METRIC_UNITS.get(metric)
    if expected_unit is not None and isinstance(unit, str) and unit.strip() and unit != expected_unit:
        issues.append(
            ValidationIssue(
                code="UNIT_MISMATCH",
                path=f"{path}.unit",
                message=f"Metric {metric!r} requires unit {expected_unit!r}, got {unit!r}",
            )
        )

    if metric in TRAINING_THROUGHPUT_METRICS and isinstance(unit, str) and unit.strip():
        if not _TRAINING_THROUGHPUT_UNIT_RE.match(unit) or unit == "1/s":
            issues.append(
                ValidationIssue(
                    code="TRAINING_THROUGHPUT_UNIT_INVALID",
                    path=f"{path}.unit",
                    message=(
                        f"Training throughput {metric!r} must state counted object and denominator "
                        f"(e.g. token/s, samples/s, rollouts/s), got {unit!r}"
                    ),
                )
            )

    effective_modality = modality or event.get("modality")
    if effective_modality == "text" and metric in VISION_ONLY_METRICS:
        issues.append(
            ValidationIssue(
                code="MODALITY_METRIC_MISMATCH",
                path=f"{path}.metric",
                message=f"Vision metric {metric!r} cannot appear on text modality run",
            )
        )
    elif effective_modality == "vision" and metric in TEXT_ONLY_METRICS:
        issues.append(
            ValidationIssue(
                code="MODALITY_METRIC_MISMATCH",
                path=f"{path}.metric",
                message=f"Text metric {metric!r} cannot appear on vision modality run",
            )
        )

    timing_scope = event.get("timing_scope")
    if timing_scope is not None:
        if timing_scope not in VALID_TIMING_SCOPES:
            issues.append(
                ValidationIssue(
                    code="INVALID_TIMING_SCOPE",
                    path=f"{path}.timing_scope",
                    message=f"timing_scope={timing_scope!r} not in {sorted(VALID_TIMING_SCOPES)}",
                )
            )
        else:
            if timing_scope == "offline_batch" and metric.startswith("ttft") and event.get("value") is not None:
                issues.append(
                    ValidationIssue(
                        code="SCOPE_METRIC_MISMATCH",
                        path=f"{path}.metric",
                        message="offline_batch scope cannot report non-null TTFT metric",
                    )
                )
            if timing_scope in {"gpu_forward", "end_to_end"} and metric in TEXT_ONLY_METRICS:
                issues.append(
                    ValidationIssue(
                        code="SCOPE_METRIC_MISMATCH",
                        path=f"{path}.timing_scope",
                        message=f"Text metric {metric!r} incompatible with vision scope {timing_scope!r}",
                    )
                )
            if timing_scope in {"offline_batch", "online_request"} and metric in VISION_ONLY_METRICS:
                issues.append(
                    ValidationIssue(
                        code="SCOPE_METRIC_MISMATCH",
                        path=f"{path}.timing_scope",
                        message=f"Vision metric {metric!r} incompatible with text scope {timing_scope!r}",
                    )
                )
    elif run_type == "inference" or metric in INFERENCE_SCOPED_METRICS:
        issues.append(
            ValidationIssue(
                code="MISSING_TIMING_SCOPE",
                path=f"{path}.timing_scope",
                message=f"Inference metric {metric!r} requires explicit timing_scope",
            )
        )

    effective_type = run_type
    if effective_type is None and (
        metric in {"loss", "learning_rate"} or metric in TRAINING_THROUGHPUT_METRICS
    ):
        effective_type = "training"
    if effective_type == "training" and isinstance(phase, str) and phase not in VALID_TRAIN_PHASES:
        issues.append(
            ValidationIssue(
                code="INVALID_TRAIN_PHASE",
                path=f"{path}.phase",
                message=f"Training metric phase must be 'train' or 'eval', got {phase!r}",
            )
        )

    if "global_step" in event and event["global_step"] is not None:
        gs = event["global_step"]
        if not _is_int(gs) or gs < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_GLOBAL_STEP",
                    path=f"{path}.global_step",
                    message=f"global_step must be non-negative int, got {gs!r}",
                )
            )

    if "sample_count" in event and event["sample_count"] is not None:
        sc = event["sample_count"]
        if not _is_int(sc) or sc < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_SAMPLE_COUNT",
                    path=f"{path}.sample_count",
                    message=f"sample_count must be non-negative int, got {sc!r}",
                )
            )

    if "window" in event and event["window"] is not None:
        win = event["window"]
        if not isinstance(win, dict) or "start" not in win or "end" not in win:
            issues.append(
                ValidationIssue(
                    code="INVALID_METRIC_WINDOW",
                    path=f"{path}.window",
                    message="window must be {start, end}",
                )
            )
        else:
            start_issues = validate_iso8601_utc(win["start"], f"{path}.window.start")
            end_issues = validate_iso8601_utc(win["end"], f"{path}.window.end")
            issues.extend(start_issues)
            issues.extend(end_issues)
            if not start_issues and not end_issues:
                if parse_iso8601_utc(win["start"]) > parse_iso8601_utc(win["end"]):
                    issues.append(
                        ValidationIssue(
                            code="INVALID_METRIC_WINDOW",
                            path=f"{path}.window",
                            message="window.start must be <= window.end",
                        )
                    )

    return issues


def validate_event(
    event: Any,
    *,
    modality: Optional[str] = None,
    run_type: Optional[str] = None,
    expected_run_id: Optional[str] = None,
    expected_attempt_id: Optional[str] = None,
    allowed_site_refs: Optional[Set[str]] = None,
    path: str = "$",
) -> List[ValidationIssue]:
    """Validate a single telemetry event envelope and kind-specific payload."""
    issues: List[ValidationIssue] = []
    if not isinstance(event, dict):
        return [
            ValidationIssue(
                code="INVALID_EVENT_TYPE",
                path=path,
                message="Event must be a JSON object",
            )
        ]

    issues.extend(check_finite_numbers(event, path=path))

    for field in REQUIRED_EVENT_FIELDS:
        if field not in event:
            issues.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    path=f"{path}.{field}",
                    message=f"Missing required event field {field!r}",
                )
            )

    if "run_id" in event:
        issues.extend(validate_opaque_id(event["run_id"], f"{path}.run_id"))
        if expected_run_id is not None and event["run_id"] != expected_run_id:
            issues.append(
                ValidationIssue(
                    code="CROSS_RUN_EVENT_MISMATCH",
                    path=f"{path}.run_id",
                    message=f"Expected run_id={expected_run_id!r}, got {event['run_id']!r}",
                )
            )

    if "attempt_id" in event:
        issues.extend(validate_opaque_id(event["attempt_id"], f"{path}.attempt_id"))
        if expected_attempt_id is not None and event["attempt_id"] != expected_attempt_id:
            issues.append(
                ValidationIssue(
                    code="CROSS_ATTEMPT_EVENT_MISMATCH",
                    path=f"{path}.attempt_id",
                    message=f"Expected attempt_id={expected_attempt_id!r}, got {event['attempt_id']!r}",
                )
            )

    if "seq" in event:
        seq = event["seq"]
        if not _is_int(seq) or seq < 1:
            issues.append(
                ValidationIssue(
                    code="INVALID_EVENT_SEQ",
                    path=f"{path}.seq",
                    message=f"Event seq must be integer >= 1, got {seq!r}",
                )
            )

    if "timestamp_utc" in event:
        issues.extend(validate_iso8601_utc(event["timestamp_utc"], f"{path}.timestamp_utc"))

    if "source" in event:
        src = event["source"]
        if not isinstance(src, str) or not src.strip():
            issues.append(
                ValidationIssue(
                    code="INVALID_EVENT_SOURCE",
                    path=f"{path}.source",
                    message=f"Event source must be non-empty string, got {src!r}",
                )
            )

    kind = event.get("kind")
    if "kind" in event and kind not in VALID_EVENT_KINDS:
        issues.append(
            ValidationIssue(
                code="INVALID_EVENT_KIND",
                path=f"{path}.kind",
                message=f"kind={kind!r} not in {sorted(VALID_EVENT_KINDS)}",
            )
        )

    if kind == "metric":
        issues.extend(
            _validate_metric_payload(
                event,
                modality=modality,
                run_type=run_type,
                path=path,
            )
        )
    elif kind == "resume":
        resumed_from = event.get("resumed_from")
        if resumed_from is not None:
            if not isinstance(resumed_from, dict):
                issues.append(
                    ValidationIssue(
                        code="INVALID_RESUMED_FROM",
                        path=f"{path}.resumed_from",
                        message="resumed_from must be an object",
                    )
                )
            else:
                issues.extend(
                    validate_opaque_id(
                        resumed_from.get("attempt_id"), f"{path}.resumed_from.attempt_id"
                    )
                )
                gs = resumed_from.get("global_step")
                if not _is_int(gs) or gs < 0:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_RESUMED_FROM",
                            path=f"{path}.resumed_from.global_step",
                            message=f"resumed_from.global_step must be int >= 0, got {gs!r}",
                        )
                    )

    if event.get("assumed_engine_without_manifest") is True:
        issues.append(
            ValidationIssue(
                code="ASSUMED_ENGINE_FORBIDDEN",
                path=f"{path}.assumed_engine_without_manifest",
                message="Inference engine must come from manifest, never hardcoded",
            )
        )

    issues.extend(validate_anti_leakage(event, path=path, allowed_site_refs=allowed_site_refs))
    return issues


def _summary_sort_tuple(item: Dict[str, Any]) -> Tuple[datetime, str]:
    updated = item.get("updated_at")
    dt = datetime.min.replace(tzinfo=timezone.utc)
    if isinstance(updated, str):
        try:
            dt = parse_iso8601_utc(updated)
        except ValueError:
            pass
    return (dt, str(item.get("run_id", "")))


def _check_default_sort_order(
    items: Sequence[Any], *, path: str = "$.items"
) -> List[ValidationIssue]:
    sort_keys: List[Tuple[datetime, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        rid = item.get("run_id")
        updated_at = item.get("updated_at")
        if isinstance(rid, str) and isinstance(updated_at, str):
            try:
                sort_keys.append((parse_iso8601_utc(updated_at), rid))
            except ValueError:
                pass
    for idx in range(len(sort_keys) - 1):
        cur_dt, cur_rid = sort_keys[idx]
        nxt_dt, nxt_rid = sort_keys[idx + 1]
        if (cur_dt < nxt_dt) or (cur_dt == nxt_dt and cur_rid < nxt_rid):
            return [
                ValidationIssue(
                    code="INVALID_DEFAULT_SORT_ORDER",
                    path=path,
                    message=(
                        f"Default order must be updated_at DESC, run_id DESC: "
                        f"item {idx} ({cur_dt.isoformat()}, {cur_rid!r}) preceded "
                        f"item {idx + 1} ({nxt_dt.isoformat()}, {nxt_rid!r})"
                    ),
                )
            ]
    return []


def validate_runs_list_response(
    payload: Any,
    *,
    expected_default_sort: bool = False,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate GET /api/v1/runs response contract."""
    issues = validate_envelope(payload, path="$")
    if not isinstance(payload, dict):
        return issues

    if "items" not in payload or not isinstance(payload["items"], list):
        issues.append(
            ValidationIssue(
                code="MISSING_REQUIRED_FIELD",
                path="$.items",
                message="runs response must include list field 'items'",
            )
        )
        return issues

    if "next_cursor" not in payload or (
        payload["next_cursor"] is not None and not isinstance(payload["next_cursor"], str)
    ):
        issues.append(
            ValidationIssue(
                code="INVALID_NEXT_CURSOR",
                path="$.next_cursor",
                message="next_cursor must be present as string or null",
            )
        )

    seen_run_ids: Set[str] = set()
    for idx, item in enumerate(payload["items"]):
        item_path = f"$.items[{idx}]"
        issues.extend(validate_summary(item, path=item_path, allowed_site_refs=allowed_site_refs))
        if isinstance(item, dict):
            rid = item.get("run_id")
            if isinstance(rid, str):
                if rid in seen_run_ids:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_RUN_ID_IN_LIST",
                            path=f"{item_path}.run_id",
                            message=f"Duplicate run_id={rid!r} in runs list; expected one row per run_id",
                        )
                    )
                seen_run_ids.add(rid)

    if expected_default_sort:
        issues.extend(_check_default_sort_order(payload["items"], path="$.items"))

    return issues


def _validate_resumed_from(resumed_from: Any, path: str) -> List[ValidationIssue]:
    if resumed_from is None:
        return []
    issues: List[ValidationIssue] = []
    if not isinstance(resumed_from, dict):
        return [
            ValidationIssue(
                code="INVALID_RESUMED_FROM",
                path=path,
                message="resumed_from must be null or {attempt_id, global_step}",
            )
        ]
    issues.extend(validate_opaque_id(resumed_from.get("attempt_id"), f"{path}.attempt_id"))
    gs = resumed_from.get("global_step")
    if not _is_int(gs) or gs < 0:
        issues.append(
            ValidationIssue(
                code="INVALID_RESUMED_FROM",
                path=f"{path}.global_step",
                message=f"resumed_from.global_step must be int >= 0, got {gs!r}",
            )
        )
    return issues


def canonicalize_final_result_verdict(
    final_result: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve canonical final_result.raw_verdict vs legacy verdict without silent overwrite.

    Director ruling #1:
    - final_result.raw_verdict is canonical.
    - Legacy final_result.verdict is accepted for backward-compatible ingestion.
    - Conflicting raw_verdict vs verdict MUST raise VerdictConflictError.
    """
    raw_verdict = final_result.get("raw_verdict")
    legacy_verdict = final_result.get("verdict")

    raw_mapped: Optional[str] = None
    legacy_mapped: Optional[str] = None

    if raw_verdict is not None:
        if not isinstance(raw_verdict, str) or raw_verdict not in _VERDICT_TO_OPTIMIZATION_RESULT:
            raise VerdictConflictError(f"Unknown authoritative raw_verdict={raw_verdict!r}")
        raw_mapped = _VERDICT_TO_OPTIMIZATION_RESULT[raw_verdict]

    if legacy_verdict is not None:
        if not isinstance(legacy_verdict, str) or legacy_verdict not in _VERDICT_TO_OPTIMIZATION_RESULT:
            raise VerdictConflictError(f"Unknown legacy verdict={legacy_verdict!r}")
        legacy_mapped = _VERDICT_TO_OPTIMIZATION_RESULT[legacy_verdict]

    if raw_verdict is not None and legacy_verdict is not None:
        same_case_insensitive = raw_verdict.lower() == legacy_verdict.lower()
        canonical_equivalence = (
            legacy_verdict == raw_mapped or raw_verdict == legacy_mapped
        )
        if raw_mapped != legacy_mapped or (not same_case_insensitive and not canonical_equivalence):
            raise VerdictConflictError(
                f"Conflicting final_result.raw_verdict={raw_verdict!r} and "
                f"legacy verdict={legacy_verdict!r}"
            )
        return raw_verdict, raw_mapped

    if raw_verdict is not None:
        return raw_verdict, raw_mapped
    if legacy_verdict is not None:
        return legacy_verdict, legacy_mapped
    return None, None


def validate_final_result(
    final_result: Any,
    *,
    selected: Optional[Dict[str, Any]] = None,
    selected_attempt_id: Optional[str] = None,
    path: str = "$.final_result",
) -> List[ValidationIssue]:
    """Validate final_result consistency, raw_verdict vs legacy verdict, and 3-state alignment."""
    issues: List[ValidationIssue] = []
    sel_opt = selected.get("optimization_result") if isinstance(selected, dict) else None
    sel_status = selected.get("status") if isinstance(selected, dict) else None
    sel_run_id = selected.get("run_id") if isinstance(selected, dict) else None
    sel_att = (
        selected_attempt_id
        if selected_attempt_id is not None
        else (selected.get("attempt_id") if isinstance(selected, dict) else None)
    )

    if final_result is None:
        if sel_opt == "passed":
            issues.append(
                ValidationIssue(
                    code="FINAL_RESULT_MISSING_ON_PASSED",
                    path=path,
                    message="optimization_result='passed' requires authoritative final_result reference",
                )
            )
        return issues

    if not isinstance(final_result, dict):
        return [
            ValidationIssue(
                code="INVALID_FINAL_RESULT",
                path=path,
                message="final_result must be null or an object",
            )
        ]

    fr_run_id = final_result.get("run_id")
    if fr_run_id is not None and sel_run_id is not None and fr_run_id != sel_run_id:
        issues.append(
            ValidationIssue(
                code="FINAL_RESULT_RUN_MISMATCH",
                path=f"{path}.run_id",
                message=f"final_result.run_id={fr_run_id!r} != selected run_id={sel_run_id!r}",
            )
        )
    fr_attempt_id = final_result.get("attempt_id")
    if fr_attempt_id is not None and sel_att is not None and fr_attempt_id != sel_att:
        issues.append(
            ValidationIssue(
                code="FINAL_RESULT_ATTEMPT_MISMATCH",
                path=f"{path}.attempt_id",
                message=(
                    f"final_result.attempt_id={fr_attempt_id!r} != "
                    f"selected_attempt_id={sel_att!r}"
                ),
            )
        )
    fr_opt = final_result.get("optimization_result")
    if fr_opt is not None:
        if fr_opt not in VALID_OPTIMIZATION_RESULTS:
            issues.append(
                ValidationIssue(
                    code="INVALID_OPTIMIZATION_RESULT",
                    path=f"{path}.optimization_result",
                    message=f"final_result.optimization_result={fr_opt!r} invalid",
                )
            )
        elif sel_opt in VALID_OPTIMIZATION_RESULTS and fr_opt != sel_opt:
            issues.append(
                ValidationIssue(
                    code="FINAL_RESULT_OPTIMIZATION_MISMATCH",
                    path=f"{path}.optimization_result",
                    message=(
                        f"final_result.optimization_result={fr_opt!r} != "
                        f"selected.optimization_result={sel_opt!r}"
                    ),
                )
            )

    raw_verdict = final_result.get("raw_verdict")
    legacy_verdict = final_result.get("verdict")
    if raw_verdict is not None and legacy_verdict is not None:
        try:
            canonicalize_final_result_verdict(final_result)
        except VerdictConflictError as exc:
            issues.append(
                ValidationIssue(
                    code="FINAL_RESULT_VERDICT_CONFLICT",
                    path=path,
                    message=str(exc),
                )
            )

    for verdict_field in ("verdict", "raw_verdict"):
        verdict = final_result.get(verdict_field)
        if verdict is not None:
            mapped = (
                _VERDICT_TO_OPTIMIZATION_RESULT.get(verdict)
                if isinstance(verdict, str)
                else None
            )
            if mapped is None:
                issues.append(
                    ValidationIssue(
                        code="INVALID_FINAL_RESULT_VERDICT",
                        path=f"{path}.{verdict_field}",
                        message=f"Unknown authoritative verdict {verdict!r}",
                    )
                )
            else:
                if sel_status is not None and sel_status != "succeeded" and mapped == "passed":
                    issues.append(
                        ValidationIssue(
                            code="THREE_STATE_NON_SUCCEEDED_PASSED",
                            path=f"{path}.{verdict_field}",
                            message=(
                                f"final_result.{verdict_field} cannot be PASS "
                                "when selected status != succeeded"
                            ),
                        )
                    )
                if sel_opt in VALID_OPTIMIZATION_RESULTS and mapped != sel_opt:
                    issues.append(
                        ValidationIssue(
                            code="FINAL_RESULT_OPTIMIZATION_MISMATCH",
                            path=f"{path}.{verdict_field}",
                            message=(
                                f"final_result.{verdict_field}={verdict!r} (-> {mapped!r}) "
                                f"contradicts selected.optimization_result={sel_opt!r}"
                            ),
                        )
                    )
    return issues


def validate_run_detail_response(
    payload: Any,
    *,
    requested_run_id: Optional[str] = None,
    requested_attempt_id: Optional[str] = None,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate GET /api/v1/runs/{run_id} response contract."""
    issues = validate_envelope(payload, path="$")
    if not isinstance(payload, dict):
        return issues

    for req_key in ("summary", "attempts", "selected_attempt_id", "selected", "final_result"):
        if req_key not in payload:
            issues.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    path=f"$.{req_key}",
                    message=f"Run detail missing required field {req_key!r}",
                )
            )

    summary = payload.get("summary")
    if summary is not None:
        issues.extend(validate_summary(summary, path="$.summary", allowed_site_refs=allowed_site_refs))

    selected_attempt_id = payload.get("selected_attempt_id")
    if "selected_attempt_id" in payload:
        issues.extend(validate_opaque_id(selected_attempt_id, "$.selected_attempt_id"))
        if requested_attempt_id is not None and selected_attempt_id != requested_attempt_id:
            issues.append(
                ValidationIssue(
                    code="SELECTED_ATTEMPT_MISMATCH",
                    path="$.selected_attempt_id",
                    message=(
                        f"Requested attempt_id={requested_attempt_id!r}, "
                        f"got selected_attempt_id={selected_attempt_id!r}"
                    ),
                )
            )

    selected = payload.get("selected")
    if isinstance(selected, dict):
        issues.extend(
            validate_summary(selected, path="$.selected", allowed_site_refs=allowed_site_refs)
        )
        if "last_seq" not in selected or not _is_int(selected["last_seq"]) or selected["last_seq"] < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_LAST_SEQ",
                    path="$.selected.last_seq",
                    message=f"selected.last_seq must be int >= 0, got {selected.get('last_seq')!r}",
                )
            )
        if "resumed_from" not in selected:
            issues.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    path="$.selected.resumed_from",
                    message="selected must include nullable resumed_from field",
                )
            )
        else:
            issues.extend(_validate_resumed_from(selected["resumed_from"], "$.selected.resumed_from"))
        if selected.get("attempt_id") != selected_attempt_id:
            issues.append(
                ValidationIssue(
                    code="SELECTED_ATTEMPT_MISMATCH",
                    path="$.selected.attempt_id",
                    message=(
                        f"selected.attempt_id ({selected.get('attempt_id')!r}) != "
                        f"selected_attempt_id ({selected_attempt_id!r})"
                    ),
                )
            )
        if requested_run_id is not None and selected.get("run_id") != requested_run_id:
            issues.append(
                ValidationIssue(
                    code="CROSS_RUN_DETAIL_MISMATCH",
                    path="$.selected.run_id",
                    message=f"Expected run_id={requested_run_id!r}, got {selected.get('run_id')!r}",
                )
            )
    elif "selected" in payload:
        issues.append(
            ValidationIssue(
                code="INVALID_SELECTED_TYPE",
                path="$.selected",
                message="selected must be an object",
            )
        )

    attempts = payload.get("attempts")
    if isinstance(attempts, list):
        attempt_ids: Set[str] = set()
        for idx, att in enumerate(attempts):
            if isinstance(att, dict):
                att_id = att.get("attempt_id")
                issues.extend(validate_opaque_id(att_id, f"$.attempts[{idx}].attempt_id"))
                if isinstance(att_id, str):
                    attempt_ids.add(att_id)
                if "last_seq" in att and (not _is_int(att["last_seq"]) or att["last_seq"] < 0):
                    issues.append(
                        ValidationIssue(
                            code="INVALID_LAST_SEQ",
                            path=f"$.attempts[{idx}].last_seq",
                            message=f"attempt last_seq must be int >= 0, got {att['last_seq']!r}",
                        )
                    )
                if "resumed_from" in att:
                    issues.extend(
                        _validate_resumed_from(att["resumed_from"], f"$.attempts[{idx}].resumed_from")
                    )
                if "status" in att and att["status"] not in VALID_STATUSES:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_STATUS",
                            path=f"$.attempts[{idx}].status",
                            message=f"Invalid attempt status {att['status']!r}",
                        )
                    )
            else:
                issues.append(
                    ValidationIssue(
                        code="INVALID_ATTEMPT_ENTRY",
                        path=f"$.attempts[{idx}]",
                        message="Attempt entry must be an object",
                    )
                )
        if isinstance(selected_attempt_id, str) and selected_attempt_id not in attempt_ids:
            issues.append(
                ValidationIssue(
                    code="SELECTED_ATTEMPT_NOT_IN_ATTEMPTS",
                    path="$.selected_attempt_id",
                    message=f"selected_attempt_id {selected_attempt_id!r} missing from attempts[]",
                )
            )
    elif "attempts" in payload:
        issues.append(
            ValidationIssue(
                code="INVALID_ATTEMPTS_TYPE",
                path="$.attempts",
                message="attempts must be a list",
            )
        )

    final_result = payload.get("final_result")
    issues.extend(
        validate_final_result(
            final_result,
            selected=selected if isinstance(selected, dict) else None,
            selected_attempt_id=selected_attempt_id if isinstance(selected_attempt_id, str) else None,
            path="$.final_result",
        )
    )
    issues.extend(validate_anti_leakage(payload, path="$", allowed_site_refs=allowed_site_refs))
    return issues


def validate_events_response(
    payload: Any,
    *,
    expected_run_id: Optional[str] = None,
    expected_attempt_id: Optional[str] = None,
    after_seq: int = 0,
    modality: Optional[str] = None,
    run_type: Optional[str] = None,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate GET /api/v1/runs/{run_id}/attempts/{attempt_id}/events response contract."""
    issues = validate_envelope(payload, path="$")
    if not isinstance(payload, dict):
        return issues

    required_keys = (
        "events",
        "first_available_seq",
        "last_seq",
        "next_after_seq",
        "has_more",
        "sealed",
    )
    for key in required_keys:
        if key not in payload:
            issues.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    path=f"$.{key}",
                    message=f"Events response missing required field {key!r}",
                )
            )

    events = payload.get("events")
    if not isinstance(events, list):
        issues.append(
            ValidationIssue(
                code="INVALID_EVENTS_LIST",
                path="$.events",
                message="events must be a list",
            )
        )
        return issues

    first_avail = payload.get("first_available_seq")
    last_seq = payload.get("last_seq")
    next_after = payload.get("next_after_seq")
    has_more = payload.get("has_more")
    sealed = payload.get("sealed")

    for name, val in (
        ("first_available_seq", first_avail),
        ("last_seq", last_seq),
        ("next_after_seq", next_after),
    ):
        if val is not None and (not _is_int(val) or val < 0):
            issues.append(
                ValidationIssue(
                    code="INVALID_SEQ_METADATA",
                    path=f"$.{name}",
                    message=f"{name} must be non-negative int, got {val!r}",
                )
            )
    if not isinstance(has_more, bool):
        issues.append(
            ValidationIssue(
                code="INVALID_BOOLEAN_FLAG",
                path="$.has_more",
                message=f"has_more must be boolean, got {has_more!r}",
            )
        )
    if not isinstance(sealed, bool):
        issues.append(
            ValidationIssue(
                code="INVALID_BOOLEAN_FLAG",
                path="$.sealed",
                message=f"sealed must be boolean, got {sealed!r}",
            )
        )

    prev_seq: Optional[int] = None
    for idx, ev in enumerate(events):
        ev_path = f"$.events[{idx}]"
        issues.extend(
            validate_event(
                ev,
                modality=modality,
                run_type=run_type,
                expected_run_id=expected_run_id,
                expected_attempt_id=expected_attempt_id,
                allowed_site_refs=allowed_site_refs,
                path=ev_path,
            )
        )
        if isinstance(ev, dict) and _is_int(ev.get("seq")):
            seq = ev["seq"]
            if seq <= after_seq:
                issues.append(
                    ValidationIssue(
                        code="EVENT_SEQ_NOT_AFTER_CURSOR",
                        path=f"{ev_path}.seq",
                        message=f"Event seq {seq} must be > after_seq {after_seq}",
                    )
                )
            if prev_seq is not None and seq <= prev_seq:
                issues.append(
                    ValidationIssue(
                        code="EVENT_SEQ_NOT_STRICTLY_ASCENDING",
                        path=f"{ev_path}.seq",
                        message=f"Event seq {seq} not strictly greater than previous {prev_seq}",
                    )
                )
            prev_seq = seq

    if events and _is_int(next_after) and prev_seq is not None and next_after != prev_seq:
        issues.append(
            ValidationIssue(
                code="NEXT_AFTER_SEQ_MISMATCH",
                path="$.next_after_seq",
                message=f"next_after_seq ({next_after}) should equal last returned seq ({prev_seq})",
            )
        )
    elif not events and _is_int(next_after) and next_after < after_seq:
        issues.append(
            ValidationIssue(
                code="NEXT_AFTER_SEQ_MISMATCH",
                path="$.next_after_seq",
                message=f"Empty events page next_after_seq ({next_after}) < after_seq ({after_seq})",
            )
        )

    return issues


def validate_formal_acceptance_eligibility(
    payload: Any, path: str = "$"
) -> List[ValidationIssue]:
    """Ensure only schema_version='v0', data_kind='live', non-trial_batch can enter formal acceptance."""
    issues: List[ValidationIssue] = []
    if not isinstance(payload, dict):
        return [
            ValidationIssue(
                code="UNLABELED_DATA_BLOCKED",
                path=path,
                message="Formal acceptance payload must be an object",
            )
        ]
    if payload.get("schema_version") != SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                code="INVALID_SCHEMA_VERSION",
                path=f"{path}.schema_version",
                message=f"Expected schema_version={SCHEMA_VERSION!r}",
            )
        )
    data_kind = payload.get("data_kind")
    if data_kind in NON_FORMAL_DATA_KINDS:
        issues.append(
            ValidationIssue(
                code="NON_LIVE_DATA_BLOCKED_FROM_FORMAL_ACCEPTANCE",
                path=f"{path}.data_kind",
                message=(
                    f"data_kind={data_kind!r} is strictly blocked from formal acceptance "
                    "and authoritative ledgers"
                ),
            )
        )
    elif data_kind != "live":
        issues.append(
            ValidationIssue(
                code="UNLABELED_DATA_BLOCKED",
                path=f"{path}.data_kind",
                message=f"Formal acceptance requires data_kind='live', got {data_kind!r}",
            )
        )

    if payload.get("acceptance_eligible") is False:
        issues.append(
            ValidationIssue(
                code="ACCEPTANCE_ELIGIBLE_FALSE_BLOCKED",
                path=f"{path}.acceptance_eligible",
                message="acceptance_eligible=false blocks entry into formal acceptance",
            )
        )

    def _check_trial_mode(candidate: Any, cpath: str) -> None:
        if isinstance(candidate, dict) and candidate.get("mode") == "trial_batch":
            issues.append(
                ValidationIssue(
                    code="THREE_STATE_TRIAL_SUBSTITUTED_FOR_FORMAL_PASS",
                    path=f"{cpath}.mode",
                    message="trial_batch run cannot enter formal optimization acceptance",
                )
            )

    _check_trial_mode(payload, path)
    _check_trial_mode(payload.get("summary"), f"{path}.summary")
    _check_trial_mode(payload.get("selected"), f"{path}.selected")
    runs_list = payload.get("runs_list")
    if isinstance(runs_list, dict) and isinstance(runs_list.get("items"), list):
        for idx, item in enumerate(runs_list["items"]):
            _check_trial_mode(item, f"{path}.runs_list.items[{idx}]")
    if isinstance(payload.get("items"), list):
        for idx, item in enumerate(payload["items"]):
            _check_trial_mode(item, f"{path}.items[{idx}]")

    return issues


def validate_cursor_expired_410_response(
    payload: Any,
    *,
    after_seq: Optional[int] = None,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate HTTP 410 expired-cursor response (must expose top-level first_available_seq & last_seq)."""
    issues = validate_envelope(payload, path="$")
    if not isinstance(payload, dict):
        return issues

    first_avail = payload.get("first_available_seq")
    last_seq = payload.get("last_seq")

    first_ok = False
    if "first_available_seq" not in payload or first_avail is None:
        issues.append(
            ValidationIssue(
                code="MISSING_410_FIRST_AVAILABLE_SEQ",
                path="$.first_available_seq",
                message="HTTP 410 expired-cursor JSON must include top-level first_available_seq",
            )
        )
    elif not _is_int(first_avail) or first_avail < 1:
        issues.append(
            ValidationIssue(
                code="INVALID_410_SEQ_RANGE",
                path="$.first_available_seq",
                message=f"first_available_seq must be integer >= 1, got {first_avail!r}",
            )
        )
    else:
        first_ok = True

    last_ok = False
    if "last_seq" not in payload or last_seq is None:
        issues.append(
            ValidationIssue(
                code="MISSING_410_LAST_SEQ",
                path="$.last_seq",
                message="HTTP 410 expired-cursor JSON must include top-level last_seq",
            )
        )
    elif not _is_int(last_seq) or last_seq < 0:
        issues.append(
            ValidationIssue(
                code="INVALID_410_SEQ_RANGE",
                path="$.last_seq",
                message=f"last_seq must be non-negative integer, got {last_seq!r}",
            )
        )
    else:
        last_ok = True

    if first_ok and last_ok:
        if last_seq < first_avail - 1:
            issues.append(
                ValidationIssue(
                    code="INVALID_410_SEQ_RANGE",
                    path="$",
                    message=(
                        f"HTTP 410 last_seq ({last_seq}) < first_available_seq - 1 "
                        f"({first_avail - 1})"
                    ),
                )
            )
        if after_seq is not None and after_seq >= first_avail - 1:
            issues.append(
                ValidationIssue(
                    code="INVALID_410_SEQ_RANGE",
                    path="$.first_available_seq",
                    message=(
                        f"HTTP 410 returned even though after_seq ({after_seq}) >= "
                        f"first_available_seq - 1 ({first_avail - 1})"
                    ),
                )
            )

    issues.extend(validate_anti_leakage(payload, path="$", allowed_site_refs=allowed_site_refs))
    return issues


def validate_task_grouped_list_response(
    payload: Any,
    *,
    expected_default_sort: bool = False,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate one page of GET /api/v1/runs?group_by=task."""
    issues = validate_runs_list_response(
        payload,
        expected_default_sort=expected_default_sort,
        allowed_site_refs=allowed_site_refs,
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return issues

    seen_task_ids: Set[str] = set()
    for idx, item in enumerate(payload["items"]):
        if not isinstance(item, dict):
            continue
        item_path = f"$.items[{idx}]"
        tid = item.get("task_id")
        if "task_id" not in item or tid is None or (isinstance(tid, str) and not tid.strip()):
            issues.append(
                ValidationIssue(
                    code="MISSING_TASK_ID",
                    path=f"{item_path}.task_id",
                    message="Grouped task row requires non-empty task_id",
                )
            )
        else:
            issues.extend(validate_opaque_id(tid, f"{item_path}.task_id"))
            if isinstance(tid, str) and tid.strip():
                if tid in seen_task_ids:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_TASK_ID_IN_GROUPED_LIST",
                            path=f"{item_path}.task_id",
                            message=f"Duplicate task_id={tid!r} on grouped page",
                        )
                    )
                seen_task_ids.add(tid)

        if "task_name" in item and item["task_name"] is not None:
            tname = item["task_name"]
            if not isinstance(tname, str) or not tname.strip() or tname != tname.strip():
                issues.append(
                    ValidationIssue(
                        code="INVALID_TASK_NAME",
                        path=f"{item_path}.task_name",
                        message=f"task_name must be a non-empty trimmed string, got {tname!r}",
                    )
                )

        rc = item.get("run_count")
        if "run_count" not in item or not _is_int(rc) or rc < 1:
            issues.append(
                ValidationIssue(
                    code="INVALID_TASK_RUN_COUNT",
                    path=f"{item_path}.run_count",
                    message=f"Grouped task run_count must be integer >= 1, got {rc!r}",
                )
            )
    return issues


def validate_task_grouped_pages(
    pages: Sequence[Dict[str, Any]],
    *,
    all_ungrouped_runs: Optional[Sequence[Dict[str, Any]]] = None,
    all_run_attempts: Optional[Dict[str, Sequence[Any]]] = None,
    filter_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ungrouped_has_explicit_task_ids: bool = True,
    expected_default_sort: bool = True,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate paginated GET /api/v1/runs?group_by=task across all pages against ungrouped runs."""
    issues: List[ValidationIssue] = []
    all_items: List[Dict[str, Any]] = []
    seen_task_page: Dict[str, int] = {}
    seen_run_page: Dict[str, int] = {}

    for p_idx, page in enumerate(pages):
        page_issues = validate_task_grouped_list_response(
            page,
            expected_default_sort=expected_default_sort,
            allowed_site_refs=allowed_site_refs,
        )
        for iss in page_issues:
            issues.append(
                ValidationIssue(
                    code=iss.code,
                    path=f"$.pages[{p_idx}].{iss.path.lstrip('$.')}",
                    message=iss.message,
                )
            )
        if not isinstance(page, dict) or not isinstance(page.get("items"), list):
            continue
        for i_idx, item in enumerate(page["items"]):
            if not isinstance(item, dict):
                continue
            all_items.append(item)
            item_path = f"$.pages[{p_idx}].items[{i_idx}]"
            tid = item.get("task_id")
            rid = item.get("run_id")
            if isinstance(tid, str) and tid.strip():
                if tid in seen_task_page and seen_task_page[tid] != p_idx:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_TASK_ID_ACROSS_PAGES",
                            path=f"{item_path}.task_id",
                            message=(
                                f"task_id={tid!r} duplicated across pages "
                                f"({seen_task_page[tid]} and {p_idx}); per-page folding is forbidden"
                            ),
                        )
                    )
                seen_task_page.setdefault(tid, p_idx)
            if isinstance(rid, str) and rid.strip():
                if rid in seen_run_page and seen_run_page[rid] != p_idx:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_RUN_ID_ACROSS_PAGES",
                            path=f"{item_path}.run_id",
                            message=(
                                f"run_id={rid!r} duplicated across grouped pages "
                                f"({seen_run_page[rid]} and {p_idx})"
                            ),
                        )
                    )
                seen_run_page.setdefault(rid, p_idx)

    if expected_default_sort:
        issues.extend(_check_default_sort_order(all_items, path="$.pages"))

    if all_ungrouped_runs is None:
        return issues

    ungrouped_by_run_id: Dict[str, Dict[str, Any]] = {}
    for run in all_ungrouped_runs:
        if isinstance(run, dict) and isinstance(run.get("run_id"), str):
            ungrouped_by_run_id[run["run_id"]] = run

    for idx, item in enumerate(all_items):
        rid = item.get("run_id")
        if isinstance(rid, str) and rid not in ungrouped_by_run_id:
            issues.append(
                ValidationIssue(
                    code="ORIGINAL_RUN_ID_MUTATED",
                    path=f"$.all_items[{idx}].run_id",
                    message=(
                        f"Grouped item run_id={rid!r} does not match any original run_id; "
                        "grouping must preserve original run_id intact"
                    ),
                )
            )

    if not ungrouped_has_explicit_task_ids:
        return issues

    pred = filter_predicate if filter_predicate is not None else (lambda _r: True)
    explicit_runs_by_task: Dict[str, List[Dict[str, Any]]] = {}
    matching_runs_by_task: Dict[str, List[Dict[str, Any]]] = {}
    standalone_runs: Dict[str, Dict[str, Any]] = {}
    matching_standalone_runs: Dict[str, Dict[str, Any]] = {}

    for run in all_ungrouped_runs:
        if not isinstance(run, dict) or not isinstance(run.get("run_id"), str):
            continue
        rid = run["run_id"]
        raw_tid = run.get("task_id")
        if isinstance(raw_tid, str) and raw_tid.strip():
            explicit_runs_by_task.setdefault(raw_tid, []).append(run)
            if pred(run):
                matching_runs_by_task.setdefault(raw_tid, []).append(run)
        else:
            standalone_runs[rid] = run
            if pred(run):
                matching_standalone_runs[rid] = run

    explicit_task_ids = set(explicit_runs_by_task.keys())
    returned_by_task: Dict[str, Dict[str, Any]] = {}
    returned_by_run: Dict[str, Dict[str, Any]] = {}
    returned_by_model: Dict[str, List[Dict[str, Any]]] = {}
    fallback_task_owners: Dict[str, Set[str]] = {}

    for item in all_items:
        tid = item.get("task_id")
        rid = item.get("run_id")
        model = item.get("model")
        if isinstance(tid, str) and tid not in returned_by_task:
            returned_by_task[tid] = item
        if isinstance(rid, str) and rid not in returned_by_run:
            returned_by_run[rid] = item
        if isinstance(model, str):
            returned_by_model.setdefault(model, []).append(item)

        if isinstance(rid, str) and rid in standalone_runs:
            if isinstance(tid, str):
                fallback_task_owners.setdefault(tid, set()).add(rid)
                if tid in explicit_task_ids:
                    issues.append(
                        ValidationIssue(
                            code="FALLBACK_TASK_ID_COLLISION",
                            path="$.all_items",
                            message=(
                                f"Standalone run {rid!r} received fallback task_id={tid!r} "
                                "colliding with an existing explicit task_id"
                            ),
                        )
                    )
            rc = item.get("run_count")
            if _is_int(rc) and rc != 1:
                if (
                    all_run_attempts is not None
                    and rid in all_run_attempts
                    and len(all_run_attempts[rid]) == rc
                ):
                    issues.append(
                        ValidationIssue(
                            code="RETRY_COUNTED_IN_RUN_COUNT",
                            path="$.all_items",
                            message=(
                                f"Standalone run {rid!r} reported run_count={rc} matching its "
                                "attempt count instead of 1 run"
                            ),
                        )
                    )
                issues.append(
                    ValidationIssue(
                        code="TASK_RUN_COUNT_MISMATCH",
                        path="$.all_items",
                        message=f"Standalone run {rid!r} must have run_count=1, got {rc!r}",
                    )
                )

    for fb_tid, owners in fallback_task_owners.items():
        if len(owners) > 1:
            issues.append(
                ValidationIssue(
                    code="FALLBACK_TASK_ID_COLLISION",
                    path="$.all_items",
                    message=(
                        f"Fallback task_id={fb_tid!r} collided across multiple standalone runs "
                        f"{sorted(owners)}"
                    ),
                )
            )

    # Check explicit tasks with matching runs
    for exp_tid, matching in matching_runs_by_task.items():
        if exp_tid not in returned_by_task:
            models = {r.get("model") for r in matching if isinstance(r.get("model"), str)}
            merged_by_model = any(
                other.get("task_id") != exp_tid
                for m in models
                for other in returned_by_model.get(m, [])
            )
            if merged_by_model:
                issues.append(
                    ValidationIssue(
                        code="DIFFERENT_TASKS_MERGED_BY_MODEL",
                        path="$.all_items",
                        message=(
                            f"Explicit task {exp_tid!r} (models={sorted(models)}) missing from grouped "
                            "output because different tasks sharing the same model were merged"
                        ),
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        code="MISSING_EXPECTED_TASK_GROUP",
                        path="$.all_items",
                        message=f"Expected task_id={exp_tid!r} missing from grouped homepage results",
                    )
                )
            continue

        item = returned_by_task[exp_tid]
        total_runs_for_task = explicit_runs_by_task[exp_tid]
        expected_rc = len({r["run_id"] for r in total_runs_for_task if isinstance(r.get("run_id"), str)})
        actual_rc = item.get("run_count")
        if _is_int(actual_rc) and actual_rc != expected_rc:
            if all_run_attempts is not None:
                total_attempts = sum(
                    len(all_run_attempts.get(str(r.get("run_id")), [1]))
                    for r in total_runs_for_task
                )
                if actual_rc > expected_rc and total_attempts >= actual_rc and total_attempts > expected_rc:
                    issues.append(
                        ValidationIssue(
                            code="RETRY_COUNTED_IN_RUN_COUNT",
                            path="$.all_items",
                            message=(
                                f"Task {exp_tid!r} run_count={actual_rc} incorrectly includes retry "
                                f"attempts (expected {expected_rc} runs across {total_attempts} attempts)"
                            ),
                        )
                    )
            issues.append(
                ValidationIssue(
                    code="TASK_RUN_COUNT_MISMATCH",
                    path="$.all_items",
                    message=(
                        f"Task {exp_tid!r} run_count={actual_rc} != total task run count {expected_rc}"
                    ),
                )
            )

        expected_rep = max(matching, key=_summary_sort_tuple)
        actual_rid = item.get("run_id")
        if actual_rid != expected_rep.get("run_id"):
            if isinstance(actual_rid, str) and actual_rid in ungrouped_by_run_id:
                actual_src_tid = ungrouped_by_run_id[actual_rid].get("task_id")
                if actual_src_tid and actual_src_tid != exp_tid:
                    issues.append(
                        ValidationIssue(
                            code="CROSS_TASK_RUN_CONTAMINATION",
                            path="$.all_items",
                            message=(
                                f"Task {exp_tid!r} returned representative run {actual_rid!r} "
                                f"belonging to {actual_src_tid!r}"
                            ),
                        )
                    )
            issues.append(
                ValidationIssue(
                    code="GROUPED_REPRESENTATIVE_RUN_MISMATCH",
                    path="$.all_items",
                    message=(
                        f"Task {exp_tid!r} representative run_id={actual_rid!r} != "
                        f"latest matching {expected_rep.get('run_id')!r}"
                    ),
                )
            )

    # Check matching standalone runs were not merged into another model row or dropped
    for s_rid, s_run in matching_standalone_runs.items():
        if s_rid not in returned_by_run:
            s_model = s_run.get("model")
            if isinstance(s_model, str) and returned_by_model.get(s_model):
                issues.append(
                    ValidationIssue(
                        code="DIFFERENT_TASKS_MERGED_BY_MODEL",
                        path="$.all_items",
                        message=(
                            f"Standalone run {s_rid!r} (model={s_model!r}) missing from grouped "
                            "output; suspected merge by model"
                        ),
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        code="MISSING_EXPECTED_TASK_GROUP",
                        path="$.all_items",
                        message=f"Standalone run {s_rid!r} missing from grouped homepage results",
                    )
                )

    for ret_tid, item in returned_by_task.items():
        if ret_tid in explicit_task_ids and ret_tid not in matching_runs_by_task:
            issues.append(
                ValidationIssue(
                    code="UNEXPECTED_TASK_GROUP_AFTER_FILTER",
                    path="$.all_items",
                    message=(
                        f"Explicit task {ret_tid!r} appeared in filtered grouped output despite "
                        "having no matching runs"
                    ),
                )
            )
        if not pred(item):
            issues.append(
                ValidationIssue(
                    code="FILTER_PREDICATE_VIOLATION",
                    path="$.all_items",
                    message=(
                        f"Grouped item {item.get('run_id')!r} does not satisfy active filter"
                    ),
                )
            )

    return issues


def validate_task_rounds_response(
    payload: Any,
    *,
    expected_task_id: str,
    known_task_by_run_id: Optional[Dict[str, str]] = None,
    expected_default_sort: bool = True,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate one page of GET /api/v1/runs?task_id=<id> expansion."""
    issues = validate_runs_list_response(
        payload,
        expected_default_sort=expected_default_sort,
        allowed_site_refs=allowed_site_refs,
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return issues

    for idx, item in enumerate(payload["items"]):
        if not isinstance(item, dict):
            continue
        rid = item.get("run_id")
        item_tid = item.get("task_id")
        if "task_id" in item and item_tid is not None and item_tid != expected_task_id:
            issues.append(
                ValidationIssue(
                    code="CROSS_TASK_RUN_CONTAMINATION",
                    path=f"$.items[{idx}].task_id",
                    message=(
                        f"Task expansion for task_id={expected_task_id!r} leaked run "
                        f"{rid!r} with task_id={item_tid!r}"
                    ),
                )
            )
        elif (
            known_task_by_run_id is not None
            and isinstance(rid, str)
            and rid in known_task_by_run_id
            and known_task_by_run_id[rid] != expected_task_id
        ):
            issues.append(
                ValidationIssue(
                    code="CROSS_TASK_RUN_CONTAMINATION",
                    path=f"$.items[{idx}].run_id",
                    message=(
                        f"Task expansion for task_id={expected_task_id!r} leaked run "
                        f"{rid!r} belonging to task_id={known_task_by_run_id[rid]!r}"
                    ),
                )
            )
    return issues


def validate_task_rounds_pages(
    pages: Sequence[Dict[str, Any]],
    *,
    expected_task_id: str,
    known_task_by_run_id: Optional[Dict[str, str]] = None,
    expected_run_ids: Optional[Sequence[str]] = None,
    expected_run_count: Optional[int] = None,
    expected_default_sort: bool = True,
    allowed_site_refs: Optional[Set[str]] = None,
) -> List[ValidationIssue]:
    """Validate paginated GET /api/v1/runs?task_id=<id> across all pages."""
    issues: List[ValidationIssue] = []
    all_items: List[Dict[str, Any]] = []
    seen_run_page: Dict[str, int] = {}

    for p_idx, page in enumerate(pages):
        page_issues = validate_task_rounds_response(
            page,
            expected_task_id=expected_task_id,
            known_task_by_run_id=known_task_by_run_id,
            expected_default_sort=expected_default_sort,
            allowed_site_refs=allowed_site_refs,
        )
        for iss in page_issues:
            issues.append(
                ValidationIssue(
                    code=iss.code,
                    path=f"$.pages[{p_idx}].{iss.path.lstrip('$.')}",
                    message=iss.message,
                )
            )
        if not isinstance(page, dict) or not isinstance(page.get("items"), list):
            continue
        for i_idx, item in enumerate(page["items"]):
            if not isinstance(item, dict):
                continue
            all_items.append(item)
            rid = item.get("run_id")
            if isinstance(rid, str):
                if rid in seen_run_page and seen_run_page[rid] != p_idx:
                    issues.append(
                        ValidationIssue(
                            code="DUPLICATE_RUN_ID_ACROSS_PAGES",
                            path=f"$.pages[{p_idx}].items[{i_idx}].run_id",
                            message=f"run_id={rid!r} duplicated across task expansion pages",
                        )
                    )
                seen_run_page.setdefault(rid, p_idx)

    if expected_default_sort:
        issues.extend(_check_default_sort_order(all_items, path="$.pages"))

    if expected_run_count is not None and len(all_items) != expected_run_count:
        issues.append(
            ValidationIssue(
                code="TASK_RUN_COUNT_MISMATCH",
                path="$.pages",
                message=(
                    f"Expanded task {expected_task_id!r} returned {len(all_items)} runs, "
                    f"expected {expected_run_count}"
                ),
            )
        )

    if expected_run_ids is not None:
        actual_rids = [str(it.get("run_id")) for it in all_items]
        if set(actual_rids) != set(expected_run_ids) or len(actual_rids) != len(expected_run_ids):
            issues.append(
                ValidationIssue(
                    code="TASK_ROUNDS_RUN_SET_MISMATCH",
                    path="$.pages",
                    message=(
                        f"Expanded task {expected_task_id!r} run_ids={actual_rids} != "
                        f"expected {list(expected_run_ids)}"
                    ),
                )
            )

    return issues


def issue_codes(issues: Sequence[ValidationIssue]) -> Set[str]:
    """Return the set of issue codes for concise assertions."""
    return {issue.code for issue in issues}
