"""v2.0 contracts and validators for SiteProfile, WorkloadSpec, and BenchmarkResult."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


class ContractError(ValueError):
    """Raised when a contract document violates v2.0 schema or invariant rules."""


REF_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*@[a-zA-Z0-9][a-zA-Z0-9._-]*$")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

WORKLOAD_KINDS = ("inference", "training")
COMPILE_CACHE_STATES = ("cold", "warm", "mixed")
JUDGE_VERDICTS = ("pending", "PASS", "INCORRECT", "INVALID", "ERROR", "no_benefit")
NUMERICAL_TIERS = (None, "N0", "N1", "N2", "N3", "N4", "N5")
RESULT_STATUSES = (
    "pending",
    "succeeded",
    "failed_retryable",
    "failed_fatal",
    "cancelled",
    "blocked",
    "invalid",
)

_SCHEMA_DIR = Path(__file__).resolve().parent


def load_schema(name: str) -> dict[str, Any]:
    """Load a bundled JSON schema file by name (with or without '.json')."""
    filename = name if name.endswith(".json") else f"{name}.json"
    path = _SCHEMA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Schema {filename!r} not found under {_SCHEMA_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_ref(value: Any, *, field: str = "ref") -> str:
    """Validate canonical `<id>@<revision>` reference syntax."""
    if not isinstance(value, str) or not REF_PATTERN.fullmatch(value):
        raise ContractError(
            f"{field}: expected canonical '<id>@<revision>' string, got {value!r}"
        )
    return value


validate_id_revision = validate_ref


def validate_sha256(value: Any, *, field: str = "sha256") -> str:
    """Validate a 64-character hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ContractError(
            f"{field}: expected 64-character hex SHA-256 string, got {value!r}"
        )
    return value


validate_sha256_hex = validate_sha256


def validate_finite_number(value: Any, *, field: str = "value") -> int | float:
    """Validate an int/float while rejecting bool, NaN, Inf, and -Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            f"{field}: expected finite int or float, got {type(value).__name__}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError(f"{field}: non-finite float {value!r} is forbidden")
    return value


def _validate_json_tree(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(
                    f"{path}: object keys must be strings, got {type(key).__name__}"
                )
            _validate_json_tree(item, f"{path}.{key}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json_tree(item, f"{path}[{idx}]")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{path}: non-finite float {value!r} is forbidden")
        return
    if value is None or isinstance(value, (bool, int, str)):
        return
    raise ContractError(
        f"{path}: unsupported value type {type(value).__name__} in JSON contract"
    )


def _require_mapping(value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{field}: expected object/dict, got {type(value).__name__}")
    return value


def _require_non_empty_str(mapping: dict[str, Any], key: str, *, prefix: str) -> str:
    field = f"{prefix}.{key}" if prefix else key
    if key not in mapping:
        raise ContractError(f"{field}: missing required field")
    value = mapping[key]
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field}: expected non-empty string, got {value!r}")
    return value


def _require_int(
    mapping: dict[str, Any], key: str, *, minimum: int = 0, prefix: str
) -> int:
    field = f"{prefix}.{key}" if prefix else key
    if key not in mapping:
        raise ContractError(f"{field}: missing required field")
    return _check_int(mapping[key], minimum=minimum, field=field)


def _check_int(value: Any, *, minimum: int = 0, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{field}: expected integer, got {value!r}")
    if value < minimum:
        raise ContractError(f"{field}: must be >= {minimum}, got {value}")
    return value


def _require_list(
    mapping: dict[str, Any], key: str, *, non_empty: bool = False, prefix: str
) -> list[Any]:
    field = f"{prefix}.{key}" if prefix else key
    if key not in mapping:
        raise ContractError(f"{field}: missing required field")
    value = mapping[key]
    if not isinstance(value, list):
        raise ContractError(f"{field}: expected list, got {type(value).__name__}")
    if non_empty and not value:
        raise ContractError(f"{field}: must be a non-empty list")
    return value


def _require_str_dict(mapping: dict[str, Any], key: str, *, prefix: str) -> dict[str, str]:
    field = f"{prefix}.{key}" if prefix else key
    if key not in mapping:
        raise ContractError(f"{field}: missing required field")
    value = mapping[key]
    if not isinstance(value, dict) or not value:
        raise ContractError(f"{field}: expected non-empty dict, got {value!r}")
    for sub_key, sub_val in value.items():
        if not isinstance(sub_key, str) or not sub_key.strip():
            raise ContractError(f"{field}: keys must be non-empty strings, got {sub_key!r}")
        if not isinstance(sub_val, str) or not sub_val.strip():
            raise ContractError(
                f"{field}.{sub_key}: expected non-empty string value, got {sub_val!r}"
            )
    return value


def canonical_digest(doc: dict[str, Any]) -> str:
    """Compute SHA-256 of the canonical compact JSON representation."""
    _require_mapping(doc, field="doc")
    _validate_json_tree(doc, "doc")
    try:
        payload = json.dumps(
            doc, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ContractError(f"Unable to canonicalize contract document: {exc}") from exc
    return hashlib.sha256(payload).hexdigest()


def validate_site_profile(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate a v2.0 SiteProfile document without mutating it."""
    profile = _require_mapping(doc, field="site_profile")
    _validate_json_tree(profile, "site_profile")

    site_id = _require_non_empty_str(profile, "site_id", prefix="site_profile")
    revision = _require_non_empty_str(profile, "revision", prefix="site_profile")
    expected_ref = validate_ref(f"{site_id}@{revision}", field="site_profile.site_ref")

    if "site_ref" in profile and profile["site_ref"] is not None:
        site_ref = validate_ref(profile["site_ref"], field="site_profile.site_ref")
        if site_ref != expected_ref:
            raise ContractError(
                f"site_profile.site_ref: expected {expected_ref!r}, got {site_ref!r}"
            )

    _require_non_empty_str(profile, "runner", prefix="site_profile")

    devices = _require_list(profile, "devices", non_empty=True, prefix="site_profile")
    for idx, device in enumerate(devices):
        dev = _require_mapping(device, field=f"site_profile.devices[{idx}]")
        _require_int(dev, "index", minimum=0, prefix=f"site_profile.devices[{idx}]")
        _require_non_empty_str(dev, "uuid", prefix=f"site_profile.devices[{idx}]")

    _require_list(profile, "protected_resources", prefix="site_profile")

    writable_mounts = _require_list(
        profile, "writable_mounts", non_empty=True, prefix="site_profile"
    )
    for idx, mount in enumerate(writable_mounts):
        if isinstance(mount, str) and not mount.strip():
            raise ContractError(
                f"site_profile.writable_mounts[{idx}]: mount path cannot be blank"
            )

    ro_mounts = _require_list(profile, "ro_mounts", prefix="site_profile")
    for idx, mount in enumerate(ro_mounts):
        if isinstance(mount, str) and not mount.strip():
            raise ContractError(
                f"site_profile.ro_mounts[{idx}]: mount path cannot be blank"
            )

    if "capabilities" not in profile or not isinstance(
        profile["capabilities"], (dict, list)
    ):
        raise ContractError(
            "site_profile.capabilities: expected dict or list"
        )

    _require_non_empty_str(profile, "inventory_ref", prefix="site_profile")
    _require_non_empty_str(profile, "lease_policy_ref", prefix="site_profile")
    return profile


def validate_workload_spec(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate a v2.0 WorkloadSpec document without mutating it."""
    spec = _require_mapping(doc, field="workload_spec")
    _validate_json_tree(spec, "workload_spec")

    workload_id = _require_non_empty_str(spec, "workload_id", prefix="workload_spec")
    revision = _require_non_empty_str(spec, "revision", prefix="workload_spec")
    expected_ref = validate_ref(
        f"{workload_id}@{revision}", field="workload_spec.workload_ref"
    )

    if "workload_ref" in spec and spec["workload_ref"] is not None:
        workload_ref = validate_ref(
            spec["workload_ref"], field="workload_spec.workload_ref"
        )
        if workload_ref != expected_ref:
            raise ContractError(
                f"workload_spec.workload_ref: expected {expected_ref!r}, got {workload_ref!r}"
            )

    kind = spec.get("kind")
    if kind not in WORKLOAD_KINDS:
        raise ContractError(
            f"workload_spec.kind: expected one of {WORKLOAD_KINDS}, got {kind!r}"
        )

    _require_str_dict(spec, "engine_refs", prefix="workload_spec")
    _require_non_empty_str(spec, "model_ref", prefix="workload_spec")
    _require_non_empty_str(spec, "replay_ref", prefix="workload_spec")
    _require_non_empty_str(spec, "precision_policy", prefix="workload_spec")

    world_size = _require_int(
        spec, "target_world_size", minimum=1, prefix="workload_spec"
    )
    global_batch = _require_int(
        spec, "global_batch_size", minimum=1, prefix="workload_spec"
    )
    per_rank_batch = _require_int(
        spec, "per_rank_batch", minimum=1, prefix="workload_spec"
    )
    if per_rank_batch * world_size != global_batch:
        raise ContractError(
            "workload_spec: batch invariant violated: "
            f"per_rank_batch ({per_rank_batch}) * target_world_size ({world_size}) "
            f"!= global_batch_size ({global_batch})"
        )

    _require_non_empty_str(spec, "timing_boundary", prefix="workload_spec")

    if "primary_metric" not in spec:
        raise ContractError("workload_spec.primary_metric: missing required field")
    primary_metric = spec["primary_metric"]
    if isinstance(primary_metric, str):
        if not primary_metric.strip():
            raise ContractError("workload_spec.primary_metric: cannot be blank")
    elif isinstance(primary_metric, dict):
        if not primary_metric:
            raise ContractError("workload_spec.primary_metric: cannot be empty dict")
    else:
        raise ContractError(
            "workload_spec.primary_metric: expected non-empty string or dict, "
            f"got {type(primary_metric).__name__}"
        )

    if "site_ref" not in spec:
        raise ContractError("workload_spec.site_ref: missing required field")
    validate_ref(spec["site_ref"], field="workload_spec.site_ref")
    return spec


def _validate_provenance(provenance: dict[str, Any]) -> None:
    _require_str_dict(provenance, "git_commits", prefix="benchmark_result.provenance")

    gpu_uuids = _require_list(
        provenance, "gpu_uuids", prefix="benchmark_result.provenance"
    )
    for idx, uuid in enumerate(gpu_uuids):
        if not isinstance(uuid, str) or not uuid.strip():
            raise ContractError(
                f"benchmark_result.provenance.gpu_uuids[{idx}]: "
                f"expected non-empty string, got {uuid!r}"
            )

    _require_non_empty_str(
        provenance, "env_manifest", prefix="benchmark_result.provenance"
    )
    _require_non_empty_str(
        provenance, "constraints_file", prefix="benchmark_result.provenance"
    )

    cache_state = provenance.get("compile_cache_state")
    if cache_state not in COMPILE_CACHE_STATES:
        raise ContractError(
            "benchmark_result.provenance.compile_cache_state: "
            f"expected one of {COMPILE_CACHE_STATES}, got {cache_state!r}"
        )


def _validate_workload_section(workload: dict[str, Any]) -> None:
    _require_non_empty_str(workload, "timing_boundary", prefix="benchmark_result.workload")

    if workload.get("steps") is not None:
        _check_int(workload["steps"], minimum=0, field="benchmark_result.workload.steps")
    if workload.get("train_token_budget") is not None:
        _check_int(
            workload["train_token_budget"],
            minimum=0,
            field="benchmark_result.workload.train_token_budget",
        )

    world_size = workload.get("target_world_size")
    global_batch = workload.get("global_batch_size")
    per_rank_batch = workload.get("per_rank_batch")
    if world_size is not None:
        _check_int(
            world_size, minimum=1, field="benchmark_result.workload.target_world_size"
        )
    if global_batch is not None:
        _check_int(
            global_batch, minimum=1, field="benchmark_result.workload.global_batch_size"
        )
    if per_rank_batch is not None:
        _check_int(
            per_rank_batch, minimum=1, field="benchmark_result.workload.per_rank_batch"
        )
    if (
        world_size is not None
        and global_batch is not None
        and per_rank_batch is not None
        and per_rank_batch * world_size != global_batch
    ):
        raise ContractError(
            "benchmark_result.workload: batch invariant violated: "
            f"per_rank_batch ({per_rank_batch}) * target_world_size ({world_size}) "
            f"!= global_batch_size ({global_batch})"
        )


def _validate_inference_section(
    inference: dict[str, Any], *, check_conservation: bool
) -> None:
    count_fields = (
        "offered_requests",
        "successful_requests",
        "failed_requests",
        "timed_out_requests",
        "zero_token_requests",
    )
    for key in count_fields:
        if inference.get(key) is not None:
            _check_int(
                inference[key],
                minimum=0,
                field=f"benchmark_result.inference.{key}",
            )

    if inference.get("logprob_cos_sim_min") is not None:
        cos_sim = validate_finite_number(
            inference["logprob_cos_sim_min"],
            field="benchmark_result.inference.logprob_cos_sim_min",
        )
        if not (-1.0 <= float(cos_sim) <= 1.0):
            raise ContractError(
                "benchmark_result.inference.logprob_cos_sim_min: "
                f"must be in [-1.0, 1.0], got {cos_sim!r}"
            )

    if check_conservation and inference.get("offered_requests") is not None:
        offered = inference["offered_requests"]
        parts = []
        for key in ("successful_requests", "failed_requests", "timed_out_requests"):
            val = inference.get(key)
            if val is None:
                raise ContractError(
                    f"benchmark_result.inference.{key}: required for request "
                    "conservation when offered_requests is set"
                )
            parts.append(val)
        if offered != sum(parts):
            raise ContractError(
                "benchmark_result.inference: request conservation violated: "
                f"offered_requests ({offered}) != successful_requests ({parts[0]}) "
                f"+ failed_requests ({parts[1]}) + timed_out_requests ({parts[2]})"
            )


def _validate_judge_section(judge: dict[str, Any]) -> None:
    verdict = judge.get("verdict")
    if verdict not in JUDGE_VERDICTS:
        raise ContractError(
            f"benchmark_result.judge.verdict: expected one of {JUDGE_VERDICTS}, "
            f"got {verdict!r}"
        )

    if "tier_measured" not in judge:
        raise ContractError("benchmark_result.judge.tier_measured: missing required field")
    tier = judge["tier_measured"]
    if tier not in NUMERICAL_TIERS:
        raise ContractError(
            "benchmark_result.judge.tier_measured: "
            f"expected one of {NUMERICAL_TIERS}, got {tier!r}"
        )

    if "final_mode" not in judge or not isinstance(judge["final_mode"], bool):
        raise ContractError(
            "benchmark_result.judge.final_mode: expected boolean, "
            f"got {judge.get('final_mode')!r}"
        )

    signatures = _require_list(
        judge, "invalid_run_signatures_hit", prefix="benchmark_result.judge"
    )
    for idx, sig in enumerate(signatures):
        if not isinstance(sig, str) or not sig.strip():
            raise ContractError(
                f"benchmark_result.judge.invalid_run_signatures_hit[{idx}]: "
                f"expected non-empty string, got {sig!r}"
            )

    if judge.get("evaluator_sha256") is not None:
        validate_sha256(
            judge["evaluator_sha256"],
            field="benchmark_result.judge.evaluator_sha256",
        )

    if judge.get("window_spread_pct") is not None:
        spread = validate_finite_number(
            judge["window_spread_pct"],
            field="benchmark_result.judge.window_spread_pct",
        )
        if spread < 0:
            raise ContractError(
                f"benchmark_result.judge.window_spread_pct: must be >= 0, got {spread!r}"
            )


def validate_benchmark_result(
    doc: dict[str, Any], *, kind: str | None = None
) -> dict[str, Any]:
    """Validate a BenchmarkResult v2.0 document without mutating it."""
    if kind is not None and kind not in WORKLOAD_KINDS:
        raise ContractError(
            f"kind: expected None or one of {WORKLOAD_KINDS}, got {kind!r}"
        )

    result = _require_mapping(doc, field="benchmark_result")
    _validate_json_tree(result, "benchmark_result")

    schema_version = result.get("schema_version")
    if schema_version != "2.0":
        raise ContractError(
            f"benchmark_result.schema_version: expected '2.0', got {schema_version!r}"
        )

    _require_non_empty_str(result, "sop_step", prefix="benchmark_result")
    validate_ref(result.get("site_ref"), field="benchmark_result.site_ref")
    validate_ref(result.get("workload_ref"), field="benchmark_result.workload_ref")
    _require_non_empty_str(result, "experiment_id", prefix="benchmark_result")
    _require_non_empty_str(result, "run_id", prefix="benchmark_result")
    _require_str_dict(result, "engine_refs", prefix="benchmark_result")

    provenance = _require_mapping(
        result.get("provenance"), field="benchmark_result.provenance"
    )
    _validate_provenance(provenance)

    workload = _require_mapping(result.get("workload"), field="benchmark_result.workload")
    _validate_workload_section(workload)

    for nullable_section in ("training", "inference"):
        if nullable_section not in result:
            raise ContractError(
                f"benchmark_result.{nullable_section}: missing required field"
            )
        section_val = result[nullable_section]
        if section_val is not None and not isinstance(section_val, dict):
            raise ContractError(
                f"benchmark_result.{nullable_section}: expected dict or None, "
                f"got {type(section_val).__name__}"
            )

    for dict_section in ("memory_by_gpu_mib", "weight_sync", "quality", "stability"):
        if dict_section not in result:
            raise ContractError(
                f"benchmark_result.{dict_section}: missing required field"
            )
        _require_mapping(
            result[dict_section], field=f"benchmark_result.{dict_section}"
        )

    judge = _require_mapping(result.get("judge"), field="benchmark_result.judge")
    _validate_judge_section(judge)

    evidence_refs = _require_list(
        result, "evidence_refs", prefix="benchmark_result"
    )
    for idx, ref in enumerate(evidence_refs):
        if isinstance(ref, str):
            if not ref.strip():
                raise ContractError(
                    f"benchmark_result.evidence_refs[{idx}]: string ref cannot be blank"
                )
        elif isinstance(ref, dict):
            if not ref:
                raise ContractError(
                    f"benchmark_result.evidence_refs[{idx}]: dict ref cannot be empty"
                )
        else:
            raise ContractError(
                f"benchmark_result.evidence_refs[{idx}]: expected string or dict, "
                f"got {type(ref).__name__}"
            )

    status = result.get("status")
    if status not in RESULT_STATUSES:
        raise ContractError(
            f"benchmark_result.status: expected one of {RESULT_STATUSES}, got {status!r}"
        )

    inference = result["inference"]
    if inference is not None:
        has_request_counts = any(
            inference.get(key) is not None
            for key in (
                "offered_requests",
                "successful_requests",
                "failed_requests",
                "timed_out_requests",
            )
        )
        _validate_inference_section(
            inference,
            check_conservation=(kind == "inference" or has_request_counts),
        )

    return result
