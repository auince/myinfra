"""Strict B0 registration and deterministic replay in a dedicated staging store."""

import hashlib
from pathlib import Path

from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import canonical_digest, validate_benchmark_result

from .capture import analyze
from .config import parse_json, preflight, require
from .provenance import bind_processes
from .source import encode, read_jsonl


def staging(directory, *, create=False):
    """Never initialize over an existing ledger."""
    root = Path(directory).absolute()
    marker = root / ".grpo-staging-v1"
    if create and not root.exists():
        root.mkdir(mode=0o700)
        marker.touch(exist_ok=False)
    require(marker.is_file() and not marker.is_symlink(), "use a dedicated new GRPO staging directory")
    if not create:
        require((root / "registry.sqlite3").is_file(), "missing staging registry")
    return ArtifactRegistry(root)


def benchmark_id(run_id, attempt_id):
    # v2 has a single primary key, v0 has two opaque identifiers.
    return "grpo-" + canonical_digest({"run_id": run_id, "attempt_id": attempt_id})


def _result(plan, capture, refs):
    spec = plan["spec"]
    hashes = spec["task_profile"]["inputs"]["sha256"]
    head = capture.start
    proof = bind_processes(plan, head["run_id"], head["attempt_id"], head.get("source_receipts"))
    status = capture.end["status"]
    if status == "succeeded" and capture.incomplete:
        status = "invalid"
    return validate_benchmark_result({
        "schema_version": "2.0", "sop_step": "S3", "data_kind": plan["data_kind"],
        "site_ref": spec["site_ref"], "workload_ref": f"{spec['workload_id']}@{spec['revision']}",
        "experiment_id": head["run_id"], "attempt_id": head["attempt_id"],
        "run_id": benchmark_id(head["run_id"], head["attempt_id"]),
        "arm": plan["arm"], "engine_refs": spec["engine_refs"],
        "resumed_from": head.get("resumed_from"), "incomplete": capture.incomplete,
        "failure_reason": capture.end.get("failure_reason"),
        "provenance": {
            "git_commits": plan["git_commits"], "gpu_uuids": plan["gpu_uuids"],
            "build_ids": [spec["engine_refs"]["rollout_build"]],
            "env_manifest": "sha256:" + hashes["env_manifest"],
            "constraints_file": "sha256:" + hashes["constraints_file"],
            "compile_cache_state": plan["compile_cache_state"], "seeds": spec["seeds"],
            "dataset_hash": hashes["train_file"], "workload_sha256": canonical_digest(spec),
            "workload_snapshot": spec, "binding_sha256": head["binding_sha256"],
            **({"source_receipts_sha256": proof} if proof is not None else {}),
        },
        "workload": {k: spec[k] for k in ("timing_boundary", "steps", "target_world_size",
                                          "global_batch_size", "per_rank_batch", "train_token_budget")},
        "training": capture.training, "inference": None, "memory_by_gpu_mib": capture.memory,
        "weight_sync": {}, "quality": {"frozen_rollout_ref": spec["replay_ref"]}, "stability": {},
        "judge": {"verdict": "pending", "tier_measured": None, "final_mode": False,
                  "invalid_run_signatures_hit": []},
        "status": status, "evidence_refs": refs,
    }, kind="training")


def _updates(trace):
    # No display estimates, deduced zeros or authoritative verdicts enter timing.
    return encode({"steps": trace.steps, "eval": trace.evaluations,
                   "saves": trace.saves, "incomplete": trace.incomplete})


def _analyze(registry, plan, raw, visited):
    start = parse_json(raw.split(b"\n", 1)[0])
    parent = None
    if start.get("resumed_from") is not None:
        key = benchmark_id(start["run_id"], start["resumed_from"]["attempt_id"])
        _, parent = replay(registry, key, visited)
    return analyze(plan, read_jsonl(raw), parent)


def replay(registry, key, visited=None):
    visited = set() if visited is None else visited
    require(key not in visited, "cyclic resume")
    visited.add(key)
    result = registry.get_benchmark_result(key)
    require(result is not None, "unknown attempt or resume source")
    blobs = {}
    for ref in result["evidence_refs"]:
        item = registry.get_artifact(ref["artifact_id"])
        require(item and item["run_id"] == key and all(item[k] == v for k, v in ref.items()),
                "artifact identity mismatch")
        blob = Path(item["path"]).read_bytes()
        require(len(blob) == item["size_bytes"] and hashlib.sha256(blob).hexdigest() == item["sha256"],
                "corrupt artifact")
        require(item["kind"] not in blobs, "duplicate artifact")
        blobs[item["kind"]] = blob
    plan = parse_json(blobs["plan"])
    require(registry.get_site_profile(result["site_ref"]) == plan["site"]
            and registry.get_workload_spec(result["workload_ref"]) == plan["spec"],
            "frozen site or workload mismatch")
    require("sha256:" + hashlib.sha256(blobs["rollout"]).hexdigest() == plan["spec"]["replay_ref"],
            "rollout identity mismatch")
    trace = _analyze(registry, plan, blobs["raw"], visited)
    require(blobs["updates"] == _updates(trace), "updates replay mismatch")
    rebuilt = _result(plan, trace, result["evidence_refs"])
    require(rebuilt["run_id"] == key and canonical_digest(rebuilt) == canonical_digest(result),
            "B0 replay mismatch")
    return rebuilt, trace


def record(registry, config, arm, raw):
    plan = preflight(config, arm)
    trace = _analyze(registry, plan, raw, set())
    draft = _result(plan, trace, [])
    key = draft["run_id"]
    if registry.get_benchmark_result(key):
        result, _ = replay(registry, key)
        old = {r["kind"]: r["sha256"] for r in result["evidence_refs"]}
        require(old["raw"] == hashlib.sha256(raw).hexdigest(), "conflicting attempt log")
        return result
    for other in registry.list_benchmark_results(experiment_id=draft["experiment_id"]):
        require(other["provenance"]["binding_sha256"] == trace.start["binding_sha256"],
                "retry changed frozen inputs or arm")
    rollout = Path(config["paths"]["frozen_rollout"]).read_bytes()
    require("sha256:" + hashlib.sha256(rollout).hexdigest() == plan["spec"]["replay_ref"],
            "rollout changed after preflight")
    registry.register_site_profile(plan["site"])
    registry.register_workload_spec(plan["spec"], require_site=True)
    artifacts = {"plan": encode(plan), "raw": raw, "rollout": rollout, "updates": _updates(trace)}
    refs = []
    for kind, blob in artifacts.items():
        ref = registry.put_artifact(blob, kind, run_id=key, metadata={"data_kind": plan["data_kind"]})
        # Keep local references relocatable.
        refs.append({k: ref[k] for k in ("artifact_id", "sha256", "size_bytes", "run_id", "kind")})
    result = _result(plan, trace, refs)
    registry.record_benchmark_result(result, kind="training", require_refs=True)
    return result
