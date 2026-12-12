"""Per-experiment, non-publishing #3 registry. Only sanitized data crosses this boundary."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
from uuid import uuid4

from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import canonical_digest
from .freeze import prepare, require, write
from .metrics import compare_outputs, summarize, timing_input
from .replay import replay


def collector():
    here = Path(__file__).resolve().parent
    commit = subprocess.check_output(["git", "-C", str(here), "rev-parse", "HEAD"], text=True)
    dirty = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(here), "status", "--porcelain", "--", "."]
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob("*.py")}
    return {"commit": commit.strip(), "dirty": bool(dirty), "source_sha256": canonical_digest(hashes),
            "python": platform.python_version()}


def _artifact(registry, name, doc, run_id=None):
    data = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ref = registry.put_artifact(data, "vllm-" + name, filename=name + ".json", run_id=run_id)
    del ref["path"]  # omit absolute host paths
    return ref


def _result(frozen, experiment, index, raw, metrics, pair, evidence, client):
    spec = frozen["workload"]
    dep = spec["task_profile"]["deployment"]
    demo = frozen["mode"] == "demo"
    commits = {"myinfra": client["commit"]}
    builds = []
    if not demo:
        commits.update(vllm=dep["vllm_commit"], torch=dep["torch_commit"])
        builds = [dep["build_sha256"], dep["torch_build_sha256"]]
    metrics = {**metrics, "greedy_exact_match_rate": pair["greedy_exact_match_rate"]}
    status = "pending"
    if raw["problem"] == "cancelled":
        status = "cancelled"
    elif raw["problem"]:
        status = "blocked"
    elif not pair["complete"]:
        status = "failed_retryable"
    elif pair["different_ordinals"]:
        status = "invalid"
    return {
        "schema_version": "2.0", "sop_step": "S3", "site_ref": spec["site_ref"],
        "workload_ref": f"{spec['workload_id']}@{spec['revision']}",
        "experiment_id": experiment, "run_id": raw["run_id"], "engine_refs": spec["engine_refs"],
        "provenance": {
            "mode": frozen["mode"], "source_binding": raw["source_binding"],
            "git_commits": commits, "build_ids": builds, "collector_versions": client,
            "gpu_uuids": [] if demo or raw["start_ns"] is None else [dep["device"]["uuid"]],
            "env_manifest": "sha256:" + dep["env_manifest_sha256"],
            "constraints_file": "sha256:" + dep["constraints_sha256"],
            "compile_cache_state": dep["compile_cache_state"],
            "workload_sha256": frozen["workload_sha256"], "seeds": spec["seeds"],
            "dataset_hash": spec["task_profile"]["inputs"]["trace_sha256"],
        },
        "workload": {"cache_state": dep["prefix_cache"], **{k: spec[k] for k in (
            "target_world_size", "global_batch_size", "per_rank_batch", "timing_boundary")}},
        "training": None, "inference": metrics, "memory_by_gpu_mib": {}, "weight_sync": {},
        "quality": {}, "stability": {"repeat_run_index": index},
        "judge": {"verdict": "pending", "tier_measured": None, "final_mode": False,
                  "real_path_passed": None, "window_spread_pct": None,
                  "invalid_run_signatures_hit": []},
        "evidence_refs": evidence, "status": status,
    }


async def record_pair(plan, frozen, output, service, cancel):
    require(canonical_digest(prepare(plan)) == canonical_digest(frozen), "frozen workload")
    require(service.mode == frozen["mode"], "source mode")
    binding = service.binding
    if service.mode == "service":
        require(binding and binding.workload_sha256 == frozen["workload_sha256"], "service binding")
        binding.check()
    client = collector()
    output.mkdir(mode=0o700)  # refuse reuse, including a shared or official ledger
    registry = ArtifactRegistry(output)
    registry.register_site_profile(frozen["site"])
    receipt = registry.register_workload_spec(frozen["workload"], require_site=True)
    require(receipt["digest"] == frozen["workload_sha256"], "workload digest")
    experiment = f"{frozen['mode']}-{uuid4().hex}"
    windows, refs, summaries = [], [], []
    for repeat in (1, 2):
        run_id = f"{experiment}-{repeat}"
        raw = await replay(plan, service, run_id, cancel)
        if binding and not raw["problem"]:
            try:
                binding.check()
            except (ValueError, OSError):
                raw["problem"] = "source_binding_changed"
        raw.update(workload_sha256=receipt["digest"], mode=frozen["mode"],
                   source_binding=binding.evidence if binding else None)
        metrics = summarize(raw)
        raw["timing_input"] = timing_input(raw, metrics)
        windows.append(raw)
        summaries.append(metrics)
        refs.append(_artifact(registry, "window", raw, run_id))
        if raw["problem"]:
            break

    pair = compare_outputs(windows, frozen["workload"]["task_profile"]["inputs"]["trace"])
    command = ('python3.11 -B -m agent_framework.pilots.vllm_baseline run '
               '--input "$PRIVATE" --prepared "$FROZEN" --output "$NEW"')
    if service.mode == "service":
        command += ' --target "$TARGET" --attestation "$SITE_RECORD" --model-dir "$MODEL_DIR"'
        command += ' --task-id "$TASK_ID" --source-proof "$SOURCE_PROOF"'
    manifest = {
        "experiment_id": experiment, "frozen": frozen, "collector": client,
        "source_binding": binding.evidence if binding else None, "replay": command, "pair": pair,
        "windows": refs,
    }
    common = _artifact(registry, "manifest", manifest)
    runs = []
    for i, raw in enumerate(windows):
        result = _result(frozen, experiment, i, raw, summaries[i], pair, [common, refs[i]], client)
        saved = registry.record_benchmark_result(result, kind="inference", require_refs=True)
        runs.append({**saved, "status": result["status"], "inference": result["inference"]})
    index = {"mode": frozen["mode"], "manifest": common, "runs": runs,
             "pair": pair, "replay": command}
    write(output / "index.json", index)
    return index
