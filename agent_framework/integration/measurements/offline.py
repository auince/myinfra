"""Single-run timing and strict B0 round trips for explicitly simulated sources."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from agent_framework.bench import timing
from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import canonical_digest, validate_benchmark_result

from . import pilots


def _evidence(db, key, kind, payload):
    """A retry must use the same evidence ID. put_artifact always allocates a new ID."""
    previous = db.get_benchmark_result(key)
    if previous is not None:
        ref, = previous["evidence_refs"]
        if ref["sha256"] != canonical_digest(payload):
            raise ValueError("conflicting measurement replay")
        return ref
    data = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ref = db.put_artifact(data, "offline-" + kind, run_id=key)
    return {k: ref[k] for k in ("artifact_id", "sha256", "size_bytes", "kind", "run_id")}


def register(db, task_id, envelope, *, telemetry=None):
    """Pass exactly one pilot run to assess. No cross-attempt window concatenation."""
    site, spec, plan, run = pilots.inputs(envelope, task_id)
    sample = envelope["payload"]
    kind, draft = spec["kind"], sample["draft"]
    measured = timing.assess(plan, run)
    patch = timing.benchmark_fragment(measured, telemetry.collect() if telemetry else None)
    if patch["judge"]["final_mode"] or patch["judge"]["verdict"] == "PASS":
        raise ValueError("offline measurement cannot grant acceptance")
    db.register_site_profile(site)
    db.register_workload_spec(spec, require_site=True)
    payload = {"pilot": sample, "plan": plan, "run": run, "fragment": patch}
    ref = _evidence(db, draft["run_id"], kind, payload)
    result = {
        **draft, "task_id": task_id, "evidence_refs": [ref], "offline": True,
        "status": patch["status"], "judge": {**draft["judge"], **patch["judge"]},
        "resource_usage": {**draft.get("resource_usage", {}), **patch["resource_usage"]},
        "memory_by_gpu_mib": {**patch["memory_by_gpu_mib"], **draft["memory_by_gpu_mib"]},
    }
    validate_benchmark_result(result, kind=kind)
    return db.record_benchmark_result(result, kind=kind, require_refs=True)


def verify(db, task_id, receipt):
    """Verify reopened records against the original receipt and the local blobs."""
    result = db.get_benchmark_result(receipt["run_id"])
    if (not result or result["task_id"] != task_id or canonical_digest(result) != receipt["digest"]
            or result["offline"] is not True):
        raise ValueError("missing or mismatched measurement")
    ref, = result["evidence_refs"]
    key = ref["artifact_id"]
    if not db.verify_artifact(key):
        raise ValueError("corrupt measurement evidence")
    payload = json.loads(Path(db.get_artifact(key)["path"]).read_bytes())
    plan, run = payload["plan"], payload["run"]
    kind = plan["kind"]
    if (canonical_digest(payload) != ref["sha256"] or run["task_id"] != task_id
            or run["run_id"] != receipt["run_id"] or result[kind] != run[kind]
            or db.get_site_profile(result["site_ref"]) != payload["pilot"]["frozen"]["site"]
            or canonical_digest(db.get_workload_spec(result["workload_ref"])) != plan["workload_sha256"]
            or db.record_benchmark_result(result, kind=kind, require_refs=True) != receipt):
        raise ValueError("measurement round trip mismatch")
    timing_result = result["resource_usage"]["timing"]
    return {
        "kind": kind, "arm": run["arm"], "experiment_id": run["experiment_id"],
        "attempt_id": run["attempt_id"], "run_id": run["run_id"], "digest": receipt["digest"],
        "evidence_id": key, "sha256": ref["sha256"], "verified_on_reopen": True,
        "plan": plan, "units": run["units"], "metrics": result[kind],
        "windows": run["windows"], "raw_windows": run["raw_windows"],
        "pilot_status": run["pilot_status"], "execution_status": run.get("status"),
        "pilot_problem": payload["pilot"]["raw"]["problem"] if kind == "inference" else None,
        "pair": run.get("pair"), "declared": run["declared"], "requests": run.get("requests"),
        "binding_sha256": run.get("binding_sha256"), "incomplete": run.get("incomplete"),
        "timing": timing_result, "judge": result["judge"], "status": result["status"],
        "process_proof": "unavailable", "formal": "blocked",
        "request_counts": run.get("request_counts"), "memory_by_gpu_mib": result["memory_by_gpu_mib"],
    }


def _collect(root):
    root.mkdir(mode=0o700)
    task_id = "offline-" + uuid4().hex
    db = ArtifactRegistry(root / "registry")
    samples = asyncio.run(pilots.inference(task_id))
    samples.extend(pilots.training(task_id, root / "grpo"))
    receipts = [register(db, task_id, sample) for sample in samples]
    reopened = ArtifactRegistry(root / "registry")
    runs = [verify(reopened, task_id, receipt) for receipt in receipts]
    return {
        "task_id": task_id, "source": "simulated", "monitoring": False,
        "formal": "blocked", "runs": runs,
        "unavailable": ["actual_process_source_proof", "independent_evaluation",
                        "independent_bcb", "real_path", "gpu", "kernel_profile"],
    }


def demo(output=None):
    if output is None:
        with TemporaryDirectory(prefix="measurements-") as tmp:
            return dict(_collect(Path(tmp) / "demo"), retained=False)
    root = Path(output).absolute()
    summary = dict(_collect(root), retained=True)
    with (root / "summary.json").open("x") as stream:
        json.dump(summary, stream, allow_nan=False, sort_keys=True, indent=2)
    return summary
