"""Collect only the two pilots' built-in CPU examples. Keep their raw observations."""

import asyncio
import hashlib
from pathlib import Path
from uuid import uuid4

from agent_framework.bench import gate0
from agent_framework.pilots.grpo_baseline import archive as grpo, capture, config, example, source
from agent_framework.pilots.vllm_baseline import archive as vllm, freeze, metrics, replay, service
from agent_framework.schemas import canonical_digest


# Git archives have no HEAD. Pin the actual collector sources, never the surrounding repo.
VLLM_COMMIT = "f675c8f7261d65e78415652f4b11dde81cbe2775"
VLLM_PY_DIGEST = "745aacd8aee4c533117440ef407505024512e4f504d07b8705eee7b07dd9630e"


def _collector():
    files = Path(vllm.__file__).parent.glob("*.py")
    digest = canonical_digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if digest != VLLM_PY_DIGEST:
        raise ValueError("vllm_baseline archive sources do not match the pinned delivery")
    return {"commit": VLLM_COMMIT, "source_sha256": digest, "origin": "pinned_archive"}


def _sample(task_id, **payload):
    # Local integrity check across the handoff, never an engine attestation.
    return {"payload": payload, "digest": canonical_digest({"task_id": task_id, "payload": payload})}


async def inference(task_id, *, clock=None):
    request_plan = freeze.example()
    frozen = freeze.prepare(request_plan)
    client = _collector()
    experiment = "demo-" + uuid4().hex
    demo = service.Demo()
    windows = []
    for repeat in (1, 2):
        raw = await replay.replay(request_plan, demo, f"{experiment}-{repeat}", asyncio.Event(),
                                  **({} if clock is None else {"clock": clock}))
        raw.update(mode=demo.mode, workload_sha256=frozen["workload_sha256"],
                   source_binding=demo.binding)
        windows.append(raw)
    trace = frozen["workload"]["task_profile"]["inputs"]["trace"]
    pair = metrics.compare_outputs(windows, trace)
    samples = []
    for index, raw in enumerate(windows):
        measures = metrics.summarize(raw)
        raw["timing_input"] = metrics.timing_input(raw, measures)
        draft = vllm._result(frozen, experiment, index, raw, measures, pair, [], client)
        samples.append(_sample(task_id, draft=draft, raw=raw, pair=pair, frozen=frozen))
    return samples


def training(task_id, directory):
    fixture = example.fixture(directory)
    plans = {arm: config.preflight(fixture, arm) for arm in config.ARMS}
    if not config.same_objective_pair(plans["sync"], plans["async"]):
        raise ValueError("GRPO sync/async workloads differ")
    for plan in plans.values():
        rows = example.example_rows(plan)
        log = b"\n".join(map(source.encode, rows))
        trace = capture.analyze(plan, source.read_jsonl(log))
        draft = grpo._result(plan, trace, [])
        yield _sample(task_id, draft=draft, raw=rows, updates=config.parse_json(grpo._updates(trace)),
                      frozen=plan)


def _requests(sample, spec):
    raw, draft = sample["raw"], sample["draft"]
    section = draft["inference"]
    timing_input = raw["timing_input"]
    if (raw["mode"] != "demo" or raw["source_binding"] is not None
            or raw["run_id"] != draft["run_id"]
            or raw["workload_sha256"] != canonical_digest(spec)
            or timing_input != metrics.timing_input(raw, section)):
        raise ValueError("inference window identity or timing_input mismatch")
    records = [{"status": r["status"], "output_tokens": r["completion_tokens"]}
               for r in raw["requests"]]
    # Gate 0 requires measured lengths, including known zeros. Unknown is not zero.
    counts = None
    if all(r["output_tokens"] is not None for r in records):
        counts = gate0.request_counts(records)
        if counts != timing_input["counts"]:
            raise ValueError("inference count drift")
    return {
        "raw_windows": [timing_input], "windows": [section[spec["primary_metric"]]],
        "requests": records, "request_counts": counts, "pair": sample["pair"],
        # The pilot's pending/invalid describes the pair, not a process exit.
        "source_binding": raw["source_binding"],
    }


def _updates(sample, spec):
    rows, draft, frozen = sample["raw"], sample["draft"], sample["frozen"]
    first, last = rows[0], rows[-1]
    if (frozen["data_kind"] != "simulated" or first.get("source_receipts") is not None
            or first["binding_sha256"] != canonical_digest(frozen)
            or draft["run_id"] != grpo.benchmark_id(first["run_id"], first["attempt_id"])
            or draft["arm"] != frozen["arm"]):
        raise ValueError("training attempt or frozen plan mismatch")
    steps = sample["updates"]["steps"]
    section = draft["training"]
    if section["completed_updates"] != len(steps):
        raise ValueError("training count drift")
    return {
        "raw_windows": steps, "windows": [s[spec["primary_metric"]] for s in steps],
        "saves": sample["updates"]["saves"], "steps": section["completed_updates"],
        "incomplete": sample["updates"]["incomplete"], "status": last["status"],
        "binding_sha256": first["binding_sha256"], "source_receipts": first.get("source_receipts"),
    }


def inputs(envelope, task_id):
    """Translate pilot fields. Planned configuration is not an observed process probe."""
    sample = envelope["payload"]
    if not task_id or canonical_digest({"task_id": task_id, "payload": sample}) != envelope["digest"]:
        raise ValueError("wrong task or changed pilot output")
    draft, frozen = sample["draft"], sample["frozen"]
    spec = frozen.get("workload") or frozen["spec"]
    kind = spec["kind"]
    profile = spec["task_profile"]
    provenance = draft["provenance"]
    if (draft["judge"]["final_mode"] or draft["judge"]["verdict"] != "pending"
            or draft["judge"].get("real_path_passed") or draft["judge"]["tier_measured"] is not None):
        raise ValueError("unexpected acceptance claim in pilot data")
    if (provenance["workload_sha256"] != canonical_digest(spec)
            or draft["engine_refs"] != spec["engine_refs"] or draft["site_ref"] != spec["site_ref"]
            or draft["workload"]["timing_boundary"] != spec["timing_boundary"]):
        raise ValueError("pilot workload or engine mismatch")
    plan = {
        "kind": kind, "higher_is_better": True, "workload_sha256": canonical_digest(spec),
        "primary_metric": spec["primary_metric"], "timing_boundary": spec["timing_boundary"],
        "per_rank_batch": spec["per_rank_batch"], "model_ref": spec["model_ref"],
        "weights_sha256": profile["weights_sha256"], "engine_refs": spec["engine_refs"],
    }
    if kind == "inference":
        dep = profile["deployment"]
        plan.update(window_count=1, offered_requests=len(profile["inputs"]["trace"]),
                    compile_cache_state=dep["compile_cache_state"], build_sha256=dep["build_sha256"])
        run = _requests(sample, spec)
    else:
        plan.update(window_count=spec["steps"], steps=spec["steps"], gpu_uuids=frozen["gpu_uuids"],
                    train_token_budget=spec["train_token_budget"],
                    compile_cache_state=frozen["compile_cache_state"], trainer=frozen["trainer"],
                    build_sha256=profile["inputs"]["sha256"]["rollout_build"])
        run = _updates(sample, spec)
    run.update({
        "task_id": task_id, "run_id": draft["run_id"], "experiment_id": draft["experiment_id"],
        "attempt_id": draft.get("attempt_id"), "arm": draft.get("arm"),
        "workload_sha256": provenance["workload_sha256"], kind: draft[kind],
        "units": {"timestamps": "ns", "duration": "s", "windows": "token/s",
                  "memory": "MiB", "latency": "ms"},
        "declared": {k: provenance[k] for k in ("git_commits", "build_ids", "gpu_uuids",
                                                "compile_cache_state", "dataset_hash")},
        "memory_by_gpu_mib": draft["memory_by_gpu_mib"], "pilot_status": draft["status"],
    })
    return frozen["site"], spec, plan, run
