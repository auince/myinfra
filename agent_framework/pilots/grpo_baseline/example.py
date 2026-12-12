"""Generate tiny, explicitly simulated records without accessing training assets."""

from pathlib import Path

from agent_framework.schemas import canonical_digest

from .config import EVAL, PEAKS
from .source import encode, trl_log


def fixture(root: Path):
    root.mkdir(mode=0o700)
    (root / "data").mkdir()
    files = {"train_file": "data/train_mixed.jsonl", "frozen_rollout": "rollout.jsonl",
             "data_order": "order", "rollout_build": "mock-build", "env_manifest": "inventory",
             "scorer": "scorer", "constraints_file": "constraints", **{k: k+".jsonl" for k in EVAL}}
    paths = {k: str(root / v) for k, v in files.items()}
    paths["model_dir"] = str(root)
    for name in [*files.values(), "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "config.json"]:
        (root / name).write_bytes(encode({"fixture_only": name}))
    rollout = {"group_id": "G", "prompt_id": "P", "policy_version": 0, "reward": 0,
               "advantage": 0, "completion_ids": [1], "mask": [1], "behavior_logprobs": [-0.3],
               "candidates": [[{"id": 1, "logprob": -0.3}]]}
    Path(paths["frozen_rollout"]).write_bytes(b"".join(
        encode(dict(rollout, completion_id=f"C{n}")) + b"\n" for n in (0, 1)
    ))
    config = {
        "data_kind": "simulated", "compile_cache_state": "cold", "paths": paths,
        "site": {"site_id": "simulated-grpo", "revision": "cpu", "runner": "fixture",
                 "devices": [{"index": i, "uuid": f"sim-{i}"} for i in (0, 1)],
                 "protected_resources": [], "writable_mounts": [str(root)], "ro_mounts": [],
                 "capabilities": {}, "inventory_ref": "simulated", "lease_policy_ref": "simulated"},
        "params": {"seed": 42, "data_seed": 43, "steps": 2, "save_steps": 1, "per_rank_batch": 1,
                   "trainer_dp_size": 2, "train_token_budget": 8, "num_generations": 2,
                   "max_completion_length": 8, "temperature": 0.9, "top_k": 10, "top_p": 0.95,
                   "num_sampler_logprobs": 1, "epsilon": 0.2, "beta": 0.0, "learning_rate": 1e-6,
                   "optimizer": "adamw", "lr_scheduler_type": "linear", "attention": "simulated",
                   "update_mode": "fixture"},
    }
    (root / "fixture.json").write_bytes(encode(config))
    return config


def example_rows(plan):
    def clock(n):
        return {"monotonic_ns": n * 10**9, "timestamp_utc": f"2026-01-01T00:00:0{n}Z"}

    def update(step, n):
        items = []
        for dp in (0, 1):
            for tp in (0, 1):
                items.append({"completion_id": f"{step}-{dp}", "dp_rank": dp, "tp_rank": tp,
                              "pp_rank": 0, "rollout_version": 0,
                              "completion_mask": [0, 1, 1, 1, 1], "attention_mask": [1, 1, 1, 1, 0],
                              "loss_mask": [1, 1, 0, 1, 1]})
        return trl_log(step, {"loss": 0.8 / step, "learning_rate": (2 - step) * 1e-6,
                              "num_tokens": 200 * step}, phase="train", **clock(n),
                       policy_version=step-1, completions=items, drop_counts_by_reason={"stale": 1},
                       memory_by_gpu_mib={gpu: dict.fromkeys(PEAKS, step) for gpu in plan["gpu_uuids"]})

    return [
        {"kind": "start", **clock(0), "run_id": "sim-" + plan["arm"], "attempt_id": "A1",
         "binding_sha256": canonical_digest(plan)},
        update(1, 1),
        {"kind": "save", **clock(2), "global_step": 1, "start_ns": 10**9,
         "checkpoint_sha256": "a" * 64, "policy_version": 1},
        update(2, 3),
        trl_log(2, {"eval_loss": 0.5}, phase="eval", **clock(4)),
        {"kind": "save", **clock(6), "global_step": 2, "start_ns": 4 * 10**9,
         "checkpoint_sha256": "b" * 64, "policy_version": 2},
        {"kind": "end", **clock(7), "status": "succeeded"},
    ]
