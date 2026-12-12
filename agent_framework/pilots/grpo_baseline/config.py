"""Resolve the B0 controls without importing any training runtime."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import subprocess
import sys

from agent_framework.schemas import (
    canonical_digest, validate_finite_number, validate_site_profile, validate_workload_spec,
)

ARMS = ("sync", "async", "centered")
SITE = json.loads((Path(__file__).parents[2] / "sites/l40-frp.json").read_bytes())
TRAIN = Path("data/train_mixed.jsonl")
EVAL = ("eval_countdown_500", "eval_gsm8k_test", "eval_math500", "eval_scienceqa_500")
BOUNDARY = "job_start_to_final_save"
METRIC = "effective_completion_tok_s"
PEAKS = ("device_peak", "torch_allocated_peak", "torch_reserved_peak", "activation_peak")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be integer >= {minimum}")
    return value


def label(value, name):
    require(isinstance(value, str) and value.strip(), f"missing {name}")
    return value


def parse_json(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    doc = json.loads(data, object_pairs_hook=unique)
    canonical_digest(doc)  # Reject non-objects, NaN, infinity (including 1e999).
    return doc


def digest_file(path):
    require(path.is_file() and path.stat().st_size, f"missing or empty file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_checks(arm, train_file):
    """Static diagnostics only. Never install/download packages or probe a GPU."""
    problems = []
    train = Path(train_file)
    expected = Path(SITE["readonly_paths"][0]) / TRAIN
    if train != expected or not train.is_file():
        problems.append(f"train_file: expected existing {expected}, got {train} (check data/)")
    if Path(sys.prefix) != Path(SITE["conda_env"]):
        problems.append(f"expected environment {SITE['conda_env']}")
    packages = {"torch": SITE["torch_version"], "torchcodec": "0.16.0+cu129",
                "trl": "1.21.0.dev0", "vllm": "0.32.0"}
    for package, version in packages.items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = "missing"
        if actual != version:
            problems.append(f"{package}: expected {version}, got {actual}")
    if arm != "sync" and util.find_spec("kernels") is None:
        problems.append("async attention requires local kernels; no fallback or download")
    for name, repo in SITE["repos"].items():
        try:
            head = git_head(repo["path"])
            if head != repo["commit"]:
                problems.append(f"{name}: expected {repo['commit']}, got {head}")
        except (OSError, subprocess.CalledProcessError):
            problems.append(f"cannot verify {name} checkout {repo['path']}")
    return problems


def git_head(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
    ).strip()


def _params(params, centered, simulated):
    positive = ("steps", "save_steps", "per_rank_batch", "train_token_budget",
                "num_generations", "max_completion_length", "trainer_dp_size")
    nonnegative = ("seed", "data_seed", "top_k", "num_sampler_logprobs")
    sampling = ("temperature", "top_p", "epsilon", "learning_rate", "beta")
    names = ("optimizer", "lr_scheduler_type", "attention", "update_mode")
    require(isinstance(params, dict), "expected params object")
    unknown = params.keys() - set(positive + nonnegative + sampling + names)
    require(not unknown, f"unexpected or frozen training settings: {sorted(unknown)}")
    for key in positive:
        integer(params.get(key), key, 1)
    for key in nonnegative:
        integer(params.get(key), key)
    for key in sampling:
        value = validate_finite_number(params.get(key), field=key)
        require(value >= 0 if key == "beta" else value > 0, f"bad {key}")
    require(params["top_p"] <= 1, "top_p > 1")
    require(params["num_generations"] >= 2, "num_generations must be >= 2")
    require(not centered or params["num_sampler_logprobs"] >= 1,
            "score_centering=True requires num_sampler_logprobs >= 1")
    require(params["trainer_dp_size"] <= 2, "trainer_dp_size exceeds pilot devices")
    require(params["save_steps"] <= params["steps"], "save_steps exceeds steps")
    if not simulated:
        require(params["steps"] in (20, 120) or (params["steps"], params["save_steps"]) == (3, 2),
                "expected 20-step smoke, 120-step baseline or 3/2 recovery")
    for key in names:
        label(params.get(key), key)
    fixed = dict(loss_type="grpo", objective="clipped-grpo", dtype="bfloat16",
                 kv_dtype="bfloat16", device_map=None, quantization=None,
                 score_centering=centered, final_save=True, data_order="frozen")
    return {**params, **fixed}


def _inventory(config):
    paths = config["paths"]
    train = Path(paths["train_file"])
    require(train.parts[-2:] == TRAIN.parts, f"train_file must end in {TRAIN} (check data/)")
    model = Path(paths["model_dir"])
    weights = sorted(model.glob("*.safetensors"))
    require(weights, f"no local safetensors under {model}")
    index = model / "model.safetensors.index.json"
    if index.exists() or len(weights) > 1:
        require(index.is_file(), "missing weight shard index")
        mapping = parse_json(index.read_bytes())["weight_map"]
        require(isinstance(mapping, dict), "missing weight_map")
        shards = set(mapping.values())
        require(shards == {p.name for p in weights}, "weight shard manifest mismatch")
        weights.append(index)
    files = {k: Path(paths[k]) for k in (
        "train_file", *EVAL, "scorer", "env_manifest", "constraints_file",
        "data_order", "rollout_build", "frozen_rollout",
    )}
    for task in EVAL:
        require(files[task].name == task + ".jsonl", f"wrong eval file: {task}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        files[name] = model / name
    require(all(p.is_absolute() for p in files.values()), "use absolute local paths")
    if config["data_kind"] == "replay":
        require(model == Path(SITE["readonly_paths"][1]) / "Qwen3-4B", "unexpected model_dir")
        model_config = parse_json(files["config.json"].read_bytes())
        dtype = model_config.get("dtype", model_config.get("torch_dtype"))
        require(not model_config.get("quantization_config") and dtype == "bfloat16",
                "expected unquantized BF16 model configuration")
        for task in ("train_file", *EVAL):
            require(files[task].resolve().is_relative_to(Path(SITE["readonly_paths"][0])),
                    f"{task} outside read-only GRPO directory")
    hashes = {k: digest_file(path) for k, path in files.items()}
    hashes["weights"] = {w.name: digest_file(w) for w in weights}
    return hashes


def validate_rollout(data, params):
    """A small frozen comparison batch, separate from the live loss counts."""
    groups = {}
    for line in data.splitlines():
        row = parse_json(line)
        group = label(row["group_id"], "group_id")
        key = (group, label(row["completion_id"], "completion_id"))
        require(key not in groups, "duplicate frozen completion")
        groups[key] = (label(row["prompt_id"], "prompt_id"),
                       integer(row["policy_version"], "policy_version"))
        for name in ("reward", "advantage"):
            validate_finite_number(row[name], field=name)
        tokens = row["completion_ids"]
        require(isinstance(tokens, list) and 0 < len(tokens) <= params["max_completion_length"],
                "invalid frozen completion length")
        for name in ("behavior_logprobs", "mask", "candidates"):
            require(isinstance(row[name], list) and len(row[name]) == len(tokens),
                    f"misaligned {name}")
        for token, logp, mask, candidates in zip(
            tokens, row["behavior_logprobs"], row["mask"], row["candidates"]
        ):
            integer(token, "token")
            require(validate_finite_number(logp) <= 0, "positive logprob")
            require(integer(mask, "mask") <= 1, "invalid mask")
            require(isinstance(candidates, list) and len(candidates) >= params["num_sampler_logprobs"],
                    "insufficient top-K candidates")
            ids = set()
            for candidate in candidates:
                ids.add(integer(candidate["id"], "candidate id"))
                require(validate_finite_number(candidate["logprob"]) <= 0, "bad candidate logprob")
            require(len(ids) == len(candidates), "duplicate top-K candidate")
    require(groups, "empty frozen rollout")
    for group in {k[0] for k in groups}:
        members = [v for k, v in groups.items() if k[0] == group]
        require(len(members) == params["num_generations"] and len(set(members)) == 1,
                "incomplete or mixed-version frozen group")


def preflight(config, arm):
    """Freeze a comparison workload plus an arm-specific capture binding."""
    require(arm in ARMS, "unknown GRPO arm")
    kind = config["data_kind"]
    require(kind in ("simulated", "replay"), "offline adapter accepts simulated or replay")
    simulated = kind == "simulated"
    if not simulated:
        issues = runtime_checks(arm, config["paths"]["train_file"])
        require(not issues, "\n".join(issues))
    site = validate_site_profile(deepcopy(config["site"]))
    require(site["site_id"] == ("simulated-grpo" if simulated else "l40-frp"),
            "site and data_kind mismatch")
    devices = {d["index"]: d for d in site["devices"]}
    require(all(i in devices and not devices[i].get("protected") for i in (0, 1)),
            "requires unprotected GPU slots 0 and 1")
    if not simulated:
        require(devices[0]["uuid"] == SITE["gpu_uuid"], "unexpected site GPU 0 UUID")
    require(config["compile_cache_state"] in ("cold", "warm", "mixed"), "unknown cache state")
    centered = arm == "centered"
    params = _params(config["params"], centered, simulated)
    hashes = _inventory(config)
    validate_rollout(Path(config["paths"]["frozen_rollout"]).read_bytes(), params)
    commits = {n: r["commit"] for n, r in SITE["repos"].items()}
    commits["myinfra"] = "simulated" if simulated else git_head(Path(__file__).parent)
    engines = {"trainer": "trl@" + commits["trl"], "rollout": "vllm@" + commits["vllm"],
               "rollout_build": "sha256:" + hashes["rollout_build"]}
    inputs = {"params": params, "sha256": hashes, "data_kind": kind,
              "token_scope": "unique_completion_positions_in_loss_over_dp_dedup_tp_pp"}
    if not simulated:
        from .provenance import validate_lock
        lock = deepcopy(config.get("source_lock"))
        validate_lock(lock, commits, hashes["rollout_build"], params["trainer_dp_size"])
        commits["torch"] = lock["frameworks"]["torch"]["commit"]
        inputs["source_lock"] = lock
    spec = {
        "kind": "training", "site_ref": f"{site['site_id']}@{site['revision']}",
        "workload_id": "pilot-trl-grpo" + ("-centered" if centered else ""),
        "engine_refs": engines, "model_ref": "Qwen3-4B@bf16",
        "task_profile": {"task": "grpo", "model_source": config["paths"]["model_dir"],
                         "weights_sha256": canonical_digest(hashes["weights"]), "inputs": inputs},
        "replay_ref": "sha256:" + hashes["frozen_rollout"],
        "precision_policy": "pure_bf16_no_quant", "target_world_size": 2,
        "per_rank_batch": params["per_rank_batch"], "global_batch_size": 2 * params["per_rank_batch"],
        "timing_boundary": BOUNDARY, "primary_metric": METRIC,
        "seeds": [params["seed"], params["data_seed"]],
        **{k: params[k] for k in ("steps", "train_token_budget", "score_centering",
                                  "num_sampler_logprobs", "loss_type", "save_steps")},
    }
    spec["revision"] = canonical_digest(spec)
    validate_workload_spec(spec)
    return {"site": site, "spec": spec, "data_kind": kind, "arm": arm, "git_commits": commits,
            "gpu_uuids": [devices[i]["uuid"] for i in (0, 1)],
            "trainer": "GRPOTrainer" if arm == "sync" else "AsyncGRPOTrainer",
            "compile_cache_state": config["compile_cache_state"]}


def same_objective_pair(sync, candidate):
    return (sync["arm"] == "sync" and candidate["arm"] == "async"
            and sync["spec"]["score_centering"] is False
            and sync["trainer"] == "GRPOTrainer" and candidate["trainer"] == "AsyncGRPOTrainer"
            and canonical_digest(dict(sync, arm="async", trainer="AsyncGRPOTrainer"))
            == canonical_digest(candidate))


def load_trainer_types(plan, *, run_id=None, attempt_id=None, receipts=None):
    """Explicit site-only import. The capture and replay paths never call this."""
    require(plan["data_kind"] == "replay", "simulated plans cannot load TRL")
    from importlib import import_module
    from .provenance import bind_processes

    bind_processes(plan, label(run_id, "run_id"), label(attempt_id, "attempt_id"), receipts)
    name = plan["trainer"]
    require(name in ("GRPOTrainer", "AsyncGRPOTrainer"), "unexpected trainer")
    module = import_module("trl")
    return getattr(module, name.removesuffix("Trainer") + "Config"), getattr(module, name)
