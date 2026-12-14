"""Validate private, pre-tokenized requests and freeze a public #3 workload."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from agent_framework.schemas import (
    canonical_digest, validate_site_profile, validate_workload_spec,
)


SITE = json.loads((Path(__file__).resolve().parents[2] / "sites/l40-frp.json").read_text())
MODEL = "Qwen3-4B"
VERSION = "0.32.0"
VOCAB = 151936
PINNED = {
    "model": MODEL, "tokenizer": MODEL, "vllm_version": VERSION,
    "vllm_commit": SITE["repos"]["vllm"]["commit"], "torch": SITE["torch_version"],
    "dtype": "bfloat16", "kv_dtype": "bfloat16", "quantization": None,
    "tensor_parallel_size": 1, "pipeline_parallel_size": 1, "data_parallel_size": 1,
    "compile_cache_state": "warm",
}
HASHES = ("weights_sha256", "tokenizer_sha256", "build_sha256",
          "env_manifest_sha256", "constraints_sha256")
SOURCE_HASHES = ("vllm_source_sha256", "torch_source_sha256", "torch_build_sha256")
BOUNDARY = "scheduled_arrival_to_stream_done_including_client_queue"
FIXTURE = {"index": 0, "uuid": "fixture-cpu", "protected": False}
SAMPLING = {
    "n": 1, "temperature": 0, "top_p": 1, "repetition_penalty": 1,
    "frequency_penalty": 0, "presence_penalty": 0,
    "ignore_eos": True, "add_special_tokens": False,
}


def require(condition, field):
    if not condition:
        raise ValueError(f"invalid {field}")


def fields(obj, keys):
    require(isinstance(obj, dict) and obj.keys() == set(keys), "fields: " + ", ".join(keys))


def integer(value, low, high, name):
    require(type(value) is int and low <= value <= high, name)


def token_ids(values):
    return isinstance(values, list) and all(type(x) is int and 0 <= x < VOCAB for x in values)


def load(path):
    # Reject duplicate fields, including duplicate sampling/precision overrides.
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), "duplicate JSON field")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def example():
    """Synthetic CPU data, deliberately unusable as a service deployment."""
    return {
        "mode": "demo",
        "deployment": {
            **PINNED, **{k: hashlib.sha256(k.encode()).hexdigest() for k in HASHES},
            "device": FIXTURE.copy(), "prefix_cache": "disabled", "max_model_len": 4096,
        },
        "target_batch_size": 2, "concurrency": 2, "timeout_ms": 3000,
        "requests": [
            {"arrival_ms": 0, "prompt_ids": [23, 17, 42], "input_tokens": 3,
             "output_tokens": 3, "seed": 42},
            {"arrival_ms": 0, "prompt_ids": [23, 17, 13, 8], "input_tokens": 4,
             "output_tokens": 1, "seed": 43},
            {"arrival_ms": 5, "prompt_ids": [33, 5], "input_tokens": 2,
             "output_tokens": 2, "seed": 44},
        ],
    }


def _site(deployment, demo):
    device = deployment["device"]
    if demo:
        require(canonical_digest(device) == canonical_digest(FIXTURE), "fixture topology")
    else:
        fields(device, ("index", "uuid", "protected", "pci_bus_id", "numa_node", "memory_mib"))
        integer(device["index"], 0, 0, "GPU index")
        require(device["uuid"] == SITE["gpu_uuid"] and device["protected"] is False, "GPU")
        integer(device["numa_node"], 3, 3, "GPU 0 NUMA")
        integer(device["memory_mib"], 1, 2**31, "GPU memory")
        require(isinstance(device["pci_bus_id"], str) and
                re.fullmatch(r"(?:[0-9a-fA-F]{4}|[0-9a-fA-F]{8}):[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]",
                             device["pci_bus_id"]), "PCI bus ID")
        suffix = "Projects/MyInfra/artifacts/a0"
        state = SITE["state_dir"]
        require(state.endswith("/" + suffix) and state != "/" + suffix, "site state directory")
    site = {
        "site_id": "demo-cpu" if demo else "l40-frp",
        "runner": "synthetic" if demo else "bwrap_local",
        "devices": [device], "protected_resources": [] if demo else ["GPU-2-3"],
        "writable_mounts": ["temporary"] if demo else [state.removesuffix(suffix)],
        "ro_mounts": [] if demo else [SITE["readonly_paths"][1]],
        "capabilities": {"streaming": True, "bwrap": not demo},
        "inventory_ref": "sha256:" + canonical_digest(device),
        "lease_policy_ref": "fixture" if demo else "exclusive-bwrap-gpu0",
    }
    site["revision"] = "pilot4-" + canonical_digest(site)
    return validate_site_profile(site)


def prepare(plan):
    fields(plan, ("mode", "deployment", "target_batch_size", "concurrency", "timeout_ms", "requests"))
    require(plan["mode"] in ("demo", "service"), "mode")
    demo = plan["mode"] == "demo"
    dep = deepcopy(plan["deployment"])
    hashes = HASHES if demo else HASHES + SOURCE_HASHES
    required = (*PINNED, *hashes, "device", "prefix_cache", "max_model_len")
    fields(dep, required if demo else (*required, "torch_commit"))
    if not demo:
        require(isinstance(dep["torch_commit"], str) and re.fullmatch("[a-f0-9]{40}", dep["torch_commit"]),
                "PyTorch source commit")
    require(canonical_digest({k: dep[k] for k in PINNED}) == canonical_digest(PINNED),
            "native BF16 deployment")
    for key in hashes:
        require(isinstance(dep[key], str) and re.fullmatch("[a-f0-9]{64}", dep[key]), key)
    require(dep["prefix_cache"] in ("disabled", "isolated"), "prefix cache")
    integer(dep["max_model_len"], 2, 40960, "context length")
    site = _site(dep, demo)

    requests = plan["requests"]
    require(isinstance(requests, list) and requests, "trace")
    integer(plan["target_batch_size"], 1, 2**31 - 1, "target batch")
    integer(plan["concurrency"], 1, len(requests), "concurrency")
    integer(plan["timeout_ms"], 1, 86_400_000, "timeout")
    trace = []
    for i, row in enumerate(requests):
        fields(row, ("arrival_ms", "input_tokens", "output_tokens", "prompt_ids", "seed"))
        integer(row["arrival_ms"], trace[-1]["arrival_ms"] if i else 0,
                86_400_000 if i else 0, "arrival")
        integer(row["seed"], 0, 2**31 - 1, "seed")
        integer(row["input_tokens"], 1, dep["max_model_len"], "input length")
        integer(row["output_tokens"], 1, dep["max_model_len"] - row["input_tokens"],
                "output length")
        require(token_ids(row["prompt_ids"]) and len(row["prompt_ids"]) == row["input_tokens"],
                "prompt token IDs")
        trace.append({"ordinal": i, "request_sha256": canonical_digest(row),
                      **{k: v for k, v in row.items() if k != "prompt_ids"}})

    trace_hash = canonical_digest({"requests": requests})
    spec = {
        "workload_id": "demo-vllm-infer" if demo else "pilot-vllm-infer",
        "site_ref": f"{site['site_id']}@{site['revision']}",
        "kind": "inference", "engine_refs": {"serve": "vllm@" + dep["vllm_commit"]},
        "model_ref": MODEL + "@" + dep["weights_sha256"],
        "replay_ref": "sha256:" + trace_hash,
        "precision_policy": "pure_bf16_no_quant", "target_world_size": 1,
        "global_batch_size": plan["target_batch_size"], "per_rank_batch": plan["target_batch_size"],
        "timing_boundary": BOUNDARY, "primary_metric": "output_tok_s", "slo": None,
        "seeds": [r["seed"] for r in trace],
        "task_profile": {
            "task": "streaming_completions", "model_source": MODEL,
            "weights_sha256": dep["weights_sha256"], "deployment": dep,
            "inputs": {"trace": trace, "trace_sha256": trace_hash,
                       "concurrency": plan["concurrency"], "timeout_ms": plan["timeout_ms"],
                       "sampling": SAMPLING.copy()},
        },
    }
    spec["revision"] = canonical_digest(spec)
    validate_workload_spec(spec)
    return {"mode": plan["mode"], "site": site, "workload": spec,
            "workload_sha256": canonical_digest(spec)}


def snapshot(directory):
    """Recompute hashes over the site-local Qwen3 assets without importing a model."""
    config = load(directory / "config.json")
    require(config.get("model_type") == "qwen3" and config.get("vocab_size") == VOCAB
            and config.get("dtype", config.get("torch_dtype")) == "bfloat16"
            and config.get("quantization_config") is None, "model config")
    shards = sorted(directory.glob("*.safetensors"))
    require(shards, "weight shards")
    index = directory / "model.safetensors.index.json"
    if index.exists():
        require(set(load(index)["weight_map"].values()) == {p.name for p in shards}, "shards")
    else:
        require(len(shards) == 1, "weight index")

    def manifest(paths):
        digests = {}
        for path in paths:
            with path.open("rb") as stream:
                digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return canonical_digest(digests)

    weights = [directory / "config.json", *shards]
    for path in (index, directory / "generation_config.json"):
        if path.exists():
            weights.append(path)
    tokenizer = [directory / "tokenizer.json", directory / "tokenizer_config.json"]
    tokenizer.extend(directory / name for name in ("vocab.json", "merges.txt",
                     "special_tokens_map.json", "added_tokens.json") if (directory / name).exists())
    return {"weights_sha256": manifest(weights), "tokenizer_sha256": manifest(tokenizer)}
