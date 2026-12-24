import functools
import operator
from itertools import chain
from pathlib import Path
from time import perf_counter

from agent_framework.env_snapshot import write_env_snapshot

from .common import cli, digest, driver_trace, load_pipeline, percentile, records
from .workloads import SERVING_EXECUTION as EXECUTION, serving_size


def prompts(root, tok, n):
    limits = [n // 2, round(n * 0.35), n - n // 2 - round(n * 0.35)]
    groups = [[], [], []]
    seen = set()
    for row in chain(records(root / "gsm8k.jsonl"), records(root / "ultrachat.jsonl")):
        if "question" in row:
            msgs = [{"role": "user", "content": row["question"]}]
        else:
            msgs = row["messages"]
            if msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
        if not msgs or msgs[-1]["role"] != "user":
            continue
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
        key = digest(ids)
        i = 0 if len(ids) <= 512 else 1 if len(ids) <= 2048 else 2
        if len(ids) <= 4096 and key not in seen and len(groups[i]) < limits[i]:
            seen.add(key)
            groups[i].append(ids)
        if len(seen) == n:
            import random

            result = functools.reduce(operator.iadd, groups, [])
            random.Random(42).shuffle(result)
            return result
    raise ValueError("insufficient independent prompts by bucket")


def replay(engine, params, inputs, limit, clock=perf_counter):
    active = {}
    outputs = {}
    ttft, tpot = [], []
    start = clock()
    pending = iter(inputs)
    while len(outputs) < len(inputs):
        while len(active) < limit and len(active) + len(outputs) < len(inputs):
            key = str(len(outputs) + len(active))
            active[key] = [clock(), None]
            engine.add_request(key, {"prompt_token_ids": next(pending)}, params)
        for result in engine.step():
            now = clock()
            key = result.request_id
            tokens = result.outputs[0].token_ids
            if tokens and active[key][1] is None:
                active[key][1] = now
                ttft.append(1000 * (now - active[key][0]))
            if result.finished:
                _, first = active.pop(key)
                if not tokens or result.outputs[0].finish_reason not in ("stop", "length"):
                    raise ValueError("failed generation")
                if len(tokens) > 1:
                    tpot.append(1000 * (now - first) / (len(tokens) - 1))
                outputs[key] = list(tokens)
    return outputs, clock() - start, ttft, tpot


def build_engine(pipeline, args):
    from vllm import EngineArgs, LLMEngine

    fixed = dict(model=str(args.model), max_model_len=4096 + getattr(args, "max_tokens", EXECUTION["max_tokens"]),
                 enable_prefix_caching=EXECUTION["prefix_caching"], seed=EXECUTION["seed"])
    options = pipeline.engine_options(args.model, args.device)
    if not isinstance(options, dict) or fixed.keys() & options.keys():
        raise ValueError("pipeline attempted to override frozen engine settings")
    engine = LLMEngine.from_engine_args(EngineArgs(**fixed, **options))
    config = getattr(engine, "vllm_config", None)
    cache = getattr(config, "cache_config", None)
    if cache is not None and cache.enable_prefix_caching != fixed["enable_prefix_caching"]:
        raise ValueError("engine cache policy mismatch")
    return engine


def output_digests(outputs):
    """Keep exact per-request digests and only short prefixes for attribution."""
    return {key: dict(digest=digest(tokens), length=len(tokens), prefix=tokens[:16])
            for key, tokens in outputs.items()}


def run(args):
    """Qwen3-4B local engine. Data directory contains gsm8k.jsonl and ultrachat.jsonl."""
    with driver_trace(args, ("engine_init", "prompt_tokenize")) as trace:
        with trace.stage("engine_init"):
            from transformers import AutoTokenizer
            from vllm import SamplingParams

            if args.device != "cuda:0":
                raise ValueError("requires CUDA")
            pipeline = load_pipeline(args, "vllm_serve_pipeline")
            engine = build_engine(pipeline, args)
            policy = dict(EXECUTION, max_tokens=getattr(args, "max_tokens", EXECUTION["max_tokens"]))
            params = SamplingParams(temperature=policy["temperature"], max_tokens=policy["max_tokens"],
                                   seed=policy["seed"])
            n = serving_size(args.stage)
        with trace.stage("prompt_tokenize"):
            inputs = prompts(args.data, AutoTokenizer.from_pretrained(args.model), n)
        result = {"inputs": digest([inputs, policy]), "requests": n, "max_tokens": policy["max_tokens"],
                  "prefix_caching": policy["prefix_caching"]}
        total = elapsed = 0
        breakdown, digests = {}, {}
        trace.set_meta("by_concurrency", breakdown)
        for limit in EXECUTION["concurrency"]:
            with trace.stage(f"replay_{limit}_ms"):
                outputs, seconds, ttft, tpot = replay(engine, params, inputs, limit)
            lengths = list(map(len, outputs.values()))
            total += sum(lengths)
            elapsed += seconds
            result[str(limit)] = {
                "exact": digest([outputs[str(index)] for index in range(n)]),
                "completed": len(outputs),
                "output_tokens": sum(lengths),
                "generation_p50_tokens": percentile(lengths, 50),
                "generation_p95_tokens": percentile(lengths),
                "single_token_requests": lengths.count(1),
                "tpot_samples": len(tpot),
                "elapsed_s": seconds,
                "ttft_p50_ms": percentile(ttft, 50),
                "ttft_p95_ms": percentile(ttft),
                "tpot_p50_ms": percentile(tpot, 50) if tpot else None,
                "tpot_p95_ms": percentile(tpot) if tpot else None,
            }
            metrics = result[str(limit)]
            # Median TTFT includes queuing. TPOT applies only after the first token.
            breakdown[str(limit)] = {
                **{key: metrics[key] for key in ("elapsed_s", "ttft_p50_ms", "ttft_p95_ms",
                                                  "tpot_p50_ms", "tpot_p95_ms")},
                "prefill_est_ms": metrics["ttft_p50_ms"],
                "decode_est_ms": (metrics["tpot_p50_ms"] or 0.0) * (metrics["generation_p50_tokens"] - 1),
            }
            try:
                digests[str(limit)] = output_digests(outputs)
            except Exception:
                pass
        if getattr(args, "out", None) is not None:
            try:
                write_env_snapshot(Path(args.out).parent / "output_digests.json", digests)
            except Exception:
                pass  # The full-output hash above remains the sole exactness check.
        return dict(result, output_tokens=total, elapsed_s=elapsed, output_tokens_per_s=total / elapsed)


def main(argv=None):
    cli(run, argv, configure=lambda p: p.add_argument("--max-tokens", type=int, default=EXECUTION["max_tokens"]))


if __name__ == "__main__":
    main()
