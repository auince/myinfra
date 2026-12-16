import functools
import operator
from itertools import chain
from time import perf_counter

from .common import cli, digest, percentile, records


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


def run(args):
    """Qwen3-4B local engine. Data directory contains gsm8k.jsonl and ultrachat.jsonl."""
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

    if args.device != "cuda:0":
        raise ValueError("requires CUDA")
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=str(args.model), max_model_len=4352, max_num_seqs=4, enable_prefix_caching=False, seed=42
        )
    )
    params = SamplingParams(temperature=0, max_tokens=256)
    n = 128 if args.stage == 1 else 512
    inputs = prompts(args.data, AutoTokenizer.from_pretrained(args.model), n)
    result = {"inputs": digest(inputs), "requests": n}
    total = elapsed = 0
    for limit in (1, 4):
        outputs, seconds, ttft, tpot = replay(engine, params, inputs, limit)
        total += sum(map(len, outputs.values()))
        elapsed += seconds
        result[str(limit)] = {
            "exact": digest(outputs),
            "completed": len(outputs),
            "ttft_p50_ms": percentile(ttft, 50),
            "ttft_p95_ms": percentile(ttft),
            "tpot_p50_ms": percentile(tpot, 50),
            "tpot_p95_ms": percentile(tpot),
        }
    return dict(result, output_tokens=total, elapsed_s=elapsed, output_tokens_per_s=total / elapsed)


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
