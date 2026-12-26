import functools
import json
import math
import operator
import os
import re
import threading
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from agent_framework.env_snapshot import write_env_snapshot

from .common import cli, digest, driver_trace, load_pipeline, percentile, records
from .workloads import (
    SERVING_EXECUTION as EXECUTION,
    SERVING_TF_NUM_SEQS,
    SERVING_TF_TOPK,
    serving_size,
)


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


def _write_json_atomic(path, payload):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            os.fchmod(tmp.fileno(), 0o600)
            tmp.write(data)
            tmp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _extract_gsm8k_answer(text):
    if not isinstance(text, str):
        return None
    if "####" in text:
        candidate = text.rsplit("####", 1)[1].strip()
    else:
        matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        candidate = matches[-1] if matches else ""
    candidate = candidate.replace(",", "").strip().rstrip(".")
    return candidate or None


def _gsm8k_gold_map(root, tok):
    path = Path(root) / "gsm8k.jsonl"
    if not path.is_file():
        return {}
    gold = {}
    has_answer = False
    for row in records(path):
        if "question" not in row or "answer" not in row or not row["answer"]:
            continue
        ans = _extract_gsm8k_answer(str(row["answer"]))
        if ans is None:
            continue
        has_answer = True
        msgs = [{"role": "user", "content": row["question"]}]
        ids = tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
        gold[digest(ids)] = ans
    return gold if has_answer else {}


def _compute_gsm8k_accuracy(tok, inputs, outputs, gold_by_digest):
    if not gold_by_digest:
        return None
    correct = total = 0
    for idx, prompt_ids in enumerate(inputs):
        gold = gold_by_digest.get(digest(prompt_ids))
        if gold is None:
            continue
        tokens = outputs.get(str(idx))
        if not tokens:
            continue
        text = tok.decode(tokens, skip_special_tokens=True)
        pred = _extract_gsm8k_answer(text)
        total += 1
        if pred == gold:
            correct += 1
    return (correct / total) if total > 0 else None


def _ref_sequences_digest(entries):
    return digest([
        {"request_id": e["request_id"], "prompt_digest": e["prompt_digest"], "gen_tokens": e["gen_tokens"]}
        for e in entries
    ])


def select_reference_sequences(inputs, outputs, max_model_len, num_seqs=SERVING_TF_NUM_SEQS):
    """Select evenly strided conc=1 reference sequences that fit max_model_len."""
    if num_seqs <= 0:
        raise ValueError("num_seqs must be positive")
    valid = []
    for idx, prompt_ids in enumerate(inputs):
        key = str(idx)
        gen = outputs.get(key)
        if not gen:
            continue
        if len(prompt_ids) + len(gen) <= max_model_len:
            valid.append(idx)
    if not valid:
        raise ValueError("no valid reference sequences for teacher forcing")
    if len(valid) <= num_seqs:
        chosen = valid
    else:
        step = (len(valid) - 1) / (num_seqs - 1) if num_seqs > 1 else 0
        chosen = [valid[round(i * step)] for i in range(num_seqs)]
    entries = []
    for idx in chosen:
        prompt_ids = list(inputs[idx])
        gen_tokens = list(outputs[str(idx)])
        entries.append({
            "request_id": str(idx),
            "prompt_len": len(prompt_ids),
            "prompt_digest": digest(prompt_ids),
            "gen_tokens": gen_tokens,
        })
    return {
        "version": 1,
        "reference_digest": _ref_sequences_digest(entries),
        "sequences": entries,
    }


def load_and_verify_reference_sequences(path, inputs, max_model_len):
    """Load b1's reference_sequences.json and verify prompts/lengths/digest match."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("invalid reference sequences format")
    entries = payload.get("sequences")
    if not isinstance(entries, list) or not entries:
        raise ValueError("empty reference sequences")
    expected_digest = payload.get("reference_digest")
    if not isinstance(expected_digest, str) or not expected_digest:
        raise ValueError("missing reference_digest")
    if _ref_sequences_digest(entries) != expected_digest:
        raise ValueError("reference_sequences digest mismatch")
    for entry in entries:
        rid = entry.get("request_id")
        if not isinstance(rid, str) or not rid.isdigit():
            raise ValueError("invalid reference request_id")
        idx = int(rid)
        if not 0 <= idx < len(inputs):
            raise ValueError(f"reference request_id out of range: {rid}")
        prompt_ids = list(inputs[idx])
        gen_tokens = entry.get("gen_tokens")
        if not isinstance(gen_tokens, list) or not gen_tokens or not all(type(t) is int for t in gen_tokens):
            raise ValueError(f"invalid reference gen_tokens for {rid}")
        if entry.get("prompt_len") != len(prompt_ids) or entry.get("prompt_digest") != digest(prompt_ids):
            raise ValueError(f"reference prompt mismatch for {rid}")
        if len(prompt_ids) + len(gen_tokens) > max_model_len:
            raise ValueError(f"reference sequence exceeds max_model_len for {rid}")
    return payload


def _extract_pos_logprobs(prompt_logprobs, pos, target_id, top_k):
    pos_lp = prompt_logprobs[pos]
    if pos_lp is None:
        raise ValueError(f"missing prompt_logprobs at position {pos}")
    items = []
    target_lp = None
    for tid, val in pos_lp.items():
        token_id = int(tid)
        lp = float(val.logprob if hasattr(val, "logprob") else val)
        if not math.isfinite(lp):
            raise ValueError(f"non-finite logprob at position {pos} token {token_id}")
        items.append((token_id, lp))
        if token_id == target_id:
            target_lp = lp
    if target_lp is None:
        raise ValueError(f"target token {target_id} missing from prompt_logprobs at position {pos}")
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    top = items[:top_k]
    return [
        pos,
        target_id,
        round(target_lp, 6),
        [tid for tid, _ in top],
        [round(lp, 6) for _, lp in top],
    ]


def teacher_forcing_logprobs(engine, inputs, ref_payload, top_k=SERVING_TF_TOPK, batch_size=4):
    """Score reference (prompt + y*) sequences using prompt_logprobs without free-gen drift."""
    from vllm import SamplingParams

    entries = ref_payload["sequences"]
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=top_k)
    seq_results = {}
    for start in range(0, len(entries), batch_size):
        chunk = entries[start:start + batch_size]
        active = {}
        for offset, entry in enumerate(chunk):
            rid = entry["request_id"]
            req_key = f"tf_{start + offset}_{rid}"
            prompt_ids = list(inputs[int(rid)])
            gen_tokens = list(entry["gen_tokens"])
            full_tokens = prompt_ids + gen_tokens
            active[req_key] = (entry, len(prompt_ids), gen_tokens, full_tokens)
            engine.add_request(req_key, {"prompt_token_ids": full_tokens}, params)
        while active:
            for result in engine.step():
                req_key = result.request_id
                if not result.finished or req_key not in active:
                    continue
                entry, prompt_len, gen_tokens, full_tokens = active.pop(req_key)
                prompt_lps = getattr(result, "prompt_logprobs", None)
                if prompt_lps is None or len(prompt_lps) < len(full_tokens):
                    raise ValueError(f"incomplete prompt_logprobs for request {entry['request_id']}")
                tokens_data = [
                    _extract_pos_logprobs(prompt_lps, pos, full_tokens[pos], top_k)
                    for pos in range(prompt_len, len(full_tokens))
                ]
                seq_results[entry["request_id"]] = {
                    "request_id": entry["request_id"],
                    "prompt_len": prompt_len,
                    "gen_len": len(gen_tokens),
                    "tokens": tokens_data,
                }
    ordered = [seq_results[e["request_id"]] for e in entries]
    total_tokens = sum(len(s["tokens"]) for s in ordered)
    return {
        "version": 1,
        "reference_digest": ref_payload["reference_digest"],
        "top_k": top_k,
        "num_sequences": len(ordered),
        "num_tokens": total_tokens,
        "sequences": ordered,
    }


def _supports_teacher_forcing(engine):
    return callable(getattr(engine, "add_request", None)) and callable(getattr(engine, "step", None))


@contextmanager
def _engine_death_watchdog(engine, poll_s=1.0):
    """Unblock vLLM SyncMPClient.get_output() if EngineCore exits unexpectedly."""
    client = getattr(engine, "engine_core", None)
    resources = getattr(client, "resources", None)
    outputs_queue = getattr(client, "outputs_queue", None)
    if resources is None or outputs_queue is None or not callable(getattr(outputs_queue, "put_nowait", None)):
        yield
        return
    stop = threading.Event()

    def _watch():
        while not stop.is_set():
            if getattr(resources, "engine_dead", False):
                try:
                    outputs_queue.put_nowait(RuntimeError("vLLM EngineCore exited unexpectedly"))
                except Exception:
                    pass
                return
            if stop.wait(poll_s):
                return

    thread = threading.Thread(target=_watch, name="MyInfraEngineDeadWatchdog", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=poll_s + 0.5)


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
        with _engine_death_watchdog(engine):
            with trace.stage("prompt_tokenize"):
                tok = AutoTokenizer.from_pretrained(args.model)
                inputs = prompts(args.data, tok, n)
            result = {"inputs": digest([inputs, policy]), "requests": n, "max_tokens": policy["max_tokens"],
                      "prefix_caching": policy["prefix_caching"]}
            total = elapsed = 0
            breakdown, digests = {}, {}
            conc1_outputs = None
            trace.set_meta("by_concurrency", breakdown)
            for limit in EXECUTION["concurrency"]:
                with trace.stage(f"replay_{limit}_ms"):
                    outputs, seconds, ttft, tpot = replay(engine, params, inputs, limit)
                if limit == 1:
                    conc1_outputs = outputs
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
            if conc1_outputs is not None and args.data is not None:
                try:
                    gold = _gsm8k_gold_map(args.data, tok)
                    acc = _compute_gsm8k_accuracy(tok, inputs, conc1_outputs, gold)
                    if acc is not None:
                        result["gsm8k_accuracy"] = acc
                except Exception:
                    pass
            ref_path = getattr(args, "reference_outputs", None)
            out_path = getattr(args, "out", None)
            max_model_len = 4096 + policy["max_tokens"]
            if (ref_path is not None or _supports_teacher_forcing(engine)) and conc1_outputs is not None:
                with trace.stage("teacher_forcing_ms"):
                    if ref_path is not None:
                        ref_payload = load_and_verify_reference_sequences(ref_path, inputs, max_model_len)
                    else:
                        ref_payload = select_reference_sequences(inputs, conc1_outputs, max_model_len)
                        if out_path is not None:
                            _write_json_atomic(Path(out_path).parent / "reference_sequences.json", ref_payload)
                    tf_payload = teacher_forcing_logprobs(engine, inputs, ref_payload)
                    if out_path is not None:
                        _write_json_atomic(Path(out_path).parent / "teacher_forcing_logprobs.json", tf_payload)
                result["tf_reference_digest"] = ref_payload["reference_digest"]
                result["tf_num_sequences"] = tf_payload["num_sequences"]
                result["tf_num_tokens"] = tf_payload["num_tokens"]
            if out_path is not None:
                try:
                    write_env_snapshot(Path(out_path).parent / "output_digests.json", digests)
                except Exception:
                    pass  # Sidecar diagnostics must not fail a completed benchmark.
            return dict(result, output_tokens=total, elapsed_s=elapsed, output_tokens_per_s=total / elapsed)


def _configure(p):
    p.add_argument("--max-tokens", type=int, default=EXECUTION["max_tokens"])
    p.add_argument("--reference-outputs", type=Path, default=None)


def main(argv=None):
    cli(run, argv, configure=_configure)


if __name__ == "__main__":
    main()
