"""Measure one CUDA inference arm. Torch and Transformers stay in this process."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from ..grpo_loop.bench_driver import load_deterministic_prompts
from ..grpo_loop.steady_state import steady_decode


def select_dtype(torch):
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # Older Torch lacks the emulation switch.
        native = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16


def measure_prompts(prompts, generate, *, early_stop_steady=False, min_steady_prompts=4):
    """Measure complete prompts after the separate warmup generation."""
    rows, tpot, rates = [], [], []
    for prompt in prompts:
        row = generate(prompt)
        rows.append(row)
        _, ids, ttft, elapsed = row
        tpot.append(1000 * (elapsed - ttft) / (len(ids) - 1) if len(ids) > 1 else 0)
        rates.append(len(ids) / elapsed)
        if early_stop_steady and steady_decode(tpot, rates, min_steady_prompts):
            break
    return rows, dict(early_stopped_steady=len(rows) < len(prompts),
                      steady_prompts_observed=len(rows), prompt_tpot_ms=tpot,
                      prompt_tokens_per_s=rates)


def benchmark(args):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("cuda_unavailable")
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

    prompts = load_deterministic_prompts(args.train_file, args.num_prompts)
    torch.manual_seed(0)
    dtype = select_dtype(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, device_map=args.device_map, local_files_only=True,
    ).eval()
    placements = getattr(model, "hf_device_map", None) or {"": model.device}
    if not str(model.device).startswith("cuda") or any(
            not (isinstance(d, int) or str(d).startswith("cuda")) for d in placements.values()):
        raise ValueError("cuda_unavailable")
    if model.dtype != dtype:
        raise ValueError("unexpected model placement or dtype")
    placement = {
        key: f"cuda:{d}" if isinstance(d, int) else
        (f"cuda:{torch.cuda.current_device()}" if str(d) == "cuda" else str(d))
        for key, d in placements.items()
    }
    devices = sorted(set(placement.values()))

    def synchronize():
        for device in devices:
            torch.cuda.synchronize(device)
    # A maximum alone permits EOS to turn a long-decode trial into a short one.
    limits = {"min_new_tokens": args.min_new_tokens} if args.min_new_tokens else {}

    input_options = (dict(truncation=True, max_length=args.max_input_tokens)
                     if args.max_input_tokens is not None else {})

    def generate(prompt):
        batch = tokenizer(prompt, return_tensors="pt", **input_options)
        inputs = batch.input_ids[0].tolist()
        batch = batch.to(model.device)
        first = None

        # Observe the first completed decode step without streaming every ID to the CPU.
        def mark_first(input_ids, scores, **kwargs):
            nonlocal first
            if first is None:
                synchronize()
                first = time.perf_counter()
            return False

        criteria = StoppingCriteriaList([mark_first])
        synchronize()
        start = time.perf_counter()
        output = model.generate(
            **batch, do_sample=False, num_beams=1, num_return_sequences=1,
            max_new_tokens=args.max_new_tokens, stopping_criteria=criteria,
            return_dict_in_generate=False, use_cache=True, **limits,
        )
        synchronize()
        end = time.perf_counter()
        if (output.ndim != 2 or output.shape[0] != 1 or first is None
                or output.dtype != batch.input_ids.dtype or output.device != batch.input_ids.device):
            raise ValueError("invalid greedy output")
        ids = output[0].tolist()
        if ids[:len(inputs)] != inputs:
            raise ValueError("generation changed input prefix")
        return inputs, ids[len(inputs):], first - start, end - start

    with torch.inference_mode():
        generate(prompts[0])  # Exclude lazy initialization from all arms.
        synchronize()
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        rows, steady = measure_prompts(prompts, generate, early_stop_steady=args.early_stop_steady,
                                       min_steady_prompts=args.min_steady_prompts)
    inputs, outputs, first, elapsed = zip(*rows)
    tokens = sum(map(len, outputs))
    decode_steps = tokens - len(rows)
    decode_s = sum(total - ttft for _, ids, ttft, total in rows if len(ids) > 1)
    peaks = {device: torch.cuda.max_memory_allocated(device) / 2**20 for device in devices}
    return dict(
        tokens_per_s=tokens / sum(elapsed), token_ids=outputs, device=str(model.device),
        input_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        ttft_ms=1000 * sum(first) / len(rows),
        tpot_ms=1000 * decode_s / decode_steps if decode_steps else 0,
        peak_mem_mib=max(peaks.values()), peak_by_device_mib=peaks, placement=placement, dtype=str(model.dtype),
        transformers_file=str(Path(transformers.__file__).resolve()),
        **steady,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--early-stop-steady", action="store_true")
    parser.add_argument("--min-steady-prompts", type=int, default=4)
    parser.add_argument("--device-map", choices=("auto", "cuda:0"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.min_steady_prompts, args.num_prompts, args.max_new_tokens) < 1:
        parser.error("prompt and token counts must be positive")
    if args.max_input_tokens is not None and args.max_input_tokens < 1:
        parser.error("--max-input-tokens must be positive")
    if not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("--min-new-tokens must be between zero and --max-new-tokens")
    args.out.write_text(json.dumps(benchmark(args), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        if str(exc) == "cuda_unavailable":
            raise SystemExit(78) from None
        raise
