"""Measure one CUDA inference arm. Torch and Transformers stay in this process."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from ..grpo_loop.bench_driver import load_deterministic_prompts


def select_dtype(torch):
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # Older Torch lacks the emulation switch.
        native = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16


def benchmark(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

    prompts = load_deterministic_prompts(args.train_file, args.num_prompts)
    torch.manual_seed(0)
    dtype = select_dtype(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=dtype, device_map=args.device_map, local_files_only=True,
    ).eval()
    if model.device.type != "cuda" or model.dtype != dtype:
        raise ValueError("unexpected model placement or dtype")

    def generate(prompt):
        batch = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = batch.input_ids[0].tolist()
        batch = batch.to(model.device)
        first = None

        # Observe the first completed decode step without streaming every ID to the CPU.
        def mark_first(input_ids, scores, **kwargs):
            nonlocal first
            if first is None:
                torch.cuda.synchronize()
                first = time.perf_counter()
            return False

        criteria = StoppingCriteriaList([mark_first])
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.generate(
            **batch, do_sample=False, num_beams=1, num_return_sequences=1,
            max_new_tokens=args.max_new_tokens, stopping_criteria=criteria,
            return_dict_in_generate=False, use_cache=True,
        )
        torch.cuda.synchronize()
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
        torch.cuda.reset_peak_memory_stats()
        rows = [generate(prompt) for prompt in prompts]
    inputs, outputs, first, elapsed = zip(*rows)
    tokens = sum(map(len, outputs))
    decode_steps = tokens - len(rows)
    decode_s = sum(total - ttft for _, ids, ttft, total in rows if len(ids) > 1)
    return dict(
        tokens_per_s=tokens / sum(elapsed), token_ids=outputs,
        input_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        ttft_ms=1000 * sum(first) / len(rows),
        tpot_ms=1000 * decode_s / decode_steps if decode_steps else 0,
        peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20, dtype=str(model.dtype),
        transformers_file=str(Path(transformers.__file__).resolve()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--device-map", choices=("auto", "cuda:0"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(benchmark(args), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
