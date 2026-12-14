"""Standalone GRPO benchmark. Keep imports lightweight for synthetic CI runs."""

import argparse
import importlib
import inspect
import json
import os
import random
import time
from pathlib import Path


def load_deterministic_prompts(train_file: Path, count: int) -> list[str]:
    """Read the first usable prompts in file order, cycling short datasets."""
    prompts = []
    with train_file.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("prompt", "question", "problem"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    prompts.append(value)
                    break
            if len(prompts) >= count:
                break
    if not prompts:
        raise ValueError(f"No usable prompts in {train_file}")
    return [prompts[i % len(prompts)] for i in range(count)]


def metrics(losses, steps, tokens, seconds, memory, trl_file, world_size, device):
    return dict(tokens_per_s=tokens / seconds, step_time_ms=1000 * seconds / steps,
                peak_mem_mib=memory, final_loss=losses[-1], loss_curve=losses,
                steps_completed=steps, trl_file=trl_file, world_size=world_size,
                device=str(device))


def synthetic(args):
    rng = random.Random(args.seed)
    steps = args.max_steps
    tokens = steps * args.batch_size * args.num_generations * args.max_completion_length
    losses = [1 / (i + 1) + rng.random() * 0.01 for i in range(steps)]
    return metrics(losses, steps, tokens, steps * 0.05, 128.0, "", 1, "cpu")


def find_logprob():
    """Use TRL when it exposes a logits/indices kernel with a compatible API."""
    for module in ("chunked_logprob", "logprob_entropy", "chunked_divergence"):
        try:
            kernels = importlib.import_module(f"trl.kernels.{module}")
        except ImportError:
            continue
        for name in ("chunked_logprob", "logprob_entropy", "selective_log_softmax"):
            fn = getattr(kernels, name, None)
            if not callable(fn):
                continue
            try:
                signature = inspect.signature(fn)
                signature.bind(None, None)
            except (TypeError, ValueError):
                continue
            if len(signature.parameters) < 2:
                continue
            first, second = list(signature.parameters)[:2]
            if first == "logits" and second in ("labels", "targets", "index", "indices"):
                return fn
    return None


def kernel_bench(args):
    import torch
    import trl

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.bfloat16 if cuda else torch.float32
    hidden, vocab = (2560, 151936) if cuda else (64, 512)
    batch = args.batch_size * args.num_generations
    seq = args.max_completion_length
    torch.manual_seed(args.seed)
    logprob = find_logprob() if cuda else None
    print("Logprob kernel:", logprob if logprob is not None else "PyTorch fallback")
    head = torch.nn.Linear(hidden, vocab, bias=False, device=device, dtype=dtype)
    x = torch.randn(batch, seq, hidden, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(vocab, (batch, seq), device=device)

    def step():
        head.zero_grad(set_to_none=True)
        x.grad = None
        total = torch.zeros((), device=device)
        for start in range(0, seq, 32):
            logits = head(x[:, start:start + 32])
            ids = labels[:, start:start + 32].contiguous()
            if logprob is None:
                logps = logits.float().log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            else:
                result = logprob(logits, ids)
                logps = result[0] if isinstance(result, tuple) else result
            loss = -logps.float().sum() / labels.numel()
            loss.backward()
            total += loss.detach()
        return total

    step()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = [step() for _ in range(args.max_steps)]
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
    return metrics([v.item() for v in losses], len(losses), labels.numel() * len(losses),
                   elapsed, memory, trl.__file__, 1, device)


def format_reward(completions, **kwargs):
    scores = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        scores.append(min(len(text.strip()), 128) / 128 + float("\\boxed{" in text))
    return scores


def grpo_trainer(args):
    import torch
    import trl
    from datasets import Dataset

    world = int(os.environ.get("WORLD_SIZE", "1"))
    prompts = load_deterministic_prompts(
        Path(args.train_file), args.max_steps * args.batch_size * world
    )
    config = trl.GRPOConfig(
        output_dir=str(args.out.parent), bf16=True, fp16=False,
        model_init_kwargs={"torch_dtype": torch.bfloat16},
        max_steps=args.max_steps, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1, num_generations=args.num_generations,
        max_completion_length=args.max_completion_length, seed=args.seed,
        data_seed=args.seed, logging_steps=1, save_strategy="no", report_to="none",
    )
    trainer = trl.GRPOTrainer(
        model=args.model_dir, args=config, reward_funcs=format_reward,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
    )
    device = trainer.accelerator.device
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    trainer.accelerator.wait_for_everyone()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize(device)
    trainer.accelerator.wait_for_everyone()
    elapsed = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated(device) / 2**20
    if not trainer.is_world_process_zero():
        return None
    history = trainer.state.log_history
    losses = [float(row["loss"]) for row in history if "loss" in row]
    tokens = max((row.get("num_tokens", 0) for row in history), default=0)
    if not tokens:
        tokens = trainer.state.num_input_tokens_seen
    if not tokens:
        tokens = args.batch_size * world * sum(
            row.get("completions/mean_length", 0) for row in history if "loss" in row
        )
    if not tokens:
        raise RuntimeError("TRL did not report token counts or completion lengths")
    return metrics(losses or [float(result.training_loss)], trainer.state.global_step,
                   tokens, elapsed, memory, trl.__file__, world, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {"kernel-bench": kernel_bench, "grpo-trainer": grpo_trainer, "synthetic": synthetic}
    parser.add_argument("--mode", choices=tuple(modes), default="kernel-bench")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_steps, args.batch_size, args.num_generations, args.max_completion_length) < 1:
        parser.error("step, batch, generation and length arguments must be positive")
    if args.mode == "grpo-trainer" and not (args.model_dir and args.train_file):
        parser.error("grpo-trainer requires --model-dir and --train-file")
    result = modes[args.mode](args)
    if result is not None and int(os.environ.get("RANK", "0")) == 0:
        payload = {"schema": "grpo-bench/v1", "mode": args.mode, **result}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
