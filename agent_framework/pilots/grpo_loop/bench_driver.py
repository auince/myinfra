"""Standalone GRPO benchmark. Keep imports lightweight for synthetic CI runs."""

import argparse
import copy
import hashlib
import importlib
import importlib.util
import inspect
import re
import json
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields, is_dataclass
from functools import wraps
from pathlib import Path

if __package__:
    from .steady_state import steady_training
else:  # Standalone script and torchrun
    from steady_state import steady_training
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from agent_framework.env_snapshot import read_diagnostic
from agent_framework.pilots.eval_drivers.profiler import (
    StageTracer, capture_memory_breakdown, profile_torch_step, write_stage_trace,
)


DEFAULT_KERNEL_SHAPE = (2560, 151936)


def _finite_number(value):
    return value if type(value) is int or type(value) is float and math.isfinite(value) else None


def _step_row(step, logs, wall_s, peak_mib):
    return dict(step=_finite_number(step), loss=_finite_number(logs.get("loss")),
                grad_norm=_finite_number(logs.get("grad_norm")), reward=_finite_number(logs.get("reward")),
                step_wall_ms=_finite_number(1000 * wall_s) if wall_s is not None else None,
                peak_mem_mib=_finite_number(peak_mib))


def _peak_mib(torch, device):
    # Read the running high-water mark. Resetting it here would invalidate the memory judge.
    try:
        return torch.cuda.max_memory_allocated(device) / 2**20
    except Exception:
        return None


class _GrpoTrace(StageTracer):
    def __init__(self, args):
        super().__init__()
        self.steps = []
        self.set_meta("steps", self.steps)
        self.set_meta("dynamo_recompiles", dict(count=0, sample_guards=[]))
        for key in ("rollout_total", "generate", "weight_sync", "reward_scoring", "logprob",
                    "forward_backward", "optimizer_step", "unaccounted_host_overhead"):
            self.record(key + "_ms", 0.)
        out = getattr(args, "out", None)
        self.arm_dir = Path(out).parent if isinstance(out, (str, Path)) else None
        self.rank = os.environ.get("RANK", "0")
        self.current_stage = "setup"
        self.profile_ops = self.rank == "0" and self.arm_dir is not None and self.arm_dir.name == "baseline_profile"

    def publish(self, device):
        if self.arm_dir is None:
            return
        payload = self.to_dict()
        if payload["exception_stage"] is not None:
            # A peer may fail before rank zero reaches the next collective. Keep
            # its stage instead of overwriting it with a secondary transport error.
            previous = read_diagnostic(self.arm_dir / "stage_trace.json")
            if previous.get("exception_stage") and previous.get("exception_rank") != self.rank:
                return
            payload["exception_rank"] = self.rank
        elif self.rank != "0":
            return
        if "memory_breakdown_mib" not in payload:
            payload["memory_breakdown_mib"] = capture_memory_breakdown(device)
        write_stage_trace(self.arm_dir, payload)

    def profile_once(self, fn, device):
        """Run a real baseline microstep exactly once even if Kineto fails mid-profile."""
        self.profile_ops = False
        result = []
        errors = []

        def run():
            try:
                result.append(fn())
            except Exception as exc:
                errors.append(exc)
                raise

        self.set_meta("op_profile", profile_torch_step(run, device))
        if errors:
            raise errors[0]
        # Profiler setup can fail before the callback is entered.
        return result[0] if result else fn()

    def phases(self, timings, elapsed):
        # Rollout is nested in training_step. Its subphases (including logprobs)
        # may overlap and must not be subtracted again from total wall time.
        rollout = sum(timings["rollout"])
        train = sum(timings["train_step"])
        optim = sum(timings["optim"])
        self.record("rollout_total_ms", 1000 * rollout)
        self.record("generate_ms", 1000 * sum(timings["generate"] or timings["turn_totals"]))
        self.record("logprob_ms", 1000 * sum(timings["logps"]))
        self.record("forward_backward_ms", 1000 * max(0., train - rollout))
        self.record("optimizer_step_ms", 1000 * optim)
        self.record("unaccounted_host_overhead_ms", 1000 * max(0., elapsed - train - optim))


def _trace_arm(run):
    @wraps(run)
    def traced(args):
        trace = _GrpoTrace(args)
        try:
            return run(args, trace)
        except BaseException as exc:
            trace.set_exception(trace.current_stage, type(exc))
            raise
        finally:
            trace.publish("cpu" if getattr(args, "mode", None) == "synthetic" else None)

    return traced


class SteadyStateEarlyStopCallback:
    """Time complete optimizer steps, waiting for the per-step gradient log."""

    def __init__(self, min_steady_steps=4, *, clock=time.perf_counter, sync_stop=None):
        if min_steady_steps < 1:
            raise ValueError("min_steady_steps must be positive")
        self.min_steady_steps = min_steady_steps
        self.clock = clock
        self.sync_stop = sync_stop
        self.step_wall_times_s = []
        self.gradients = []
        self.early_stopped_steady = False
        self.early_stop = True
        self.phase_timings = {}
        self.updates = []
        self.trace_step = None
        self._start = None

    @property
    def steady_steps_observed(self):
        return max(0, len(self.step_wall_times_s) - 1)

    def on_step_begin(self, args, state, control, **kwargs):
        self._offsets = {key: len(values) for key, values in self.phase_timings.items()}
        self._start = self.clock()

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Ignore duplicate and end-of-training logs. global_step is one-based here.
        if self._start is None or state.global_step != len(self.step_wall_times_s) + 1:
            return control
        self.step_wall_times_s.append(self.clock() - self._start)
        self._start = None
        self.updates.append({k: sum(self.phase_timings[k][offset:]) for k, offset in self._offsets.items()})
        self.gradients.append((logs or {}).get("grad_norm"))
        if self.trace_step is not None:
            self.trace_step(state.global_step, logs or {}, self.step_wall_times_s[-1])
        if (not self.early_stop or state.global_step >= state.max_steps
                or self.steady_steps_observed < self.min_steady_steps):
            return control
        stop = steady_training(self.step_wall_times_s[1:], self.gradients[1:], self.min_steady_steps)
        if self.sync_stop is not None:
            stop = self.sync_stop(stop)
        if stop:
            self.early_stopped_steady = True
            control.should_training_stop = True
        return control


def _steady_callback(args, torch, device, world):
    # Keep Transformers out of lightweight imports, including kernel-only runs.
    try:
        from transformers import TrainerCallback
    except ImportError:  # Offline trainer fixtures
        TrainerCallback = object

    if isinstance(TrainerCallback, type):
        class Callback(SteadyStateEarlyStopCallback, TrainerCallback):
            pass
    else:  # A mocked Transformers module may supply a non-class attribute.
        Callback = SteadyStateEarlyStopCallback

    def sync_stop(stop):
        # Rank zero owns the receipt. Local wall clocks can disagree near the CV cutoff.
        flag = torch.tensor(int(stop), device=device)
        torch.distributed.broadcast(flag, src=0)
        return bool(flag.item())

    return Callback(args.min_steady_steps, sync_stop=sync_stop if world > 1 else None)


def _examples(train_file):
    """Keep the original row, including conversational prompts and reward columns."""
    with Path(train_file).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            for key in ("prompt", "question", "problem", "messages", "conversations", "instruction", "text"):
                value = row.get(key)
                text = value
                if isinstance(value, list):
                    text = "\n".join(
                        content for message in value
                        if isinstance(message, dict)
                        and isinstance(content := message.get("content") or message.get("value"), str)
                        and content.strip()
                    )
                if isinstance(text, str) and text.strip():
                    if key != "prompt":
                        row["prompt"] = value if key == "messages" else text
                    yield text, row
                    break


def load_training_columns(train_file, count):
    """Select complete training examples without deduplicating different labels."""
    rows = []
    for _, row in _examples(train_file):
        rows.append(row)
        if len(rows) == count:
            keys = dict.fromkeys(key for row in rows for key in row)
            return {key: [row.get(key) for row in rows] for key in keys}
    raise ValueError(f"expected {count} training examples, found {len(rows)}")


def load_deterministic_prompts(train_file: Path, count: int, allow_repeat: bool = False) -> list[str]:
    """Read unique inference prompts in file order."""
    if type(count) is not int or count <= 0:
        raise ValueError("expected a positive prompt count")
    prompts = []
    seen = set()
    for text, _ in _examples(train_file):
        if text.strip() not in seen:
            seen.add(text.strip())
            prompts.append(text)
        if len(prompts) == count:
            return prompts
    if not prompts or not allow_repeat:
        raise ValueError(f"expected {count} unique prompts, found {len(prompts)}")
    return [prompts[i % len(prompts)] for i in range(count)]


def metrics(losses, steps, tokens, seconds, memory, trl_file, world_size, device, kernel_used,
            grad_norm=None, *, steady_tokens_per_s=None, steady_step_time_ms=None, profile=None):
    payload = dict(tokens_per_s=tokens / seconds, step_time_ms=1000 * seconds / steps,
                   peak_mem_mib=memory, final_loss=losses[-1], loss_curve=losses,
                   steps_completed=steps, trl_file=trl_file, world_size=world_size,
                   device=str(device), kernel_used=kernel_used, grad_norm=grad_norm)
    if steady_tokens_per_s is not None:
        payload["steady_tokens_per_s"] = steady_tokens_per_s
    if steady_step_time_ms is not None:
        payload["steady_step_time_ms"] = steady_step_time_ms
    if profile is not None:
        payload["profile"] = profile
    return payload


@_trace_arm
def synthetic(args, trace):
    rng = random.Random(args.seed)
    steps = args.max_steps
    tokens = steps * args.batch_size * args.num_generations * args.max_completion_length
    losses = [1 / (i + 1) + rng.random() * 0.01 for i in range(steps)]
    trace.steps.extend(_step_row(i, dict(loss=loss, grad_norm=1.), .05, 128.) for i, loss in enumerate(losses, 1))
    return metrics(losses, steps, tokens, steps * 0.05, 128.0, "", 1, "cpu", "synthetic",
                   grad_norm=1.0)


def select_kernels(kernel, cuda):
    chunked = selective = None
    if kernel in ("auto", "chunked_logprob", "both"):
        try:
            from trl.kernels.chunked_logprob import ChunkedLogProbFunction
        except ImportError:
            if kernel != "auto":
                raise
        else:
            chunked = ChunkedLogProbFunction.apply

    if kernel in ("logprob_entropy", "both") or (kernel == "auto" and cuda and chunked is None):
        try:
            from trl.kernels.logprob_entropy import selective_log_softmax_and_entropy
        except ImportError:
            if kernel == "logprob_entropy" or (kernel == "both" and cuda):
                raise
        else:
            selective = selective_log_softmax_and_entropy

    if kernel == "both":
        used = "both" if selective is not None else "ChunkedLogProbFunction+torch_fallback"
    elif chunked is not None:
        used = "ChunkedLogProbFunction"
    elif selective is not None:
        used = "selective_log_softmax_and_entropy"
    else:
        used = "torch_fallback"
    return chunked, selective, used


@_trace_arm
def kernel_bench(args, trace):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("cuda_unavailable")
    import trl

    device = "cuda"
    dtype = _dtype(torch, args.dtype, _auto_precision(torch))
    hidden, vocab = args.hidden_size, args.vocab_size
    batch = args.batch_size * args.num_generations
    seq = args.max_completion_length
    torch.manual_seed(args.seed)
    chunked, selective, kernel_used = select_kernels(args.kernel, True)
    chunk_size = 4096
    print("Logprob kernel:", kernel_used)
    head = torch.nn.Linear(hidden, vocab, bias=False, device=device, dtype=dtype)
    x = torch.randn(batch, seq, hidden, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(vocab, (batch, seq), device=device)
    if not str(x.device).startswith("cuda"):
        raise ValueError("cuda_unavailable")
    calls = {}

    def step():
        head.zero_grad(set_to_none=True)
        x.grad = None
        total = torch.zeros((), device=device)
        if chunked is not None:
            logps, *_ = chunked(
                x.reshape(-1, hidden), head.weight, None, labels.reshape(-1), 1.0, chunk_size
            )
            calls["chunked_logprob"] = calls.get("chunked_logprob", 0) + 1
            loss = -logps.float().mean()
            loss.backward()
            total += loss.detach()
            if args.kernel != "both":
                return total

        for start in range(0, seq, 32):
            logits = head(x[:, start:start + 32])
            ids = labels[:, start:start + 32].contiguous()
            if selective is None:
                logps = logits.float().log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            else:
                logps, _ = selective(logits, ids, 1.0)
                calls["logprob_entropy"] = calls.get("logprob_entropy", 0) + 1
            loss = -logps.float().sum() / labels.numel()
            loss.backward()
            total += loss.detach()
        return total

    with trace.stage("kernel_warmup_ms"):
        step()
    calls.clear()  # Exclude warmup from execution evidence.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trace.current_stage = "forward_backward"
    start = time.perf_counter()
    losses = []
    for index in range(args.max_steps):
        # Host launch intervals only. Keep the single synchronization after all steps.
        t0 = time.perf_counter()
        losses.append(step())
        wall = time.perf_counter() - t0
        trace.steps.append(_step_row(index + 1, {}, wall, _peak_mib(torch, device)))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    trace.record("forward_backward_ms", elapsed * 1000)
    trace.current_stage = "kernel_evidence"
    memory = torch.cuda.max_memory_allocated() / 2**20
    trace.set_meta("memory_breakdown_mib", capture_memory_breakdown(device))
    # Audit the final backward pass outside the timing and peak memory measurements.
    grads = [g for g in (x.grad, head.weight.grad) if g is not None]
    grad_norm = sum(g.detach().float().pow(2).sum().item() for g in grads) ** 0.5
    payload = metrics([v.item() for v in losses], len(losses), labels.numel() * len(losses),
                      elapsed, memory, trl.__file__, 1, device, kernel_used, grad_norm=grad_norm)
    for row, loss in zip(trace.steps, payload["loss_curve"]):
        row["loss"] = _finite_number(loss)
    trace.steps[-1]["grad_norm"] = _finite_number(grad_norm)
    trace.set_meta("step_wall_basis", "host_launch")
    # Bind the measured entry points to the actual imported module, not the
    # package __init__ alone. A missing source is not valid execution evidence.
    evidence = {}
    for name, count in calls.items():
        source = getattr(sys.modules.get("trl.kernels." + name), "__file__", None)
        if source:
            path = Path(source).resolve()
            evidence[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  calls=count)
    payload.update(dtype=str(dtype), shape=[batch, seq, hidden, vocab], kernel_calls=evidence)
    if trace.profile_ops:
        trace.set_meta("op_profile", profile_torch_step(step, device))
    return payload


def _auto_precision(torch):
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except (TypeError, AttributeError):
        capability = getattr(torch.cuda, "get_device_capability", None)
        native = capability()[0] >= 8 if capability else not hasattr(torch, "float16")
    return "bf16" if native else "fp16"


def _dtype(torch, requested, default):
    name = default if requested == "auto" else requested
    return getattr(torch, {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[name])


_TARGETS = ("answer", "solution", "ground_truth")


def _answer(value):
    if isinstance(value, list):
        value = value[-1]["content"]
    text = str(value).strip()
    # Support exact answers, GSM8K final answers and a final LaTeX box.
    text = text.rsplit("####", 1)[-1].strip()
    match = re.search(r"\\boxed\{(.*)\}\s*$", text, re.DOTALL)
    return match[1].strip() if match else text


def ground_truth_reward(completions, **columns):
    scores = []
    for i, completion in enumerate(completions):
        target = next((columns[k][i] for k in _TARGETS
                       if k in columns and columns[k][i] is not None), None)
        if target is None or not _answer(target):
            raise ValueError("missing ground truth")
        scores.append(float(_answer(completion) == _answer(target)))
    return scores


def ground_truth_shaped(completions, **columns):
    truth = ground_truth_reward(completions, **columns)
    return [t + 0.05 * f for t, f in zip(truth, format_reward(completions))]


def resolve_reward(name, columns):
    if name == "auto":
        name = "ground_truth" if any(k in columns for k in _TARGETS) else "format"
    if name in ("ground_truth", "ground_truth_reward"):
        return ground_truth_reward
    if name == "ground_truth_shaped":
        return ground_truth_shaped
    if name in ("format", "format_reward"):
        return format_reward
    module, sep, symbol = name.partition(":")
    if not sep or not symbol.isidentifier():
        raise ValueError("expected auto, ground_truth, ground_truth_shaped, format or module:function")
    fn = getattr(importlib.import_module(module), symbol)
    if not callable(fn):
        raise ValueError("reward must be callable")
    return fn


def format_reward(completions, **kwargs):
    scores = []
    for completion in completions:
        text = completion if isinstance(completion, str) else completion[-1]["content"]
        words = text.split()
        diversity = len(set(words)) / max(len(words), 1)
        scores.append(min(len(text.strip()), 128) / 128 + 0.25 * diversity + float("\\boxed{" in text))
    return scores


def _count_embed_hooks(model) -> int | None:
    try:
        unwrapped = getattr(model, "module", model)
        base = getattr(unwrapped, "model", unwrapped)
        embed = getattr(base, "embed_tokens", None)
        hooks = getattr(embed, "_forward_hooks", None)
        return len(hooks) if hooks is not None else None
    except Exception:
        return None


@contextmanager
def _observe_generation_inputs(trainer, records):
    """Observe prepared forward kwargs during this rollout without retaining tensors.

    A cache object may be empty. Its presence does not prove cache reuse.
    Engines without this optional interface still run, with explicit availability.
    """
    model = getattr(trainer, "model", None)
    model = getattr(model, "module", model)
    step = getattr(getattr(trainer, "state", None), "global_step", None)
    row = dict(update=step + 1 if type(step) is int else None, status="unavailable",
               calls=0, cache_enabled=0, cache_disabled=0, cache_unspecified=0, past_supplied=0)
    records.append(row)
    name = "prepare_inputs_for_generation"
    prepare = getattr(model, name, None)
    if not callable(prepare) or not hasattr(model, "__dict__"):
        yield
        return

    def config_cache():
        value = getattr(getattr(model, "config", None), "use_cache", None)
        return value if type(value) is bool else None

    @wraps(prepare)
    def observed(*args, **kwargs):
        inputs = prepare(*args, **kwargs)
        row["calls"] += 1
        row["status"] = "observed"
        values = inputs if isinstance(inputs, Mapping) else {}
        flag = values.get("use_cache")
        row["cache_enabled" if flag is True else "cache_disabled" if flag is False else "cache_unspecified"] += 1
        row["past_supplied"] += int(values.get("past_key_values") is not None)
        return inputs

    absent = object()
    prior = vars(model).get(name, absent)
    try:
        setattr(model, name, observed)
    except (AttributeError, TypeError):
        yield
        return
    row.update(status="unobserved", config_before=config_cache())
    try:
        yield
    finally:
        if vars(model).get(name) is observed:
            if prior is absent:
                delattr(model, name)
            else:
                setattr(model, name, prior)
        row["config_after"] = config_cache()


def _build_grpo_profile(timings, history, optimizer_cls, embed_hooks, updates=()):
    # A single update can have many microsteps and any number of rollouts.
    # Aggregate phase events within the corresponding optimizer update only.
    phase_counts = {key: len(values) for key, values in timings.items()}
    if updates:
        timings = {key: [row[key] for row in updates] if values else [] for key, values in timings.items()}
    rollout = timings["rollout"]
    train_step = timings["train_step"]
    optim = timings["optim"]
    logps = timings["logps"]
    n = min(len(rollout), len(train_step))
    fwd_bwd = [max(0.0, train_step[i] - rollout[i]) for i in range(n)]
    n_all = min(n, len(optim)) if optim else n
    step_totals = [
        rollout[i] + fwd_bwd[i] + (optim[i] if i < len(optim) else 0.0)
        for i in range(n_all)
    ]
    sl = slice(1, None) if n_all >= 2 else slice(0, None)
    steady_roll = rollout[sl] if rollout[sl] else rollout
    steady_fb = fwd_bwd[sl] if fwd_bwd[sl] else fwd_bwd
    steady_opt = optim[sl] if optim and optim[sl] else optim
    steady_tot = step_totals[sl] if step_totals[sl] else step_totals

    def _avg(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    avg_r = _avg(steady_roll)
    avg_fb = _avg(steady_fb)
    avg_o = _avg(steady_opt)
    avg_tot = max(_avg(steady_tot), 1e-9)
    rewards = [float(r["reward"]) for r in history if isinstance(r.get("reward"), (int, float))]
    entropies = [float(r["entropy"]) for r in history if isinstance(r.get("entropy"), (int, float))]
    comp_lens = [
        float(r["completions/mean_length"])
        for r in history
        if isinstance(r.get("completions/mean_length"), (int, float))
    ]
    profile = {
        "rollout_s": [round(x, 3) for x in rollout],
        "fwd_bwd_s": [round(x, 3) for x in fwd_bwd],
        "logps_fwd_s": [round(x, 3) for x in logps],
        "optim_s": [round(x, 3) for x in optim],
        "steady_rollout_s": avg_r,
        "steady_fwd_bwd_s": avg_fb,
        "steady_optim_s": avg_o,
        "steady_train_s": round(avg_fb + avg_o, 4),
        "steady_step_s": round(avg_tot, 4),
        "step0_s": round(step_totals[0], 3) if step_totals else 0.0,
        "rollout_pct": round(100.0 * avg_r / avg_tot, 1),
        "fwd_bwd_pct": round(100.0 * avg_fb / avg_tot, 1),
        "optim_pct": round(100.0 * avg_o / avg_tot, 1),
        "optimizer_cls": optimizer_cls,
        "phase_calls": phase_counts,
        "phase_basis": "update" if updates else "event",
        "embed_hooks_per_step": embed_hooks,
        "reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "entropy_mean": round(sum(entropies) / len(entropies), 4) if entropies else None,
        "mean_completion_len": round(sum(comp_lens) / len(comp_lens), 2) if comp_lens else None,
    }
    generation = timings.get("generate") or timings.get("turn_totals")
    if generation:
        avg_generate = _avg(generation[sl] or generation)
        profile["steady_generate_s"] = avg_generate
        profile["steady_post_rollout_s"] = max(0.0, avg_r - avg_generate)
    return profile


def _add_hot_path_hint(profile):
    rollout_pct = profile.get("rollout_pct")
    if (profile.get("distributed_config", {}).get("use_vllm") is True
            and rollout_pct is not None and rollout_pct > 50):
        profile["hot_path_hint"] = {
            "dominant_phase": "rollout",
            "dominant_pct": rollout_pct,
            "suggested_files": ["trl/generation/vllm_generation.py"],
        }


@_trace_arm
def grpo_trainer(args, trace):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("cuda_unavailable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix="grpo-") as output_dir:
        return _train_grpo(args, output_dir, trace=trace)


def _prompt_count(prompts):
    try:
        return len(prompts)
    except (TypeError, AttributeError):
        return None


def _sample_with_logprobs(logits, generator, temperature, top_p, top_k):
    import torch

    if temperature <= 0:
        ids = logits.argmax(dim=-1)
        return ids, torch.zeros_like(ids, dtype=torch.float32)

    scores = logits.float() / temperature
    if 0 < top_k < scores.size(-1) or top_p < 1:
        # Stable ties favor the lower token ID. Restore vocabulary order before
        # drawing so the RNG stream always indexes the same token IDs.
        ordered, indices = scores.sort(dim=-1, descending=True, stable=True)
        if top_k > 0:
            ordered, indices = ordered[..., :top_k], indices[..., :top_k]
        if top_p < 1:
            cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
            # Retain the first token that reaches the nucleus threshold.
            ordered[..., 1:].masked_fill_(cumulative[..., :-1] >= top_p, -torch.inf)
        scores = torch.full_like(scores, -torch.inf).scatter_(-1, indices, ordered)
    probs = scores.softmax(dim=-1)
    rows = probs.reshape(-1, probs.size(-1))
    sampled = torch.multinomial(rows, 1, generator=generator)
    logprobs = rows.gather(1, sampled).log()
    return sampled.reshape(scores.shape[:-1]), logprobs.reshape(scores.shape[:-1])


def deterministic_sample_from_logits(logits, generator, temperature=1.0, top_p=1.0, top_k=0):
    """Draw one token per row using only the supplied generator."""
    return _sample_with_logprobs(logits, generator, temperature, top_p, top_k)[0]


def _make_logits_rollout(trainer, logits_fn, args):
    """Bridge a logits-only engine to TRL's rollout_func(prompts, trainer)."""
    import torch

    if not callable(logits_fn):
        raise ValueError("build_rollout_logits_fn must return a callable or None")
    if not hasattr(trainer, "rollout_func") or not callable(getattr(trainer, "_tokenize_prompts", None)):
        raise ValueError("installed GRPOTrainer does not support external text rollouts")
    generator = torch.Generator(device=trainer.accelerator.device)
    generator.manual_seed(args.seed + trainer.accelerator.process_index)
    temperature, top_p, top_k = trainer.temperature, trainer.top_p, trainer.top_k
    limit = args.max_completion_length
    eos = frozenset(trainer.eos_token_ids)
    vocab = getattr(trainer.model.config, "vocab_size", None)

    @torch.no_grad()
    def rollout(prompts, trainer):
        # TRL's sampler already repeats prompts for each generation.
        prompt_ids, images, fields = trainer._tokenize_prompts(prompts)
        if images is not None or fields or len(prompt_ids) != len(prompts):
            raise ValueError("external GRPO rollouts require one text input per prompt")
        frozen = _frozen_workload(trainer, trainer.args)
        completions = [[] for _ in prompts]
        logprobs = [[] for _ in prompts]
        active = list(range(len(prompts)))
        for _ in range(limit):
            prefixes = tuple(tuple(prompt_ids[i]) + tuple(completions[i]) for i in active)
            logits = logits_fn(prefixes)
            if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                    or logits.ndim != 2 or logits.size(0) != len(active) or logits.size(1) == 0
                    or (vocab is not None and logits.size(1) != vocab) or logits.device != generator.device):
                raise ValueError("expected floating rollout logits [active, vocab] on the trainer device")
            ids, logps = _sample_with_logprobs(logits, generator, temperature, top_p, top_k)
            for i, token, logp in zip(active, ids.tolist(), logps.tolist(), strict=True):
                completions[i].append(token)
                logprobs[i].append(logp)
            active = [i for i in active if completions[i][-1] not in eos]
            if not active:
                break
        if _frozen_workload(trainer, trainer.args) != frozen:
            raise ValueError("rollout logits function changed the frozen GRPO workload")
        return dict(prompt_ids=prompt_ids, completion_ids=completions, logprobs=logprobs)

    return rollout


def _clone_with_seed(value, seed):
    try:
        clone = copy.copy(value)
        setattr(clone, "seed", seed)
    except (AttributeError, TypeError, ValueError, copy.Error):
        return value
    return clone


def _wrap_vllm_generate(trainer, seed):
    """Seed each vLLM request while preserving explicit caller seeds."""
    engine = (getattr(getattr(trainer, "vllm_generation", None), "llm", None)
              or getattr(trainer, "llm", None))
    original = getattr(engine, "generate", None)
    if not callable(original):
        return None
    call_idx = 0

    @wraps(original)
    def generate(*args, **kwargs):
        nonlocal call_idx
        request_idx = call_idx
        call_idx += 1
        prompts = kwargs.get("prompts", args[0] if args else ())
        prompt_count = _prompt_count(prompts)
        if "sampling_params" in kwargs:
            sampling_params = kwargs["sampling_params"]
            params_location = "kwargs"
        elif len(args) > 1:
            sampling_params = args[1]
            params_location = "args"
        else:
            return original(*args, **kwargs)
        if prompt_count is None:
            return original(*args, **kwargs)
        try:
            rank = int(os.environ.get("RANK", "0") or 0)
        except (TypeError, ValueError):
            rank = 0

        def request_seed(index):
            return (seed * 1_000_003 + rank * 100_003 + request_idx * 1_009 + index) & 0x7fffffff

        is_sequence = isinstance(sampling_params, Sequence) and not isinstance(
            sampling_params, (str, bytes, bytearray))
        if is_sequence:
            try:
                params = list(sampling_params)
            except (TypeError, ValueError):
                params = None
            if params is not None and any(getattr(item, "seed", None) is None for item in params):
                params = [
                    _clone_with_seed(item, request_seed(index))
                    if getattr(item, "seed", None) is None else item
                    for index, item in enumerate(params)
                ]
                if params_location == "kwargs":
                    kwargs["sampling_params"] = params
                else:
                    args = (*args[:1], params, *args[2:])
        elif getattr(sampling_params, "seed", None) is None:
            params = [_clone_with_seed(sampling_params, request_seed(index))
                      for index in range(prompt_count)]
            if params_location == "kwargs":
                kwargs["sampling_params"] = params
            else:
                args = (*args[:1], params, *args[2:])
        return original(*args, **kwargs)

    try:
        setattr(engine, "generate", generate)
    except (AttributeError, TypeError):
        return None

    def restore():
        try:
            setattr(engine, "generate", original)
        except (AttributeError, TypeError):
            pass

    return restore


def _load_pipeline(path: Path | None = None):
    if path is None and __package__:
        from agent_framework.pilots.eval_pipelines import grpo_pipeline
        return grpo_pipeline
    # Direct execution of the standalone script may lack the framework on sys.path.
    path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "eval_pipelines/grpo_pipeline.py"
    if not path.is_file() or path.resolve() != path.absolute():
        raise ValueError("invalid GRPO pipeline")
    spec = importlib.util.spec_from_file_location("_pipeline.grpo_pipeline", path)
    if spec is None or spec.loader is None:
        raise ValueError("invalid GRPO pipeline")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _apply_runtime_options(torch, options):
    flags = {"allow_tf32", "cudnn_benchmark", "deterministic"}
    if (type(options) is not dict or options.keys() - flags - {"sdpa_backends"}
            or any(type(options[k]) is not bool for k in options.keys() & flags)):
        raise ValueError("invalid GRPO runtime_options")
    sdpa = options.get("sdpa_backends")
    kernels = ("flash", "mem_efficient", "math")
    if "sdpa_backends" in options and (type(sdpa) not in (list, tuple) or not sdpa
                                       or any(type(k) is not str or k not in kernels for k in sdpa)):
        raise ValueError("invalid sdpa_backends")
    deterministic = options.get("deterministic", True)
    use_det = getattr(torch, "use_deterministic_algorithms", None)
    if callable(use_det):
        use_det(deterministic)
    backends = getattr(torch, "backends", None)
    cudnn = getattr(backends, "cudnn", None)
    if cudnn is not None:
        cudnn.deterministic = deterministic
        cudnn.benchmark = options.get("cudnn_benchmark", False)
        cudnn.allow_tf32 = options.get("allow_tf32", False)
    cuda = getattr(backends, "cuda", None)
    matmul = getattr(cuda, "matmul", None)
    if matmul is not None:
        matmul.allow_tf32 = options.get("allow_tf32", False)
    if sdpa:
        for key in kernels:
            getattr(cuda, f"enable_{key}_sdp")(key in sdpa)
        if hasattr(cuda, "enable_cudnn_sdp"):
            cuda.enable_cudnn_sdp(False)
    return deterministic and callable(use_det)


_GRPO_OVERRIDES = {
    "gradient_checkpointing", "gradient_checkpointing_kwargs", "optim", "optim_args",
    "torch_compile", "torch_compile_backend", "torch_compile_mode", "dataloader_num_workers",
    "dataloader_pin_memory", "dataloader_prefetch_factor", "ddp_find_unused_parameters",
    "ddp_bucket_cap_mb", "tf32", "generation_kwargs", "use_vllm", "vllm_mode",
    "vllm_gpu_memory_utilization", "vllm_max_model_length", "vllm_enable_sleep_mode",
}
# Positively select execution options so new sampling or length controls stay frozen.
_GENERATION_PERF_KEYS = {
    "use_cache", "cache_implementation", "cache_config", "return_legacy_cache",
    "compile_config", "disable_compile", "prefill_chunk_size", "synced_gpus", "low_memory",
}


def _validate_vllm_options(options):
    """Keep candidate overrides within the same limits as the workload spec."""
    utilization = options.get("vllm_gpu_memory_utilization", 0.3)
    length = options.get("vllm_max_model_length")
    if (type(options.get("use_vllm", False)) is not bool
            or type(options.get("vllm_enable_sleep_mode", False)) is not bool
            or options.get("vllm_mode", "colocate") not in ("colocate", "server")
            or type(utilization) not in (int, float) or not math.isfinite(utilization)
            or not 0.05 <= utilization <= 0.9
            or (length is not None and (type(length) is not int or length < 128))):
        raise ValueError("invalid vLLM options")


def _validate_grpo_config_overrides(overrides):
    if type(overrides) is not dict:
        raise ValueError("grpo_config_overrides must return a dict")
    unknown = overrides.keys() - _GRPO_OVERRIDES
    if unknown:
        raise ValueError(f"frozen or unknown GRPOConfig fields: {unknown}")
    generation = overrides.get("generation_kwargs", {})
    if type(generation) is not dict or generation.keys() - _GENERATION_PERF_KEYS:
        raise ValueError("generation_kwargs must contain only cache or execution options")
    _validate_vllm_options(overrides)
    if "optim" in overrides and (type(overrides["optim"]) is not str or not overrides["optim"].strip()):
        raise ValueError("optim must be a non-empty string")
    return overrides


def _config_options(config_cls, args, overrides):
    """Keep optional flags compatible across TRL releases."""
    options = dict(gradient_checkpointing=True, optim=args.optim)
    if not overrides and getattr(args, "use_vllm", False) is not True:
        return options
    supported = ({item.name for item in fields(config_cls) if item.init} if is_dataclass(config_cls)
                 else inspect.signature(config_cls.__init__).parameters)
    if overrides.get("use_vllm", getattr(args, "use_vllm", False)) is True:
        if "use_vllm" not in supported:
            raise ValueError("installed trl.GRPOConfig does not support use_vllm")
        options["use_vllm"] = True
        for key in ("vllm_mode", "vllm_gpu_memory_utilization", "vllm_max_model_length"):
            if key in supported and getattr(args, key, None) is not None:
                options[key] = getattr(args, key)
    options.update((k, v) for k, v in overrides.items() if k in supported or k in options)
    return options


def _frozen_workload(trainer, config):
    """Freeze normalized arguments, including defaults and TRL's cached copies."""
    def snapshot(value):
        if isinstance(value, Mapping):
            return {k: snapshot(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value), tuple(map(snapshot, value))
        if isinstance(value, (bool, int, float, str, type(None))):
            return type(value), value
        # Don't duplicate opaque objects such as datasets, tensors or dtypes.
        return id(value)

    def public_fields(obj):
        if isinstance(obj, Mapping):
            return obj
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}

    args = public_fields(getattr(trainer, "args", config))
    if args.get("generation_kwargs") is not None and not isinstance(args["generation_kwargs"], Mapping):
        raise ValueError("invalid generation_kwargs")
    fields = vars(trainer)
    generation = fields.get("generation_config")
    # GRPOTrainer consumes several fields directly instead of consulting args.
    keys = set(args) | {
        "train_dataset", "reward_funcs", "generation_kwargs", "eos_token_ids", "rollout_func",
        "temperature", "top_p", "top_k", "max_completion_length",
    }
    cached = {k: fields[k] for k in keys if k in fields}
    return snapshot((args, cached, public_fields(generation) if generation is not None else None))


def _prepare_grpo_trainer(trainer, config, pipeline, args):
    candidate = vars(args).get("pipeline")
    if candidate:
        frozen = _frozen_workload(trainer, config)
    pipeline.prepare_trainer(trainer, copy.copy(args))
    if not candidate:
        return
    if _frozen_workload(trainer, config) != frozen:
        raise ValueError("prepare_trainer changed the frozen GRPO workload")

    # Older candidate overlays can omit the hook. Baseline arms never call it.
    builder = vars(pipeline).get("build_rollout_logits_fn")
    if builder is None:
        return
    if not callable(builder):
        raise ValueError("build_rollout_logits_fn must be callable")
    logits_fn = builder(trainer, copy.copy(args))
    if _frozen_workload(trainer, config) != frozen:
        raise ValueError("build_rollout_logits_fn changed the frozen GRPO workload")
    if logits_fn is not None:
        trainer.rollout_func = _make_logits_rollout(trainer, logits_fn, args)


def _train_with_optimizer(trainer, args, effective_optim=None):
    # TRL 1.21's implicit FastAdafactor uses nondeterministic floating-point atomics.
    # Pin Transformers' selection on this trainer, keeping its parameter groups.
    select = getattr(trainer, "get_optimizer_cls_and_kwargs", None)
    if ((effective_optim or args.optim) == "adafactor"
            and getattr(trainer, "optimizer", None) is None and callable(select)
            and getattr(trainer, "optimizer_cls_and_kwargs", ()) is None):
        trainer.optimizer_cls_and_kwargs = select(trainer.args, trainer.model)
        try:
            return trainer.train()
        finally:
            trainer.optimizer_cls_and_kwargs = None
    return trainer.train()


def _timed_call(fn, trace, key):
    @wraps(fn)
    def timed(*args, **kwargs):
        with trace.stage(key):
            return fn(*args, **kwargs)
    return timed


def _observe_method(stack, obj, name, trace, key):
    """Observe optional TRL hooks without changing CUDA synchronization."""
    original = getattr(obj, name, None)
    if not callable(original) or not hasattr(obj, "__dict__"):
        return False
    prior = vars(obj).get(name)
    try:
        setattr(obj, name, _timed_call(original, trace, key))
    except (AttributeError, TypeError):
        return False
    if prior is None:
        stack.callback(delattr, obj, name)
    else:
        stack.callback(setattr, obj, name, prior)
    return True


def _train_grpo(args, output_dir, *, trace=None):
    import torch
    import trl
    from datasets import Dataset

    trace = trace or _GrpoTrace(args)
    seed = getattr(args, "seed", 0)
    if type(seed) is not int:
        seed = 0
    random.seed(seed)
    manual_seed = getattr(torch, "manual_seed", None)
    if callable(manual_seed):
        manual_seed(seed)
    if torch.cuda.is_available() is True:
        manual_seed_all = getattr(torch.cuda, "manual_seed_all", None)
        if callable(manual_seed_all):
            manual_seed_all(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)

    pipeline_path = vars(args).get("pipeline")
    trace.current_stage = "runtime_options"
    pipeline = _load_pipeline(pipeline_path)
    # The hooks can inspect the invocation without rewriting its fixed inputs.
    runtime = pipeline.runtime_options(copy.copy(args))
    deterministic = _apply_runtime_options(torch, runtime)
    runtime = copy.deepcopy(runtime)  # Later hooks must not change the recorded options.
    overrides = _validate_grpo_config_overrides(pipeline.grpo_config_overrides(copy.copy(args)))

    world = int(os.environ.get("WORLD_SIZE", "1"))
    trace.current_stage = "training_data"
    columns = load_training_columns(
        Path(args.train_file), args.max_steps * args.batch_size * world * args.gradient_accumulation_steps
    )
    input_sha256 = hashlib.sha256(json.dumps(columns, sort_keys=True).encode()).hexdigest()
    dtype = _auto_precision(torch) if args.dtype == "auto" else args.dtype
    config_options = _config_options(trl.GRPOConfig, args, overrides)
    effective_use_vllm = config_options.get("use_vllm", False)
    effective_optim = config_options["optim"]
    workload = dict(
        output_dir=output_dir, bf16=dtype == "bf16", fp16=dtype == "fp16",
        model_init_kwargs={"dtype": _dtype(torch, dtype, "bf16")},
        beta=args.beta, remove_unused_columns=False,
        max_steps=args.max_steps, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, num_generations=args.num_generations,
        max_completion_length=args.max_completion_length, seed=args.seed,
        data_seed=args.seed, logging_steps=1, save_strategy="no", report_to="none",
    )
    config = trl.GRPOConfig(**workload, **config_options)

    timings = {"rollout": [], "generate": [], "generate_single_turn": [], "turn_totals": [],
               "logps": [], "train_step": [], "optim": []}
    generation_inputs = []
    embed_hooks: list[int] = []
    cls = trl.GRPOTrainer
    can_wrap = (
        callable(getattr(cls, "_generate_and_score_completions", None))
        and callable(getattr(cls, "training_step", None))
        and not hasattr(cls, "assert_called")  # skip on unittest MagicMock
    )
    saved_methods = {}
    if can_wrap:
        def _sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        for attr, key in (
            ("_generate_and_score_completions", "rollout"),
            ("_generate", "generate"),
            ("_generate_single_turn", "generate_single_turn"),
            ("_get_per_token_logps_and_entropies", "logps"),
            ("training_step", "train_step"),
        ):
            orig = getattr(cls, attr, None)
            if callable(orig):
                saved_methods[attr] = orig

                def _make_wrap(fn, bucket, record_hooks=False):
                    @wraps(fn)
                    def _wrapped(self, *a, **kw):
                        _sync()
                        turns = timings["generate_single_turn"]
                        first_turn = len(turns)
                        t0 = time.perf_counter()
                        try:
                            with (_observe_generation_inputs(self, generation_inputs) if record_hooks else nullcontext()):
                                if bucket == "train_step" and trace.profile_ops:
                                    res = trace.profile_once(lambda: fn(self, *a, **kw), self.accelerator.device)
                                else:
                                    res = fn(self, *a, **kw)
                            _sync()
                        except BaseException as exc:
                            trace.set_exception(bucket, type(exc))
                            raise
                        finally:
                            timings[bucket].append(time.perf_counter() - t0)
                        if record_hooks:
                            if len(turns) > first_turn:
                                timings["turn_totals"].append(sum(turns[first_turn:]))
                            hc = _count_embed_hooks(getattr(self, "model", None))
                            if hc is not None:
                                embed_hooks.append(hc)
                        return res
                    return _wrapped

                setattr(cls, attr, _make_wrap(orig, key, record_hooks=(key == "rollout")))

        orig_create_opt = getattr(cls, "create_optimizer", None)
        if callable(orig_create_opt):
            saved_methods["create_optimizer"] = orig_create_opt

            def _wrapped_create_opt(self, *a, **kw):
                opt = orig_create_opt(self, *a, **kw)
                if opt is not None and not getattr(opt, "_myinfra_timed", False):
                    orig_step = opt.step

                    def _timed_step(*oa, **okw):
                        _sync()
                        t0 = time.perf_counter()
                        try:
                            out = orig_step(*oa, **okw)
                            _sync()
                            return out
                        except BaseException as exc:
                            trace.set_exception("optimizer_step", type(exc))
                            raise
                        finally:
                            timings["optim"].append(time.perf_counter() - t0)

                    opt.step = _timed_step
                    opt._myinfra_timed = True
                return opt

            setattr(cls, "create_optimizer", _wrapped_create_opt)

    restore_vllm_generate = None
    hooks = ExitStack()
    elapsed = 0.
    try:
        trace.current_stage = "trainer_init"
        reward = resolve_reward(args.reward_fn, columns)
        # Older TRL versions invoke the reward function directly.
        if not callable(getattr(cls, "_calculate_rewards", None)) and inspect.isfunction(reward):
            reward = _timed_call(reward, trace, "reward_scoring_ms")
        trainer = trl.GRPOTrainer(
            model=args.model_dir, args=config, reward_funcs=reward,
            train_dataset=Dataset.from_dict(columns),
        )
        trace.current_stage = "prepare_trainer"
        _prepare_grpo_trainer(trainer, config, pipeline, args)
        _observe_method(hooks, trainer, "_calculate_rewards", trace, "reward_scoring_ms")
        if effective_use_vllm:
            restore_vllm_generate = _wrap_vllm_generate(trainer, seed)
            engine = getattr(trainer, "vllm_generation", None)
            if not _observe_method(hooks, engine, "sync_weights", trace, "weight_sync_ms"):
                _observe_method(hooks, trainer, "_move_model_to_vllm", trace, "weight_sync_ms")
        device = trainer.accelerator.device
        if not torch.cuda.is_available() or not str(device).startswith("cuda"):
            raise ValueError("cuda_unavailable")
        callback = None
        if callable(getattr(trainer, "add_callback", None)):
            callback = _steady_callback(args, torch, device, world)
            callback.early_stop = args.early_stop_steady
            callback.phase_timings = timings
            callback.trace_step = lambda step, logs, wall: trace.steps.append(
                _step_row(step, logs, wall, _peak_mib(torch, device)))
            trainer.add_callback(callback)
        trace.current_stage = "train"
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        trainer.accelerator.wait_for_everyone()
        start = time.perf_counter()
        result = _train_with_optimizer(trainer, args, effective_optim)
        torch.cuda.synchronize(device)
        trainer.accelerator.wait_for_everyone()
        elapsed = time.perf_counter() - start
        trace.current_stage = "training_evidence"
        model = getattr(trainer.model, "module", trainer.model)
        param_dtype = str(getattr(model, "dtype", ""))
        memory = torch.cuda.max_memory_allocated(device) / 2**20
        trace.set_meta("memory_breakdown_mib", capture_memory_breakdown(device))
        device_str = (
            f'cuda:{device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()}'
            if getattr(device, 'type', None) == 'cuda' or str(device) == 'cuda'
            else str(device)
        )
        rank = dict(rank=int(os.environ.get("RANK", "0")), device=device_str,
                    peak_mem_mib=memory, param_dtype=param_dtype if param_dtype.startswith("torch.") else None,
                    elapsed_s=elapsed, steps=trainer.state.global_step,
                    generation_inputs=generation_inputs,
                    step_wall_times_s=callback.step_wall_times_s if callback else [])
        ranks = [rank]
        if world > 1 and torch.distributed.is_initialized() is True:
            ranks = [None] * world
            torch.distributed.all_gather_object(ranks, rank)
        if not trainer.is_world_process_zero():
            return None
        memory = max(row["peak_mem_mib"] for row in ranks)
        elapsed = max(row["elapsed_s"] for row in ranks)
        history = trainer.state.log_history
        grad_norm = None
        grad_norms = []
        nonfinite_grad_steps = []
        missing_grad_steps = []
        train_rows = [r for r in history if "loss" in r or "grad_norm" in r]
        if not trace.steps:
            trace.steps.extend(_step_row(row.get("step", i), row, None, None)
                               for i, row in enumerate(train_rows, 1))
        for index, row in enumerate(train_rows, 1):
            value = row.get("grad_norm")
            if type(value) in (int, float):
                if math.isfinite(value):
                    grad_norm = float(value)
                    grad_norms.append(grad_norm)
                else:
                    nonfinite_grad_steps.append(row.get("step", index))
            else:
                missing_grad_steps.append(row.get("step", index))
        missing_grad_steps.extend(range(len(train_rows) + 1, trainer.state.global_step + 1))
        losses = [float(row["loss"]) for row in history if "loss" in row]
        token_source = "num_tokens"
        tokens = max((row.get("num_tokens", 0) for row in history), default=0)
        if not tokens:
            token_source = "num_input_tokens_seen"
            tokens = trainer.state.num_input_tokens_seen
        if not tokens:
            token_source = "completion_length_estimate"
            tokens = args.batch_size * world * args.gradient_accumulation_steps * sum(
                row.get("completions/mean_length", 0) for row in history if "loss" in row
            )
        if not tokens:
            raise RuntimeError("TRL did not report token counts or completion lengths")

        opt_obj = getattr(trainer, "optimizer", None)
        inner_opt = getattr(opt_obj, "optimizer", opt_obj)
        opt_cls_name = type(inner_opt).__name__ if inner_opt is not None else "unknown"
        profile = (
            _build_grpo_profile(timings, history, opt_cls_name, embed_hooks,
                                callback.updates if callback else ())
            if timings["rollout"] and timings["train_step"]
            else {}
        )
        profile["generation_inputs"] = generation_inputs
        model_config = getattr(getattr(trainer, "model", None), "config", None)
        checkpointing = getattr(config, "gradient_checkpointing", config_options["gradient_checkpointing"])
        settings = dict(
            world_size=world,
            pipeline_applied=bool(pipeline_path),
            effective_use_vllm=effective_use_vllm,
            effective_optim=effective_optim,
            effective_gradient_checkpointing=checkpointing,
            deterministic_algorithms=deterministic,
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            fsdp_enabled=os.environ.get("ACCELERATE_USE_FSDP") == "true",
            fsdp_version=os.environ.get("FSDP_VERSION"),
            fsdp_reshard_after_forward=os.environ.get("FSDP_RESHARD_AFTER_FORWARD"),
            use_vllm=effective_use_vllm,
            deterministic_vllm_seed_wrapped=restore_vllm_generate is not None,
            vllm_batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"),
            optimizer_cls=opt_cls_name,
            gradient_checkpointing=checkpointing,
            use_cache=getattr(model_config, "use_cache", None),
        )
        if effective_use_vllm:
            settings.update((k, v) for k, v in config_options.items() if k.startswith("vllm_"))
        profile["distributed_config"] = {
            key: value if type(value) in (bool, int, float, str) else None for key, value in settings.items()
        }
        profile["distributed_config"]["runtime_options"] = runtime
        _add_hot_path_hint(profile)
        # Only complete optimizer intervals may be used for promotion. Phase
        # samples can overlap and are diagnostics, never a timing denominator.
        steady_tot = callback.step_wall_times_s[1:] if callback is not None else []
        cumulative = [row.get("num_tokens") for row in train_rows]
        if (len(cumulative) != trainer.state.global_step or
                not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in cumulative) or
                any(x > y for x, y in zip(cumulative, cumulative[1:]))):
            cumulative = []
        steady_tps = steady_step_ms = steady_source = steady_toks = None
        # A partial profile is not a steady-state measurement. Never compare a
        # subset of an incomplete run against the full post-warmup window.
        if (steady_tot and len(steady_tot) == trainer.state.global_step - 1
                and cumulative and sum(steady_tot) > 0):
            steady_step_ms = 1000.0 * sum(steady_tot) / len(steady_tot)
            steady_source = "num_tokens_delta"
            steady_toks = cumulative[-1] - cumulative[0]
            if steady_toks > 0:
                steady_tps = steady_toks / sum(steady_tot)

        payload = metrics(
            losses or [float(result.training_loss)], trainer.state.global_step,
            tokens, elapsed, memory, trl.__file__, world, device_str, "grpo-trainer",
            grad_norm=grad_norm, steady_tokens_per_s=steady_tps,
            steady_step_time_ms=steady_step_ms, profile=profile,
        )
        payload["logged_steps"] = [row.get("step") for row in train_rows]
        payload["grad_norms"] = grad_norms
        payload["rank_evidence"] = ranks
        payload["input_sha256"] = input_sha256
        rewards = [row["reward"] for row in train_rows if type(row.get("reward")) in (float, int)]
        payload["reward_curve"] = rewards or None
        payload.update(
            early_stopped_steady=bool(callback and callback.early_stopped_steady),
            steady_steps_observed=max(0, trainer.state.global_step - 1),
            steady_step_times_s=steady_tot, wall_time_s=elapsed,
        )
        if callback is not None:
            payload["step_wall_times_s"] = callback.step_wall_times_s
        payload["nonzero_grad_steps"] = sum(g > 0 for g in grad_norms)
        payload["nonfinite_grad_steps"] = nonfinite_grad_steps
        payload["missing_grad_steps"] = missing_grad_steps
        payload["token_accounting"] = dict(
            source=token_source, tokens=tokens, steady_source=steady_source,
            steady_tokens=steady_toks, steady_steps=len(steady_tot) if steady_tps else 0,
            cumulative_tokens=cumulative,
        )
        # FSDP2 can keep FP32 parameters while computing in lower precision.
        mp = getattr(getattr(trainer, "accelerator", None), "mixed_precision", None)
        mp_dtype = None
        if isinstance(mp, str):
            mp_dtype = {"bf16": "torch.bfloat16", "fp16": "torch.float16"}.get(mp)
        if mp_dtype is None:
            trainer_args = getattr(trainer, "args", None)
            if getattr(trainer_args, "bf16", False) is True:
                mp_dtype = "torch.bfloat16"
            elif getattr(trainer_args, "fp16", False) is True:
                mp_dtype = "torch.float16"
        effective = mp_dtype or param_dtype
        payload["dtype"] = effective if effective.startswith("torch.") else None
        if param_dtype.startswith("torch."):
            payload["param_dtype"] = param_dtype
        return payload
    finally:
        hooks.close()
        trace.phases(timings, elapsed)
        if restore_vllm_generate is not None:
            restore_vllm_generate()
        for attr, orig in saved_methods.items():
            setattr(cls, attr, orig)


MODES = {"kernel-bench": kernel_bench, "grpo-trainer": grpo_trainer, "synthetic": synthetic}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--kernel", default="auto",
                        choices=("auto", "chunked_logprob", "logprob_entropy", "both", "torch",
                                 "torch_fallback"))
    parser.add_argument("--mode", choices=tuple(MODES), default="kernel-bench")
    parser.add_argument("--pipeline", type=Path)
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--vllm-mode", choices=("colocate", "server"), default="colocate")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.3)
    parser.add_argument("--vllm-max-model-length", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--reward-fn", default="auto")
    parser.add_argument("--optim", default="adafactor")
    parser.add_argument("--beta", type=float, default=0.)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--early-stop-steady", action="store_true")
    parser.add_argument("--min-steady-steps", type=int, default=4)
    parser.add_argument("--batch-size", "--per-device-batch-size", dest="batch_size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_KERNEL_SHAPE[0])
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_KERNEL_SHAPE[1])
    args = parser.parse_args(argv)
    if not 0 <= args.beta < math.inf:
        parser.error("beta must be finite and nonnegative")
    if min(args.max_steps, args.gradient_accumulation_steps, args.min_steady_steps, args.batch_size,
           args.num_generations, args.max_completion_length, args.hidden_size, args.vocab_size) < 1:
        parser.error("step, batch, generation and length arguments must be positive")
    if args.mode == "grpo-trainer" and not (args.model_dir and args.train_file):
        parser.error("grpo-trainer requires --model-dir and --train-file")
    return args


def main():
    args = parse_args()
    result = MODES[args.mode](args)
    if result is not None and int(os.environ.get("RANK", "0")) == 0:
        payload = {"schema": "grpo-bench/v1", "mode": args.mode, **result}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        if str(exc) == "cuda_unavailable":
            raise SystemExit(78) from None
        raise
