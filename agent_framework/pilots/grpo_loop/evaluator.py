"""Paired GRPO measurements. Training dependencies live in the driver process."""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Callable, Literal

from agent_framework.env_snapshot import read_diagnostic
from agent_framework.redaction import PRIVATE_VALUE as _SECRET_RE
from agent_framework.pilots.eval_drivers.profiler import write_stage_trace
from agent_framework.pilots.training_evidence import compare_updates, rate_after_warmup
from agent_framework.pilots.worker_launch import (
    companion_mounts, discover_companions, extract_pipeline_env_overrides, isolated, launch_command,
    verify_worker, worker_environment, worker_overlay,
)

from ..paired import inconclusive, paired_floor
from .steady_state import steady_training


def sanitize_diagnostic(text: str, *, max_chars: int = 1200) -> str:
    """Extract a concise, secret-redacted diagnostic tail from driver output."""
    if not text:
        return ""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    # Prioritize traceback/error/recompile lines while keeping compact context
    interesting = [
        line for line in lines
        if any(k in line for k in (
            "Error:", "Exception", "Traceback", "File ", "__recompiles",
            "guard failure", "OutOfMemoryError", "AssertionError", "RuntimeError",
            "ValueError", "TypeError", "AttributeError", "ImportError", "SyntaxError",
        ))
    ]
    selected = interesting[-16:] if interesting else lines[-12:]
    joined = "\n".join(selected)
    joined = _SECRET_RE.sub("[REDACTED]", joined)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


class GrpoTrialError(RuntimeError):
    """Raised when a GRPO trial subprocess fails, carrying a sanitized diagnostic."""

    def __init__(self, message: str, diagnostic: str = ""):
        super().__init__(message)
        self.diagnostic = diagnostic


@dataclass
class GrpoWorkloadSpec:
    model_dir: str
    train_file: str
    trl_repo: str
    python_bin: str
    devices: tuple[str, ...] = ("0", "1")
    mode: str = "kernel-bench"
    max_steps: int = 4
    per_device_batch_size: int = 2
    num_generations: int = 4
    max_completion_length: int = 128
    min_speedup: float = 1.03
    max_loss_rel_diff: float = 0.05
    max_baseline_drift: float = 0.15
    timeout_s: float = 420.0
    kernel: str = "auto"
    max_grad_rel_diff: float = 0.05
    max_mem_overhead_ratio: float = 1.25
    min_free_mem_mib: float = 0.0
    early_stop_steady: bool = field(default=False, kw_only=True)
    min_steady_steps: int = field(default=4, kw_only=True)
    reward_fn: str = "auto"
    optim: str = "adafactor"
    beta: float = 0.0
    gradient_accumulation_steps: int = 1
    dtype: str = "auto"
    max_reward_drop: float = 0.0
    hidden_size: int | None = None
    vocab_size: int | None = None
    screen_min_speedup: float | None = field(default=None, kw_only=True)
    use_vllm: bool = field(default=False, kw_only=True)
    vllm_mode: str = field(default="colocate", kw_only=True)
    vllm_gpu_memory_utilization: float = field(default=0.3, kw_only=True)
    vllm_max_model_length: int | None = field(default=None, kw_only=True)

    @property
    def source_root(self):
        return Path(self.trl_repo).resolve()

    def __post_init__(self):
        from .bench_driver import DEFAULT_KERNEL_SHAPE, _validate_vllm_options

        if self.hidden_size is None:
            self.hidden_size = DEFAULT_KERNEL_SHAPE[0]
        if self.vocab_size is None:
            self.vocab_size = DEFAULT_KERNEL_SHAPE[1]
        _validate_vllm_options(vars(self))
        if (type(self.gradient_accumulation_steps) is not int or self.gradient_accumulation_steps < 1
                or self.dtype not in ("auto", "bf16", "fp16", "fp32")
                or not all(isinstance(v, str) and v.strip() for v in (self.reward_fn, self.optim))
                or not all(type(v) is int and v > 0 for v in (self.hidden_size, self.vocab_size))
                or not all(0 <= v < math.inf for v in (self.beta, self.max_loss_rel_diff,
                                                     self.max_grad_rel_diff, self.max_reward_drop))):
            raise ValueError("invalid GRPO training options")

    def assessment_contract(self) -> dict:
        coverage = dict(mode=self.mode, max_steps=self.max_steps, devices=len(self.devices),
                        per_device_batch_size=self.per_device_batch_size, dtype=self.dtype,
                        num_generations=self.num_generations, max_completion_length=self.max_completion_length)
        quality = dict(max_loss_rel_diff=self.max_loss_rel_diff, max_grad_rel_diff=self.max_grad_rel_diff,
                       max_mem_overhead_ratio=self.max_mem_overhead_ratio,
                       max_baseline_drift=self.max_baseline_drift)
        if self.mode == "grpo-trainer":
            coverage.update(gradient_accumulation_steps=self.gradient_accumulation_steps,
                            reward_fn=self.reward_fn, optim=self.optim, beta=self.beta,
                            early_stop_steady=self.early_stop_steady, min_steady_steps=self.min_steady_steps)
            if self.use_vllm:
                coverage.update(use_vllm=True, vllm_mode=self.vllm_mode,
                                vllm_gpu_memory_utilization=self.vllm_gpu_memory_utilization)
                if self.vllm_max_model_length is not None:
                    coverage["vllm_max_model_length"] = self.vllm_max_model_length
            quality.update(max_reward_drop=self.max_reward_drop, require_gradient_signal=True)
        elif self.mode == "kernel-bench":
            coverage.update(kernel=self.kernel, hidden_size=self.hidden_size, vocab_size=self.vocab_size)
        return dict(primary_metric="tokens_per_s", unit="tokens/s", direction="maximize",
                    min_speedup=self.min_speedup, coverage=coverage, quality=quality,
                    timing=("Complete updates after warmup when all arms have aligned counters, otherwise wall time"
                            if self.mode == "grpo-trainer" else "Measured wall time"))


_KERNEL_IDS = {
    "chunked_logprob": "ChunkedLogProbFunction",
    "logprob_entropy": "selective_log_softmax_and_entropy",
}
_TORCH_ALIASES = ("torch", "torch_fallback")


def bind_kernel_spec(spec: GrpoWorkloadSpec, touched_files) -> GrpoWorkloadSpec:
    """Select the *same* benchmark for all arms based on this round's edits."""
    if spec.mode != "kernel-bench":
        return spec
    edits = set(touched_files)
    targets = {f"trl/kernels/{name}.py": name for name in _KERNEL_IDS}
    if not edits or not edits.issubset(targets):
        raise ValueError("kernel-bench requires edits to chunked_logprob.py or logprob_entropy.py")
    kernel = "both" if len(edits) == 2 else targets[next(iter(edits))]
    if spec.kernel not in ("auto", kernel, "both"):
        raise ValueError(f"kernel {spec.kernel} cannot exercise {kernel} edits")
    return replace(spec, kernel=kernel) if spec.kernel == "auto" else spec


def check_gpus_free(devices: tuple[str, ...], min_free_mem_mib: float) -> str | None:
    """Require a valid free-memory reading for every target when the guard is enabled."""
    if min_free_mem_mib <= 0 or not devices:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.used",
             "--format=csv,noheader,nounits", "-i", ",".join(map(str, devices))],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return "nvidia-smi timed out while checking free memory"
    except Exception as exc:
        return f"nvidia-smi failed while checking free memory ({type(exc).__name__})"
    selected = set(map(str, devices))
    readings: dict[str, tuple[float, str | None]] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or parts[0] not in selected:
            continue
        try:
            free = float(parts[1])
        except ValueError:
            continue
        if math.isfinite(free) and free >= 0:
            used = parts[2] if len(parts) > 2 and parts[2].isdigit() else None
            readings[parts[0]] = (free, used)
    busy = []
    for dev in devices:
        free, used = readings.get(str(dev), (None, None))
        if free is None:
            busy.append(f"GPU {dev}: missing or invalid free memory from nvidia-smi")
        elif free < min_free_mem_mib:
            detail = f" (used={used}MiB)" if used is not None else ""
            busy.append(f"GPU {dev}: free={free:.0f}MiB < required={min_free_mem_mib:.0f}MiB{detail}")
    return "; ".join(busy) if busy else None


@dataclass
class GrpoMeasurement:
    tokens_per_s: float
    step_time_ms: float
    peak_mem_mib: float
    final_loss: float
    loss_curve: list[float]
    steps_completed: int
    gpu_util_mean_pct: float | None = None
    grad_norm: float | None = None
    steady_tokens_per_s: float | None = None
    steady_step_time_ms: float | None = None
    profile: dict | None = None
    trl_file: str | None = None
    world_size: int | None = None
    mode: str | None = None
    kernel_used: str | None = None
    device: str | None = None
    grad_norms: list[float] | None = None
    nonzero_grad_steps: int | None = None
    # The launcher supplies provenance independently of the measured values.
    from_driver: bool = field(default=False, compare=False)
    dtype: str | None = None
    shape: list[int] | None = None
    kernel_calls: dict | None = None
    token_accounting: dict | None = None
    nonfinite_grad_steps: list[int] | None = None
    missing_grad_steps: list[int] | None = None
    # Only the launcher can decide whether an actual driver receipt is complete.
    receipt_errors: list[str] = field(default_factory=list, compare=False)
    early_stopped_steady: bool = False
    steady_steps_observed: int = 0
    steady_step_times_s: list[float] | None = None
    step_wall_times_s: list[float] | None = None
    wall_time_s: float | None = None
    param_dtype: str | None = None
    rank_evidence: list[dict] | None = None
    input_sha256: str | None = None
    reward_curve: list[float] | None = None
    logged_steps: list[int] | None = None


@dataclass
class GrpoVerdict:
    status: str
    speedup: float
    correctness_ok: bool
    loss_rel_diff: float
    baseline: GrpoMeasurement
    candidate: GrpoMeasurement
    rollback: GrpoMeasurement
    reasons: list[str]
    grad_rel_diff: float | None = None
    mem_ratio: float | None = None
    steady_speedup: float | None = None
    diagnostic: str | None = None
    overall_speedup: float = 0.0
    metric_basis: Literal["steady", "overall"] = "overall"
    overall_drift: float | None = None
    steady_drift: float | None = None
    overall_valid: bool = False
    steady_valid: bool = False
    gpu_telemetry: dict = field(default_factory=dict)
    compared_steps: int = 0
    max_reward_drop: float | None = None
    first_divergent_step: dict | None = None


GrpoTrialResult = GrpoVerdict


def _relative_diff(actual, reference):
    if actual == reference:
        return 0.0
    return abs(actual - reference) / abs(reference) if reference else math.inf


def _finite_loss(measurement: GrpoMeasurement) -> bool:
    return math.isfinite(measurement.final_loss) and all(
        math.isfinite(loss) for loss in measurement.loss_curve
    )


def _has_positive_gradient(m: GrpoMeasurement) -> bool:
    if m.grad_norms:
        return any(math.isfinite(g) and g > 0 for g in m.grad_norms)
    return (
        (m.nonzero_grad_steps or 0) > 0
        or (m.grad_norm is not None and math.isfinite(m.grad_norm) and m.grad_norm > 0)
    )


def _zero_grad_collapse(b1: GrpoMeasurement, candidate: GrpoMeasurement, b2: GrpoMeasurement) -> bool:
    if candidate.steps_completed < 2 or not all(_has_positive_gradient(m) for m in (b1, b2)):
        return False
    # A zero final step alone says nothing about earlier updates.
    return not _has_positive_gradient(candidate)


def _source_inside(source: str, root: Path) -> bool:
    try:
        return root in Path(source).resolve().parents
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _matches_driver_identity(m: GrpoMeasurement, spec: GrpoWorkloadSpec) -> bool:
    expected_world = 1 if spec.mode == "kernel-bench" else len(spec.devices)
    return (
        isinstance(m.trl_file, str) and bool(m.trl_file.strip())
        and m.mode == spec.mode
        and type(m.world_size) is int and m.world_size == expected_world
    )


def _complete_steps(spec: GrpoWorkloadSpec, m: GrpoMeasurement) -> bool:
    if not m.early_stopped_steady:
        return m.steps_completed == spec.max_steps
    return (
        spec.mode == "grpo-trainer" and spec.early_stop_steady and m.early_stopped_steady is True
        and spec.min_steady_steps <= m.steady_steps_observed == m.steps_completed - 1
        and m.steps_completed < spec.max_steps
        and len(m.steady_step_times_s or ()) == m.steady_steps_observed
        and len(m.grad_norms or ()) == m.steps_completed
        and steady_training(m.steady_step_times_s, m.grad_norms[1:], spec.min_steady_steps)
        and m.steady_tokens_per_s is not None and math.isfinite(m.steady_tokens_per_s)
        and m.steady_tokens_per_s > 0
    )


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _valid_updates(values, n):
    return isinstance(values, list) and len(values) == n and all(_positive(v) for v in values)


def _training_receipt_errors(spec, m):
    """Require evidence for every real update, including fallback wall-clock runs."""
    n = m.steps_completed
    if type(n) is not int or n < 1:
        yield "incomplete_steps"
        return
    if (not isinstance(m.input_sha256, str) or len(m.input_sha256) != 64
            or any(c not in "0123456789abcdef" for c in m.input_sha256)
            or m.param_dtype not in ("torch.float16", "torch.bfloat16", "torch.float32")):
        yield "missing_execution_identity"
    if (not isinstance(m.logged_steps, list) or len(m.logged_steps) != n
            or any(type(v) is not int or v != i for i, v in enumerate(m.logged_steps, 1))):
        yield "invalid_update_sequence"
    if len(m.grad_norms or ()) != n:
        yield "incomplete_gradient_evidence"
    if len(m.loss_curve) != n or m.final_loss != m.loss_curve[-1]:
        yield "incomplete_loss_evidence"
    if (len(m.reward_curve or ()) != n or
            not all(type(v) in (int, float) and math.isfinite(v) for v in m.reward_curve)):
        yield "incomplete_reward_evidence"

    rows = m.rank_evidence
    if (not isinstance(rows, list) or not rows or len(rows) != len(spec.devices)
            or any(not isinstance(row, dict) or row.get("rank") != idx or row.get("steps") != n
                   or row.get("device") != f"cuda:{idx}" or row.get("param_dtype") != m.param_dtype
                   or not _positive(row.get("peak_mem_mib")) or not _positive(row.get("elapsed_s"))
                   or not _valid_updates(row.get("step_wall_times_s"), n)
                   or sum(row["step_wall_times_s"]) > row["elapsed_s"] * (1 + 1e-9)
                   for idx, row in enumerate(rows))
            or max(row["peak_mem_mib"] for row in rows) != m.peak_mem_mib
            or max(row["elapsed_s"] for row in rows) != m.wall_time_s
            or rows[0]["step_wall_times_s"] != m.step_wall_times_s
            or rows[0]["step_wall_times_s"][1:] != m.steady_step_times_s):
        yield "invalid_rank_evidence"

    counts = m.token_accounting
    if (not isinstance(counts, dict) or not _positive(counts.get("tokens"))
            or counts.get("source") not in ("num_tokens", "num_input_tokens_seen", "completion_length_estimate")):
        yield "missing_token_accounting"
        return
    if (not _positive(m.wall_time_s) or not _positive(m.tokens_per_s)
            or not math.isclose(m.tokens_per_s, counts["tokens"] / m.wall_time_s)
            or not _positive(m.step_time_ms) or not math.isclose(m.step_time_ms, 1000 * m.wall_time_s / n)):
        yield "invalid_wall_rate"
    cumulative = counts.get("cumulative_tokens")
    if counts["source"] == "num_tokens":
        if (not _valid_updates(cumulative, n) or any(a > b for a, b in zip(cumulative, cumulative[1:]))
                or cumulative[-1] != counts["tokens"]):
            yield "invalid_cumulative_tokens"
            return
    elif cumulative:
        yield "invalid_cumulative_tokens"
        return
    if cumulative and cumulative[-1] > cumulative[0]:
        delta = cumulative[-1] - cumulative[0]
        if (counts.get("steady_source") != "num_tokens_delta" or counts.get("steady_steps") != n - 1
                or counts.get("steady_tokens") != delta or not _valid_updates(m.steady_step_times_s, n - 1)
                or not _positive(m.steady_tokens_per_s)
                or not math.isclose(m.steady_tokens_per_s, delta / sum(m.steady_step_times_s))):
            yield "incomplete_steady_evidence"
    elif m.steady_tokens_per_s is not None or counts.get("steady_steps") or counts.get("steady_tokens"):
        yield "incomplete_steady_evidence"


def _receipt_errors(spec: GrpoWorkloadSpec, m: GrpoMeasurement, source_root: Path) -> list[str]:
    """Check the external driver's proof against the launcher's workload and paths."""
    if spec.mode == "synthetic":
        return []
    errors = []
    if not m.device or not m.dtype or not m.kernel_used or not _complete_steps(spec, m):
        errors.append("missing_execution_identity")
    if spec.mode == "grpo-trainer":
        errors.extend(_training_receipt_errors(spec, m))
        return errors

    expected = [spec.per_device_batch_size * spec.num_generations, spec.max_completion_length,
                spec.hidden_size, spec.vocab_size]
    if m.shape != expected or m.dtype not in ("torch.bfloat16", "torch.float16", "torch.float32"):
        errors.append("invalid_kernel_geometry")
    names = {name for name, symbol in _KERNEL_IDS.items() if m.kernel_used in (symbol, "both")}
    calls = m.kernel_calls or {}
    if set(calls) != names or (not names and spec.kernel not in _TORCH_ALIASES):
        errors.append("missing_kernel_evidence")
        return errors
    for name in names:
        proof = calls[name]
        count = spec.max_steps
        if name == "logprob_entropy":
            count *= math.ceil(spec.max_completion_length / 32)
        path = source_root / "trl/kernels" / f"{name}.py"
        if (not isinstance(proof, dict) or proof.get("calls") != count
                or proof.get("path") != str(path.resolve()) or not path.is_file()
                or not _source_inside(str(path), source_root)
                or proof.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
            errors.append("kernel_execution_mismatch")
            break
    return errors


def _measurement_errors(spec: GrpoWorkloadSpec, m: GrpoMeasurement) -> list[str]:
    errors = list(m.receipt_errors)
    if spec.mode != "synthetic" and spec.devices:
        if not isinstance(m.device, str) or not m.device.startswith("cuda"):
            errors.append("cuda_unavailable")
        expected = {"bf16": "torch.bfloat16", "fp16": "torch.float16", "fp32": "torch.float32"}
        if spec.dtype != "auto" and m.dtype != expected[spec.dtype]:
            errors.append("dtype_mismatch")
        if spec.dtype == "auto" and m.dtype not in ("torch.float16", "torch.bfloat16"):
            errors.append("dtype_mismatch")
    if spec.mode != "synthetic" and m.from_driver and not _matches_driver_identity(m, spec):
        errors.append("missing_driver_identity")
    if spec.mode == "grpo-trainer":
        if m.from_driver:
            # Recheck injected or deserialized driver measurements at the verdict boundary.
            errors.extend(_training_receipt_errors(spec, m))
        if m.from_driver and (m.grad_norm is None or m.grad_norms and m.grad_norm != m.grad_norms[-1]):
            errors.append("incomplete_gradient_evidence")
        if m.nonfinite_grad_steps or any(not math.isfinite(g) for g in m.grad_norms or ()):
            errors.append("nonfinite_gradient")
        if m.missing_grad_steps:
            errors.append("missing_gradient")
        if m.reward_curve is not None and (
                len(m.reward_curve) != m.steps_completed
                or not all(type(value) in (float, int) and math.isfinite(value) for value in m.reward_curve)):
            errors.append("incomplete_reward_evidence")
    if spec.mode == "kernel-bench" and m.kernel_used is not None:
        expected = "torch_fallback" if spec.kernel in _TORCH_ALIASES else _KERNEL_IDS.get(spec.kernel, spec.kernel)
        if "torch_fallback" in m.kernel_used and expected != "torch_fallback":
            errors.append("kernel_fallback")
        elif expected != "auto" and m.kernel_used != expected:
            errors.append("kernel_target_mismatch")
        elif expected == "auto" and m.kernel_used not in _KERNEL_IDS.values():
            errors.append("kernel_target_mismatch")
    return errors


def validate_baseline(spec: GrpoWorkloadSpec, measurement: GrpoMeasurement) -> None:
    """Reject an invalid training profile before it can trigger paid proposals."""
    m = measurement
    errors = _measurement_errors(spec, m)
    if not _matches_driver_identity(m, spec):
        errors.append("missing_driver_identity")
    if spec.trl_repo and not _source_inside(m.trl_file, Path(spec.trl_repo).resolve()):
        errors.append("control_trl_source_mismatch")
    if not _complete_steps(spec, m):
        errors.append("incomplete_control_steps")
    if not math.isfinite(m.tokens_per_s) or m.tokens_per_s <= 0:
        errors.append("invalid_throughput")
    if not _finite_loss(m) or (m.grad_norm is not None and not math.isfinite(m.grad_norm)):
        errors.append("invalid_control_numerics")
    if spec.mode == "grpo-trainer" and not _has_positive_gradient(m):
        errors.append("no_training_signal")
    if errors:
        raise ValueError(", ".join(dict.fromkeys(errors)))


def _rank_windows(measurement: GrpoMeasurement):
    if measurement.rank_evidence:
        for worker in measurement.rank_evidence:
            yield (worker.get("step_wall_times_s") or [])[1:]
    else:
        yield measurement.steady_step_times_s or []


def _first_divergent_step(arms, compared_steps):
    """Exact differences are diagnostic only. Keep the judge's common update window."""
    if type(compared_steps) is not int:
        return None

    def curve(arm, key):
        if key == "cumulative_tokens":
            values = arm.token_accounting.get(key) if isinstance(arm.token_accounting, dict) else None
        else:
            values = getattr(arm, key)
        return values if isinstance(values, (list, tuple)) else ()

    curves = {key: [curve(m, key) for m in arms]
              for key in ("loss_curve", "grad_norms", "reward_curve", "cumulative_tokens")}
    covered = max(len(seq) for data in curves.values() for seq in data)
    for index in range(min(compared_steps, covered)):
        for key, series in curves.items():
            b1, c, b2 = (values[index] if index < len(values) else None for values in series)
            if not b1 == c == b2:
                return dict(step=index + 1, metric=key, b1=b1, c=c, b2=b2)
    return None


def evaluate_grpo_bcb(
    spec: GrpoWorkloadSpec,
    run_trial_fn: Callable[[Path | None], GrpoMeasurement],
    candidate_overlay: Path | None = None,
) -> GrpoTrialResult:
    """Call the trial with an overlay root, or None for unmodified TRL."""
    b1 = run_trial_fn(None)
    try:
        candidate = run_trial_fn(candidate_overlay)
    finally:
        b2 = run_trial_fn(None)
    arms = (b1, candidate, b2)
    same_steps = b1.steps_completed == candidate.steps_completed == b2.steps_completed
    compared_steps = min(m.steps_completed for m in arms)
    reasons = list(dict.fromkeys(reason for m in arms for reason in _measurement_errors(spec, m)))

    overall_drift = abs(b1.tokens_per_s - b2.tokens_per_s) / max(b1.tokens_per_s, 1e-9)
    use_steady = (
        spec.mode == "grpo-trainer"
        and all(
            m.steady_tokens_per_s is not None
            and math.isfinite(m.steady_tokens_per_s)
            and m.steady_tokens_per_s > 0
            for m in arms
        )
    )
    steady = [m.steady_tokens_per_s for m in arms]
    if use_steady and (not same_steps or any((m.token_accounting or {}).get("cumulative_tokens") for m in arms)):
        try:
            # Distributed throughput is limited by completion of the slowest worker.
            steady = [min(rate_after_warmup((m.token_accounting or {}).get("cumulative_tokens") or [],
                                            window, compared_steps)
                          for window in _rank_windows(m)) for m in arms]
        except ValueError:
            reasons.append("incomplete_steady_evidence")
            use_steady = False
    steady_drift = abs(steady[0] - steady[2]) / steady[0] if use_steady else None
    drift = steady_drift if use_steady else overall_drift

    paired_total_tps = (b1.tokens_per_s + b2.tokens_per_s) / 2
    total_speedup = candidate.tokens_per_s / max(paired_total_tps, 1e-9)
    steady_speedup = None
    if use_steady:
        paired_steady_tps = (steady[0] + steady[2]) / 2
        steady_speedup = steady[1] / max(paired_steady_tps, 1e-9)
        speedup = steady_speedup
    else:
        speedup = total_speedup

    loss_rel_diff = _relative_diff(candidate.final_loss, b1.final_loss)
    grad_rel_diff = reward_drop = None
    if spec.mode != "synthetic":
        for key in ("device", "dtype", "param_dtype", "input_sha256", "shape", "kernel_used"):
            values = [getattr(m, key) for m in arms if m.from_driver or getattr(m, key) is not None]
            if any(value != values[0] for value in values[1:]):
                reasons.append(key + "_mismatch")
    if spec.mode == "grpo-trainer":
        # Align all evidence at a common optimizer step. An early-stopped arm's
        # last update need not be the final comparable update in another arm.
        if any(m.grad_norms and not any(g > 0 for g in m.grad_norms[:compared_steps]) for m in (b1, b2)):
            reasons.append("no_training_signal")
        try:
            losses = compare_updates(*(m.loss_curve for m in arms), compared_steps)
            if losses.control > spec.max_loss_rel_diff:
                reasons.append("unstable_control_loss")
            loss_rel_diff = max(losses.candidate, loss_rel_diff if same_steps else 0.)
            if any(m.grad_norms for m in arms):
                gradients = compare_updates(*(m.grad_norms or [] for m in arms), compared_steps)
                if gradients.control > spec.max_grad_rel_diff:
                    reasons.append("unstable_control_gradient")
                grad_rel_diff = gradients.candidate
            if any(m.reward_curve is not None for m in arms):
                rewards = compare_updates(*(m.reward_curve or [] for m in arms), compared_steps,
                                          higher_is_better=True)
                if rewards.control > spec.max_reward_drop:
                    reasons.append("unstable_control_reward")
                reward_drop = rewards.candidate
        except ValueError:
            reasons.append("incomplete_update_evidence")
        account_fields = ("source", "steady_source") if use_steady else ("source",)
        # Early stops may differ by arm. Each receipt still accounts for every
        # completed step. Never compare warmup-inclusive rates across unequal runs.
        if not same_steps and spec.early_stop_steady:
            if not use_steady:
                reasons.append("incomparable_step_counts")
        elif use_steady:
            account_fields += ("steady_steps",)
        if any((m.token_accounting or {}).get(key) != (b1.token_accounting or {}).get(key)
               for key in account_fields for m in (candidate, b2)):
            reasons.append("token_accounting_mismatch")
        # A change in warmup allocation can create a fictitious steady gain.
        # Compare only the shared prefix so a longer run remains comparable.
        if not reasons:
            profiles = [(m.token_accounting or {}).get("cumulative_tokens", [])[:compared_steps]
                        for m in arms]
            if profiles[0] != profiles[2]:
                reasons.append("unstable_control_tokens")
            elif profiles[1] != profiles[0]:
                reasons.append("token_trajectory_mismatch")
    if any(m.mode is not None and m.mode != spec.mode for m in arms):
        reasons.append("mode_mismatch")
    if spec.mode == "grpo-trainer" and any(
        m.world_size is not None and m.world_size != len(spec.devices) for m in arms
    ):
        reasons.append("world_size_mismatch")
    if spec.trl_repo:
        repo = Path(spec.trl_repo).resolve()
        if any(m.trl_file and not _source_inside(m.trl_file, repo) for m in (b1, b2)):
            reasons.append("control_trl_source_mismatch")
    if spec.mode != "synthetic" and candidate_overlay is not None:
        overlay = candidate_overlay.resolve()
        if candidate.trl_file is not None and not _source_inside(candidate.trl_file, overlay):
            reasons.append("candidate_source_mismatch")
        if spec.trl_repo and any(
            m.trl_file and _source_inside(m.trl_file, overlay)
            for m in (b1, b2)
        ):
            reasons.append("control_source_mismatch")
    if not all(_complete_steps(spec, m) for m in (b1, b2)):
        reasons.append("incomplete_control_steps")
    if spec.mode == "grpo-trainer" and _zero_grad_collapse(b1, candidate, b2):
        reasons.append("zero_grad_collapse")
    measurements_ok = not reasons

    if drift > spec.max_baseline_drift:
        reasons.append("baseline_drift")
    if (any(not math.isfinite(m.tokens_per_s) or m.tokens_per_s < 0 for m in arms)
            or min(b1.tokens_per_s, b2.tokens_per_s) <= 0
            or not math.isfinite(total_speedup) or not math.isfinite(speedup)):
        reasons.append("invalid_throughput")
    rates = steady if use_steady else [m.tokens_per_s for m in arms]
    if not reasons and inconclusive(speedup, paired_floor(*rates), spec.min_speedup):
        reasons.append("inconclusive_speedup")
    invalid = bool(reasons)

    loss_ok = all(_finite_loss(m) for m in arms) and loss_rel_diff <= spec.max_loss_rel_diff
    steps_ok = _complete_steps(spec, candidate)
    if not loss_ok:
        reasons.append("loss_mismatch")
    if not steps_ok:
        reasons.append("incomplete_steps")
    reward_ok = reward_drop is None or reward_drop <= spec.max_reward_drop
    if not reward_ok:
        reasons.append("reward_regression")

    grad_ok = grad_rel_diff is None or grad_rel_diff <= spec.max_grad_rel_diff
    base_grad, candidate_grad = b1.grad_norm, candidate.grad_norm
    if same_steps and (base_grad is not None or candidate_grad is not None):
        if (base_grad is None or candidate_grad is None
                or not math.isfinite(base_grad) or not math.isfinite(candidate_grad)):
            grad_rel_diff = math.inf
            grad_ok = False
        else:
            grad_rel_diff = max(grad_rel_diff or 0., _relative_diff(candidate_grad, base_grad))
            grad_ok = candidate_grad >= 0 and grad_rel_diff <= spec.max_grad_rel_diff
    if not grad_ok:
        reasons.append("grad_mismatch")

    mem_ratio = None
    if b1.peak_mem_mib > 0 and candidate.peak_mem_mib > 0:
        mem_ratio = candidate.peak_mem_mib / b1.peak_mem_mib
        if mem_ratio > spec.max_mem_overhead_ratio:
            reasons.append("memory_regression")

    # Guard against pathological compile times that never amortize even if steady-state is fast
    if use_steady and same_steps and total_speedup < 0.45:
        reasons.append("compile_overhead_regression")

    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")

    return GrpoVerdict(
        status="INVALID" if invalid else "REJECT" if reasons else "PASS",
        speedup=speedup,
        correctness_ok=measurements_ok and loss_ok and steps_ok and grad_ok and reward_ok,
        compared_steps=compared_steps,
        first_divergent_step=_first_divergent_step(arms, compared_steps),
        max_reward_drop=reward_drop,
        grad_rel_diff=grad_rel_diff,
        mem_ratio=mem_ratio,
        loss_rel_diff=loss_rel_diff,
        baseline=b1,
        candidate=candidate,
        rollback=b2,
        reasons=reasons,
        overall_speedup=total_speedup,
        steady_speedup=steady_speedup,
        metric_basis="steady" if use_steady else "overall",
        overall_drift=overall_drift,
        steady_drift=steady_drift,
        overall_valid=not invalid and same_steps and overall_drift <= spec.max_baseline_drift,
        steady_valid=not invalid and use_steady and steady_drift <= spec.max_baseline_drift,
    )


_DRIVER = "agent_framework.pilots.grpo_loop.bench_driver"


def _driver_command(spec: GrpoWorkloadSpec, out: Path, pipeline: Path | None = None) -> list[str]:
    command = [
        spec.python_bin, "-B", "-m", _DRIVER,
        "--mode", spec.mode,
        "--kernel", spec.kernel,
        "--model-dir", spec.model_dir,
        "--train-file", spec.train_file,
        "--max-steps", str(spec.max_steps),
        "--reward-fn", spec.reward_fn, "--optim", spec.optim, "--beta", str(spec.beta),
        "--gradient-accumulation-steps", str(spec.gradient_accumulation_steps), "--dtype", spec.dtype,
        "--hidden-size", str(spec.hidden_size), "--vocab-size", str(spec.vocab_size),
        "--per-device-batch-size", str(spec.per_device_batch_size),
        "--num-generations", str(spec.num_generations),
        "--max-completion-length", str(spec.max_completion_length),
        "--out", str(out),
    ]
    if spec.use_vllm:
        command.append("--use-vllm")
    if spec.use_vllm or pipeline is not None:
        # A candidate opting in must inherit the site's resource settings.
        command.extend(["--vllm-mode", spec.vllm_mode,
                        "--vllm-gpu-memory-utilization", str(spec.vllm_gpu_memory_utilization)])
        if spec.vllm_max_model_length is not None:
            command.extend(["--vllm-max-model-length", str(spec.vllm_max_model_length)])
    if spec.mode == "grpo-trainer" and spec.early_stop_steady:
        command.extend(["--early-stop-steady", "--min-steady-steps", str(spec.min_steady_steps)])
    if pipeline is not None:
        command.extend(["--pipeline", str(pipeline)])
    return command


def _run_local_ranks(command, env, work_dir, world, timeout):
    # Direct workers use env:// rendezvous without torchrun's libuv store.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    shared = dict(env, WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(world),
                  MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    deadline = time.monotonic() + timeout
    workers = []
    try:
        for rank in range(world):
            rank_env = dict(shared, RANK=str(rank), LOCAL_RANK=str(rank))
            with (work_dir / f"driver_rank{rank}.log").open("w", encoding="utf-8") as log:
                workers.append(subprocess.Popen(
                    command, cwd=work_dir, env=rank_env, stdout=log, stderr=subprocess.STDOUT,
                ))

        # A failed peer can leave rank zero blocked in a collective.
        while True:
            codes = [worker.poll() for worker in workers]
            for rank, code in enumerate(codes):
                if code:
                    error = subprocess.CalledProcessError(code, command)
                    error.rank = rank
                    raise error
            if None not in codes:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            time.sleep(min(0.05, remaining))
    finally:
        pending = [worker for worker in workers if worker.poll() is None]
        for worker in pending:
            worker.terminate()
        grace = time.monotonic() + 5
        for worker in pending:
            try:
                worker.wait(timeout=max(0, grace - time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def run_trl_subprocess(
    spec: GrpoWorkloadSpec,
    work_dir: Path,
    overlay_dir: Path | None = None,
) -> GrpoMeasurement:
    """Run one isolated driver invocation and require a fresh metrics file."""
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "metrics.json"
    out.unlink(missing_ok=True)

    # The launcher's cwd can contain an unrelated vllm/ or trl/ checkout. Use
    # the trial directory for imports and anchor relative inputs beforehand.
    # Do not resolve symlinks on the venv executable.
    spec = replace(
        spec,
        trl_repo=str(Path(spec.trl_repo).resolve()),
        python_bin=str(Path(spec.python_bin).absolute()) if os.sep in spec.python_bin else spec.python_bin,
        model_dir=str(Path(spec.model_dir).absolute()) if spec.model_dir and Path(spec.model_dir).exists() else spec.model_dir,
        train_file=str(Path(spec.train_file).absolute()) if spec.train_file else "",
    )
    roots = [spec.trl_repo, str(Path(__file__).resolve().parents[3])]
    pipeline = None
    if overlay_dir is not None:
        hook = "grpo_pipeline.py" if spec.mode == "grpo-trainer" else None
        overlay_dir, pipeline = worker_overlay(overlay_dir, hook)
        roots.insert(0, str(overlay_dir))
    restricted = (isolated() and spec.mode != "synthetic") or pipeline is not None
    companions = ()
    if restricted and spec.mode == "grpo-trainer":
        packages = discover_companions(spec.python_bin, spec.source_root, "trl", work_dir=work_dir)
        companions = companion_mounts(work_dir, overlay_dir, *packages.values(), python_bin=spec.python_bin)
        # Editable installs can live outside the venv. Only the package itself is bound.
        roots.extend(str(p.parent) for p in companions)
    env = dict(
        worker_environment(),
        CUDA_VISIBLE_DEVICES=",".join(spec.devices),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(dict.fromkeys(roots)),
        TORCHINDUCTOR_CACHE_DIR=str(work_dir / "cache"),
        VLLM_CACHE_ROOT=str(work_dir / "vllm-cache"),
        TRITON_CACHE_DIR=str(work_dir / "triton"),
    )
    env.setdefault("USE_LIBUV", "0")
    env.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")
    env.setdefault("NCCL_CUMEM_ENABLE", "0")
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if spec.mode == "grpo-trainer":
        env.setdefault("TORCH_LOGS", "recompiles")
    if pipeline is not None:
        env.update(extract_pipeline_env_overrides(pipeline))
    command = _driver_command(spec, out, pipeline)
    world = len(spec.devices) if spec.mode == "grpo-trainer" else 1
    if world > 1 and restricted:
        command = [spec.python_bin, "-B", "-m", "agent_framework.pilots.rank_group",
                   str(world), str(spec.timeout_s), *command]
    command, expected_code = launch_command(
        command, work_dir, env, devices=spec.devices, world=world, restricted=restricted,
        readonly=(spec.trl_repo, overlay_dir, spec.model_dir, spec.train_file, *companions))
    if world > 1:
        try:
            if restricted:
                with (work_dir / "driver.log").open("w") as log:
                    subprocess.run(command, cwd=work_dir, env=env, check=True, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=spec.timeout_s)
            else:
                _run_local_ranks(command, env, work_dir, world, spec.timeout_s)
        except subprocess.CalledProcessError as exc:
            failed = getattr(exc, "rank", None)
            ranks = sorted(range(len(spec.devices)), key=lambda rank: rank != failed)
            diag = _collect_log_diagnostic(work_dir, tuple(f"driver_rank{r}.log" for r in ranks))
            if diag:
                exc.output = diag
            raise
    else:
        with (work_dir / "driver.log").open("w", encoding="utf-8") as log:
            try:
                subprocess.run(
                    command, cwd=work_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=spec.timeout_s,
                )
            except subprocess.CalledProcessError as exc:
                diag = _collect_log_diagnostic(work_dir, ("driver.log",))
                if diag:
                    exc.output = diag
                raise
    verify_worker(expected_code)
    metrics = json.loads(out.read_text(encoding="utf-8"))
    metrics["from_driver"] = True
    measurement = GrpoMeasurement(**{
        field.name: metrics[field.name]
        for field in fields(GrpoMeasurement)
        if field.name in metrics
    })
    measurement.receipt_errors = _receipt_errors(spec, measurement, Path(roots[0]))
    if spec.mode == "grpo-trainer":
        recompiles = _collect_recompile_summary(work_dir)
        if recompiles:
            prof = dict(measurement.profile or {})
            prof["dynamo_recompiles"] = recompiles
            measurement.profile = prof
            # TORCH_LOGS is captured by the launcher, after the worker wrote its trace.
            trace = read_diagnostic(work_dir / "stage_trace.json")
            if trace:
                write_stage_trace(work_dir, dict(trace, dynamo_recompiles=recompiles))
    return measurement


def _collect_log_diagnostic(work_dir: Path, names: tuple[str, ...]) -> str:
    parts = []
    for name in names:
        log_path = work_dir / name
        if log_path.is_file():
            diag = sanitize_diagnostic(log_path.read_text(encoding="utf-8", errors="replace"))
            if diag:
                parts.append(f"[{name}]\n{diag}")
    return "\n".join(parts)[:1500]


def _collect_recompile_summary(work_dir: Path) -> dict | None:
    count = 0
    reasons: list[str] = []
    for name in ("driver_rank0.log", "driver.log"):
        log_path = work_dir / name
        if not log_path.is_file():
            continue
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "[__recompiles]" in line:
                if "Recompiling function" in line:
                    count += 1
                elif "0/" in line and len(reasons) < 5:
                    cleaned = sanitize_diagnostic(line, max_chars=240)
                    if cleaned and cleaned not in reasons:
                        reasons.append(cleaned)
    return {"count": count, "sample_guards": reasons} if count > 0 else None
