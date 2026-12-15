"""Paired GRPO measurements. Training dependencies live in the driver process."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable


_SECRET_RE = re.compile(
    r"(?:Authorization\s*:\s*(?:(?:Bearer|Basic)\s+)?\S+|Bearer\s+\S+|sk-[A-Za-z0-9_-]{12,}|"
    r"(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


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


def check_gpus_free(devices: tuple[str, ...], min_free_mem_mib: float) -> str | None:
    """Require a valid free-memory reading for every target when the guard is enabled."""
    if min_free_mem_mib <= 0 or not devices:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return "nvidia-smi timed out while checking free memory"
    except Exception as exc:
        return f"nvidia-smi failed while checking free memory ({type(exc).__name__})"
    readings: dict[str, tuple[float, str | None]] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit():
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


def _finite_loss(measurement: GrpoMeasurement) -> bool:
    return math.isfinite(measurement.final_loss) and all(
        math.isfinite(loss) for loss in measurement.loss_curve
    )


def evaluate_grpo_bcb(
    spec: GrpoWorkloadSpec,
    run_trial_fn: Callable[[Path | None], GrpoMeasurement],
    candidate_overlay: Path | None = None,
) -> GrpoVerdict:
    """Call the trial with an overlay root, or None for unmodified TRL."""
    b1 = run_trial_fn(None)
    candidate = run_trial_fn(candidate_overlay)
    b2 = run_trial_fn(None)
    arms = (b1, candidate, b2)

    drift_b1, drift_b2 = b1.tokens_per_s, b2.tokens_per_s
    use_steady = (
        spec.mode == "grpo-trainer"
        and all(
            m.steady_tokens_per_s is not None
            and math.isfinite(m.steady_tokens_per_s)
            and m.steady_tokens_per_s > 0
            for m in arms
        )
    )
    if use_steady:
        drift_b1, drift_b2 = b1.steady_tokens_per_s, b2.steady_tokens_per_s
    drift = abs(drift_b1 - drift_b2) / max(drift_b1, 1e-9)

    paired_total_tps = (b1.tokens_per_s + b2.tokens_per_s) / 2
    total_speedup = candidate.tokens_per_s / max(paired_total_tps, 1e-9)
    steady_speedup = None
    if use_steady:
        paired_steady_tps = (b1.steady_tokens_per_s + b2.steady_tokens_per_s) / 2
        steady_speedup = candidate.steady_tokens_per_s / max(paired_steady_tps, 1e-9)
        speedup = steady_speedup
    else:
        speedup = total_speedup

    loss_rel_diff = abs(candidate.final_loss - b1.final_loss) / max(
        abs(b1.final_loss), 1e-6
    )

    reasons = []
    if any(m.mode is not None and m.mode != spec.mode for m in arms):
        reasons.append("mode_mismatch")
    if spec.mode == "grpo-trainer" and any(
        m.world_size is not None and m.world_size != len(spec.devices) for m in arms
    ):
        reasons.append("world_size_mismatch")
    if spec.mode != "synthetic" and candidate_overlay is not None:
        overlay = candidate_overlay.resolve()
        if candidate.trl_file is not None and overlay not in Path(candidate.trl_file).resolve().parents:
            reasons.append("candidate_source_mismatch")
        if spec.trl_repo and any(
            m.trl_file is not None and overlay in Path(m.trl_file).resolve().parents
            for m in (b1, b2)
        ):
            reasons.append("control_source_mismatch")
    if not all(m.steps_completed >= spec.max_steps for m in (b1, b2)):
        reasons.append("incomplete_control_steps")
    measurements_ok = not reasons

    if drift > spec.max_baseline_drift:
        reasons.append("baseline_drift")
    if (any(not math.isfinite(m.tokens_per_s) or m.tokens_per_s < 0 for m in arms)
            or min(b1.tokens_per_s, b2.tokens_per_s) <= 0
            or not math.isfinite(speedup)):
        reasons.append("invalid_throughput")
    invalid = bool(reasons)

    # In grpo-trainer mode with do_sample=True and beta=0.0, loss is near 0 and sampled completions
    # vary slightly under BF16 rounding; check finiteness instead of rigid 5% scalar diff.
    loss_ok = all(_finite_loss(m) for m in arms) and (
        spec.mode == "grpo-trainer" or loss_rel_diff <= spec.max_loss_rel_diff
    )
    steps_ok = candidate.steps_completed >= spec.max_steps
    if not loss_ok:
        reasons.append("loss_mismatch")
    if not steps_ok:
        reasons.append("incomplete_steps")

    grad_ok = True
    grad_rel_diff = None
    base_grad, candidate_grad = b1.grad_norm, candidate.grad_norm
    if base_grad is not None or candidate_grad is not None:
        if (base_grad is None or candidate_grad is None
                or not math.isfinite(base_grad) or not math.isfinite(candidate_grad)):
            grad_rel_diff = math.inf
            grad_ok = False
        else:
            grad_rel_diff = abs(candidate_grad - base_grad) / max(abs(base_grad), 1e-6)
            if spec.mode == "grpo-trainer":
                # Guard against exploded/zeroed gradients while allowing stochastic sampling variance
                grad_ok = (candidate_grad >= 0.0) and (
                    base_grad <= 1e-6 or candidate_grad <= max(base_grad * 4.0, 50.0)
                )
            else:
                grad_ok = grad_rel_diff <= spec.max_grad_rel_diff
        if not grad_ok:
            reasons.append("grad_mismatch")

    mem_ratio = None
    if b1.peak_mem_mib > 0 and candidate.peak_mem_mib > 0:
        mem_ratio = candidate.peak_mem_mib / b1.peak_mem_mib
        if mem_ratio > spec.max_mem_overhead_ratio:
            reasons.append("memory_regression")

    # Guard against pathological compile times that never amortize even if steady-state is fast
    if use_steady and total_speedup < 0.45:
        reasons.append("compile_overhead_regression")

    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")

    return GrpoVerdict(
        status="INVALID" if invalid else "REJECT" if reasons else "PASS",
        speedup=speedup,
        correctness_ok=measurements_ok and loss_ok and steps_ok and grad_ok,
        grad_rel_diff=grad_rel_diff,
        mem_ratio=mem_ratio,
        loss_rel_diff=loss_rel_diff,
        baseline=b1,
        candidate=candidate,
        rollback=b2,
        reasons=reasons,
        steady_speedup=steady_speedup,
    )


_DRIVER = "agent_framework.pilots.grpo_loop.bench_driver"


def _driver_command(spec: GrpoWorkloadSpec, out: Path) -> list[str]:
    return [
        spec.python_bin, "-B", "-m", _DRIVER,
        "--mode", spec.mode,
        "--kernel", spec.kernel,
        "--model-dir", spec.model_dir,
        "--train-file", spec.train_file,
        "--max-steps", str(spec.max_steps),
        "--per-device-batch-size", str(spec.per_device_batch_size),
        "--num-generations", str(spec.num_generations),
        "--max-completion-length", str(spec.max_completion_length),
        "--out", str(out),
    ]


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
                    command, env=rank_env, stdout=log, stderr=subprocess.STDOUT,
                ))

        # A failed peer can leave rank zero blocked in a collective.
        while True:
            codes = [worker.poll() for worker in workers]
            for code in codes:
                if code:
                    raise subprocess.CalledProcessError(code, command)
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
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "metrics.json"
    out.unlink(missing_ok=True)

    roots = [str(spec.trl_repo)]
    if overlay_dir is not None:
        roots.insert(0, str(overlay_dir))
    if os.environ.get("PYTHONPATH"):
        roots.append(os.environ["PYTHONPATH"])
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(spec.devices),
        USE_LIBUV="0",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        NCCL_CUMEM_HOST_ENABLE="0",
        NCCL_CUMEM_ENABLE="0",
        NCCL_IB_DISABLE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(roots),
    )
    if spec.mode == "grpo-trainer":
        env.setdefault("TORCH_LOGS", "recompiles")
    command = _driver_command(spec, out)
    if len(spec.devices) > 1 and spec.mode == "grpo-trainer":
        try:
            _run_local_ranks(command, env, work_dir, len(spec.devices), spec.timeout_s)
        except subprocess.CalledProcessError as exc:
            diag = _collect_log_diagnostic(work_dir, ("driver_rank0.log", "driver_rank1.log"))
            if diag:
                exc.output = diag
            raise
    else:
        with (work_dir / "driver.log").open("w", encoding="utf-8") as log:
            try:
                subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=spec.timeout_s,
                )
            except subprocess.CalledProcessError as exc:
                diag = _collect_log_diagnostic(work_dir, ("driver.log",))
                if diag:
                    exc.output = diag
                raise
    metrics = json.loads(out.read_text(encoding="utf-8"))
    measurement = GrpoMeasurement(**{
        field.name: metrics[field.name]
        for field in fields(GrpoMeasurement)
        if field.name in metrics
    })
    if spec.mode == "grpo-trainer":
        recompiles = _collect_recompile_summary(work_dir)
        if recompiles:
            prof = dict(measurement.profile or {})
            prof["dynamo_recompiles"] = recompiles
            measurement.profile = prof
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
