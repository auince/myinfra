"""Paired GRPO measurements. Training dependencies live in the driver process."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable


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

    drift = abs(b1.tokens_per_s - b2.tokens_per_s) / max(b1.tokens_per_s, 1e-9)
    paired_tps = (b1.tokens_per_s + b2.tokens_per_s) / 2
    speedup = candidate.tokens_per_s / max(paired_tps, 1e-9)
    loss_rel_diff = abs(candidate.final_loss - b1.final_loss) / max(
        abs(b1.final_loss), 1e-6
    )

    reasons = []
    if drift > spec.max_baseline_drift:
        reasons.append("baseline_drift")
    if (any(not math.isfinite(m.tokens_per_s) or m.tokens_per_s < 0
            for m in (b1, candidate, b2))
            or min(b1.tokens_per_s, b2.tokens_per_s) <= 0
            or not math.isfinite(speedup)):
        reasons.append("invalid_throughput")
    invalid = bool(reasons)

    loss_ok = all(_finite_loss(m) for m in (b1, candidate, b2)) and (
        loss_rel_diff <= spec.max_loss_rel_diff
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
            grad_ok = grad_rel_diff <= spec.max_grad_rel_diff
        if not grad_ok:
            reasons.append("grad_mismatch")

    mem_ratio = None
    if b1.peak_mem_mib > 0 and candidate.peak_mem_mib > 0:
        mem_ratio = candidate.peak_mem_mib / b1.peak_mem_mib
        if mem_ratio > spec.max_mem_overhead_ratio:
            reasons.append("memory_regression")

    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")

    return GrpoVerdict(
        status="INVALID" if invalid else "REJECT" if reasons else "PASS",
        speedup=speedup,
        correctness_ok=loss_ok and steps_ok and grad_ok,
        grad_rel_diff=grad_rel_diff,
        mem_ratio=mem_ratio,
        loss_rel_diff=loss_rel_diff,
        baseline=b1,
        candidate=candidate,
        rollback=b2,
        reasons=reasons,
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
    command = _driver_command(spec, out)
    if len(spec.devices) > 1 and spec.mode == "grpo-trainer":
        _run_local_ranks(command, env, work_dir, len(spec.devices), spec.timeout_s)
    else:
        with (work_dir / "driver.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT,
                check=True, timeout=spec.timeout_s,
            )
    metrics = json.loads(out.read_text(encoding="utf-8"))
    return GrpoMeasurement(**{
        field.name: metrics[field.name]
        for field in fields(GrpoMeasurement)
        if field.name in metrics
    })
