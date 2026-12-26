"""Launch independent baseline, candidate and rollback drivers and judge their receipts."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import KW_ONLY, dataclass, field, replace
from pathlib import Path
from agent_framework.pilots.worker_launch import (
    companion_mounts, discover_companions, isolated, launch_command, verify_worker, worker_environment,
)

from ..grpo_loop.evaluator import check_gpus_free
from ..grpo_loop.steady_state import steady_decode
from ..paired import inconclusive, paired_floor
from ..stage_gate import validate_screen_options


@dataclass(frozen=True)
class TransformersWorkloadSpec:
    model_dir: str
    train_file: str
    transformers_repo: str
    python_bin: str = sys.executable
    devices: tuple[str, ...] = ("0",)
    device_map: str = "cuda:0"
    num_prompts: int = 4
    max_new_tokens: int = 64
    min_speedup: float = 1.02
    min_free_mem_mib: float = 8192
    timeout_s: float = 420
    _: KW_ONLY
    min_new_tokens: int = 0
    max_input_tokens: int | None = None
    early_stop_steady: bool = False
    min_steady_prompts: int = 4
    confirm_max_new_tokens: int | None = None
    confirm_num_prompts: int = 8
    confirm_min_steady_prompts: int = 4
    confirm_timeout_s: float = 1200
    screen_min_speedup: float | None = None
    confirm_min_new_tokens: int | None = None
    max_baseline_drift: float = 0.15

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)
        if (not self.devices or not all(d.isdecimal() for d in self.devices)
                or self.device_map not in ("cuda:0", "auto")
                or not 0 <= self.min_new_tokens <= self.max_new_tokens
                or min(self.num_prompts, self.max_new_tokens, self.min_steady_prompts,
                       self.confirm_num_prompts, self.confirm_min_steady_prompts) < 1
                or not all(math.isfinite(x) and x > 0
                           for x in (self.min_speedup, self.timeout_s, self.confirm_timeout_s))
                or not math.isfinite(self.min_free_mem_mib) or self.min_free_mem_mib < 0):
            raise ValueError("invalid Transformers workload")
        if self.max_input_tokens is not None and (type(self.max_input_tokens) is not int or self.max_input_tokens < 1):
            raise ValueError("max_input_tokens must be positive")
        if not 0 <= self.max_baseline_drift < math.inf:
            raise ValueError("invalid control drift limit")
        if any(x is not None and (type(x) is not int or x < 0)
               for x in (self.confirm_min_new_tokens, self.confirm_max_new_tokens)):
            raise ValueError("invalid confirmation lengths")

    def confirmation(self):
        length = self.confirm_max_new_tokens
        if length is None:
            length = max(512, self.max_new_tokens)
        if not length:
            return None
        minimum = self.confirm_min_new_tokens
        if minimum is None:
            minimum = min(length, max(self.min_new_tokens, 512))
        # A stable prefix can determine screening cost, never correctness coverage.
        return replace(self, max_new_tokens=length, min_new_tokens=minimum, num_prompts=self.confirm_num_prompts,
                       early_stop_steady=False, min_steady_prompts=self.confirm_min_steady_prompts,
                       timeout_s=self.confirm_timeout_s, confirm_max_new_tokens=0, confirm_min_new_tokens=None)

    def assessment_contract(self) -> dict:
        verification = self.confirmation()
        return dict(
            primary_metric="tokens_per_s", unit="tokens/s", direction="maximize",
            min_speedup=self.min_speedup,
            timing="Greedy generation after warmup, including prefill and decode",
            quality=dict(exact_output_tokens=True, same_input_order=True, same_dtype=True,
                         max_baseline_drift=self.max_baseline_drift),
            coverage=dict(num_prompts=self.num_prompts, max_input_tokens=self.max_input_tokens,
                          min_new_tokens=self.min_new_tokens, max_new_tokens=self.max_new_tokens,
                          screen_early_stop=self.early_stop_steady,
                          full_confirmation_prompts=verification.num_prompts if verification else None,
                          confirmation_min_tokens=verification.min_new_tokens if verification else None,
                          confirmation_max_tokens=verification.max_new_tokens if verification else None),
        )

    @property
    def checkout(self):
        repo = Path(self.transformers_repo).resolve()
        return repo.parent if repo.name == "src" and (repo.parent / ".git").exists() else repo

    @property
    def source_root(self):
        src = self.checkout / "src"
        return src if (src / "transformers/__init__.py").is_file() else self.checkout


@dataclass
class TransformersMeasurement:
    tokens_per_s: float
    token_ids: list[list[int]]
    ttft_ms: float
    tpot_ms: float
    peak_mem_mib: float
    dtype: str
    input_sha256: str
    transformers_file: str
    from_driver: bool = field(default=False, compare=False)
    early_stopped_steady: bool = False
    steady_prompts_observed: int = 0
    prompt_tpot_ms: list[float] | None = None
    prompt_tokens_per_s: list[float] | None = None
    device: str | None = None
    peak_by_device_mib: dict[str, float] | None = None
    placement: dict[str, str] | None = None


@dataclass
class TransformersVerdict:
    status: str
    reasons: list[str]
    speedup: float
    correctness_ok: bool
    baseline_drift: float
    baseline: TransformersMeasurement
    candidate: TransformersMeasurement
    rollback: TransformersMeasurement
    gpu_telemetry: dict = field(default_factory=dict)


class GpuBusy(RuntimeError):
    """The free memory guard failed before or after a driver."""


def require_free(spec):
    busy = check_gpus_free(spec.devices, spec.min_free_mem_mib)
    if busy:
        raise GpuBusy(busy)


def run_transformers_subprocess(spec, work_dir, overlay_dir=None, *, bwrap=False):
    work = work_dir.resolve()
    if work.is_relative_to(spec.checkout):
        raise ValueError("driver directory inside checkout")
    work.mkdir(mode=0o700, parents=True)
    roots = [spec.source_root, Path(__file__).resolve().parents[3]]
    if overlay_dir is not None:
        overlay_dir = overlay_dir.resolve()
        roots.insert(0, overlay_dir)
    restricted = bwrap or isolated()
    companions = ()
    if restricted:
        packages = discover_companions(spec.python_bin, spec.source_root, "transformers", work_dir=work)
        companions = companion_mounts(work, overlay_dir, *packages.values(), python_bin=spec.python_bin)
        roots.extend(dict.fromkeys(p.parent for p in companions))
    env = worker_environment()
    env.update(PYTHONPATH=os.pathsep.join(map(str, roots)), CUDA_VISIBLE_DEVICES=",".join(spec.devices),
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO",
               TMPDIR=str(work), TOKENIZERS_PARALLELISM="false")
    python = str(Path(spec.python_bin).absolute()) if os.sep in spec.python_bin else spec.python_bin
    model = str(Path(spec.model_dir).absolute()) if Path(spec.model_dir).exists() else spec.model_dir
    out = work / "metrics.json"
    command = [
        python, "-B", "-m", "agent_framework.pilots.transformers_loop.bench_driver",
        "--model-dir", model, "--train-file", str(Path(spec.train_file).absolute()),
        "--num-prompts", str(spec.num_prompts), "--max-new-tokens", str(spec.max_new_tokens),
        "--device-map", spec.device_map, "--out", str(out),
    ]
    if spec.max_input_tokens is not None:
        command.extend(["--max-input-tokens", str(spec.max_input_tokens)])
    if spec.min_new_tokens:
        command.extend(["--min-new-tokens", str(spec.min_new_tokens)])
    if spec.early_stop_steady:
        command.extend(["--early-stop-steady", "--min-steady-prompts", str(spec.min_steady_prompts)])
    command, expected_code = launch_command(
        command, work, env, devices=spec.devices, restricted=restricted,
        readonly=(spec.source_root, overlay_dir, spec.model_dir, spec.train_file, *companions))
    require_free(spec)
    try:
        with (work / "driver.log").open("x") as log:
            subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, check=True, timeout=spec.timeout_s)
    finally:
        require_free(spec)
    verify_worker(expected_code)
    receipt = json.loads(out.read_bytes())
    receipt["from_driver"] = True
    return TransformersMeasurement(**receipt)


def _complete_prompts(spec, m):
    count = len(m.token_ids)
    if not m.early_stopped_steady:
        return count == spec.num_prompts
    return (
        spec.early_stop_steady and m.early_stopped_steady is True
        and spec.min_steady_prompts <= count == m.steady_prompts_observed < spec.num_prompts
        and len(m.prompt_tpot_ms or ()) == len(m.prompt_tokens_per_s or ()) == count
        and steady_decode(m.prompt_tpot_ms, m.prompt_tokens_per_s, spec.min_steady_prompts)
    )


def _errors(spec, m, root):
    if spec.devices and (not isinstance(m.device, str) or not m.device.startswith("cuda")):
        yield "cuda_unavailable"
    if m.from_driver is not True:
        yield "missing_driver_identity"
    if not m.transformers_file or Path(m.transformers_file).resolve() != root / "transformers/__init__.py":
        yield "source_mismatch"
    if (m.dtype not in ("torch.float16", "torch.bfloat16")
            or not isinstance(m.input_sha256, str) or len(m.input_sha256) != 64):
        yield "missing_execution_identity"
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0
               for x in (m.tokens_per_s, m.ttft_ms, m.peak_mem_mib)):
        yield "invalid_measurement"
    peaks = m.peak_by_device_mib
    devices = {f"cuda:{i}" for i in range(len(spec.devices))}
    if (not isinstance(peaks, dict) or not peaks or not isinstance(m.placement, dict)
            or not all(isinstance(v, str) for v in m.placement.values())
            or set(peaks) != set(m.placement.values()) or not set(peaks) <= devices
            or m.device not in peaks
            or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in peaks.values())
            or max(peaks.values()) != m.peak_mem_mib):
        yield "invalid_device_evidence"
    if (not isinstance(m.token_ids, list) or not _complete_prompts(spec, m)
            or not all(isinstance(row, list) and max(1, spec.min_new_tokens) <= len(row) <= spec.max_new_tokens
                       and all(type(i) is int and i >= 0 for i in row) for row in m.token_ids)):
        yield "invalid_token_ids"
    elif (not math.isfinite(m.tpot_ms) or m.tpot_ms < 0
          or m.tpot_ms == 0 and any(len(row) > 1 for row in m.token_ids)):
        yield "invalid_tpot"


def evaluate_transformers_bcb(spec, run_trial_fn, candidate_overlay):
    """Controls always come from the pristine checkout, even when chaining."""
    if candidate_overlay.resolve() == spec.source_root:
        raise ValueError("expected a separate candidate overlay")
    b1 = run_trial_fn(None)
    # Only the first control chooses the sample count. Even if it ran to completion,
    # a faster arm must not independently shorten the workload.
    fixed = spec
    if spec.early_stop_steady:
        stopped = b1.early_stopped_steady and isinstance(b1.token_ids, list) and _complete_prompts(spec, b1)
        n = len(b1.token_ids) if stopped else spec.num_prompts
        fixed = replace(spec, num_prompts=n, early_stop_steady=False)

    def replay(path):
        return run_trial_fn(path, fixed) if fixed is not spec else run_trial_fn(path)

    try:
        candidate = replay(candidate_overlay)
    finally:
        b2 = replay(None)
    arms = (b1, candidate, b2)
    roots = (spec.source_root, candidate_overlay.resolve(), spec.source_root)
    reasons = list(dict.fromkeys(error for arm, root, settings in zip(arms, roots, (spec, fixed, fixed))
                                 for error in _errors(settings, arm, root)))
    if (not b1.device == candidate.device == b2.device
            or not b1.placement == candidate.placement == b2.placement):
        reasons.append("device_mismatch")
    if not b1.dtype == candidate.dtype == b2.dtype:
        reasons.append("dtype_mismatch")
    if not b1.input_sha256 == candidate.input_sha256 == b2.input_sha256:
        reasons.append("input_mismatch")
    if b1.token_ids != b2.token_ids:
        reasons.append("unstable_baseline")
    speedup = drift = 0.0
    if not reasons:
        drift = abs(b1.tokens_per_s - b2.tokens_per_s) / b1.tokens_per_s
        speedup = candidate.tokens_per_s / ((b1.tokens_per_s + b2.tokens_per_s) / 2)
        if not math.isfinite(speedup):
            reasons.append("invalid_throughput")
        if drift > spec.max_baseline_drift:
            reasons.append("baseline_drift")
        elif inconclusive(speedup, paired_floor(b1.tokens_per_s, candidate.tokens_per_s, b2.tokens_per_s),
                          spec.min_speedup):
            reasons.append("inconclusive_speedup")
    invalid = bool(reasons)
    if candidate.token_ids != b1.token_ids:
        reasons.append("token_mismatch")
    correct = not reasons
    if not invalid and speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")
    status = "INVALID" if invalid else "REJECT" if reasons else "PASS"
    return TransformersVerdict(status, reasons, speedup, correct, drift, *arms)
