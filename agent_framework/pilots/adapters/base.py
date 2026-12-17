"""Fresh interpreter per arm, with one logical GPU mapped to the leased index."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from ...task_registry import TaskAdapter


@dataclass(frozen=True)
class Workload:
    source_root: Path
    data: str
    model: str
    stage: int = 1
    devices: tuple[str, ...] = ("0",)
    python_bin: str = sys.executable
    min_speedup: float = 1.02
    screen_min_speedup: float | None = None
    timeout_s: float = 7200
    max_p95_ratio: float = 1.05
    max_baseline_drift: float = 0.10

    def __post_init__(self):
        for k in ("source_root", "data", "model"):
            object.__setattr__(self, k, Path(getattr(self, k)).resolve())
        if (
            self.stage not in (1, 2)
            or len(self.devices) > 1
            or not 0 <= self.max_baseline_drift < 1
            or self.max_p95_ratio < 1
            or any(
                not math.isfinite(x) or x <= 0 for x in (self.min_speedup, self.max_p95_ratio, self.timeout_s)
            )
        ):
            raise ValueError("invalid stage, limits or single GPU binding")

    def confirmation(self):
        return replace(self, stage=2)


def number(x, positive=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (positive and not x):
        raise ValueError("invalid metric")
    return x


def mean(a, b):
    return (a + b) / 2


def _short_tmpdir(work):
    """Leave room for multiprocessing AF_UNIX socket names inside deep arm paths."""
    if len(str(work)) <= 64:
        return None
    name = f"myi_{hashlib.sha256(os.fsencode(work)).hexdigest()[:10]}"
    for parent in (os.environ.get("TMPDIR"), "/tmp"):
        if not parent:
            continue
        try:
            base = Path(parent).resolve()
            candidate = base / name
            if len(str(candidate)) > 64:
                continue
            base.mkdir(parents=True, exist_ok=True)
            candidate.mkdir(mode=0o700)
        except OSError:
            # Never reuse or remove a directory owned by another run.
            continue
        return candidate.resolve()
    return None


class DriverAdapter(TaskAdapter):
    spec_type = Workload
    pipeline_file: str | None = None
    direction = "higher_is_better"

    def assessment_contract(self, spec):
        confirmation = self.stage2_spec(spec)
        return dict(primary_metric=self.rate, unit=self.unit, direction=self.direction,
                    min_speedup=spec.min_speedup, max_baseline_drift=spec.max_baseline_drift,
                    stages=dict(stage1_screen=self.coverage(spec),
                                stage2_realistic=self.coverage(confirmation) if confirmation else None),
                    quality=self.quality_limits(spec), execution=self.execution,
                    pipeline=f"_pipeline/{self.pipeline_file}" if self.pipeline_file else None)

    def extra_sources(self, spec):
        if not self.pipeline_file:
            return {}
        path = Path(__file__).resolve().parents[1] / "eval_pipelines" / self.pipeline_file
        return {f"_pipeline/{self.pipeline_file}": path}

    def targets(self, spec, requested):
        if requested is None and self.pipeline_file:
            return (*self.default_targets, f"_pipeline/{self.pipeline_file}")
        return super().targets(spec, requested)

    def package(self, spec):
        return self.default_targets[0].split("/")[0]

    def validate(self, spec, targets):
        super().validate(spec, targets)
        if not spec.data.exists() or not spec.model.exists():
            raise ValueError("expected local data and weights")

    def snapshot_inputs(self, spec):
        return {"data": str(spec.data), "model": str(spec.model)}

    def extra_args(self, spec):
        return []

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False):
        work = Path(work_dir).resolve()
        work.mkdir(parents=True, mode=0o700)
        root = Path(overlay or spec.source_root).resolve()
        env = {
            k: os.environ[k]
            for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "HF_HOME",
                      "OMP_NUM_THREADS", "VLLM_USE_FLASHINFER_SAMPLER")
            if k in os.environ
        }
        if "VLLM_USE_FLASHINFER_SAMPLER" not in env and shutil.which("ninja") is None:
            env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        env.update(
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            HOME=str(work),
            XDG_CACHE_HOME=str(work / "xdg"),
            TRITON_CACHE_DIR=str(work / "triton"),
            CUDA_CACHE_PATH=str(work / "cuda"),
            MPLCONFIGDIR=str(work / "mpl"),
            VLLM_NO_USAGE_STATS="1",
            PYTHONPATH=os.pathsep.join(map(str, (root, Path(__file__).resolve().parents[3]))),
            CUDA_VISIBLE_DEVICES=",".join(spec.devices),
            HF_HUB_OFFLINE="1",
            TORCHINDUCTOR_CACHE_DIR=str(work / "cache"),
            VLLM_CACHE_ROOT=str(work / "vllm-cache"),
        )
        out = work / "metrics.json"
        python = str(Path(spec.python_bin).absolute()) if "/" in spec.python_bin else spec.python_bin
        cmd = [
            python,
            "-B",
            "-m",
            "agent_framework.pilots.eval_drivers." + self.driver,
            "--model",
            str(spec.model),
            "--data",
            str(spec.data),
            "--stage",
            str(spec.stage),
            "--out",
            str(out),
            "--device",
            "cuda:0" if spec.devices else "cpu",
            "--package",
            self.package(spec),
            "--root",
            str(root),
            *self.extra_args(spec),
        ]
        if overlay is not None and self.pipeline_file:
            candidate_pipe = root / "_pipeline" / self.pipeline_file
            if candidate_pipe.is_file():
                cmd.extend(["--pipeline", str(candidate_pipe)])
        created_tmp = _short_tmpdir(work)
        try:
            tmpdir = (created_tmp or work).resolve()
            env["TMPDIR"] = str(tmpdir)
            if bwrap:
                cmd = [
                    "bwrap",
                    "--die-with-parent",
                    "--unshare-net",
                    "--unshare-pid",
                    "--ro-bind",
                    "/",
                    "/",
                    "--dev-bind",
                    "/dev",
                    "/dev",
                    "--proc",
                    "/proc",
                    "--bind",
                    str(work),
                    str(work),
                    *(["--bind", str(tmpdir), str(tmpdir)] if tmpdir != work else []),
                    "--",
                    *cmd,
                ]
            with (work / "driver.log").open("x") as log:
                subprocess.run(
                    cmd,
                    cwd=work,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=spec.timeout_s,
                )
        finally:
            if created_tmp is not None:
                shutil.rmtree(created_tmp, ignore_errors=True)
        return json.loads(out.read_bytes())

    def judge_bcb(self, spec, trial, overlay):
        rows = []
        for path in (None, overlay, None):
            row = trial(path)
            if row["device"] != ("cuda:0" if spec.devices else "cpu"):
                raise ValueError("unexpected device")
            rows.append(self.metrics(spec, row))
        a, c, b = rows
        result, reasons = self.compare(spec, a, c, b)
        controls = [number(r[self.rate], True) for r in (a, b)]
        drift = abs(controls[0] - controls[1]) / mean(*controls)
        unstable = result.setdefault("unstable_fields", [])
        if drift > spec.max_baseline_drift:
            unstable.append(self.rate)
        if unstable and "unstable_baseline" not in reasons:
            reasons.insert(0, "unstable_baseline")
        result.update(primary_metric=self.rate, metric_unit=self.unit, baseline_drift=drift,
                      baseline_metric=controls[0], rollback_metric=controls[1], candidate_metric=c[self.rate])
        speed = number(result["speedup"], True)
        ok = not reasons
        if speed < spec.min_speedup:
            reasons.append("insufficient_speedup")
        return dict(
            result,
            status="INVALID" if "unstable_baseline" in reasons else "REJECT" if reasons else "PASS",
            correctness_ok=ok,
            reasons=reasons,
            device=row["device"],
        )
