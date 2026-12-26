"""Fresh interpreter per arm, with one logical GPU mapped to the leased index."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from agent_framework.pilots.worker_launch import (
    companion_mounts, extract_pipeline_env_overrides, isolated, launch_command, verify_worker,
    worker_environment, worker_overlay,
)

from ...task_registry import TaskAdapter
from ..paired import inconclusive, paired_floor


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
    confirm_timeout_s: float | None = field(default=None, kw_only=True)
    # Additional boundaries for files referenced by a manifest. These directories
    # are never themselves passed to the worker as mounts.
    resource_roots: tuple[Path, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        for k in ("source_root", "data", "model"):
            object.__setattr__(self, k, Path(getattr(self, k)).resolve())
        if not isinstance(self.resource_roots, (list, tuple)):
            raise ValueError("resource_roots must be an array of absolute directories")
        roots = []
        for value in self.resource_roots:
            if not isinstance(value, (str, Path)) or not Path(value).is_absolute():
                raise ValueError("expected an absolute resource root")
            directory = Path(value).resolve()
            if not directory.is_dir() or Path.home().resolve().is_relative_to(directory):
                raise ValueError("invalid or overly broad resource root")
            roots.append(directory)
        object.__setattr__(self, "resource_roots", tuple(dict.fromkeys(roots)))
        if (
            self.stage not in (1, 2)
            or len(self.devices) > 1
            or not 0 <= self.max_baseline_drift < 1
            or self.max_p95_ratio < 1
            or any(
                not math.isfinite(x) or x <= 0 for x in (self.min_speedup, self.max_p95_ratio, self.timeout_s)
            )
            or (
                self.confirm_timeout_s is not None
                and (not math.isfinite(self.confirm_timeout_s) or self.confirm_timeout_s <= 0)
            )
        ):
            raise ValueError("invalid stage, limits or single GPU binding")

    def confirmation(self):
        confirm_timeout = (
            self.confirm_timeout_s
            if self.confirm_timeout_s is not None
            else max(self.timeout_s, min(7200.0, max(self.timeout_s * 2.5, 5400.0)))
        )
        return replace(self, stage=2, timeout_s=confirm_timeout)

    def resource_file(self, reference):
        """Authorize a single manifest entry at both its worker path and host target."""
        if not isinstance(reference, str) or not reference or "\0" in reference:
            raise ValueError("expected a resource file path")
        base = self.data.parent
        path = base / reference
        if ".." in path.parts:
            raise ValueError("resource path uses parent traversal")
        # A manifest stored directly in a home directory must not implicitly
        # authorize the entire home tree. Explicit narrower roots still work.
        roots = self.resource_roots if Path.home().resolve().is_relative_to(base) else (base, *self.resource_roots)
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError("resource outside declared roots")
        target = path.resolve()
        if not any(target.is_relative_to(root) for root in roots):
            raise ValueError("resource target outside declared roots")
        if not target.is_file():
            raise ValueError("expected an existing regular resource file")
        # The launcher binds the resolved source to this name, as used by the driver.
        return path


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


def _has_ninja(python_bin: str) -> bool:
    """Check ninja in the target interpreter's bin directory first, then controller PATH."""
    path_env = os.environ.get("PATH", "")
    search_path = path_env
    if python_bin and "/" in str(python_bin):
        bin_dir = str(Path(python_bin).parent)
        search_path = f"{bin_dir}{os.pathsep}{path_env}" if path_env else bin_dir
    if shutil.which("ninja") is not None:
        return True
    return shutil.which("ninja", path=search_path) is not None


def _has_flashinfer_jit_toolchain(env: dict[str, str]) -> bool:
    """Check whether both ninja and nvcc are reachable inside the worker environment."""
    worker_path = env.get("PATH", "")
    if shutil.which("ninja", path=worker_path) is None:
        return False
    if shutil.which("nvcc", path=worker_path) is not None:
        return True
    for root in (env.get("CUDA_HOME"), env.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "bin/nvcc").is_file():
            return True
    return False


_BASELINE_VRAM_RETRY_SLEEP_S = 15.0


def _is_transient_vram_startup_error(log_path: Path) -> bool:
    """Detect vLLM startup free-memory race left behind by an exiting sibling process."""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > 8192:
                fh.seek(size - 8192)
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    return (
        "Free memory on device" in tail
        and "is less than desired GPU memory utilization" in tail
    )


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

    def readonly_inputs(self, spec):
        """Only explicit workload inputs. Manifest adapters may append individual files."""
        return (spec.data, spec.model)

    def extra_args(self, spec):
        return []

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False, extra_readonly=(), extra_cli=()):
        inputs = self.readonly_inputs(spec)
        work = Path(work_dir)
        if work.is_symlink():
            raise ValueError("unsafe arm directory")
        work.mkdir(parents=True, mode=0o700, exist_ok=True)
        if (work / "metrics.json").exists() or (work / "driver.log").exists():
            raise FileExistsError("arm directory already populated")
        work = work.resolve()
        root, pipeline = spec.source_root, None
        if overlay is not None:
            root, pipeline = worker_overlay(overlay, self.pipeline_file)
        restricted = bwrap or isolated() or pipeline is not None
        companions = ()
        if restricted:
            companions = companion_mounts(work, root if overlay is not None else None,
                                          *self.extra_packages(spec).values(), python_bin=spec.python_bin)
        roots = [root, Path(__file__).resolve().parents[3], *(p.parent for p in companions)]
        env = worker_environment()
        if "VLLM_USE_FLASHINFER_SAMPLER" not in env and not _has_flashinfer_jit_toolchain(env):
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
            PYTHONPATH=os.pathsep.join(map(str, dict.fromkeys(roots))),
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
            *extra_cli,
        ]
        if pipeline is not None:
            env.update(extract_pipeline_env_overrides(pipeline))
            cmd.extend(["--pipeline", str(pipeline)])
        created_tmp = _short_tmpdir(work)
        try:
            tmpdir = (created_tmp or work).resolve()
            env["TMPDIR"] = str(tmpdir)
            cmd, expected_code = launch_command(
                cmd, work, env, devices=spec.devices,
                readonly=(root, *inputs, *extra_readonly, *companions),
                restricted=restricted, scratch=tmpdir)
            for attempt in (1, 2):
                try:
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
                    break
                except subprocess.CalledProcessError:
                    log_file = work / "driver.log"
                    if (overlay is None and attempt == 1
                            and _is_transient_vram_startup_error(log_file)):
                        if log_file.exists():
                            log_file.replace(work / "driver.attempt1.log")
                        out.unlink(missing_ok=True)
                        time.sleep(_BASELINE_VRAM_RETRY_SLEEP_S)
                        continue
                    raise
        finally:
            if created_tmp is not None:
                shutil.rmtree(created_tmp, ignore_errors=True)
        verify_worker(expected_code)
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
        floor = paired_floor(controls[0], c[self.rate], controls[1],
                             lower_is_better=self.direction == "lower_is_better")
        result["paired_speedup_floor"] = floor
        ok = not reasons
        uncertain = ok and inconclusive(speed, floor, spec.min_speedup)
        if uncertain:
            reasons.append("inconclusive_speedup")
        if speed < spec.min_speedup:
            reasons.append("insufficient_speedup")
        return dict(
            result,
            status="INVALID" if uncertain or "unstable_baseline" in reasons else "REJECT" if reasons else "PASS",
            correctness_ok=ok,
            reasons=reasons,
            device=row["device"],
        )
