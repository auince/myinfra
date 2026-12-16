"""Optimize an Ultralytics checkout with task-local planning and paired inference trials."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from agent_framework.env_snapshot import record_run_snapshot
from agent_framework.time_budget import parse_round_limit

from ..proposal_api import parse_json_reply
from ..qwen3_loop import transport
from ..stage_gate import validate_screen_options
from ..unified_loop import (
    InvalidReceipt as _InvalidReceipt, _cites_confirmation, _measure, _optimize, _safe_json,
    apply_proposal, run_unified_loop,
)
from .pilot import VisionWorkloadSpec, _numeric_check, compare_detections
from .yolo_driver import steady


DEFAULT_TARGETS = (
    "ultralytics/nn/modules/block.py", "ultralytics/nn/modules/conv.py",
    "ultralytics/nn/modules/head.py", "ultralytics/utils/ops.py",
)


@dataclass(frozen=True)
class YoloWorkloadSpec:
    ultralytics_repo: str
    weights: str
    images_dir: str | None = None
    python_bin: str = sys.executable
    devices: tuple[str, ...] = ("0",)
    num_images: int = 8
    imgsz: int = 640
    dtype: str = "auto"
    warmup: int = 3
    repeats: int = 15
    batch_size: int = 1
    timeout_s: float = 420
    early_stop_steady: bool = False
    min_steady_batches: int = 6
    confirm_repeats: int = 60
    confirm_batch_size: int = 4
    confirm_min_steady_batches: int = 6
    confirm_timeout_s: float = 900
    min_iou_match: float = 0.98
    max_p95_regression: float = 0.25
    allow_empty_detections: bool = False
    min_speedup: float = 1.02
    screen_min_speedup: float | None = None

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)
        if (self.dtype not in ("auto", "fp16", "fp32") or self.warmup < 0
                or not self.devices or not all(d.isdecimal() for d in self.devices)
                or min(self.num_images, self.imgsz, self.repeats, self.batch_size,
                       self.min_steady_batches, self.confirm_batch_size, self.confirm_min_steady_batches) < 1
                or not 0 <= self.max_p95_regression < math.inf
                or type(self.allow_empty_detections) is not bool
                or self.confirm_repeats < 0 or not 0 < self.min_iou_match <= 1
                or not all(math.isfinite(x) and x > 0 for x in (
                    self.timeout_s, self.confirm_timeout_s, self.min_speedup))):
            raise ValueError("invalid YOLO workload")

    @property
    def source_root(self):
        return Path(self.ultralytics_repo).resolve()

    def confirmation(self):
        if not self.confirm_repeats:
            return None
        batches = math.ceil(self.num_images / self.confirm_batch_size)
        return replace(self, repeats=max(batches, self.confirm_repeats), batch_size=self.confirm_batch_size,
                       timeout_s=self.confirm_timeout_s, early_stop_steady=True,
                       min_steady_batches=self.confirm_min_steady_batches, confirm_repeats=0)


def apply_overlay(source, proposal, overlay, targets=DEFAULT_TARGETS):
    apply_proposal(source, proposal, overlay, targets, "ultralytics")


def _settings(spec):
    return dict(repeats=spec.repeats, batch_size=spec.batch_size, timeout_s=spec.timeout_s,
                early_stop_steady=spec.early_stop_steady, min_steady_batches=spec.min_steady_batches)


def run_yolo_subprocess(spec, work_dir, overlay_dir=None, *, bwrap=False):
    work = work_dir.resolve()
    if work.is_relative_to(spec.source_root):
        raise ValueError("driver directory inside checkout")
    work.mkdir(mode=0o700, parents=True)
    roots = [spec.source_root]
    if overlay_dir is not None:
        roots.insert(0, overlay_dir.resolve())
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME") if k in os.environ}
    env.update(PYTHONPATH=os.pathsep.join(map(str, roots)), CUDA_VISIBLE_DEVICES=",".join(spec.devices),
               PYTHONDONTWRITEBYTECODE="1", YOLO_CONFIG_DIR=str(work), HOME=str(work),
               YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", TMPDIR=str(work))
    python = str(Path(spec.python_bin).absolute()) if os.sep in spec.python_bin else spec.python_bin
    out = work / "metrics.json"
    cmd = [
        python, "-B", str(Path(__file__).with_name("yolo_driver.py").resolve()),
        "--weights", str(Path(spec.weights).resolve()), "--num-images", str(spec.num_images),
        "--imgsz", str(spec.imgsz), "--dtype", spec.dtype, "--warmup", str(spec.warmup),
        "--repeats", str(spec.repeats), "--batch-size", str(spec.batch_size),
        "--min-steady-batches", str(spec.min_steady_batches), "--out", str(out),
    ]
    if spec.images_dir:
        cmd.extend(["--images-dir", str(Path(spec.images_dir).resolve())])
    if spec.early_stop_steady:
        cmd.append("--early-stop-steady")
    if bwrap:
        cmd = ["bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/",
               "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--bind", str(work), str(work),
               "--", *cmd]
    with (work / "driver.log").open("x") as log:
        subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, check=True, timeout=spec.timeout_s)
    return json.loads(out.read_bytes())


def _validate_arm(spec, receipt, root):
    if Path(receipt["ultralytics_file"]).resolve() != root / "ultralytics/__init__.py":
        raise _InvalidReceipt("source_mismatch")
    if spec.devices and receipt.get("device") != "cuda:0":
        raise _InvalidReceipt("cuda_unavailable")
    expected = "fp16" if spec.dtype == "auto" else spec.dtype
    if (receipt["dtype"] != expected or len(receipt["input_sha256"]) != 64
            or receipt["num_images"] != spec.num_images):
        raise _InvalidReceipt("execution_identity")
    samples = receipt["sample_ms"]
    n = len(samples)
    if (not 0 < n <= spec.repeats or receipt["steady_batches_observed"] != n
            or receipt["early_stopped_steady"] is not (n < spec.repeats)
            or not all(math.isfinite(v) and v > 0 for v in samples)
            or n < spec.repeats and not (spec.early_stop_steady and steady(samples, spec.min_steady_batches))):
        raise _InvalidReceipt("invalid_sampling")
    verified = min(spec.num_images, n * spec.batch_size)
    if (type(receipt.get("unique_images_verified")) is not int or receipt["unique_images_verified"] != verified
            or (not spec.confirm_repeats or n < spec.repeats) and verified < spec.num_images):
        raise _InvalidReceipt("incomplete_image_coverage")
    median = statistics.median(samples)
    if (not math.isclose(receipt["p50_ms"], median)
            or not math.isclose(receipt["p95_ms"], sorted(samples)[math.ceil(n * 0.95) - 1])
            or not math.isclose(receipt["fps"], spec.batch_size * n * 1000 / sum(samples))
            or not 0 <= receipt["peak_mem_mib"] < math.inf):
        raise _InvalidReceipt("invalid_measurement")
    batches = receipt["detections"]
    if len(batches) != n or any(len(batch) != spec.batch_size for batch in batches):
        raise _InvalidReceipt("incomplete_detections")
    for batch in batches:
        for rows in batch:
            for row in rows:
                if (len(row) != 6 or not all(math.isfinite(v) for v in row)
                        or not 0 <= row[4] <= 1 or int(row[5]) != row[5] or row[5] < 0):
                    raise _InvalidReceipt("invalid_detection")


def _compare(spec, reference, candidate):
    numeric = VisionWorkloadSpec("YOLO", min_iou_match=spec.min_iou_match, min_speedup=spec.min_speedup)
    reasons = []
    worst, match = 0.0, 1.0
    left, right = reference["detections"], candidate["detections"]
    numeric_ok = True
    for a, b in zip(left, right, strict=True):
        for ref, cand in zip(a, b, strict=True):
            ok, error = _numeric_check(ref, cand, numeric)
            numeric_ok &= ok
            worst = max(worst, error)
            match = min(match, compare_detections(ref, cand, iou_threshold=spec.min_iou_match))
    if not numeric_ok:
        reasons.append("numeric_mismatch")
    if match < 1.0:
        reasons.append("detection_iou_mismatch")
    return reasons, match, worst


def evaluate_yolo_bcb(spec, trial, overlay):
    b1 = trial(None)
    _validate_arm(spec, b1, spec.source_root)
    fixed = (replace(spec, repeats=len(b1["sample_ms"]), early_stop_steady=False)
             if spec.early_stop_steady else spec)

    def replay(path):
        return trial(path, fixed) if fixed is not spec else trial(path)

    try:
        candidate = replay(overlay)
    finally:
        b2 = replay(None)
    _validate_arm(fixed, candidate, overlay)
    _validate_arm(fixed, b2, spec.source_root)
    for field in ("dtype", "device", "input_sha256", "num_images"):
        if not b1[field] == candidate[field] == b2[field]:
            raise _InvalidReceipt(f"{field}_mismatch")
    drift = abs(b1["fps"] - b2["fps"]) / b1["fps"]
    speedup = candidate["fps"] / ((b1["fps"] + b2["fps"]) / 2)
    reasons, match, worst = _compare(spec, b1, candidate)
    observed = sum(len(rows) for batch in candidate["detections"] for rows in batch)
    if not observed and not spec.allow_empty_detections:
        reasons.append("empty_detections")
    correct = not reasons
    p95 = (b1["p95_ms"] + b2["p95_ms"]) / 2
    if candidate["p95_ms"] > p95 * (1 + spec.max_p95_regression):
        reasons.append("p95_regression")
    unstable = bool(_compare(spec, b1, b2)[0])
    if unstable:
        reasons.append("unstable_baseline")
    if drift > 0.15:
        reasons.append("baseline_drift")
    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")
    status = "INVALID" if unstable or drift > 0.15 else "REJECT" if reasons else "PASS"
    metrics = {k: candidate[k] for k in ("fps", "p50_ms", "p95_ms", "peak_mem_mib", "device", "dtype",
                                         "steady_batches_observed")}
    metrics["early_stopped_steady"] = b1["early_stopped_steady"]
    metrics.update(detections_observed=observed, baseline_p95_ms=p95,
                   unique_images_verified=candidate["unique_images_verified"])
    return _safe_json(dict(**_settings(spec), **metrics, status=status, reasons=reasons, speedup=speedup,
                           baseline_drift=drift, baseline_fps=b1["fps"], rollback_fps=b2["fps"],
                           correctness_ok=correct and not unstable, iou_match=match, max_abs_err=worst))


_parse_reply = parse_json_reply


def run_yolo_loop(spec: YoloWorkloadSpec, work_dir, config_dir, *, targets=DEFAULT_TARGETS,
                  branches_per_wave=3, max_rounds=None, duration_s=None, grace_s=None, unlimited=False,
                  chain_best=False, api_retries=2, scheduler_queue=None, task_id="yolo",
                  clock=time.monotonic, workload_ref=None, adapter="yolo"):
    return run_unified_loop(
        spec, work_dir, config_dir, adapter=adapter, task_id=task_id, targets=targets,
        branches_per_wave=branches_per_wave, max_rounds=max_rounds, duration_s=duration_s,
        grace_s=grace_s, unlimited=unlimited, chain_best=chain_best, api_retries=api_retries,
        scheduler_queue=scheduler_queue, clock=clock, workload_ref=workload_ref,
        snapshot_fn=record_run_snapshot, measure_fn=_measure,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--work-dir", type=Path, required=True)
    parser.add_argument("--config", "--config-dir", type=Path, required=True)
    parser.add_argument("--ultralytics-repo", required=True)
    parser.add_argument("--weights", required=True, help="local detection weights")
    parser.add_argument("--images-dir")
    parser.add_argument("--python", dest="python_bin", default=sys.executable)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--dtype", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--allow-empty-detections", action="store_true")
    parser.add_argument("--max-p95-regression", type=float, default=0.25)
    parser.add_argument("--early-stop-steady", action="store_true")
    for name in ("num_images", "imgsz", "warmup", "repeats", "batch_size", "min_steady_batches",
                 "confirm_repeats", "confirm_batch_size", "confirm_min_steady_batches"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(YoloWorkloadSpec, name))
    for name in ("timeout_s", "confirm_timeout_s", "min_speedup", "screen_min_speedup", "min_iou_match"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(YoloWorkloadSpec, name))
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--branches-per-wave", type=int, default=3)
    parser.add_argument("--chain-best", action="store_true")
    parser.add_argument("--max-rounds", type=parse_round_limit)
    parser.add_argument("--duration")
    parser.add_argument("--unlimited", action="store_true")
    parser.add_argument("--grace-s", type=int)
    args = vars(parser.parse_args(argv))
    work, config = args.pop("run"), args.pop("config")
    targets = tuple(t.strip() for t in args.pop("targets").split(","))
    args["devices"] = tuple(d.strip() for d in args["devices"].split(","))
    duration = args.pop("duration")
    options = {name: args.pop(name) for name in ("branches_per_wave", "max_rounds", "grace_s", "chain_best", "unlimited")}
    try:
        summary = run_yolo_loop(YoloWorkloadSpec(**args), work, config, targets=targets,
                                duration_s=duration, **options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
