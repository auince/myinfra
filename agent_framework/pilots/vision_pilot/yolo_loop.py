"""Optimize an Ultralytics checkout with task-local planning and paired inference trials."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from agent_framework.pilots.worker_launch import isolated, launch_command, verify_worker, worker_environment

from agent_framework.env_snapshot import record_run_snapshot
from agent_framework.time_budget import parse_round_limit

from ..proposal_api import parse_json_reply
from ..qwen3_loop import transport
from ..source_overlay import is_allowed_package_file
from ..stage_gate import validate_screen_options
from ..unified_loop import (
    _cites_confirmation, _measure, _optimize, _traceback_excerpt,
    apply_proposal, run_unified_loop,
)
from .yolo_driver import evaluate_yolo_bcb


PIPELINE = "_pipeline/yolo_pipeline.py"
EXTRA_SOURCES = {PIPELINE: Path(__file__).resolve().parents[1] / "eval_pipelines/yolo_pipeline.py"}

DEFAULT_TARGETS = (
    "ultralytics/nn/modules/block.py", "ultralytics/nn/modules/conv.py",
    "ultralytics/nn/modules/head.py", "ultralytics/utils/ops.py", PIPELINE,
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

    def assessment_contract(self):
        return dict(primary_metric="fps", unit="images/s", direction="higher_is_better",
                    quality=dict(min_iou_match=self.min_iou_match, max_p95_regression=self.max_p95_regression),
                    coverage=dict(unique_images=self.num_images, batch_size=self.batch_size,
                                  confirmation_batch_size=self.confirm_batch_size),
                    timing="decoded image batch through final detections")

    def validate_confirmation(self, result):
        count = result.get("unique_images_verified")
        if type(count) is not int or count < self.num_images:
            raise ValueError("incomplete_image_coverage")

    def confirmation(self):
        if not self.confirm_repeats:
            return None
        batches = math.ceil(self.num_images / self.confirm_batch_size)
        return replace(self, repeats=max(batches, self.confirm_repeats), batch_size=self.confirm_batch_size,
                       timeout_s=self.confirm_timeout_s, early_stop_steady=True,
                       min_steady_batches=self.confirm_min_steady_batches, confirm_repeats=0)


def apply_overlay(source, proposal, overlay, targets=None):
    implicit = targets is None
    if implicit:
        targets = DEFAULT_TARGETS
    validate_scope(targets)
    apply_proposal(source, proposal, overlay, targets, "ultralytics", extra_sources=EXTRA_SOURCES,
                   allow_package_edits=implicit)


def validate_scope(targets, source=None):
    if source is not None and (source / PIPELINE).exists():
        raise ValueError("checkout shadows the frozen YOLO pipeline source")
    if not all(is_allowed_package_file(name, "ultralytics", EXTRA_SOURCES) for name in targets):
        raise ValueError("invalid YOLO target")


def run_yolo_subprocess(spec, work_dir, overlay_dir=None, *, bwrap=False):
    work = work_dir.resolve()
    if work.is_relative_to(spec.source_root):
        raise ValueError("driver directory inside checkout")
    work.mkdir(mode=0o700, parents=True)
    roots = [spec.source_root]
    if overlay_dir is not None:
        roots.insert(0, overlay_dir.resolve())
    env = worker_environment()
    env.update(PYTHONPATH=os.pathsep.join(map(str, roots)), CUDA_VISIBLE_DEVICES=",".join(spec.devices),
               PYTHONDONTWRITEBYTECODE="1", YOLO_CONFIG_DIR=str(work), HOME=str(work),
               YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", TMPDIR=str(work))
    python = str(Path(spec.python_bin).absolute()) if os.sep in spec.python_bin else spec.python_bin
    out = work / "metrics.json"
    # The driver and its mount table must agree even when a site aliases the data volume.
    weights = Path(spec.weights).resolve()
    images = Path(spec.images_dir).resolve() if spec.images_dir else None
    cmd = [
        python, "-B", str(Path(__file__).with_name("yolo_driver.py").resolve()),
        "--weights", str(weights), "--num-images", str(spec.num_images),
        "--imgsz", str(spec.imgsz), "--dtype", spec.dtype, "--warmup", str(spec.warmup),
        "--repeats", str(spec.repeats), "--batch-size", str(spec.batch_size),
        "--min-steady-batches", str(spec.min_steady_batches), "--out", str(out),
    ]
    if overlay_dir is not None:
        pipeline = roots[0] / PIPELINE
        if pipeline.is_file():
            cmd.extend(["--pipeline", str(pipeline)])
    if images:
        cmd.extend(["--images-dir", str(images)])
    if spec.early_stop_steady:
        cmd.append("--early-stop-steady")
    cmd, expected_code = launch_command(
        cmd, work, env, devices=spec.devices, readonly=(*roots, weights, images),
        restricted=bwrap or isolated())
    with (work / "driver.log").open("x") as log:
        try:
            subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, check=True, timeout=spec.timeout_s)
        except subprocess.CalledProcessError as exc:
            exc.stderr = _traceback_excerpt(work, exc)
            raise
    verify_worker(expected_code)
    return json.loads(out.read_bytes())


_parse_reply = parse_json_reply


def run_yolo_loop(spec: YoloWorkloadSpec, work_dir, config_dir, *, targets=None,
                  branches_per_wave=3, max_rounds=None, duration_s=None, grace_s=None, unlimited=False,
                  chain_best=False, api_retries=2, scheduler_queue=None, task_id="yolo",
                  clock=time.monotonic, workload_ref=None, adapter="yolo", device_pool: tuple[str, ...] | None = None):
    validate_scope(DEFAULT_TARGETS if targets is None else targets, spec.source_root)
    return run_unified_loop(
        spec, work_dir, config_dir, adapter=adapter, task_id=task_id, targets=targets,
        branches_per_wave=branches_per_wave, max_rounds=max_rounds, duration_s=duration_s,
        grace_s=grace_s, unlimited=unlimited, chain_best=chain_best, api_retries=api_retries,
        scheduler_queue=scheduler_queue, device_pool=device_pool, clock=clock, workload_ref=workload_ref,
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
    parser.add_argument("--targets")
    parser.add_argument("--branches-per-wave", type=int, default=3)
    parser.add_argument("--chain-best", action="store_true")
    parser.add_argument("--max-rounds", type=parse_round_limit)
    parser.add_argument("--duration")
    parser.add_argument("--unlimited", action="store_true")
    parser.add_argument("--grace-s", type=int)
    args = vars(parser.parse_args(argv))
    work, config = args.pop("run"), args.pop("config")
    requested = args.pop("targets")
    targets = tuple(t.strip() for t in requested.split(",")) if requested is not None else None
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
