"""Compatibility entry point and worker launcher for the shared optimization loop."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from agent_framework.pilots.worker_launch import (
    companion_mounts, discover_companions, isolated, launch_command, verify_worker, worker_environment, worker_overlay,
)

from agent_framework.env_snapshot import record_run_snapshot
from agent_framework.time_budget import parse_round_limit

from ..proposal_api import parse_json_reply
from ..qwen3_loop import transport
from .adapter import DEFAULT_TARGETS, EXTRA_SOURCES, PIPELINE, YoloAdapter, YoloWorkloadSpec, validate_scope
from ..unified_loop import (
    _measure, _optimize, _traceback_excerpt,
    apply_proposal,
)
from .yolo_driver import evaluate_yolo_bcb


def apply_overlay(source, proposal, overlay, targets=None, *, extra_packages=None):
    implicit = targets is None
    if implicit:
        targets = DEFAULT_TARGETS
    validate_scope(targets, extra_packages=extra_packages)
    apply_proposal(source, proposal, overlay, targets, "ultralytics", extra_sources=EXTRA_SOURCES,
                   allow_package_edits=implicit, extra_packages=extra_packages)


def run_yolo_subprocess(spec, work_dir, overlay_dir=None, *, bwrap=False):
    work = work_dir.resolve()
    if work.is_relative_to(spec.source_root):
        raise ValueError("driver directory inside checkout")
    work.mkdir(mode=0o700, parents=True)
    roots = [spec.source_root]
    pipeline = None
    if overlay_dir is not None:
        overlay_dir, pipeline = worker_overlay(overlay_dir, Path(PIPELINE).name)
        roots.insert(0, overlay_dir)
    restricted = bwrap or isolated() or pipeline is not None
    companions = ()
    if restricted:
        packages = discover_companions(spec.python_bin, spec.source_root, "ultralytics", work_dir=work)
        companions = companion_mounts(work, overlay_dir, *packages.values(), python_bin=spec.python_bin)
    env = worker_environment()
    search = dict.fromkeys([*roots, *(p.parent for p in companions)])
    env.update(PYTHONPATH=os.pathsep.join(map(str, search)), CUDA_VISIBLE_DEVICES=",".join(spec.devices),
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
    if pipeline is not None:
        cmd.extend(["--pipeline", str(pipeline)])
    if images:
        cmd.extend(["--images-dir", str(images)])
    if spec.early_stop_steady:
        cmd.append("--early-stop-steady")
    cmd, expected_code = launch_command(
        cmd, work, env, devices=spec.devices, readonly=(*roots, weights, images, *companions),
        restricted=restricted)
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
                  clock=time.monotonic, workload_ref=None, adapter="yolo", device_pool: tuple[str, ...] | None = None,
                  max_stagnant_waves=12, live_observe=None, live_observe_delay_s=25.0,
                  live_observe_interval_s=60.0, max_live_consults_per_wave=2,
                  max_midflight_branches_per_wave=2, rolling_replenish=None, resume_from=None, memory_dir=None):
    validate_scope(DEFAULT_TARGETS if targets is None else targets, spec.source_root, YoloAdapter().extra_packages(spec))
    from ..unified_loop import run_unified_loop
    return run_unified_loop(
        spec, work_dir, config_dir, adapter=adapter, task_id=task_id, targets=targets,
        branches_per_wave=branches_per_wave, max_rounds=max_rounds, duration_s=duration_s,
        grace_s=grace_s, unlimited=unlimited, chain_best=chain_best, api_retries=api_retries,
        scheduler_queue=scheduler_queue, device_pool=device_pool, clock=clock, workload_ref=workload_ref,
        snapshot_fn=record_run_snapshot, measure_fn=_measure, max_stagnant_waves=max_stagnant_waves,
        live_observe=live_observe, live_observe_delay_s=live_observe_delay_s,
        live_observe_interval_s=live_observe_interval_s, max_live_consults_per_wave=max_live_consults_per_wave,
        max_midflight_branches_per_wave=max_midflight_branches_per_wave, rolling_replenish=rolling_replenish, resume_from=resume_from, memory_dir=memory_dir,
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
