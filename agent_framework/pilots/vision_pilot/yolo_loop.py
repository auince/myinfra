"""Optimize an Ultralytics checkout with task-local planning and paired inference trials."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from agent_framework.director_chat import ack_guidance, clean_text, peek_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import HardwareLeaseQueue, run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.time_budget import TimeBudgetController, loop_budget, parse_round_limit

from ..grpo_loop.loop import _device_context, _outline_source, _read_window, _safe_json
from ..proposal_api import _Expired, _admit, complete_with_retry, parse_json_reply, provider_failure_limit
from ..qwen3_loop import transport
from ..source_overlay import apply_overlay as _apply_overlay, validate_targets
from ..stage_gate import escalation_reason, request_decision, retry_suffix, screen_threshold, validate_screen_options
from .pilot import VisionWorkloadSpec, _numeric_check, compare_detections
from .prompts import YOLO_DIRECTOR_PROMPT, YOLO_OPTIMIZER_PROMPT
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
    min_speedup: float = 1.02
    screen_min_speedup: float | None = None

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)
        if (self.dtype not in ("auto", "fp16", "fp32") or self.warmup < 0
                or not self.devices or not all(d.isdecimal() for d in self.devices)
                or min(self.num_images, self.imgsz, self.repeats, self.batch_size,
                       self.min_steady_batches, self.confirm_batch_size, self.confirm_min_steady_batches) < 1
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
        return replace(self, repeats=self.confirm_repeats, batch_size=self.confirm_batch_size,
                       timeout_s=self.confirm_timeout_s, early_stop_steady=True,
                       min_steady_batches=self.confirm_min_steady_batches, confirm_repeats=0)


def apply_overlay(source, proposal, overlay, targets=DEFAULT_TARGETS):
    patch = dict(proposal)
    for key in ("diagnosis", "rationale"):
        if not isinstance(patch.pop(key, ""), str):
            raise ValueError("invalid proposal text")
    _apply_overlay(source, patch, overlay, targets, package_name="ultralytics")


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


class _InvalidReceipt(ValueError):
    """A fixed, non-sensitive diagnosis suitable for the Director."""


def _validate_arm(spec, receipt, root):
    if Path(receipt["ultralytics_file"]).resolve() != root / "ultralytics/__init__.py":
        raise _InvalidReceipt("source_mismatch")
    expected = spec.dtype
    if expected == "auto":
        expected = "fp16" if receipt["device"] == "cuda:0" else "fp32"
    if (receipt["device"] not in ("cuda:0", "cpu") or receipt["dtype"] != expected
            or len(receipt["input_sha256"]) != 64 or not 1 <= receipt["num_images"] <= spec.num_images):
        raise _InvalidReceipt("execution_identity")
    samples = receipt["sample_ms"]
    n = len(samples)
    if (not 0 < n <= spec.repeats or receipt["steady_batches_observed"] != n
            or receipt["early_stopped_steady"] is not (n < spec.repeats)
            or not all(math.isfinite(v) and v > 0 for v in samples)
            or n < spec.repeats and not (spec.early_stop_steady and steady(samples, spec.min_steady_batches))):
        raise _InvalidReceipt("invalid_sampling")
    median = statistics.median(samples)
    if (not math.isclose(receipt["p50_ms"], median)
            or not math.isclose(receipt["p95_ms"], sorted(samples)[math.ceil(n * 0.95) - 1])
            or not math.isclose(receipt["fps"], spec.batch_size * 1000 / median)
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
    drift = abs(b1["p50_ms"] - b2["p50_ms"]) / b1["p50_ms"]
    speedup = (b1["p50_ms"] + b2["p50_ms"]) / (2 * candidate["p50_ms"])
    reasons, match, worst = _compare(spec, b1, candidate)
    correct = not reasons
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
    metrics["detections_observed"] = sum(len(rows) for batch in candidate["detections"] for rows in batch)
    return _safe_json(dict(**_settings(spec), **metrics, status=status, reasons=reasons, speedup=speedup,
                           baseline_drift=drift, baseline_fps=b1["fps"], rollback_fps=b2["fps"],
                           correctness_ok=correct and not unstable, iou_match=match, max_abs_err=worst))


_parse_reply = parse_json_reply


def _complete(config, traces, label, prompt, context, controller, api_retries, *, allow_reads=False):
    if controller:
        context["time_budget"] = controller.snapshot_dict()
    ids = peek_guidance(traces.parent, context)
    prompt += json.dumps(context, ensure_ascii=False, allow_nan=False)
    answer = complete_with_retry(
        config, prompt, traces / label, controller, api_retries,
        on_success=lambda: ack_guidance(traces.parent, ids, context["round"], context.get("node_id")),
    )
    return parse_json_reply(answer, allow_reads=allow_reads)


def _optimize(config, traces, source, targets, context, controller, api_retries):
    files = {name: (source / name).read_text(encoding="utf-8") for name in targets}
    if sum(map(len, files.values())) <= 45_000:
        context["sources"] = files
    else:
        context["outlines"] = {name: _outline_source(text) for name, text in files.items()}
    context["windows"] = []
    for turn in range(1, 5):
        label = f"optimizer_{context['node_id']}{retry_suffix(context)}_turn_{turn}"
        data = _complete(config, traces, label, YOLO_OPTIMIZER_PROMPT, context, controller,
                         api_retries, allow_reads=True)
        if data.get("action") != "read":
            return data
        for window in data["requests"]:
            name = window["file"]
            if name not in files:
                raise ValueError("unapproved source window")
            lines = _read_window(source, name, window["start_line"], window["end_line"])
            context["windows"].append(dict(file=name, lines=lines))
    raise ValueError("too many source requests")


def _measure(spec, root, overlay, node, label, queue, bwrap, controller, clock):
    def evaluate():
        _admit(controller)
        arms = iter(("b1", "c", "b2"))

        power = GpuPowerMonitor(spec.devices)

        def trial(path, settings=spec):
            arm = root / next(arms)
            if path is None:
                return run_yolo_subprocess(settings, arm, path, bwrap=bwrap)
            with power:
                return run_yolo_subprocess(settings, arm, path, bwrap=bwrap)

        start = clock()
        result = evaluate_yolo_bcb(spec, trial, overlay)
        result["gpu_telemetry"] = power.summary()
        if controller:
            controller.record_trial(clock() - start)
        return result

    _admit(controller)
    return run_experiment(queue, node["task_id"], node["node_id"], node["parent_ids"],
                          label, spec.devices, evaluate)


def _cites_confirmation(history, reason):
    return any(
        isinstance(r.get("stage2_realistic"), dict)
        and r["stage2_realistic"].get("status") in ("PASS", "REJECT")
        and r.get("node_id")
        and re.search(rf"(?<![A-Za-z0-9_]){re.escape(r['node_id'])}(?![A-Za-z0-9_])", reason)
        for r in history
    )


def run_yolo_loop(spec: YoloWorkloadSpec, work_dir, config_dir, *, targets=DEFAULT_TARGETS,
                  branches_per_wave=3, max_rounds=None, duration_s=None, grace_s=None, unlimited=False,
                  chain_best: bool = False, api_retries: int = 2,
                  scheduler_queue: HardwareLeaseQueue | None = None, task_id="yolo", clock=time.monotonic):
    """Plan waves from qualified parents. Each round consumes one branch slot."""
    work, config = Path(work_dir).resolve(), Path(config_dir)
    if work.is_relative_to(spec.source_root) or spec.source_root.is_relative_to(work):
        raise ValueError("keep run and checkout directories separate")
    if run_populated(work):
        raise FileExistsError("run directory already populated")
    if type(branches_per_wave) is not int or branches_per_wave < 1:
        raise ValueError("expected positive branches_per_wave")
    if type(api_retries) is not int or api_retries < 0:
        raise ValueError("expected nonnegative api_retries")
    duration_s, max_rounds, unlimited = loop_budget(duration_s, max_rounds, unlimited)
    validate_targets(spec.source_root, targets, "ultralytics")
    controller = (TimeBudgetController(duration_s, grace_s=grace_s, clock=clock)
                  if duration_s is not None else None)
    allocator = NodeIdAllocator(task_id)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    journal = work / "journal.jsonl"
    journal.touch(mode=0o600, exist_ok=False)
    allocator.write_lineage(work / "lineage.json")
    confirmation = spec.confirmation()
    threshold = screen_threshold(spec.min_speedup, confirmation, spec.screen_min_speedup)
    staged = dict(stage1_screen=dict(**_settings(spec), screen_min_speedup=threshold),
                  stage2_realistic=_settings(confirmation) if confirmation else None)
    workload = dict(max_rounds=max_rounds, unlimited=unlimited, task_id=task_id, branches_per_wave=branches_per_wave,
                    num_images=spec.num_images, imgsz=spec.imgsz, dtype=spec.dtype, warmup=spec.warmup, target_files=targets,
                    min_iou_match=spec.min_iou_match, min_speedup=spec.min_speedup,
                    chain_best=chain_best, staged_verification=staged)
    snapshot = record_run_snapshot(
        work, track="yolo", python_bin=spec.python_bin, devices=spec.devices,
        repo_dirs={"ultralytics": spec.source_root}, source_root=spec.source_root,
        sandbox={"isolation_mode": "isolated_overlay_subprocess"},
        workload=dict(**workload, weights=spec.weights, images_dir=spec.images_dir,
                      **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = snapshot.get("sandbox", {}).get("bwrap_usable") is True
    hardware = _device_context(snapshot, spec.devices)
    history, counts = [], Counter()
    parents = {"base": spec.source_root}
    best_id, best_speedup = "base", 0.0
    wave = 0

    def monitor(termination=None):
        summary = dict(task_id=task_id, rounds_run=len(history), passes=counts["PASS"],
                       rejects=counts["REJECT"], invalids=counts["INVALID"],
                       screen_only=counts["SCREEN_ONLY"], termination=termination,
                       best_node_id=best_id, best_speedup=best_speedup,
                       best_overlay=str(parents[best_id].relative_to(work)) if best_id != "base" else None)
        if controller:
            summary["time_budget"] = controller.snapshot_dict()
        write_env_snapshot(work / "monitor.json", summary)
        return summary

    def record(row):
        nonlocal termination
        history.append(_safe_json(row))
        counts[row["status"]] += 1
        if row["node_id"] is not None:
            write_env_snapshot(work / row["node_id"] / "verdict.json", history[-1])
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(history[-1], allow_nan=False) + "\n")
        if provider_failure_limit(history):
            termination = "provider_failed"
        monitor()

    monitor()
    termination = "max_rounds"
    while termination == "max_rounds" and (max_rounds is None or len(history) < max_rounds):
        wave += 1
        slots = branches_per_wave if max_rounds is None else min(branches_per_wave, max_rounds - len(history))
        context = dict(task_id=task_id, round=len(history) + 1, wave=wave, branches_per_wave=slots, hardware=hardware,
                       workload=workload, history=history[-12:], best_node_id=best_id,
                       eligible_parents=[best_id] if chain_best else list(parents))
        try:
            def consult(ctx):
                return _complete(config, traces, f"director_{wave:04d}{retry_suffix(ctx)}",
                                 YOLO_DIRECTOR_PROMPT, ctx, controller, api_retries)

            plan = request_decision(consult, context, history)
            validate_screen_options(plan)
            parent_id, branches = plan["parent_id"], plan["branches"]
            if (parent_id not in parents or not isinstance(branches, list)
                    or not isinstance(plan.get("reason"), str) or not plan["reason"].strip()):
                raise ValueError("invalid director plan")
            if plan["action"] == "stop" and not branches:
                if not _cites_confirmation(history, plan["reason"]):
                    raise ValueError("stop requires confirmation evidence")
                termination = "director"
                break
            if plan["action"] != "branch" or not branches or not all(
                isinstance(b, dict) and set(b) == {"focus", "hypothesis", "instructions"}
                and all(isinstance(v, str) and v.strip() for v in b.values())
                for b in branches
            ):
                raise ValueError("invalid director branches")
        except _Expired:
            termination = "time_budget"
            break
        except transport.TransportError as exc:
            if str(exc) in transport.PERMANENT_ERRORS:
                termination = "provider_failed"
            # Planning failed before a branch could be allocated.
            record(dict(task_id=task_id, wave=wave, round=len(history) + 1, node_id=None,
                        status="INVALID", promoted=False, reasons=["provider_failed"], speedup=0.0,
                        stage1_screen=None, stage2_realistic=None))
            continue
        except (ValueError, TypeError, KeyError, OSError) as exc:
            if isinstance(exc, ValueError):
                record(dict(task_id=task_id, wave=wave, round=len(history) + 1, node_id=None,
                            status="INVALID", promoted=False, reasons=[type(exc).__name__], speedup=0.0,
                            diagnostic=clean_text(str(exc))[:600], stage1_screen=None, stage2_realistic=None))
            termination = "director_failed"
            break

        if chain_best:
            parent_id = best_id
        source = parents[parent_id]
        for branch in branches[:slots]:
            if controller and controller.should_stop_before_epoch():
                termination = "time_budget"
                break
            node_id, = allocator.allocate([parent_id], metadata=dict(wave=wave, **branch))
            allocator.write_lineage(work / "lineage.json")
            node = allocator.lineage(node_id)
            root = work / node_id
            overlay = root / "overlay"
            row = dict(task_id=task_id, node_id=node_id, parent_id=parent_id, parent_ids=[parent_id],
                       round=len(history) + 1, wave=wave, branch=branch, director_reason=plan["reason"],
                       status="INVALID", promoted=False, reasons=[], speedup=0.0,
                       screen_threshold_used=threshold, escalated_reason=None,
                       stage1_screen=None, stage2_realistic=None)
            label = "stage1_screen"
            try:
                body = dict(context, round=row["round"], node_id=node_id, parent_id=parent_id, parent_ids=[parent_id],
                            branch=branch, history=history[-8:])
                proposal = request_decision(
                    lambda ctx: _optimize(config, traces, source, targets, ctx, controller, api_retries),
                    body, history,
                )
                apply_overlay(source, proposal, overlay, targets)
                row.update(name=proposal["name"], files=list(proposal["file_edits"]))
                write_env_snapshot(root / "proposal.json", proposal)
                requested = proposal.get("screen_min_speedup", plan.get("screen_min_speedup", threshold))
                row["screen_threshold_used"] = screen_threshold(spec.min_speedup, confirmation, requested)
                screen = replace(spec, min_speedup=row["screen_threshold_used"]) if confirmation else spec
                result = row[label] = _measure(screen, root, overlay, node, label, scheduler_queue,
                                               bwrap, controller, clock)
                if confirmation:
                    force = plan.get("escalate_to_stage2") or proposal.get("escalate_to_stage2")
                    row["escalated_reason"] = escalation_reason(result, force)
                if row["escalated_reason"]:
                    label = "stage2_realistic"
                    result = row[label] = _measure(confirmation, root / label, overlay, node, label,
                                                   scheduler_queue, bwrap, controller, clock)
                    if result["status"] == "PASS":
                        parents[node_id] = overlay
                        if result["speedup"] > best_speedup:
                            best_id, best_speedup = node_id, result["speedup"]
                            row["promoted"] = True
                row.update(result)
                if label == "stage2_realistic" and row["status"] != "PASS":
                    row["reasons"] = ["stage2_confirm_failed", *row["reasons"]]
                elif not confirmation and row["status"] == "PASS":
                    row.update(status="SCREEN_ONLY", reasons=["confirmation_disabled"])
            except transport.TransportError as exc:
                if str(exc) in transport.PERMANENT_ERRORS:
                    termination = "provider_failed"
                row["reasons"] = ["provider_failed"]
            except (_Expired, KeyError, TypeError, ValueError, SyntaxError,
                    OSError, subprocess.SubprocessError) as exc:
                if isinstance(exc, (ValueError, SyntaxError)) and row["stage1_screen"] is None:
                    row["diagnostic"] = clean_text(str(exc))[:600]
                if isinstance(exc, _Expired):
                    termination = "time_budget"
                reason = str(exc) if isinstance(exc, _InvalidReceipt) else type(exc).__name__
                row["reasons"] = [reason]
                if label == "stage2_realistic":
                    row[label] = dict(**staged[label], status="INVALID", reasons=[reason])
                    row["reasons"] = ["stage2_confirm_failed", reason]
            finally:
                if node_id not in parents and overlay.exists():
                    shutil.rmtree(overlay)
            record(row)
            if termination != "max_rounds":
                break

    summary = monitor(termination)
    if controller:
        update_run_workload(work, **controller.scheduling())
    summary["history"] = history
    write_env_snapshot(work / "summary.json", summary)
    return summary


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
