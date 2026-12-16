"""Autonomous, time-bounded Transformers source optimization."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from agent_framework.director_chat import ack_guidance, clean_text, peek_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.time_budget import TimeBudgetController, loop_budget

from ..unified_loop import (
    WavePlanner, _device_context, _outline_source, _read_window, _safe_json, planning_failure,
)
from ..stage_gate import failure_reason
from ..proposal_api import _Expired, _admit, complete_with_retry, parse_json_reply, provider_failure_limit
from ..qwen3_loop import transport
from ..source_overlay import apply_overlay, validate_targets
from ..unified_prompts import UNIFIED_OPTIMIZER_PROMPT
from ..stage_gate import PrematureStop, escalation_reason, request_decision, retry_suffix, screen_threshold
from .evaluator import GpuBusy, evaluate_transformers_bcb, require_free, run_transformers_subprocess

DEFAULT_TARGETS = (
    "transformers/models/qwen3/modeling_qwen3.py",
    "transformers/cache_utils.py",
    "transformers/generation/utils.py",
)

_INSTRUCTIONS = UNIFIED_OPTIMIZER_PROMPT + "\n"


def resolve_targets(spec, targets=None):
    if targets is not None:
        return tuple(targets)
    try:
        config = json.loads((Path(spec.model_dir) / "config.json").read_bytes())
    except (OSError, ValueError):
        return DEFAULT_TARGETS
    if isinstance(config, dict):
        for section in (config.get("text_config"), config):
            model = section.get("model_type") if isinstance(section, dict) else None
            if isinstance(model, str) and re.fullmatch(r"[a-zA-Z0-9_]+", model):
                path = f"transformers/models/{model}/modeling_{model}.py"
                if (spec.source_root / path).is_file():
                    return (path, *DEFAULT_TARGETS[1:])
    return DEFAULT_TARGETS


def _propose(config_dir, traces, source, targets, context, controller, api_retries):
    files = {name: (source / name).read_text(encoding="utf-8") for name in targets}
    inline = sum(map(len, files.values())) <= 45_000
    if inline:
        context["sources"] = files
    else:
        context["outlines"] = {name: _outline_source(text) for name, text in files.items()}
        context["windows"] = []
    for turn in range(1, 5):
        can_read = not inline and turn < 4
        prompt = _INSTRUCTIONS
        if can_read:
            prompt += ('You may first request up to 260 lines as JSON '
                       '{"action":"read","file":"path","start_line":1,"end_line":260}.\n')
        if controller:
            context["time_budget"] = controller.snapshot_dict()
        work = traces / f"round_{context['round']:04d}{retry_suffix(context)}_turn_{turn}"
        ids = peek_guidance(traces.parent, context)
        answer = complete_with_retry(
            config_dir, prompt + json.dumps(context), work, controller, api_retries,
            on_success=lambda: ack_guidance(traces.parent, ids, context["round"], context.get("node_id")),
        )
        data = parse_json_reply(answer, allow_reads=can_read)
        if data.get("action") != "read":
            return data
        if not can_read:
            break
        for window in data["requests"]:
            name = window["file"]
            if name not in files:
                raise ValueError("unapproved source window")
            lines = _read_window(source, name, window["start_line"], window["end_line"])
            context["windows"].append(dict(file=name, lines=lines))
    raise ValueError("too many read requests")


def _stage_settings(spec):
    return dict(max_input_tokens=spec.max_input_tokens, max_new_tokens=spec.max_new_tokens,
                min_new_tokens=spec.min_new_tokens, num_prompts=spec.num_prompts,
                early_stop_steady=spec.early_stop_steady, min_steady_prompts=spec.min_steady_prompts,
                timeout_s=spec.timeout_s)


def _stage_result(spec, verdict):
    m = verdict.candidate
    return dict(**_stage_settings(spec), gpu_telemetry=verdict.gpu_telemetry, status=verdict.status,
                reasons=verdict.reasons, speedup=verdict.speedup, correctness_ok=verdict.correctness_ok,
                baseline_drift=verdict.baseline_drift, baseline_tokens_per_s=verdict.baseline.tokens_per_s,
                device=m.device, dtype=m.dtype, tokens_per_s=m.tokens_per_s,
                ttft_ms=m.ttft_ms, tpot_ms=m.tpot_ms,
                early_stopped_steady=verdict.baseline.early_stopped_steady,
                steady_prompts_observed=m.steady_prompts_observed)


def run_transformers_loop(spec, work_dir, config_dir, *, targets=None, max_rounds=None,
                          duration_s=None, grace_s=None, unlimited=False, chain_best=False, clock=time.monotonic,
                          scheduler_queue=None, task_id="transformers", branches_per_wave=3,
                          api_retries: int = 2, workload_ref=None, propose_fn=None):
    if type(api_retries) is not int or api_retries < 0:
        raise ValueError("expected nonnegative api_retries")
    if type(branches_per_wave) is not int or branches_per_wave < 1:
        raise ValueError("expected positive branches_per_wave")
    allocator = NodeIdAllocator(task_id)
    work = Path(work_dir).resolve()
    repo = spec.checkout
    if work.is_relative_to(repo) or repo.is_relative_to(work):
        raise ValueError("keep run and checkout directories separate")
    if run_populated(work):
        raise FileExistsError("run directory already populated")
    targets = resolve_targets(spec, targets)
    validate_targets(spec.source_root, targets)
    duration_s, max_rounds, unlimited = loop_budget(duration_s, max_rounds, unlimited)
    controller = (TimeBudgetController(duration_s, grace_s=grace_s, clock=clock)
                  if duration_s is not None else None)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    lineage_path = work / "lineage.json"
    allocator.write_lineage(lineage_path)
    workload = dict(max_rounds=max_rounds, unlimited=unlimited, task_id=task_id, branches_per_wave=branches_per_wave,
                    num_prompts=spec.num_prompts, generation_length=spec.max_new_tokens,
                    device_map=spec.device_map, min_speedup=spec.min_speedup, chain_best=chain_best)
    confirmation = spec.confirmation()
    threshold = screen_threshold(spec.min_speedup, confirmation, spec.screen_min_speedup)
    staged = dict(stage1_screen=dict(**_stage_settings(spec), screen_min_speedup=threshold),
                  stage2_realistic=_stage_settings(confirmation) if confirmation else None)
    workload.update(workload_ref=workload_ref, target_files=targets, staged_verification=staged)
    snapshot = record_run_snapshot(
        work, track="transformers", python_bin=spec.python_bin, devices=spec.devices,
        repo_dirs={"transformers": repo}, source_root=spec.source_root,
        sandbox={"isolation_mode": "isolated_overlay_subprocess"},
        workload=dict(workload, model_dir=spec.model_dir, train_file=spec.train_file,
                      **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = snapshot.get("sandbox", {}).get("bwrap_usable") is True
    hardware = _device_context(snapshot, spec.devices)
    history = []
    counts = Counter()
    best = None
    best_id = "base"
    parents = {"base": (spec.source_root, 1.0)}
    best_speedup = 0.0
    planner = WavePlanner(config_dir, traces, controller, api_retries, require_confirmation=bool(confirmation))
    propose = propose_fn or _propose

    def monitor(termination=None):
        summary = dict(rounds_run=len(history), passes=counts["PASS"], rejects=counts["REJECT"],
                       invalids=counts["INVALID"], best_speedup=best_speedup, termination=termination,
                       best_overlay=str(best.relative_to(work)) if best else None)
        if controller:
            summary["time_budget"] = controller.snapshot_dict()
        write_env_snapshot(work / "monitor.json", summary)
        return summary

    monitor()
    termination = "max_rounds"
    while max_rounds is None or len(history) < max_rounds:
        idx = len(history) + 1
        root = work / f"round_{idx:04d}"
        overlay = root / "overlay"
        try:
            _admit(controller)
            if scheduler_queue is None:
                require_free(spec)
            choice = planner.next_branch(
                allocator, lineage_path, history=history, hardware=hardware, workload=workload, parents=parents,
                best_id=best_id, width=branches_per_wave, limit=max_rounds, chain_best=chain_best)
        except (_Expired, GpuBusy) as exc:
            termination = "time_budget" if isinstance(exc, _Expired) else f"gpu_busy: {exc}"
            break
        except (transport.TransportError, ValueError, KeyError, TypeError, OSError) as exc:
            row, fatal = planning_failure(task_id, history, planner.wave, exc)
            history.append(row)
            counts["INVALID"] += 1
            write_env_snapshot(root / "verdict.json", row)
            with (work / "journal.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(row) + "\n")
            monitor()
            if fatal:
                termination = fatal
                break
            continue
        if choice is None:
            termination = "director"
            break
        node, inputs = choice
        plan = planner.plan_data
        source, parent_speedup = parents[node["parent_id"]]
        row = dict(**node, round=idx, status="INVALID", promoted=False, reasons=[], speedup=0.0,
                   screen_threshold_used=threshold, escalated_reason=None,
                   stage1_screen=None, stage2_realistic=None)
        confirming = False
        raw_verdict = {}

        def measure(workload_spec, directory):
            arms = iter(("b1", "c", "b2"))

            power = GpuPowerMonitor(workload_spec.devices)

            def trial(path, settings=workload_spec):
                arm = directory / next(arms)
                if path is None:
                    return run_transformers_subprocess(settings, arm, path, bwrap=bwrap)
                with power:
                    return run_transformers_subprocess(settings, arm, path, bwrap=bwrap)

            def evaluate():
                _admit(controller)
                started = clock()
                verdict = evaluate_transformers_bcb(workload_spec, trial, overlay)
                verdict.gpu_telemetry = power.summary()
                if controller:
                    controller.record_trial(clock() - started)
                return verdict

            return run_experiment(scheduler_queue, task_id, node["node_id"], node["parent_ids"],
                                  "stage2_realistic" if confirming else "stage1_screen",
                                  spec.devices, evaluate)

        try:
            _admit(controller)
            context = dict(**node, **inputs, round=idx, history=history[-8:], hardware=hardware, workload=workload,
                           staged_verification=staged, parent_speedup=parent_speedup)
            proposal = request_decision(
                lambda ctx: propose(config_dir, traces, source, targets, ctx, controller, api_retries),
                context, history,
            )
            if proposal.get("action") == "stop":
                raise ValueError("only the Director may stop a wave")
            proposal = proposal.copy()
            for field in ("rationale", "diagnosis"):
                if not isinstance(proposal.pop(field, ""), str):
                    raise ValueError("invalid proposal text")
            apply_overlay(source, proposal, overlay, targets)
            row.update(name=proposal["name"], files=list(proposal["file_edits"]))
            row["screen_threshold_used"] = screen_threshold(
                spec.min_speedup, confirmation,
                proposal.get("screen_min_speedup", plan.get("screen_min_speedup", threshold)))
            screen = replace(spec, min_speedup=row["screen_threshold_used"]) if confirmation else spec
            verdict = measure(screen, root)
            result = row["stage1_screen"] = _stage_result(screen, verdict)
            improved = verdict.status == "PASS" and verdict.speedup > best_speedup
            if confirmation:
                row["escalated_reason"] = escalation_reason(
                    result, plan.get("escalate_to_stage2") or proposal.get("escalate_to_stage2", False))
            if row["escalated_reason"]:
                confirming = True
                write_env_snapshot(root / "stage1_screen.json", _safe_json(asdict(verdict)))
                verdict = measure(confirmation, root / "stage2_realistic")
                result = row["stage2_realistic"] = _stage_result(confirmation, verdict)
                improved = verdict.status == "PASS" and verdict.speedup > best_speedup
            raw_verdict = asdict(verdict)
            row.update(result)
            if confirming and verdict.status != "PASS":
                row["reasons"] = ["stage2_confirm_failed", *verdict.reasons]
            elif confirmation and verdict.status == "PASS" and (not confirming or not improved):
                row.update(status="REJECT", reasons=["no_gain_over_parent"])
            if improved and (confirmation is None or confirming):
                parents[node["node_id"]] = (overlay, verdict.speedup)
                best_id = node["node_id"]
                best, best_speedup = overlay, verdict.speedup
                row["promoted"] = True
        except transport.TransportError as exc:
            if str(exc) in transport.PERMANENT_ERRORS:
                termination = "provider_failed"
            row["reasons"] = ["provider_failed"]
        except PrematureStop:
            termination = "director_failed"
            break
        except (_Expired, GpuBusy, KeyError, TypeError, ValueError, SyntaxError,
                OSError, subprocess.SubprocessError) as exc:
            if isinstance(exc, (ValueError, SyntaxError)) and row["stage1_screen"] is None:
                row["diagnostic"] = clean_text(str(exc))[:600]
            if isinstance(exc, (_Expired, GpuBusy)):
                termination = "time_budget" if isinstance(exc, _Expired) else f"gpu_busy: {exc}"
                if not confirming:
                    break
            reason = termination if termination != "max_rounds" else failure_reason(exc)
            row.update(status="INVALID", reasons=[reason])
            if confirming:
                row["stage2_realistic"] = dict(**staged["stage2_realistic"], status="INVALID",
                                               reasons=[reason])
                row["reasons"] = ["stage2_confirm_failed", reason]
        finally:
            if overlay != best and overlay.exists():
                shutil.rmtree(overlay)
        history.append(_safe_json(row))
        if provider_failure_limit(history):
            termination = "provider_failed"
        if row["stage1_screen"] is not None or row["reasons"] == ["provider_failed"]:
            write_env_snapshot(root / "verdict.json", _safe_json({**raw_verdict, **row}))
        counts[row["status"]] += 1
        with (work / "journal.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(history[-1], allow_nan=False) + "\n")
        monitor()
        if termination != "max_rounds":
            break

    for source, _ in parents.values():
        if source not in (spec.source_root, best):
            shutil.rmtree(source)
    summary = monitor(termination)
    if controller:
        update_run_workload(work, **controller.scheduling())
    summary["history"] = history
    write_env_snapshot(work / "summary.json", summary)
    return summary
