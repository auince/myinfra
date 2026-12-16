"""Autonomous, time-bounded Transformers source optimization."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from agent_framework.director_chat import inject_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.multi_task_scheduler import run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.time_budget import TimeBudgetController

from ..grpo_loop.loop import _device_context, _outline_source, _read_window, _safe_json
from ..proposal_api import _Expired, _admit, complete_with_retry, parse_json_reply, provider_failure_limit
from ..qwen3_loop import transport
from ..source_overlay import apply_overlay, validate_targets
from ..stage_gate import PrematureStop, escalation_reason, request_decision, retry_suffix, screen_threshold
from .evaluator import GpuBusy, evaluate_transformers_bcb, require_free, run_transformers_subprocess

DEFAULT_TARGETS = (
    "transformers/models/qwen3/modeling_qwen3.py",
    "transformers/cache_utils.py",
    "transformers/generation/utils.py",
)

_INSTRUCTIONS = """Optimize greedy Transformers CausalLM inference in place for the supplied GPU.
Enforce all standing rules:
1. In-place edits only inside existing function bodies — zero wrappers, zero added complexity or dependencies.
2. Preserve 100% official APIs, inputs, outputs, and exact greedy token-ID equivalence for drop-in replacement.
3. Two-stage realistic verification: short runs (e.g. 128 tokens) are Stage-1 screening ONLY; passing
   candidates automatically escalate to Stage-2 realistic long-decode simulation (>=512 tokens on real
   dataset prompts, exiting early once steady-state TPOT/TPS stabilizes; longer cycles are acceptable).
   Target real long-decode bottlenecks (KV-cache allocation/update, fused RMSNorm/RoPE/SwiGLU, attention/MLP
   dispatch, generation loop overhead) and do NOT stop early solely from short-decode results.
Return only JSON {"name":"...", "file_edits":{"path":[{"old":"...", "new":"..."}]}}.
Each old string must occur exactly once. Use disjoint anchors without line numbers.
Learn from the measured history. Only exact generated IDs can pass.
If verified evidence shows no worthwhile optimization headroom remains, return {"action":"stop","reason":"..."}.
Do NOT return "stop" before at least one real candidate has been benchmarked. You may also supply
optional JSON "screen_min_speedup" (in [0.99, min_speedup]) or "escalate_to_stage2": true to dynamically
lower the Stage-1 entry bar into Stage-2 realistic >=512-token confirmation while preserving exact token IDs.
When running with canonical lineage IDs (base -> A1, A2, ... -> B1, B2...) or under the shared
multi-task scheduler, focus each branch cleanly on its assigned parent without cross-task assumptions.
"""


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
        answer = complete_with_retry(config_dir, prompt + json.dumps(context), work, controller, api_retries)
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
    return dict(max_new_tokens=spec.max_new_tokens, min_new_tokens=spec.min_new_tokens,
                num_prompts=spec.num_prompts,
                early_stop_steady=spec.early_stop_steady, min_steady_prompts=spec.min_steady_prompts,
                timeout_s=spec.timeout_s)


def _stage_result(spec, verdict):
    m = verdict.candidate
    return dict(**_stage_settings(spec), status=verdict.status, reasons=verdict.reasons,
                speedup=verdict.speedup, correctness_ok=verdict.correctness_ok,
                baseline_drift=verdict.baseline_drift, baseline_tokens_per_s=verdict.baseline.tokens_per_s,
                tokens_per_s=m.tokens_per_s, ttft_ms=m.ttft_ms, tpot_ms=m.tpot_ms,
                early_stopped_steady=m.early_stopped_steady,
                steady_prompts_observed=m.steady_prompts_observed)


def run_transformers_loop(spec, work_dir, config_dir, *, targets=DEFAULT_TARGETS, max_rounds=None,
                          duration_s=None, grace_s=None, chain_best=False, clock=time.monotonic,
                          scheduler_queue=None, task_id="transformers", branches_per_wave=1,
                          api_retries: int = 2):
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
    validate_targets(spec.source_root, targets)
    if max_rounds is None and duration_s is None:
        max_rounds = 6
    controller = (TimeBudgetController(duration_s, grace_s=grace_s, clock=clock)
                  if duration_s is not None else None)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    lineage_path = work / "lineage.json"
    allocator.write_lineage(lineage_path)
    workload = dict(task_id=task_id, branches_per_wave=branches_per_wave,
                    num_prompts=spec.num_prompts, generation_length=spec.max_new_tokens,
                    device_map=spec.device_map, min_speedup=spec.min_speedup, chain_best=chain_best)
    confirmation = spec.confirmation()
    threshold = screen_threshold(spec.min_speedup, confirmation, spec.screen_min_speedup)
    staged = dict(stage1_screen=dict(**_stage_settings(spec), screen_min_speedup=threshold),
                  stage2_realistic=_stage_settings(confirmation) if confirmation else None)
    snapshot = record_run_snapshot(
        work, track="transformers", python_bin=spec.python_bin, devices=spec.devices,
        repo_dirs={"transformers": repo}, source_root=spec.source_root,
        sandbox={"isolation_mode": "isolated_overlay_subprocess"},
        workload=dict(workload, model_dir=spec.model_dir, train_file=spec.train_file,
                      staged_verification=staged,
                      target_files=targets, **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = snapshot.get("sandbox", {}).get("bwrap_usable") is True
    hardware = _device_context(snapshot, spec.devices)
    history = []
    counts = Counter()
    best = None
    best_id = "base"
    source = spec.source_root
    best_screen_speedup = 0.0
    best_speedup = 0.0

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
        slot = (idx - 1) % branches_per_wave + 1
        if slot == 1:
            if source not in (spec.source_root, best):
                shutil.rmtree(source)
            source = best if chain_best and best else spec.source_root
            parent_id = best_id if source == best else "base"
            parent_speedup = best_speedup if source == best else 1.0
        node = allocator.branch_context(parent_id, slot, branches_per_wave, lineage_path)
        row = dict(**node, round=idx, status="INVALID", promoted=False, reasons=[], speedup=0.0,
                   screen_threshold_used=threshold, escalated_reason=None,
                   stage1_screen=None, stage2_realistic=None)
        confirming = False
        raw_verdict = {}

        def measure(workload_spec, directory):
            arms = iter(("b1", "c", "b2"))

            def trial(path):
                return run_transformers_subprocess(workload_spec, directory / next(arms), path, bwrap=bwrap)

            def evaluate():
                _admit(controller)
                started = clock()
                verdict = evaluate_transformers_bcb(workload_spec, trial, overlay)
                if controller:
                    controller.record_trial(clock() - started)
                return verdict

            return run_experiment(scheduler_queue, task_id, node["node_id"], node["parent_ids"],
                                  "stage2_realistic" if confirming else "stage1_screen",
                                  spec.devices, evaluate)

        try:
            _admit(controller)
            if scheduler_queue is None:
                require_free(spec)
            context = dict(**node, round=idx, history=history[-8:], hardware=hardware, workload=workload,
                           staged_verification=staged, parent_speedup=parent_speedup)
            inject_guidance(work, context, idx)
            proposal = request_decision(
                lambda ctx: _propose(config_dir, traces, source, targets, ctx, controller, api_retries),
                context, history,
            )
            if proposal.get("action") == "stop":
                reason = proposal.get("reason")
                if set(proposal) != {"action", "reason"} or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("invalid stop proposal")
                termination = "director"
                break
            apply_overlay(source, proposal, overlay, targets)
            row.update(name=proposal["name"], files=list(proposal["file_edits"]))
            row["screen_threshold_used"] = screen_threshold(
                spec.min_speedup, confirmation, proposal.get("screen_min_speedup", threshold))
            screen = replace(spec, min_speedup=row["screen_threshold_used"]) if confirmation else spec
            verdict = measure(screen, root)
            result = row["stage1_screen"] = _stage_result(screen, verdict)
            improved = verdict.status == "PASS" and verdict.speedup > best_screen_speedup
            if confirmation:
                row["escalated_reason"] = escalation_reason(
                    result, proposal.get("escalate_to_stage2", False), improved=improved)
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
                # A chained parent is needed until the last sibling is built.
                if best and best != source:
                    shutil.rmtree(best)
                best_id = node["node_id"]
                best, best_speedup = overlay, verdict.speedup
                best_screen_speedup = row["stage1_screen"]["speedup"]
                row["promoted"] = True
        except transport.TransportError:
            row["reasons"] = ["provider_failed"]
        except PrematureStop:
            termination = "director_failed"
            break
        except (_Expired, GpuBusy, KeyError, TypeError, ValueError, SyntaxError,
                OSError, subprocess.SubprocessError) as exc:
            if isinstance(exc, (_Expired, GpuBusy)):
                termination = "time_budget" if isinstance(exc, _Expired) else f"gpu_busy: {exc}"
                if not confirming:
                    break
            reason = termination if termination != "max_rounds" else type(exc).__name__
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

    if source not in (spec.source_root, best):
        shutil.rmtree(source)
    summary = monitor(termination)
    if controller:
        update_run_workload(work, **controller.scheduling())
    summary["history"] = history
    write_env_snapshot(work / "summary.json", summary)
    return summary
