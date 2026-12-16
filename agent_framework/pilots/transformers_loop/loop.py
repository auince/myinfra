"""Autonomous, time-bounded Transformers source optimization."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.time_budget import TimeBudgetController

from ..grpo_loop.loop import _device_context, _outline_source, _read_window, _safe_json
from ..kernel_loop.materialize import _apply, _guard
from ..qwen3_loop import transport
from .evaluator import GpuBusy, evaluate_transformers_bcb, require_free, run_transformers_subprocess

DEFAULT_TARGETS = (
    "transformers/models/qwen3/modeling_qwen3.py",
    "transformers/cache_utils.py",
    "transformers/generation/utils.py",
)

_INSTRUCTIONS = """Optimize greedy Transformers CausalLM inference in place for the supplied GPU.
Preserve all official APIs, inputs, outputs and generation semantics, including other modes.
Edit existing function bodies only. No wrappers, dependencies, new files or benchmark changes.
Return only JSON {"name":"...", "file_edits":{"path":[{"old":"...", "new":"..."}]}}.
Each old string must occur exactly once. Use disjoint anchors without line numbers.
Learn from the measured history. Only exact generated IDs can pass.
If no worthwhile experiments remain, return {"action":"stop","reason":"..."}.
"""


class _Expired(Exception):
    pass


def _admit(controller):
    if controller and controller.should_stop_before_epoch():
        raise _Expired


def _propose(config_dir, traces, source, targets, context, controller):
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
        work = traces / f"round_{context['round']:04d}_turn_{turn}"
        _admit(controller)
        work.mkdir(mode=0o700)
        answer = transport.complete(config_dir, prompt + json.dumps(context), work)
        _admit(controller)
        data = json.loads(answer)
        if not isinstance(data, dict):
            raise ValueError("expected JSON object")
        if data.get("action") != "read":
            return data
        if not can_read:
            break
        name = data["file"]
        if name not in files:
            raise ValueError("unapproved source window")
        lines = _read_window(source, name, data["start_line"], data["end_line"])
        context["windows"].append(dict(file=name, lines=lines))
    raise ValueError("too many read requests")


def _interface(source):
    """Compare module and class definitions, decorators and complete function signatures."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.body = []
    return ast.dump(tree)


def _validate_targets(source, targets):
    package = source / "transformers"
    if package.is_symlink() or not (package / "__init__.py").is_file() or not targets:
        raise ValueError("expected Transformers source checkout and at least one target")
    for name in targets:
        path = source / name
        if (not name.startswith("transformers/") or path.suffix != ".py"
                or path.resolve() != path or not path.is_file()):
            raise ValueError(f"invalid source target: {name}")


def apply_overlay(source, proposal, overlay, targets):
    """Validate before copying. Never edit a checkout, symlink or shared inode."""
    _validate_targets(source, targets)
    changes = proposal.get("file_edits")
    if (set(proposal) != {"name", "file_edits"} or not isinstance(proposal["name"], str)
            or not proposal["name"].strip() or not isinstance(changes, dict)
            or not changes or not changes.keys() <= set(targets)
            or overlay.resolve().is_relative_to(source.resolve())):
        raise ValueError("expected in-place edits to approved files")
    edits = {}
    for name, replacements in changes.items():
        before = (source / name).read_text(encoding="utf-8")
        after = _apply(before, replacements)
        _guard(before, after)
        compile(after, name, "exec")
        if _interface(before) != _interface(after):
            raise ValueError("changed public interface or module structure")
        edits[name] = after
    # A sparse namespace package would be shadowed by the pristine __init__.py.
    shutil.copytree(source / "transformers", overlay / "transformers",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, text in edits.items():
        (overlay / name).write_text(text, encoding="utf-8")


def run_transformers_loop(spec, work_dir, config_dir, *, targets=DEFAULT_TARGETS, max_rounds=None,
                          duration_s=None, grace_s=None, chain_best=False, clock=time.monotonic):
    work = Path(work_dir).resolve()
    repo = spec.checkout
    if work.is_relative_to(repo) or repo.is_relative_to(work):
        raise ValueError("keep run and checkout directories separate")
    if work.exists() and any(work.iterdir()):
        raise FileExistsError("run directory already populated")
    _validate_targets(spec.source_root, targets)
    if max_rounds is None and duration_s is None:
        max_rounds = 6
    controller = (TimeBudgetController(duration_s, grace_s=grace_s, clock=clock)
                  if duration_s is not None else None)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    workload = dict(num_prompts=spec.num_prompts, generation_length=spec.max_new_tokens,
                    device_map=spec.device_map, min_speedup=spec.min_speedup, chain_best=chain_best)
    snapshot = record_run_snapshot(
        work, track="transformers", python_bin=spec.python_bin, devices=spec.devices,
        repo_dirs={"transformers": repo}, source_root=spec.source_root,
        sandbox={"isolation_mode": "isolated_overlay_subprocess"},
        workload=dict(workload, model_dir=spec.model_dir, train_file=spec.train_file,
                      target_files=targets, **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = snapshot.get("sandbox", {}).get("bwrap_usable") is True
    hardware = _device_context(snapshot, spec.devices)
    history = []
    counts = Counter()
    best = None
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
        source = best if chain_best and best else spec.source_root
        row = dict(round=idx, status="INVALID", promoted=False, reasons=[], speedup=0.0)
        try:
            _admit(controller)
            require_free(spec)
            context = dict(round=idx, history=history[-8:], hardware=hardware, workload=workload,
                           parent_speedup=best_speedup if source == best else 1.0)
            proposal = _propose(config_dir, traces, source, targets, context, controller)
            if proposal.get("action") == "stop":
                reason = proposal.get("reason")
                if set(proposal) != {"action", "reason"} or not isinstance(reason, str) or not reason.strip():
                    raise ValueError("invalid stop proposal")
                termination = "director"
                break
            apply_overlay(source, proposal, overlay, targets)
            row.update(name=proposal["name"], files=list(proposal["file_edits"]))
            arms = iter(("b1", "c", "b2"))

            def trial(path):
                return run_transformers_subprocess(spec, root / next(arms), path, bwrap=bwrap)

            _admit(controller)
            started = clock()
            verdict = evaluate_transformers_bcb(spec, trial, overlay)
            if controller:
                controller.record_trial(clock() - started)
            write_env_snapshot(root / "verdict.json", _safe_json(asdict(verdict)))
            m = verdict.candidate
            row.update(status=verdict.status, reasons=verdict.reasons, speedup=verdict.speedup,
                       tokens_per_s=m.tokens_per_s, ttft_ms=m.ttft_ms, tpot_ms=m.tpot_ms,
                       baseline_tokens_per_s=verdict.baseline.tokens_per_s)
            if verdict.status == "PASS" and verdict.speedup > best_speedup:
                old_best = best
                best, best_speedup = overlay, verdict.speedup
                row["promoted"] = True
                if old_best:
                    shutil.rmtree(old_best)
        except _Expired:
            termination = "time_budget"
            break
        except GpuBusy as exc:
            termination = f"gpu_busy: {exc}"
            break
        except transport.TransportError:
            termination = "director_failed"
            break
        except (KeyError, TypeError, ValueError, SyntaxError, subprocess.SubprocessError) as exc:
            row["reasons"] = [type(exc).__name__]
        finally:
            if overlay != best and overlay.exists():
                shutil.rmtree(overlay)
        history.append(_safe_json(row))
        counts[row["status"]] += 1
        with (work / "journal.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(history[-1], allow_nan=False) + "\n")
        monitor()

    summary = monitor(termination)
    if controller:
        update_run_workload(work, **controller.scheduling())
    summary["history"] = history
    write_env_snapshot(work / "summary.json", summary)
    return summary
