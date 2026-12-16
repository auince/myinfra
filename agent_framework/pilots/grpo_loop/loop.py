"""Bounded GRPO proposal loop with optional best-parent chaining."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import sys
import time
from contextlib import suppress
from dataclasses import KW_ONLY, asdict, dataclass, field, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_framework.director_chat import ack_guidance, peek_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.time_budget import TimeBudgetController, loop_budget, parse_round_limit

from ..kernel_loop.materialize import _apply, _guard
from ..proposal_api import _retryable, parse_json_reply, provider_failure_limit
from ..qwen3_loop import transport
from ..stage_gate import (
    SCREEN_FIELDS, escalation_reason, require_evaluation, screen_threshold, validate_screen_options,
)
from .evaluator import (
    GrpoMeasurement, GrpoWorkloadSpec, check_gpus_free, evaluate_grpo_bcb,
    fast_path_guidance, run_trl_subprocess, sanitize_diagnostic, bind_kernel_spec, validate_baseline,
)
from .monitor import inspect_grpo_run

GRPO_TARGET_FILES = (
    "trl/kernels/chunked_logprob.py",
    "trl/kernels/logprob_entropy.py",
    "trl/kernels/chunked_divergence.py",
    "trl/generation/weight_transfer.py",
    "trl/trainer/grpo_trainer.py",
    "trl/trainer/utils.py",
    "trl/models/utils.py",
)

_NEW_KERNEL_FILE_RE = re.compile(r"^trl/kernels/[a-z][a-z0-9_]*\.py$")


@dataclass
class GrpoProposal:
    name: str
    target_file: str = ""
    edits: list[dict] = field(default_factory=list)
    rationale: str = ""
    diagnosis: str = ""
    file_edits: dict[str, list[dict]] | None = None
    new_files: dict[str, str] | None = None
    screen_min_speedup: float | None = None
    escalate_to_stage2: bool = False

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)

    def normalized_file_edits(self) -> dict[str, list[dict]]:
        merged: dict[str, list[dict]] = {}
        if self.target_file and self.edits:
            merged[self.target_file] = list(self.edits)
        if self.file_edits:
            for path, edits in self.file_edits.items():
                merged.setdefault(path, []).extend(edits)
        return merged


@dataclass
class GrpoLoopConfig:
    max_rounds: int | None = None
    max_stagnant_rounds: int = 3
    director_retries: int = 2
    target_files: tuple[str, ...] | None = None
    chain_best: bool = False
    duration_s: int | None = None
    grace_s: int | None = None
    _: KW_ONLY
    unlimited: bool = False
    confirm_completion_length: int | None = None
    confirm_steps: int = 8
    confirm_min_steady_steps: int = 4
    confirm_timeout_s: float = 1200
    screen_min_speedup: float | None = None

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)
        self.duration_s, self.max_rounds, self.unlimited = loop_budget(
            self.duration_s, self.max_rounds, self.unlimited)
        if (type(self.director_retries) is not int or self.director_retries < 0
                or type(self.max_stagnant_rounds) is not int or self.max_stagnant_rounds < 1):
            raise ValueError("invalid GRPO retries or stagnation limit")
        if ((self.confirm_completion_length is not None and self.confirm_completion_length < 0)
                or min(self.confirm_steps, self.confirm_min_steady_steps) < 1
                or not math.isfinite(self.confirm_timeout_s) or self.confirm_timeout_s <= 0):
            raise ValueError("invalid GRPO confirmation settings")
        for path in self.target_files or ():
            if path not in GRPO_TARGET_FILES:
                raise ValueError(f"unknown GRPO target: {path}")

    def confirmation(self, spec: GrpoWorkloadSpec) -> GrpoWorkloadSpec | None:
        length = self.confirm_completion_length
        if length is None:
            length = 512 if spec.max_completion_length < 512 else 0
        if spec.mode != "grpo-trainer" or not length:
            return None
        return replace(spec, max_completion_length=length, max_steps=self.confirm_steps,
                       early_stop_steady=True, min_steady_steps=self.confirm_min_steady_steps,
                       timeout_s=self.confirm_timeout_s)


@dataclass
class GrpoLoopSummary:
    rounds_run: int
    passes: int
    rejects: int
    invalids: int
    best_name: str | None
    best_speedup: float
    termination: str
    history: list[dict]
    diagnostic: str | None = None


@dataclass(kw_only=True)
class _TimedGrpoLoopSummary(GrpoLoopSummary):
    """Keep the legacy dataclass and its serialized shape unchanged for untimed runs."""

    time_budget: dict


def _validate_edit_list(edits: list[dict]) -> None:
    if not isinstance(edits, list) or not edits:
        raise ValueError("expected nonempty edits")
    for edit in edits:
        if (not isinstance(edit, dict) or set(edit) != {"old", "new"}
                or type(edit["old"]) is not str or not edit["old"].strip()
                or type(edit["new"]) is not str or edit["old"] == edit["new"]):
            raise ValueError("expected old and new strings")


def _validate_new_files(
    new_files: dict[str, str], file_edits: dict[str, list[dict]], trl_repo: Path | None,
) -> None:
    if not isinstance(new_files, dict):
        raise ValueError("invalid new_files")
    for rel_path, content in new_files.items():
        if not isinstance(rel_path, str) or not _NEW_KERNEL_FILE_RE.fullmatch(rel_path):
            raise ValueError(f"new file must match trl/kernels/<name>.py: {rel_path}")
        if rel_path in file_edits:
            raise ValueError(f"new file conflicts with edits: {rel_path}")
        if trl_repo is not None and (trl_repo / rel_path).exists():
            raise ValueError(f"new file already exists: {rel_path}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"empty new file content: {rel_path}")


def apply_overlay(trl_repo: Path, proposal: GrpoProposal, overlay_dir: Path) -> Path:
    """Return the primary edited file in a fresh, importable copy of the TRL package."""
    file_edits = proposal.normalized_file_edits()
    new_files = proposal.new_files or {}
    if not file_edits and not new_files:
        raise ValueError("expected an allowed target and nonempty edits")
    if proposal.target_file and proposal.target_file not in GRPO_TARGET_FILES:
        raise ValueError("expected an allowed target and nonempty edits")
    _validate_new_files(new_files, file_edits, trl_repo)

    resolved_repo = trl_repo.resolve()
    edited_contents: dict[str, str] = {}

    for target, edits in file_edits.items():
        if target not in GRPO_TARGET_FILES:
            raise ValueError(f"disallowed target file: {target}")
        _validate_edit_list(edits)
        source = trl_repo / target
        if not source.resolve().is_relative_to(resolved_repo):
            raise ValueError("target outside repository")
        original = source.read_text(encoding="utf-8")
        edited = _apply(original, edits)
        _guard(original, edited)
        compile(edited, target, "exec")
        edited_contents[target] = edited

    for rel_path, content in new_files.items():
        _guard("", content)
        compile(content, rel_path, "exec")
        edited_contents[rel_path] = content

    # A partial namespace tree would be shadowed by the baseline's __init__.py.
    package = trl_repo / "trl"
    if overlay_dir.resolve().is_relative_to(package.resolve()):
        raise ValueError("overlay inside source package")
    if overlay_dir.exists():
        shutil.rmtree(overlay_dir)
    shutil.copytree(package, overlay_dir / "trl", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for rel_path, content in edited_contents.items():
        out_path = overlay_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")

    primary = proposal.target_file if proposal.target_file in edited_contents else next(iter(edited_contents))
    return overlay_dir / primary


def _safe_json(value):
    """Preserve failed measurements without emitting nonstandard JSON numbers."""
    if isinstance(value, dict):
        return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _save(path, data, *, exclusive=False):
    content = json.dumps(_safe_json(data), indent=2, allow_nan=False) + "\n"
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(content)


def _exception_diagnostic(exc: Exception) -> str | None:
    # Transport exceptions may contain credentials. Only relay driver diagnostics and validation errors.
    raw = getattr(exc, "diagnostic", None) or getattr(exc, "output", None)
    if not raw and isinstance(exc, (ValueError, SyntaxError)):
        raw = str(exc)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    return sanitize_diagnostic(str(raw)) if raw else None


class _GpuBusy(Exception):
    pass


class _TimeExpired(Exception):
    """A proposal or source read finished too late to admit more work."""


def _device_context(snapshot, devices):
    # Pass only relevant, non-identifying properties to the model.
    rows = (snapshot or {}).get("gpus", {}).get("devices", [])
    return [
        {k: row.get(k) for k in ("name", "compute_cap", "memory_total_mib")}
        for device in devices for row in rows if row.get("index") == str(device)
    ]


def _stage_settings(spec):
    return dict(max_completion_length=spec.max_completion_length, max_steps=spec.max_steps,
                early_stop_steady=spec.early_stop_steady, min_steady_steps=spec.min_steady_steps,
                timeout_s=spec.timeout_s)


def _stage_result(spec, verdict):
    return dict(
        **_stage_settings(spec), gpu_telemetry=verdict.gpu_telemetry, status=verdict.status, speedup=verdict.speedup,
        reasons=verdict.reasons, correctness_ok=verdict.correctness_ok,
        overall_speedup=verdict.overall_speedup, steady_speedup=verdict.steady_speedup,
        metric_basis=verdict.metric_basis, overall_valid=verdict.overall_valid,
        steady_valid=verdict.steady_valid, loss_rel_diff=verdict.loss_rel_diff,
        candidate_peak_mem_mib=verdict.candidate.peak_mem_mib,
        baseline_peak_mem_mib=verdict.baseline.peak_mem_mib,
        early_stopped_steady=verdict.candidate.early_stopped_steady,
        steady_steps_observed=verdict.candidate.steady_steps_observed,
    )


def _beats_parent(result, parent, chain_best, min_speedup):
    """Compare only like workloads, using the incumbent's valid metric basis."""
    if parent is None:
        return result["speedup"] > 0
    basis = parent["metric_basis"]
    previous, current = parent[basis + "_speedup"], result[basis + "_speedup"]
    if chain_best:
        result.update(parent_best_speedup=previous, parent_metric_basis=basis)
    if current is None or not result[basis + "_valid"]:
        problem = "missing" if current is None else "invalid"
        result["promotion_blocked_reason"] = f"{problem}_{basis}_metric"
        return False
    if chain_best:
        ratio = current / previous
        result["speedup_vs_parent"] = round(ratio, 4)
        return ratio > 1.0 and ratio >= min_speedup
    return current > previous


def run_grpo_loop(
    spec: GrpoWorkloadSpec, work_dir: Path, propose_fn, *, run_trial_fn=None,
    config: GrpoLoopConfig | None = None, clock=time.monotonic,
    scheduler_queue=None, task_id="grpo", branches_per_wave=1,
) -> GrpoLoopSummary:
    if type(branches_per_wave) is not int or branches_per_wave < 1:
        raise ValueError("expected positive branches_per_wave")
    allocator = NodeIdAllocator(task_id)
    if run_populated(work_dir):
        raise FileExistsError(f"run directory already populated: {work_dir}")
    # Claim even a pre-created empty run directory before taking a snapshot.
    trajectories = work_dir / "trajectories"
    trajectories.mkdir(parents=True)
    lineage_path = work_dir / "lineage.json"
    allocator.write_lineage(lineage_path)
    config = config or GrpoLoopConfig()
    confirmation = config.confirmation(spec)
    threshold = screen_threshold(spec.min_speedup, confirmation, config.screen_min_speedup)
    staged = dict(stage1_screen=dict(**_stage_settings(spec), screen_min_speedup=threshold),
                  stage2_realistic=_stage_settings(confirmation) if confirmation else None)
    # A distributed B-C-B uses all configured GPUs for one serial trial.
    controller = (
        TimeBudgetController(config.duration_s, grace_s=config.grace_s, clock=clock)
        if config.duration_s is not None else None
    )

    def finish(summary):
        if controller is not None:
            summary = _TimedGrpoLoopSummary(**vars(summary), time_budget=controller.snapshot_dict())
            update_run_workload(
                work_dir, duration_s=controller.target_s, grace_s=controller.grace_s,
                elapsed_s=summary.time_budget["elapsed_s"],
            )
        _save(work_dir / "summary.json", asdict(summary))
        return summary

    repo = Path(spec.trl_repo)
    targets = GRPO_TARGET_FILES if config.target_files is None else config.target_files
    available = tuple(f for f in targets if (repo / f).is_file())
    if spec.mode == "kernel-bench" and run_trial_fn is None:
        if spec.kernel in ("auto", "both"):
            allowed = GRPO_TARGET_FILES[:2]
        else:
            allowed = (f"trl/kernels/{spec.kernel}.py",)
        available = tuple(f for f in available if f in allowed)
    snapshot = record_run_snapshot(
        work_dir, track="grpo", python_bin=spec.python_bin, devices=list(spec.devices),
        repo_dirs={"trl": spec.trl_repo},
        sandbox={"isolation_mode": "isolated_overlay_subprocess"},
        workload=dict(
            max_rounds=config.max_rounds, unlimited=config.unlimited,
            mode=spec.mode, model_dir=spec.model_dir, train_file=spec.train_file,
            max_steps=spec.max_steps, per_device_batch_size=spec.per_device_batch_size,
            num_generations=spec.num_generations, max_completion_length=spec.max_completion_length,
            chain_best=config.chain_best, target_files=targets, task_id=task_id,
            branches_per_wave=branches_per_wave,
            staged_verification=staged,
            **({"kernel": spec.kernel, "available_targets": available} if spec.mode == "kernel-bench" else {}),
            **(controller.scheduling() if controller else {}),
        ),
        probe_external=spec.mode != "synthetic" and run_trial_fn is None,
    )

    def admission():
        if controller is not None and controller.should_stop_before_epoch():
            raise _TimeExpired

    set_mailbox = getattr(propose_fn, "set_mailbox", None)
    if callable(set_mailbox):
        set_mailbox(work_dir)
    configure = getattr(propose_fn, "configure_run", None)
    if callable(configure):
        configure(spec.mode, _device_context(snapshot, spec.devices), controller)
    set_stages = getattr(propose_fn, "set_staged_verification", None)
    if callable(set_stages):
        set_stages(staged)
    if spec.mode == "kernel-bench" and run_trial_fn is None and not available:
        return finish(GrpoLoopSummary(0, 0, 0, 0, None, 0.0, "no_kernel_target", []))

    def require_free():
        if run_trial_fn is None and spec.min_free_mem_mib > 0:
            busy = check_gpus_free(spec.devices, spec.min_free_mem_mib)
            if busy:
                raise _GpuBusy(f"gpu_busy_external: {busy}")

    # The initial profile also uses hardware and must wait for its own lease.
    if spec.mode == "grpo-trainer" and run_trial_fn is None:
        baseline_power = GpuPowerMonitor(spec.devices)

        def profile():
            admission()
            require_free()
            with baseline_power:
                return run_trl_subprocess(spec, work_dir / "baseline_profile", None)

        try:
            base_m = run_experiment(scheduler_queue, task_id, "base", (), "baseline_profile",
                                    spec.devices, profile)
            validate_baseline(spec, base_m)
        except (_GpuBusy, _TimeExpired) as exc:
            reason = "time_budget" if isinstance(exc, _TimeExpired) else str(exc)
            return finish(GrpoLoopSummary(0, 0, 0, 0, None, 0.0, reason, []))
        except Exception as exc:
            summary = GrpoLoopSummary(
                0, 0, 0, 0, None, 0.0, "baseline_failed", [],
                diagnostic=_exception_diagnostic(exc) or type(exc).__name__,
            )
            return finish(summary)
        base_prof = dict(
            gpu_telemetry=baseline_power.summary(),
            tokens_per_s=base_m.tokens_per_s,
            steady_tokens_per_s=base_m.steady_tokens_per_s,
            step_time_ms=base_m.step_time_ms,
            steady_step_time_ms=base_m.steady_step_time_ms,
            peak_mem_mib=base_m.peak_mem_mib,
            grad_norm=base_m.grad_norm,
            profile=base_m.profile,
        )
        _save(work_dir / "baseline_profile.json", base_prof)
        set_profile = getattr(propose_fn, "set_baseline_profile", None)
        if callable(set_profile):
            set_profile(base_prof)

    history = []
    counts = dict(PASS=0, REJECT=0, INVALID=0)
    best_name = None
    best_screen = best_result = None
    best_overlay = None
    best_id = "base"
    best_kernel = None
    stagnant = 0
    termination = "max_rounds"
    while config.max_rounds is None or len(history) < config.max_rounds:
        idx = len(history) + 1
        if controller is not None and controller.should_stop_before_epoch():
            termination = "time_budget"
            break
        if scheduler_queue is None:
            try:
                require_free()
            except _GpuBusy as exc:
                termination = str(exc)
                break
        slot = (idx - 1) % branches_per_wave + 1
        if slot == 1:
            parent_id = best_id if config.chain_best else "base"
            base_repo = best_overlay if parent_id != "base" else repo
            parent_screen, parent_result = best_screen, best_result
        node = allocator.branch_context(parent_id, slot, branches_per_wave, lineage_path)
        set_node = getattr(propose_fn, "set_node_context", None)
        guidance_ids = []
        if callable(set_node):
            context = node.copy()
            if not callable(set_mailbox):
                guidance_ids = peek_guidance(work_dir, context)
            set_node(context)
        root = work_dir / f"round_{idx:02d}"
        overlay = root / "overlay"

        def measure(workload, directory):
            arms = iter(("baseline", "candidate", "rollback"))

            def trial(path):
                return run_trl_subprocess(workload, directory / next(arms), path)

            def evaluate():
                admission()
                require_free()
                start = clock() if controller else None
                power = GpuPowerMonitor(workload.devices)

                def measured(path):
                    run = run_trial_fn or trial
                    if path is None:
                        return run(path)
                    with power:
                        return run(path)

                verdict = evaluate_grpo_bcb(workload, measured, overlay)
                verdict.gpu_telemetry = power.summary()
                if controller:
                    controller.record_trial(clock() - start)
                return verdict

            return run_experiment(scheduler_queue, task_id, node["node_id"], node["parent_ids"],
                                  "stage2_realistic" if confirming else "stage1_screen",
                                  spec.devices, evaluate)

        def beats_best(result, parent, incumbent, min_speedup):
            # Compare siblings against the same parent, then rank qualifying siblings.
            if not _beats_parent(result, parent, config.chain_best, min_speedup):
                return False
            return incumbent is parent or _beats_parent(result, incumbent, False, min_speedup)

        record = dict(**node, round=idx, proposal=None, verdict=None, overlay_path=None,
                      error=None, diagnostic=None)
        row = dict(**node, round=idx, name=None, status="INVALID", speedup=0.0, reasons=[], error=None,
                   stage1_screen=None, stage2_realistic=None, promoted=False,
                   screen_threshold_used=threshold, escalated_reason=None,
                   overall_speedup=None, steady_speedup=None, metric_basis=None,
                   diagnostic=None, candidate_peak_mem_mib=None, baseline_peak_mem_mib=None)
        trial_spec = spec
        confirming = False
        improved = False
        try:
            if parent_id != "base":
                set_source_root = getattr(propose_fn, "set_source_root", None)
                if callable(set_source_root):
                    set_source_root(base_repo)
            set_feedback = getattr(propose_fn, "set_retry_feedback", None)
            if callable(set_feedback):
                set_feedback(None)
            overlay_path = None
            for attempt in range(config.director_retries + 1):
                try:
                    if controller is not None:
                        set_budget = getattr(propose_fn, "set_time_budget", None)
                        if callable(set_budget):
                            set_budget(controller.snapshot_dict())
                    admission()
                    proposal = propose_fn(idx, history, available)
                    if guidance_ids:
                        ack_guidance(work_dir, guidance_ids, idx, node["node_id"])
                        guidance_ids = []
                    admission()
                    if isinstance(proposal, dict):
                        if proposal.get("action") == "stop":
                            require_evaluation(history)
                            if (set(proposal) != {"action", "reason"}
                                    or not isinstance(proposal["reason"], str)
                                    or not proposal["reason"].strip()):
                                raise ValueError("invalid stop proposal")
                            termination = "director"
                            break
                        validate_screen_options(proposal)
                        proposal = GrpoProposal(**proposal)
                    if not isinstance(proposal, GrpoProposal) or not isinstance(proposal.name, str):
                        raise ValueError("invalid proposal")
                    touched = list(proposal.normalized_file_edits().keys())
                    if not touched and not (proposal.new_files or {}):
                        raise ValueError("proposal has no edits")
                    for tf in touched:
                        if tf not in available:
                            raise ValueError(f"proposal outside available targets: {tf}")
                    record["proposal"] = asdict(proposal)
                    json.dumps(record["proposal"])
                    overlay_path = apply_overlay(base_repo, proposal, overlay)
                    if spec.mode == "kernel-bench" and run_trial_fn is None:
                        changed = [f for f in touched if (base_repo / f).read_bytes() != (overlay / f).read_bytes()]
                        trial_spec = bind_kernel_spec(spec, changed)
                        if best_kernel and trial_spec.kernel != best_kernel:
                            raise ValueError(f"parent was measured with {best_kernel}, keep the same benchmark")
                    break
                except _TimeExpired:
                    raise
                except Exception as prop_exc:
                    if isinstance(prop_exc, transport.TransportError) and not _retryable(prop_exc):
                        raise
                    admission()
                    record["proposal"] = None
                    if callable(set_feedback):
                        detail = (
                            f": {sanitize_diagnostic(str(prop_exc), max_chars=400)}"
                            if isinstance(prop_exc, (ValueError, SyntaxError))
                            else ""
                        )
                        set_feedback(f"{type(prop_exc).__name__}{detail}")
                    if attempt == config.director_retries:
                        raise
            if termination == "director":
                break
            touched_files = list(proposal.normalized_file_edits().keys()) + list((proposal.new_files or {}).keys())
            row.update(
                name=proposal.name,
                target_file=proposal.target_file or (touched_files[0] if touched_files else ""),
                files=touched_files,
            )
            record["overlay_path"] = str(overlay_path)
            if proposal.screen_min_speedup is not None:
                row["screen_threshold_used"] = screen_threshold(
                    spec.min_speedup, confirmation, proposal.screen_min_speedup)
            if confirmation:
                trial_spec = replace(trial_spec, min_speedup=row["screen_threshold_used"])
            admission()
            verdict = measure(trial_spec, root)
            result = row["stage1_screen"] = _stage_result(trial_spec, verdict)
            improved = beats_best(result, parent_screen, best_screen, trial_spec.min_speedup)
            if confirmation:
                row["escalated_reason"] = escalation_reason(
                    result, proposal.escalate_to_stage2, improved=improved)
            if row["escalated_reason"]:
                confirming = True
                record["stage1_screen"] = asdict(verdict)
                admission()
                verdict = measure(confirmation, root / "stage2_realistic")
                result = row["stage2_realistic"] = _stage_result(confirmation, verdict)
                improved = beats_best(result, parent_result, best_result, spec.min_speedup)
            record["verdict"] = asdict(verdict)
            row.update(result, kernel=trial_spec.kernel)
            if "promotion_blocked_reason" in result:
                record["promotion_blocked_reason"] = result["promotion_blocked_reason"]
            if confirming and verdict.status != "PASS":
                row["reasons"] = ["stage2_confirm_failed", *verdict.reasons]
            elif confirmation and verdict.status == "PASS" and (not confirming or not improved):
                reason = result.get("promotion_blocked_reason", "no_gain_over_parent")
                row.update(status="REJECT", reasons=[reason])
            if getattr(verdict, "grad_rel_diff", None) is not None:
                row["grad_rel_diff"] = verdict.grad_rel_diff
            if verdict.candidate.profile is not None:
                row["candidate_profile"] = verdict.candidate.profile
            if verdict.baseline.profile is not None:
                row["baseline_profile"] = verdict.baseline.profile
        except Exception as exc:
            if isinstance(exc, (_TimeExpired, _GpuBusy)):
                termination = "time_budget" if isinstance(exc, _TimeExpired) else str(exc)
                if not confirming:
                    root.mkdir(exist_ok=True)
                    _save(root / "not_started.json", dict(reason=termination, proposal=record["proposal"]))
                    break
            if isinstance(exc, transport.TransportError):
                row["reasons"] = ["provider_failed"]
                if str(exc) in transport.PERMANENT_ERRORS:
                    termination = "provider_failed"
            record["error"] = row["error"] = type(exc).__name__
            record["diagnostic"] = row["diagnostic"] = _exception_diagnostic(exc)
            row["status"] = "INVALID"
            if confirming:
                reason = termination if termination != "max_rounds" else type(exc).__name__
                row["stage2_realistic"] = dict(**staged["stage2_realistic"], status="INVALID",
                                               reasons=[reason])
                row["reasons"] = ["stage2_confirm_failed", reason]

        counts[row["status"]] += 1
        stagnant += 1
        record["promoted"] = row["promoted"] = (
            row["status"] == "PASS" and improved and (confirmation is None or confirming)
        )
        if row["promoted"]:
            best_name = row["name"]
            best_id = node["node_id"]
            best_screen, best_result = row["stage1_screen"], result
            best_overlay = overlay
            if spec.mode == "kernel-bench" and run_trial_fn is None:
                best_kernel = trial_spec.kernel
            stagnant = 0
        elif row["status"] == "PASS" and "speedup_vs_parent" in row:
            row["reasons"] = [*row["reasons"], "no_gain_over_parent"]
        history.append(_safe_json(row))
        if provider_failure_limit(history):
            termination = "provider_failed"
        record.update(screen_threshold_used=row["screen_threshold_used"],
                      escalated_reason=row["escalated_reason"])
        if row["stage1_screen"] is not None:
            _save(root / "verdict.json", {**(record["verdict"] or {}), **row})
        _save(trajectories / f"round_{idx:02d}.json", {**record, "status": row["status"]})
        with (work_dir / "journal.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(history[-1], allow_nan=False) + "\n")
        _save(work_dir / "monitor.json", inspect_grpo_run(work_dir))
        if termination != "max_rounds":
            break
        if not config.unlimited and stagnant >= config.max_stagnant_rounds:
            termination = "max_stagnant_rounds"
            break

    best_speedup = best_result["speedup"] if best_result else 0.0
    summary = GrpoLoopSummary(len(history), counts["PASS"], counts["REJECT"], counts["INVALID"],
                              best_name, best_speedup, termination, history)
    return finish(summary)


def _outline_source(text: str) -> list[str]:
    """Return compact class/function line ranges so large files don't overflow prompt context."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [f"lines 1-{len(text.splitlines())}"]
    items: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            items.append(f"def {node.name} (L{node.lineno}-L{node.end_lineno})")
        elif isinstance(node, ast.ClassDef):
            items.append(f"class {node.name} (L{node.lineno}-L{node.end_lineno})")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    items.append(f"  .{child.name} (L{child.lineno}-L{child.end_lineno})")
    return items


def _read_window(source_root: Path, rel_file: str, start_line: int, end_line: int, max_lines: int = 260) -> str:
    lines = (source_root / rel_file).read_text(encoding="utf-8").splitlines()
    lo = max(1, int(start_line))
    hi = min(len(lines), max(lo, int(end_line)), lo + max_lines - 1)
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1))


def _parse_proposal_payload(data: dict, source_root: Path | None = None) -> GrpoProposal:
    if isinstance(data.get("proposal"), dict):
        data = {**{k: data[k] for k in SCREEN_FIELDS if k in data}, **data["proposal"]}
    allowed_keys = {"name", "target_file", "edits", "rationale", "diagnosis", "file_edits", "new_files"}
    validate_screen_options(data)
    filtered = {k: v for k, v in data.items() if k in allowed_keys or k in SCREEN_FIELDS}
    # LLMs frequently emit JSON null for unused single-file fields when returning multi-file `file_edits`.
    if filtered.get("target_file") is None:
        filtered["target_file"] = ""
    if filtered.get("edits") is None:
        filtered["edits"] = []
    if filtered.get("rationale") is None:
        filtered["rationale"] = ""
    if filtered.get("diagnosis") is None:
        filtered["diagnosis"] = ""
    # Normalize `file_edits` if emitted as list of {file/path, edits} objects
    if isinstance(filtered.get("file_edits"), list):
        by_file: dict[str, list[dict]] = {}
        for item in filtered["file_edits"]:
            if not isinstance(item, dict):
                raise ValueError("invalid file_edits entry")
            fp = item.get("file") or item.get("path") or item.get("target_file")
            ed = item.get("edits")
            if not isinstance(fp, str) or not isinstance(ed, list):
                raise ValueError("invalid file_edits entry")
            by_file.setdefault(fp, []).extend(ed)
        filtered["file_edits"] = by_file
    proposal = GrpoProposal(**filtered)
    if not all(isinstance(v, str) for v in (
        proposal.name, proposal.target_file, proposal.diagnosis, proposal.rationale
    )) or not isinstance(proposal.edits, list):
        raise ValueError("invalid proposal fields")
    if proposal.edits:
        _validate_edit_list(proposal.edits)
    if proposal.file_edits is not None:
        if not isinstance(proposal.file_edits, dict):
            raise ValueError("invalid file_edits")
        for fpath, edits in proposal.file_edits.items():
            if not isinstance(fpath, str):
                raise ValueError("invalid file_edits key")
            _validate_edit_list(edits)
    file_edits = proposal.normalized_file_edits()
    if proposal.new_files is not None:
        _validate_new_files(proposal.new_files, file_edits, source_root)
    if not file_edits and not proposal.new_files:
        raise ValueError("proposal contains no edits")
    return proposal


def astra_proposer(
    config_dir: Path, trl_repo: Path, *, trace_dir: Path | None = None, workload_hint: str = "",
    max_read_turns: int = 3, inline_source_limit_bytes: int = 45_000,
):
    from agent_framework.pilots.qwen3_loop.transport import complete

    attempts = {}

    source_root = trl_repo
    baseline_profile: dict | None = None
    retry_feedback: str | None = None
    time_budget: dict | None = None
    staged_verification = {}
    node_context = {}
    round_windows: dict[int, dict[str, list[dict]]] = {}
    skill_guidance = ""
    mode, hardware, controller = "grpo-trainer", [], None

    def configure_run(run_mode, devices, budget):
        nonlocal mode, hardware, controller, skill_guidance
        mode, hardware, controller = run_mode, devices, budget
        skill_guidance = fast_path_guidance(hardware) if mode == "grpo-trainer" else ""

    mailbox = None

    def set_mailbox(work):
        nonlocal mailbox
        mailbox = work

    def set_node_context(context):
        nonlocal node_context
        node_context = context

    def set_staged_verification(stages):
        nonlocal staged_verification
        staged_verification = stages

    def set_source_root(root: Path):
        nonlocal source_root
        source_root = root

    def set_baseline_profile(profile: dict | None):
        nonlocal baseline_profile
        baseline_profile = profile

    def set_time_budget(snapshot: dict | None):
        nonlocal time_budget
        time_budget = snapshot

    def set_retry_feedback(message: str | None):
        nonlocal retry_feedback
        retry_feedback = message

    def _call_model(payload_prompt: str, idx: int, attempt: int, turn: int) -> str:
        if trace_dir is not None:
            work = trace_dir / f"round_{idx:02d}_attempt_{attempt:02d}_turn_{turn:02d}"
            work.mkdir(mode=0o700)
            return complete(config_dir, payload_prompt, work)
        with TemporaryDirectory() as scratch:
            return complete(config_dir, payload_prompt, Path(scratch))

    def propose(idx, history, available_files):
        attempt = attempts[idx] = attempts.get(idx, 0) + 1
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
        trace = dict(round=idx, attempt=attempt, target_files=available_files, turns=[], raw_response_len=0)
        try:
            raw_sizes = {f: (source_root / f).stat().st_size for f in available_files}
            inline_mode = sum(raw_sizes.values()) <= inline_source_limit_bytes
            opened_windows: dict[str, list[dict]] = round_windows.setdefault(idx, {})
            outlines = None if inline_mode else {
                f: {
                    "lines": len((source_root / f).read_text(encoding="utf-8").splitlines()),
                    "symbols": _outline_source((source_root / f).read_text(encoding="utf-8")),
                }
                for f in available_files
            }
            sources = {f: (source_root / f).read_text(encoding="utf-8") for f in available_files} if inline_mode else None

            for turn in range(1, max_read_turns + 2):
                must_propose = inline_mode or turn > max_read_turns
                if mode == "kernel-bench":
                    goal = (
                        "Measure a TRL kernel microbenchmark (screening signal only). Only the edited "
                        "kernel(s) in available_files will be benchmarked. Focus on bottlenecks that also "
                        "transfer to real long-sequence forward and backward paths. Keep the same target "
                        "as a promoted parent. Do not claim full end-to-end saturation from kernel-bench alone. "
                    )
                else:
                    goal = (
                        "Optimize TRL GRPO end-to-end. Use the supplied phase profile to prioritize "
                        "both rollout (generation/KV cache/sampling) and training (forward, backward, "
                        "logprob/loss, optimizer/FSDP). Treat short runs (e.g. <=128 tokens) as Stage-1 "
                        "screening ONLY: once Stage-1 passes, Stage-2 automatically escalates to realistic "
                        "simulation on real dataset prompts (>=512 tokens) with early exit once steady-state "
                        "metrics stabilize (longer cycle times are expected and acceptable). Target real "
                        "long-sequence bottlenecks rather than 128-token micro-noise. "
                    )
                header = (
                    goal + "Use the selected hardware below. If unknown, do not assume a GPU model. "
                    "Optimize in place without adding framework complexity or wrappers. Preserve all "
                    "official APIs, inputs, outputs, token, loss and gradient semantics and safe fallbacks "
                    "for seamless drop-in replacement. "
                    "Use file_edits mapping paths to [{old, new}] or target_file and edits. "
                    "Optional focused helpers may be added via new_files under trl/kernels/.\n"
                    "Use the provided canonical node_id/parent_id lineage (base -> A1, A2, A3 -> B1, B2...) "
                    "and branch focus when generating distinct hypotheses. When running under a shared "
                    "multi-task scheduler, hardware trials run serially without contention.\n"
                    "Dynamic stage gate: if short Stage-1 headroom looks modest but Stage-2 realistic long-sequence "
                    "simulation should show clear gains, you may set optional JSON \"screen_min_speedup\" (in "
                    "[0.99, min_speedup]) or \"escalate_to_stage2\": true while keeping full correctness. "
                    "GPU power-wall & saturation criterion: inspect measured gpu_telemetry (power_draw_w_mean, "
                    "power_limit_w, power_wall_ratio, gpu_util_mean_pct) in history. Ideal optimization should drive "
                    "compute toward the GPU power wall / full SM saturation. If power_wall_ratio < 0.70 or "
                    "gpu_util_mean_pct < 85%, host/launch/data-pipeline headroom remains — do not stop early. "
                    "When operating without a fixed time cap, stop only after verified Stage-2 evidence and "
                    "power/utilization saturation show negligible remaining headroom, citing node IDs and power stats. "
                    "Never return \"stop\" before at least one real candidate has been benchmarked.\n"
                )
                if must_propose:
                    header += (
                        "Return ONLY one JSON object with keys: name, diagnosis, rationale, and either "
                        "(target_file + edits) or (file_edits and optional new_files). Every old string must match "
                        "the exact file text once. Avoid repeating failed attempts.\n"
                    )
                else:
                    header += (
                        f"Turn {turn}/{max_read_turns + 1}: you may either request exact source windows by returning "
                        "ONLY JSON `{\"action\": \"read\", \"requests\": [{\"file\": \"...\", \"start_line\": 1, \"end_line\": 200}]}` "
                        "(up to 4 windows per turn, 260 lines each), OR submit your final proposal JSON directly with "
                        "name, diagnosis, rationale, and (file_edits / new_files / target_file+edits).\n"
                    )
                ids = peek_guidance(mailbox, node_context) if mailbox else []
                body = dict(
                    **node_context, round=idx,
                    attempt=attempt,
                    workload=workload_hint, mode=mode, hardware=hardware,
                    staged_verification=staged_verification,
                    available_files=list(available_files),
                    baseline_profile=baseline_profile,
                    history=history,
                    retry_feedback=retry_feedback,
                )
                budget = controller.snapshot_dict() if controller else time_budget
                if budget is not None:
                    body["time_budget"] = budget
                    header += (
                        "Use time_budget.phase to explore, exploit or wrap up, reserving sufficient window "
                        "for both Stage-1 screening and Stage-2 realistic confirmation (do not stop solely "
                        "because a short <=128-token check showed no gain while real long-sequence rollout "
                        "or training phases remain unexplored). Only return {\"action\":\"stop\",\"reason\":\"...\"} "
                        "after verified evidence confirms no worthwhile headroom.\n"
                    )
                # Keep fast_path_skill in every stateless turn so the propose turn retains full guidance.
                if skill_guidance:
                    body["fast_path_skill"] = skill_guidance
                if inline_mode:
                    body["sources"] = sources
                else:
                    body["outlines"] = outlines
                    if opened_windows:
                        body["opened_windows"] = opened_windows

                prompt = header + json.dumps(_safe_json(body))
                if controller is not None and controller.should_stop_before_epoch():
                    raise _TimeExpired
                answer = _call_model(prompt, idx, attempt, turn)
                if mailbox:
                    ack_guidance(mailbox, ids, idx, node_context.get("node_id"))
                trace["raw_response_len"] += len(answer)
                parsed = parse_json_reply(answer, allow_reads=not must_propose)
                trace["turns"].append({"turn": turn, "action": parsed.get("action", "propose"), "len": len(answer)})

                if isinstance(parsed, dict) and parsed.get("action") == "read" and not must_propose:
                    reqs = parsed.get("requests")
                    if not isinstance(reqs, list) or not reqs:
                        raise ValueError("empty read requests")
                    for req in reqs[:4]:
                        fpath = req.get("file")
                        if fpath not in available_files:
                            raise ValueError(f"disallowed read file: {fpath}")
                        s_line = int(req.get("start_line", 1))
                        e_line = int(req.get("end_line", s_line + 200))
                        opened_windows.setdefault(fpath, []).append({
                            "start_line": s_line,
                            "end_line": e_line,
                            "content": _read_window(source_root, fpath, s_line, e_line),
                        })
                    continue

                if parsed.get("action") == "stop":
                    return parsed
                proposal = _parse_proposal_payload(parsed, source_root)
                trace["parsed_proposal"] = asdict(proposal)
                return proposal

            raise ValueError("proposer exceeded read turns without submitting a proposal")
        except Exception as exc:
            # Provider transport exceptions may carry credentials; never persist raw exception text in traces.
            trace["error_type"] = type(exc).__name__
            raise
        finally:
            if trace_dir is not None:
                # A failed attempt to reuse a turn must leave its original trace intact.
                with suppress(FileExistsError):
                    _save(trace_dir / f"api_round_{idx:02d}_attempt_{attempt:02d}.json", trace,
                          exclusive=True)

    propose.set_mailbox = set_mailbox
    propose.configure_run = configure_run
    propose.set_node_context = set_node_context
    propose.set_staged_verification = set_staged_verification
    propose.set_source_root = set_source_root
    propose.set_baseline_profile = set_baseline_profile
    propose.set_retry_feedback = set_retry_feedback
    propose.set_time_budget = set_time_budget
    return propose


def _demo(root, chain_best=False):
    target = root / GRPO_TARGET_FILES[0]
    target.parent.mkdir(parents=True)
    target.write_text("tile = 1\n", encoding="utf-8")
    spec = GrpoWorkloadSpec("", "", str(root), sys.executable)

    def propose(idx, history, files):
        old = str(idx) if chain_best else "1"
        return GrpoProposal(f"tile-{idx + 1}", files[0], [{"old": old, "new": str(idx + 1)}])

    rates = iter((102, 110, 106))

    def trial(overlay):
        return GrpoMeasurement(next(rates) if overlay else 100, 10, 0, 1, [1] * 4, 4)

    return run_grpo_loop(spec, root / "work", propose, run_trial_fn=trial,
                         config=GrpoLoopConfig(max_rounds=3, chain_best=chain_best))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--demo", action="store_true")
    action.add_argument("--run", type=Path, metavar="WORK_DIR")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--trl-repo", type=Path, default=Path.cwd())
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--mode", choices=("kernel-bench", "grpo-trainer", "synthetic"),
                        default="kernel-bench")
    parser.add_argument("--kernel", default="auto")
    parser.add_argument("--targets", help="comma-separated TRL source paths")
    parser.add_argument("--max-rounds", type=parse_round_limit)
    parser.add_argument("--branches-per-wave", type=int, default=1)
    parser.add_argument("--unlimited", action="store_true")
    parser.add_argument("--duration", help="soft time budget, e.g. 1h30m")
    parser.add_argument("--grace-s", type=int, help="grace period for in-flight work in seconds")
    parser.add_argument("--chain-best", action="store_true",
                        help="Apply proposals on top of the fastest passing overlay")
    parser.add_argument("--max-stagnant-rounds", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--confirm-completion-length", type=int,
                        help="default 512 for short trainer runs, 0 disables confirmation")
    parser.add_argument("--confirm-steps", type=int, default=8)
    parser.add_argument("--confirm-min-steady-steps", type=int, default=4)
    parser.add_argument("--confirm-timeout-s", type=float, default=1200)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--screen-min-speedup", type=float)
    parser.add_argument("--min-free-mem-mib", type=float, default=0.0,
                        help="Abort cleanly before API spend if any target GPU has less free VRAM (MiB)")
    parser.add_argument("--timeout-s", type=float, default=420.0)
    args = parser.parse_args(argv)
    if args.demo:
        with TemporaryDirectory() as directory:
            summary = _demo(Path(directory), chain_best=args.chain_best)
    else:
        if args.config is None:
            parser.error("--run requires --config")
        targets = None if args.targets is None else tuple(t.strip() for t in args.targets.split(","))
        try:
            config = GrpoLoopConfig(max_rounds=args.max_rounds, unlimited=args.unlimited,
                                    screen_min_speedup=args.screen_min_speedup,
                                    duration_s=args.duration, grace_s=args.grace_s,
                                    confirm_completion_length=args.confirm_completion_length,
                                    confirm_steps=args.confirm_steps,
                                    confirm_min_steady_steps=args.confirm_min_steady_steps,
                                    confirm_timeout_s=args.confirm_timeout_s,
                                    max_stagnant_rounds=args.max_stagnant_rounds,
                                    target_files=targets, chain_best=args.chain_best)
        except ValueError as exc:
            parser.error(str(exc))
        options = {}
        if any(field.name == "kernel" for field in fields(GrpoWorkloadSpec)):
            options["kernel"] = args.kernel
        spec = GrpoWorkloadSpec(
            model_dir=args.model_dir, train_file=args.train_file, trl_repo=str(args.trl_repo.resolve()),
            python_bin=args.python, devices=tuple(d.strip() for d in args.devices.split(",")),
            mode=args.mode, max_steps=args.max_steps, per_device_batch_size=args.batch_size,
            num_generations=args.num_generations, max_completion_length=args.max_completion_length,
            min_speedup=args.min_speedup, min_free_mem_mib=args.min_free_mem_mib,
            timeout_s=args.timeout_s, **options,
        )
        propose = astra_proposer(
            args.config, args.trl_repo, trace_dir=args.run / "traces",
            workload_hint=f"mode={args.mode} devices={args.devices} kernel={args.kernel}",
        )
        summary = run_grpo_loop(spec, args.run, propose, config=config,
                                branches_per_wave=args.branches_per_wave)
    print(json.dumps(asdict(summary), allow_nan=False))


if __name__ == "__main__":
    main()
