"""Bounded GRPO proposal loop with optional best-parent chaining."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import shutil
import subprocess
import sys
import time
import threading
from contextlib import suppress
from dataclasses import KW_ONLY, asdict, dataclass, field, fields, replace
from pathlib import Path
from agent_framework.pilots.worker_launch import isolated
from tempfile import TemporaryDirectory

from agent_framework.director_chat import commit_guidance, guidance_receipt, peek_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload
from agent_framework.live_telemetry import LiveInspector, LiveRunTracker
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_on_devices
from agent_framework.task_contract import task_context
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.time_budget import TimeBudgetController, loop_budget, parse_round_limit

from ..kernel_loop.materialize import _apply, _guard, explain_preflight
from ..source_overlay import (
    _compile_source, _interface_preserved, _write_overlay, is_allowed_package_file, list_package_files, merge_overlays,
)
from ..unified_loop import (
    WavePlanner, _device_context, _outline_source, _read_window, _safe_json, _traceback_excerpt, planning_failure,
)
from ..stage_gate import OptimizerAbstained, abstention, branch_parents, failure_reason, modified_files
from ..proposal_api import _Expired, _retryable, complete_with_retry, parse_json_reply, provider_failure_limit
from ..qwen3_loop import transport
from ..stage_gate import (
    SCREEN_FIELDS, confirmed_pass, escalation_reason, validate_stop_evidence, screen_threshold, validate_screen_options,
)
from .evaluator import (
    GrpoMeasurement, GrpoWorkloadSpec, check_gpus_free, evaluate_grpo_bcb,
    run_trl_subprocess, sanitize_diagnostic, bind_kernel_spec, validate_baseline,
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

_NEW_KERNEL_FILE_RE = re.compile(r"^trl/(?:kernels/[a-z][a-z0-9_]*|_myinfra_kernels/[A-Za-z_][A-Za-z0-9_]*)\.py$")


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
    adopted_guidance_ids: list[str] = field(default_factory=list)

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
            if not is_allowed_package_file(path, "trl"):
                raise ValueError(f"unknown GRPO target: {path}")

    def confirmation(self, spec: GrpoWorkloadSpec) -> GrpoWorkloadSpec | None:
        length = self.confirm_completion_length
        if length == 0:
            return None
        if spec.mode != "grpo-trainer":
            # Standalone benchmarks still need a fresh, independent verification.
            return spec
        if length is None:
            length = max(512, spec.max_completion_length)
        return replace(spec, max_completion_length=length, max_steps=self.confirm_steps,
                       early_stop_steady=False, min_steady_steps=self.confirm_min_steady_steps,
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
    occupied = {name.casefold() for name in file_edits}
    for rel_path, content in new_files.items():
        if (not is_allowed_package_file(rel_path, "trl") or not _NEW_KERNEL_FILE_RE.fullmatch(rel_path)
                or rel_path.casefold().endswith("/__init__.py")):
            raise ValueError(f"expected a new TRL kernel module: {rel_path}")
        if rel_path.casefold() in occupied:
            raise ValueError(f"new file conflicts with edits: {rel_path}")
        occupied.add(rel_path.casefold())
        if trl_repo is not None and ((trl_repo / rel_path).exists()
                                     or (trl_repo / rel_path).resolve() != trl_repo.resolve() / rel_path):
            raise ValueError(f"new file already exists: {rel_path}")
        if not isinstance(content, str) or not content.strip() or len(content.encode()) > 256 * 1024:
            raise ValueError(f"empty or oversized new file content: {rel_path}")


def apply_overlay(trl_repo: Path, proposal: GrpoProposal, overlay_dir: Path) -> Path:
    """Return the primary edited file in a fresh, importable copy of the TRL package."""
    file_edits = proposal.normalized_file_edits()
    new_files = proposal.new_files or {}
    if not file_edits and not new_files:
        raise ValueError("expected an allowed target and nonempty edits")
    if proposal.target_file and not is_allowed_package_file(proposal.target_file, "trl"):
        raise ValueError("expected an allowed target and nonempty edits")
    _validate_new_files(new_files, file_edits, trl_repo)

    resolved_repo = trl_repo.resolve()
    edited_contents: dict[str, str] = {}

    for target, edits in file_edits.items():
        if not is_allowed_package_file(target, "trl"):
            raise ValueError(f"disallowed target file: {target}")
        _validate_edit_list(edits)
        source = trl_repo / target
        if source.resolve() != resolved_repo / target or not source.is_file():
            raise ValueError("target outside repository")
        original = source.read_text(encoding="utf-8")
        options = dict(allowed_package="trl", source_rel_path=target)
        try:
            edited = _apply(original, edits)
            _guard(original, edited, **options)
        except (ValueError, SyntaxError) as exc:
            feedback = explain_preflight(original, edits, **options)
            if feedback:
                raise ValueError(feedback[1]) from exc
            raise
        _compile_source(target, edited)
        if not _interface_preserved(original, edited):
            raise ValueError("changed public interface or module structure")
        edited_contents[target] = edited

    for rel_path, content in new_files.items():
        try:
            _guard("", content, allowed_package="trl", source_rel_path=rel_path)
        except ValueError as exc:
            token = getattr(exc, "token", None)
            hint = f" ({token!r})" if token and len(token) <= 128 else ""
            raise ValueError(f"{rel_path}: {exc}{hint} - use only approved kernel imports and operations") from exc
        _compile_source(rel_path, content)
        edited_contents[rel_path] = content

    if (overlay_dir.resolve().is_relative_to(resolved_repo / "trl") or overlay_dir.is_symlink()
            or (trl_repo / "trl").is_symlink()):
        raise ValueError("unsafe TRL overlay")
    destination = overlay_dir / "trl"
    if destination.is_symlink() or (resolved_repo / "trl").is_relative_to(destination.resolve()):
        raise ValueError("unsafe TRL destination")
    if destination.exists():
        shutil.rmtree(destination)
    _write_overlay(resolved_repo, overlay_dir, "trl", {}, edited_contents)

    primary = proposal.target_file if proposal.target_file in edited_contents else next(iter(edited_contents))
    return overlay_dir / primary


def _save(path, data, *, exclusive=False):
    content = json.dumps(_safe_json(data), indent=2, allow_nan=False) + "\n"
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(content)


def _run_driver(spec, directory, overlay):
    try:
        return run_trl_subprocess(spec, directory, overlay)
    except subprocess.CalledProcessError as exc:
        exc.diagnostic = _traceback_excerpt(directory.resolve(), exc)
        raise


def _exception_diagnostic(exc: Exception) -> str | None:
    # Transport exceptions may contain credentials. Only relay driver diagnostics and validation errors.
    raw = getattr(exc, "diagnostic", None)
    if isinstance(exc, subprocess.CalledProcessError):
        raw = raw or exc.stderr or exc.output
    if not raw and isinstance(exc, (ValueError, SyntaxError)):
        raw = str(exc)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    return sanitize_diagnostic(str(raw)) if raw else None


class _GpuBusy(Exception):
    pass


class _TimeExpired(Exception):
    """A proposal or source read finished too late to admit more work."""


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
        compared_steps=verdict.compared_steps, max_reward_drop=verdict.max_reward_drop,
        param_dtype=verdict.candidate.param_dtype, input_sha256=verdict.candidate.input_sha256,
        rank_evidence=verdict.candidate.rank_evidence,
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
    spec: GrpoWorkloadSpec, work_dir: Path, propose_fn=None, *, run_trial_fn=None,
    config_dir=None, workload_ref=None, api_retries=2,
    config: GrpoLoopConfig | None = None, clock=time.monotonic,
    scheduler_queue=None, task_id="grpo", branches_per_wave=None, device_pool=None,
    live_observe=None, live_observe_delay_s=25.0, live_observe_interval_s=60.0,
    max_live_consults_per_wave=2, max_midflight_branches_per_wave=2,
) -> GrpoLoopSummary:
    if branches_per_wave is None:
        branches_per_wave = 3 if config_dir is not None else 1
    if type(branches_per_wave) is not int or branches_per_wave < 1:
        raise ValueError("expected positive branches_per_wave")
    work_dir = Path(work_dir)
    devices = tuple(device_pool) if device_pool is not None else tuple(spec.devices)
    if len(devices) < len(spec.devices):
        raise ValueError("device_pool too small for task")
    if type(api_retries) is not int or api_retries < 0:
        raise ValueError("expected nonnegative api_retries")
    if propose_fn is None:
        if config_dir is None:
            raise ValueError("expected config_dir or propose_fn")
        propose_fn = astra_proposer(Path(config_dir), Path(spec.trl_repo),
                                    trace_dir=work_dir / "api-traces", workload_hint=f"mode={spec.mode}")
    elif inspect.isfunction(propose_fn) and hasattr(propose_fn, "for_run"):
        # Explicit single-proposal users retain the original optimizer-only API.
        if config_dir is None and branches_per_wave > 1:
            config_dir = propose_fn.config_dir
        propose_fn = propose_fn.for_run(work_dir, Path(spec.trl_repo))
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

    repo = Path(spec.trl_repo).resolve()
    catalog = list_package_files(repo, package_name="trl")
    targets = GRPO_TARGET_FILES if config.target_files is None else config.target_files
    available = tuple(f for f in targets if f in catalog)
    restricted = config.target_files is not None
    if restricted and (not available or len(available) != len(targets)):
        raise ValueError("missing or unsafe GRPO target")
    if not available and config.target_files is None:
        available = tuple(catalog[:len(GRPO_TARGET_FILES)])
    if spec.mode == "kernel-bench" and run_trial_fn is None:
        if spec.kernel in ("auto", "both"):
            allowed = GRPO_TARGET_FILES[:2]
        else:
            allowed = (f"trl/kernels/{spec.kernel}.py",)
        available = tuple(f for f in available if f in allowed)
    workload = dict(
        max_rounds=config.max_rounds, unlimited=config.unlimited, mode=spec.mode,
        max_steps=spec.max_steps, per_device_batch_size=spec.per_device_batch_size,
        num_generations=spec.num_generations, max_completion_length=spec.max_completion_length,
        optim=spec.optim, beta=spec.beta, gradient_accumulation_steps=spec.gradient_accumulation_steps,
        dtype=spec.dtype, reward_fn=spec.reward_fn, max_loss_rel_diff=spec.max_loss_rel_diff,
        max_grad_rel_diff=spec.max_grad_rel_diff, min_speedup=spec.min_speedup, workload_ref=workload_ref,
        chain_best=config.chain_best, target_files=available, task_id=task_id, branches_per_wave=branches_per_wave,
        staged_verification=staged, package_files=available if restricted else catalog, device_pool=devices,
        **({"kernel": spec.kernel, "available_targets": available} if spec.mode == "kernel-bench" else {}),
    )
    workload["assessment"] = spec.assessment_contract()
    snapshot = record_run_snapshot(
        work_dir, track="grpo", python_bin=spec.python_bin, devices=list(devices),
        repo_dirs={"trl": spec.trl_repo},
        sandbox={"requested_mode": "isolated" if isolated() else "trusted"},
        workload=dict(workload, model_dir=spec.model_dir, train_file=spec.train_file,
                      **(controller.scheduling() if controller else {})),
        probe_external=spec.mode != "synthetic" and run_trial_fn is None,
    )

    hardware = _device_context(snapshot, devices)
    planner = None
    if config_dir is not None:
        traces = work_dir / "api-traces"
        traces.mkdir(mode=0o700, exist_ok=True)
        planner = WavePlanner(Path(config_dir), traces, controller, api_retries,
                              require_confirmation=bool(confirmation))

    if live_observe is None:
        live_observe = run_trial_fn is None and planner is not None
    tracker = LiveRunTracker(work_dir)
    history = []
    inspector = LiveInspector(repo, "trl", work_dir=work_dir, live_tracker=tracker,
                              target_files=available, history_provider=history.copy,
                              allowed_files=available if restricted else None)
    observed_wave = checks = dispatched = 0

    def admission():
        if controller is not None and controller.should_stop_before_epoch():
            raise _TimeExpired

    set_mailbox = getattr(propose_fn, "set_mailbox", None)
    if callable(set_mailbox):
        set_mailbox(work_dir)
    configure = getattr(propose_fn, "configure_run", None)
    if callable(configure):
        configure(spec.mode, hardware, controller)
    set_stages = getattr(propose_fn, "set_staged_verification", None)
    if callable(set_stages):
        set_stages(staged)
    if spec.mode == "kernel-bench" and run_trial_fn is None and not available:
        return finish(GrpoLoopSummary(0, 0, 0, 0, None, 0.0, "no_kernel_target", []))

    def require_free(settings):
        if run_trial_fn is None and settings.min_free_mem_mib > 0:
            busy = check_gpus_free(settings.devices, settings.min_free_mem_mib)
            if busy:
                raise _GpuBusy(f"gpu_busy_external: {busy}")

    # The initial profile also uses hardware and must wait for its own lease.
    if spec.mode == "grpo-trainer" and run_trial_fn is None:
        def profile(settings):
            admission()
            require_free(settings)
            baseline_power = GpuPowerMonitor(settings.devices)
            directory = work_dir / "baseline_profile"
            tracker.register_trial_start("base", task_id=task_id, label="baseline_profile", parent_ids=[],
                                         devices=settings.devices, root=directory, overlay=None)
            status = "INVALID"
            try:
                publish = tracker.update_arm("base", "baseline_profile", arm_dir=directory, monitor=baseline_power)
                with baseline_power:
                    measurement = _run_driver(settings, directory, None)
                publish(baseline_power.live_snapshot(20))
                validate_baseline(settings, measurement)
                status = "PASS"
                return measurement, baseline_power.summary(), settings.devices
            finally:
                tracker.register_trial_end("base", status=status)

        try:
            base_m, baseline_power, base_devices = run_on_devices(
                scheduler_queue, task_id, "base", (), "baseline_profile", spec, profile, device_pool)
        except (_GpuBusy, _TimeExpired) as exc:
            reason = "time_budget" if isinstance(exc, _TimeExpired) else str(exc)
            return finish(GrpoLoopSummary(0, 0, 0, 0, None, 0.0, reason, []))
        except Exception as exc:
            if failure_reason(exc) == "cuda_unavailable":
                failure = dict(task_id=task_id, node_id="base", status="INVALID", reasons=["cuda_unavailable"])
                _save(work_dir / "baseline_profile.json", failure)
                return finish(GrpoLoopSummary(0, 0, 0, 0, None, 0.0, "baseline_failed", [],
                                              diagnostic="cuda_unavailable"))
            summary = GrpoLoopSummary(
                0, 0, 0, 0, None, 0.0, "baseline_failed", [],
                diagnostic=_exception_diagnostic(exc) or type(exc).__name__,
            )
            return finish(summary)
        base_prof = dict(
            gpu_telemetry=baseline_power, leased_devices=list(base_devices),
            tokens_per_s=base_m.tokens_per_s,
            steady_tokens_per_s=base_m.steady_tokens_per_s,
            step_time_ms=base_m.step_time_ms,
            steady_step_time_ms=base_m.steady_step_time_ms,
            peak_mem_mib=base_m.peak_mem_mib,
            grad_norm=base_m.grad_norm,
            profile=base_m.profile,
        )
        workload["baseline_profile"] = base_prof
        _save(work_dir / "baseline_profile.json", base_prof)
        set_profile = getattr(propose_fn, "set_baseline_profile", None)
        if callable(set_profile):
            set_profile(base_prof)

    counts = dict(PASS=0, REJECT=0, INVALID=0, SCREEN_ONLY=0)
    best_name = None
    best_screen = best_result = None
    best_id = "base"
    best_kernel = None
    parents = {"base": (repo, None, None)}
    wave_inputs = {}
    stagnant = 0
    termination = "max_rounds"
    while config.max_rounds is None or len(history) < config.max_rounds:
        idx = len(history) + 1
        if controller is not None and controller.should_stop_before_epoch():
            termination = "time_budget"
            break
        if scheduler_queue is None and device_pool is None:
            try:
                require_free(spec)
            except _GpuBusy as exc:
                termination = str(exc)
                break
        plan = {}
        if planner:
            try:
                choice = planner.next_branch(
                    allocator, lineage_path, history=history, hardware=hardware, workload=workload, parents=parents,
                    best_id=best_id, width=branches_per_wave, limit=config.max_rounds, chain_best=config.chain_best,
                    inspector=inspector)
            except _Expired:
                termination = "time_budget"
                break
            except (transport.TransportError, ValueError, KeyError, TypeError, OSError) as exc:
                row, fatal = planning_failure(task_id, history, planner.wave, exc)
                row.update(error=row["reasons"][0], name=None)
                history.append(row)
                counts["INVALID"] += 1
                with (work_dir / "journal.jsonl").open("a", encoding="utf-8") as journal:
                    journal.write(json.dumps(row) + "\n")
                _save(work_dir / "monitor.json", inspect_grpo_run(work_dir))
                if fatal:
                    termination = fatal
                    break
                continue
            if choice is None:
                termination = planner.stop_outcome
                break
            node, wave_inputs = choice
            plan = planner.current_plan
            parent_id = node["parent_id"]
            if observed_wave != planner.wave:
                observed_wave, checks, dispatched = planner.wave, 0, 0
            source_parent = max(node["parent_ids"], key=lambda k: (parents[k][2] or {}).get("speedup", 0))
            base_repo, parent_screen, parent_result = parents[source_parent]
        else:
            slot = (idx - 1) % branches_per_wave + 1
            if slot == 1:
                parent_id = best_id if config.chain_best else "base"
                base_repo, parent_screen, parent_result = parents[parent_id]
                wave_inputs = dict(assigned_skills={}, user_guidance=[])
                peek_guidance(work_dir, wave_inputs)
            node = allocator.branch_context(parent_id, slot, branches_per_wave, lineage_path)
        root = work_dir / f"round_{idx:02d}"
        overlay = root / "overlay"
        merged = root / "merged"

        def observe(stop):
            nonlocal checks, dispatched, termination
            delay = live_observe_delay_s
            while checks < max_live_consults_per_wave and not stop.wait(delay):
                delay = live_observe_interval_s
                room = max_midflight_branches_per_wave - dispatched
                if config.max_rounds is not None:
                    room = min(room, config.max_rounds - idx - len(planner.dispatched))
                if room <= 0:
                    break
                checks += 1
                tracker.record_event("director_live_check", wave=planner.wave, check_index=checks,
                                     node_id=node["node_id"])
                try:
                    decision, items = planner.observe_inflight(
                        task_id=task_id, check_index=checks, inflight_runs=tracker.active_snapshots(),
                        history=history, hardware=hardware, workload=workload, best_id=best_id,
                        parents=parents, slots=room, chain_best=config.chain_best,
                        package_files=package_files, inspector=inspector)
                    if stop.is_set() or not items:
                        continue
                    for meta, prompt in items:
                        ids = branch_parents(decision, meta["branch"], parents,
                                             chain_best=config.chain_best, best_id=best_id)
                        planner.dispatched.append((decision, ids, meta, prompt))
                        dispatched += 1
                        tracker.record_event("director_midflight_dispatch", wave=planner.wave,
                                             parent_id=ids[0], parent_ids=ids, reason=decision["reason"],
                                             branch_focus=meta["branch"]["focus"], layer=meta["layer"],
                                             dispatch_index=dispatched)
                except Exception as exc:
                    tracker.record_event("director_live_error", wave=planner.wave, error=type(exc).__name__)
                    if isinstance(exc, transport.TransportError) and transport.is_permanent_error(exc):
                        termination = "provider_failed"
                        return

        def measure(settings, directory):
            observer = None
            stop = threading.Event()
            arms = iter((("b1", "baseline"), ("c", "candidate"), ("b2", "rollback")))
            node_id = node["node_id"]
            candidate = {}

            def evaluate(workload):
                nonlocal observer
                admission()
                require_free(workload)
                row.update(gpu_attempted=bool(workload.devices), leased_devices=list(workload.devices))
                start = clock() if controller else None

                def measured(path):
                    name, folder = next(arms)
                    arm = directory / folder
                    power = GpuPowerMonitor(workload.devices)
                    publish = tracker.update_arm(node_id, name, arm_dir=arm, monitor=power)
                    try:
                        with power:
                            result = run_trial_fn(path) if run_trial_fn else _run_driver(workload, arm, path)
                    finally:
                        if name == "c":
                            candidate.update(power.summary())
                            if candidate.get("samples"):
                                row["gpu_telemetry"] = candidate
                    publish(power.live_snapshot(20))
                    return result


                tracker.register_trial_start(node_id, task_id=task_id, parent_ids=node["parent_ids"],
                    label="stage2_realistic" if confirming else "stage1_screen", devices=workload.devices,
                    root=directory, overlay=overlay, layer=node.get("layer"), modified_files=touched_files)
                verdict = None
                try:
                    if live_observe and planner and checks < max_live_consults_per_wave and termination == "max_rounds":
                        observer = threading.Thread(target=observe, args=(stop,), name="grpo-live")
                        observer.start()
                    verdict = evaluate_grpo_bcb(workload, measured, overlay)
                    verdict.gpu_telemetry = candidate or GpuPowerMonitor(()).summary()
                    if controller:
                        controller.record_trial(clock() - start)
                    return verdict
                finally:
                    stop.set()
                    tracker.register_trial_end(node_id, status=getattr(verdict, "status", "INVALID"),
                                               speedup=_safe_json(getattr(verdict, "speedup", None)))

            try:
                return run_on_devices(scheduler_queue, task_id, node["node_id"], node["parent_ids"],
                                      "stage2_realistic" if confirming else "stage1_screen",
                                      settings, evaluate, device_pool)
            finally:
                # A slow remote observation must never hold the hardware lease.
                if observer:
                    observer.join()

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
        row["artifact_root"] = root.name
        try:
            if len(node["parent_ids"]) == 2:
                merge_overlays(repo, *(parents[k][0] for k in node["parent_ids"]), merged, package_name="trl")
                base_repo = merged
            package_files = available if restricted else (
                catalog if base_repo == repo else list_package_files(base_repo, package_name="trl"))
            requested = [*node.get("branch", {}).get("target_files", []), *plan.get("target_files", [])]
            focus = tuple(dict.fromkeys(name for name in (*requested, *available) if name in package_files))
            editable = tuple(dict.fromkeys((*focus, *package_files)))
            set_node = getattr(propose_fn, "set_node_context", None)
            context = {}
            if callable(set_node):
                context = dict(node, **wave_inputs, round=idx, package_files=package_files, package_name="trl",
                               workload=task_context(workload), target_files=focus)
                if not restricted:
                    context["allowed_new_file_prefix"] = "trl/_myinfra_kernels/"
                if not callable(set_mailbox):
                    peek_guidance(work_dir, context)
                set_node(context)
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
                    proposal = propose_fn(idx, history, editable)
                    if reason := abstention(proposal):
                        raise OptimizerAbstained(reason)
                    admission()
                    if isinstance(proposal, dict):
                        if proposal.get("action") == "stop":
                            if planner:
                                raise ValueError("only the Director may stop a wave")
                            validate_stop_evidence(proposal, history)
                            if (set(proposal) - {"action", "reason", "stop_kind", "evidence_ids"}
                                    or not isinstance(proposal.get("reason"), str)
                                    or not proposal["reason"].strip()):
                                raise ValueError("invalid stop proposal")
                            kind = proposal["stop_kind"]
                            termination = "director" if kind == "converged" else kind
                            break
                        validate_screen_options(proposal)
                        proposal = GrpoProposal(**proposal)
                    if not isinstance(proposal, GrpoProposal) or not isinstance(proposal.name, str):
                        raise ValueError("invalid proposal")
                    guidance = guidance_receipt(context, proposal.adopted_guidance_ids)
                    touched = list(proposal.normalized_file_edits().keys())
                    if not touched and not (proposal.new_files or {}):
                        raise ValueError("proposal has no edits")
                    if restricted and proposal.new_files:
                        raise ValueError("new files outside explicit targets")
                    for tf in touched:
                        if tf not in editable:
                            raise ValueError(f"proposal outside available targets: {tf}")
                    record["proposal"] = asdict(proposal)
                    json.dumps(record["proposal"])
                    overlay_path = apply_overlay(base_repo, proposal, overlay)
                    if spec.mode == "kernel-bench" and run_trial_fn is None:
                        changed = [f for f in touched if (base_repo / f).read_bytes() != (overlay / f).read_bytes()]
                        trial_spec = bind_kernel_spec(spec, set(changed).intersection(GRPO_TARGET_FILES[:2]))
                        if best_kernel and trial_spec.kernel != best_kernel:
                            raise ValueError(f"parent was measured with {best_kernel}, keep the same benchmark")
                    commit_guidance(work_dir, row, guidance)
                    break
                except _Expired:
                    raise _TimeExpired from None
                except (_TimeExpired, OptimizerAbstained):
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
            if termination in ("director", "screened", "blocked"):
                break
            touched_files = list(proposal.normalized_file_edits().keys()) + list((proposal.new_files or {}).keys())
            row.update(
                name=proposal.name,
                target_file=proposal.target_file or (touched_files[0] if touched_files else ""),
                files=touched_files, modified_files=modified_files(history, node["parent_ids"], touched_files),
            )
            _save(root / "proposal.json", record["proposal"])
            record["overlay_path"] = str(overlay_path)
            requested = proposal.screen_min_speedup
            if requested is None:
                requested = plan.get("screen_min_speedup", threshold)
            row["screen_threshold_used"] = screen_threshold(spec.min_speedup, confirmation, requested)
            if confirmation:
                trial_spec = replace(trial_spec, min_speedup=row["screen_threshold_used"])
            admission()
            verdict = measure(trial_spec, root)
            result = row["stage1_screen"] = _stage_result(trial_spec, verdict)
            improved = beats_best(result, parent_screen, best_screen, trial_spec.min_speedup)
            if confirmation:
                row["escalated_reason"] = escalation_reason(
                    result, plan.get("escalate_to_stage2") or proposal.escalate_to_stage2, improved=improved)
            if row["escalated_reason"]:
                confirming = True
                record["stage1_screen"] = asdict(verdict)
                admission()
                verify = replace(confirmation, kernel=trial_spec.kernel)
                verdict = measure(verify, root / "stage2_realistic")
                result = row["stage2_realistic"] = _stage_result(verify, verdict)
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
        except OptimizerAbstained as exc:
            row.update(reasons=["optimizer_abstained"], diagnostic=str(exc))
        except Exception as exc:
            if isinstance(exc, (_TimeExpired, _GpuBusy)):
                termination = "time_budget" if isinstance(exc, _TimeExpired) else str(exc)
                if not confirming:
                    root.mkdir(exist_ok=True)
                    _save(root / "not_started.json", dict(reason=termination, proposal=record["proposal"]))
                    break
            if isinstance(exc, transport.TransportError):
                row["reasons"] = ["provider_failed"]
                if transport.is_permanent_error(exc):
                    termination = "provider_failed"
            if not row["reasons"]:
                row["reasons"] = [failure_reason(exc)]
            record["error"] = row["error"] = failure_reason(exc)
            record["diagnostic"] = row["diagnostic"] = _exception_diagnostic(exc)
            if isinstance(exc, subprocess.CalledProcessError) and row["diagnostic"]:
                row["traceback_excerpt"] = record["traceback_excerpt"] = row["diagnostic"]
            row["status"] = "INVALID"
            if confirming:
                reason = termination if termination != "max_rounds" else failure_reason(exc)
                row["stage2_realistic"] = dict(**staged["stage2_realistic"], status="INVALID",
                                               reasons=[reason])
                row["reasons"] = ["stage2_confirm_failed", reason]

        finally:
            if merged.exists():
                shutil.rmtree(merged)

        record["promoted"] = row["promoted"] = confirmed_pass(row) and improved
        counts[row["status"]] += 1
        stagnant += 1
        if row["promoted"]:
            best_name = row["name"]
            best_id = node["node_id"]
            best_screen, best_result = row["stage1_screen"], result
            parents[best_id] = (overlay, best_screen, best_result)
            if spec.mode == "kernel-bench" and run_trial_fn is None:
                best_kernel = trial_spec.kernel
            stagnant = 0
        elif row["status"] == "PASS" and "speedup_vs_parent" in row:
            row["reasons"] = [*row["reasons"], "no_gain_over_parent"]
        if planner:
            planner.record_result(row, spec.min_speedup)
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
        if (not config.unlimited and stagnant >= config.max_stagnant_rounds
                and not (planner and (planner.pending or planner.dispatched))):
            termination = "max_stagnant_rounds"
            break

    best_speedup = best_result["speedup"] if best_result else 0.0
    summary = GrpoLoopSummary(len(history), counts["PASS"], counts["REJECT"], counts["INVALID"],
                              best_name, best_speedup, termination, history)
    return finish(summary)


def _parse_proposal_payload(data: dict, source_root: Path | None = None) -> GrpoProposal:
    if isinstance(data.get("proposal"), dict):
        data = {**{k: data[k] for k in (*SCREEN_FIELDS, "adopted_guidance_ids") if k in data}, **data["proposal"]}
    allowed_keys = {"name", "target_file", "edits", "rationale", "diagnosis", "file_edits", "new_files",
                    "adopted_guidance_ids"}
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

    attempts = {}

    source_root = trl_repo
    baseline_profile: dict | None = None
    retry_feedback: str | None = None
    time_budget: dict | None = None
    staged_verification = {}
    node_context = {}
    round_windows: dict[int, dict[str, list[dict]]] = {}
    mode, hardware, controller = "grpo-trainer", [], None

    def configure_run(run_mode, devices, budget):
        nonlocal mode, hardware, controller
        mode, hardware, controller = run_mode, devices, budget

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
            return complete_with_retry(config_dir, payload_prompt, work, controller, api_retries=0)
        with TemporaryDirectory() as scratch:
            return complete_with_retry(config_dir, payload_prompt, Path(scratch) / "call", controller, api_retries=0)

    def propose(idx, history, available_files):
        attempt = attempts[idx] = attempts.get(idx, 0) + 1
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
        trace = dict(round=idx, attempt=attempt, target_files=available_files, turns=[], raw_response_len=0)
        try:
            root = source_root.resolve()
            for name in available_files:
                path = root / name
                if not path.is_relative_to(root) or path.resolve() != path:
                    raise ValueError(f"disallowed read file: {name}")
            focus = node_context.get("target_files") or available_files[:len(GRPO_TARGET_FILES)]
            inline_mode = sum((root / f).stat().st_size for f in available_files) <= inline_source_limit_bytes
            opened_windows: dict[str, list[dict]] = round_windows.setdefault(idx, {})
            outlines = None if inline_mode else {
                f: {
                    "lines": len((source_root / f).read_text(encoding="utf-8").splitlines()),
                    "symbols": _outline_source((source_root / f).read_text(encoding="utf-8")),
                }
                for f in focus if f in available_files
            }
            sources = {f: (source_root / f).read_text(encoding="utf-8") for f in available_files} if inline_mode else None

            from agent_framework.pilots.unified_prompts import UNIFIED_OPTIMIZER_PROMPT

            for turn in range(1, max_read_turns + 2):
                must_propose = turn > max_read_turns
                header = UNIFIED_OPTIMIZER_PROMPT
                if mailbox:
                    peek_guidance(mailbox, node_context)
                body = dict(
                    node_context, round=idx,
                    attempt=attempt, read_turns_remaining=max_read_turns + 1 - turn,
                    workload=node_context.get("workload", workload_hint), mode=mode, hardware=hardware,
                    staged_verification=staged_verification,
                    available_files=list(available_files),
                    baseline_profile=baseline_profile,
                    history=history,
                    retry_feedback=retry_feedback,
                )
                budget = controller.snapshot_dict() if controller else time_budget
                if budget is not None:
                    body["time_budget"] = budget
                if inline_mode:
                    body["sources"] = sources
                else:
                    body["outlines"] = outlines
                if opened_windows:
                    body["opened_windows"] = opened_windows

                body.setdefault("package_files", list(available_files))
                prompt = header + json.dumps(_safe_json(body))
                if controller is not None and controller.should_stop_before_epoch():
                    raise _TimeExpired
                answer = _call_model(prompt, idx, attempt, turn)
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

                if parsed.get("action") == "stop" or abstention(parsed):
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

    def for_run(work, repo):
        # Rebuild every mutable closure cell, even if concurrent runs share the factory.
        traces = work / trace_dir.name if trace_dir is not None else None
        return astra_proposer(config_dir, repo, trace_dir=traces, workload_hint=workload_hint,
                              max_read_turns=max_read_turns, inline_source_limit_bytes=inline_source_limit_bytes)

    propose.for_run = for_run
    propose.config_dir = config_dir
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
    spec = GrpoWorkloadSpec("", "", str(root), sys.executable, mode="synthetic")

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
    parser.add_argument("--branches-per-wave", type=int, default=3)
    parser.add_argument("--unlimited", action="store_true")
    parser.add_argument("--duration", help="soft time budget, e.g. 1h30m")
    parser.add_argument("--grace-s", type=int, help="grace period for in-flight work in seconds")
    parser.add_argument("--chain-best", action="store_true",
                        help="Apply proposals on top of the fastest passing overlay")
    parser.add_argument("--max-stagnant-rounds", type=int, default=3)
    parser.add_argument("--reward-fn", default="auto", help="auto, ground_truth, format or module:function")
    parser.add_argument("--optim", default="adafactor")
    parser.add_argument("--beta", type=float, default=0.)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--max-loss-rel-diff", type=float, default=0.05)
    parser.add_argument("--max-grad-rel-diff", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--confirm-completion-length", type=int,
                        help="default max(512, screen length) for training, 0 for screen-only runs")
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
            reward_fn=args.reward_fn, optim=args.optim, beta=args.beta, dtype=args.dtype,
            max_loss_rel_diff=args.max_loss_rel_diff, max_grad_rel_diff=args.max_grad_rel_diff,
            gradient_accumulation_steps=args.gradient_accumulation_steps, timeout_s=args.timeout_s, **options,
        )
        summary = run_grpo_loop(spec, args.run, config_dir=args.config, config=config,
                                branches_per_wave=args.branches_per_wave)
    print(json.dumps(asdict(summary), allow_nan=False))


if __name__ == "__main__":
    main()
