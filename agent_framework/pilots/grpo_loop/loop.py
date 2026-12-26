"""GRPO execution adapter and legacy API for the shared optimization loop."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from contextlib import suppress
from dataclasses import KW_ONLY, asdict, dataclass, field, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_framework.director_chat import peek_guidance
from agent_framework.env_snapshot import record_run_snapshot
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_on_devices
from agent_framework.task_registry import GrpoAdapter
from agent_framework.time_budget import loop_budget, parse_round_limit

from .. import unified_loop
from ..source_overlay import (
    _is_allowed_package_file, _source_path, _validate_extra_packages, _write_overlay, guarded_edits,
    is_allowed_package_file, is_valid_extra_package_name, list_package_files, normalize_new_files,
    validate_new_files, validate_targets,
)
from ..unified_loop import HardwareBusy, WavePlanner, _outline_source, _safe_json, _traceback_excerpt, _window
from ..stage_gate import IncomparableMetrics, SCREEN_FIELDS, abstention, validate_screen_options
from ..proposal_api import _admit, complete_with_retry, parse_json_reply
from ..worker_launch import normalize_system_aliases
from .adapter import GRPO_PIPELINE
from .evaluator import (
    GrpoMeasurement, GrpoWorkloadSpec, check_gpus_free, evaluate_grpo_bcb,
    run_trl_subprocess, bind_kernel_spec, validate_baseline,
)

GRPO_TARGET_FILES = (
    "trl/kernels/chunked_logprob.py",
    "trl/kernels/logprob_entropy.py",
    "trl/kernels/chunked_divergence.py",
    "trl/generation/weight_transfer.py",
    "trl/trainer/grpo_trainer.py",
    "trl/trainer/utils.py",
    "trl/models/utils.py",
)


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
            # Actual package availability and mode are checked against the workload.
            root = path.partition("/")[0] if isinstance(path, str) else ""
            if path != GRPO_PIPELINE and (not is_valid_extra_package_name(root)
                                          or not is_allowed_package_file(path, root)):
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
    new_files: dict[str, str], file_edits: dict[str, list[dict]], trl_repo: Path | None, *,
    extra_packages=None, max_files=16,
) -> None:
    validate_new_files(new_files, file_edits, trl_repo, package_name="trl", extra_packages=extra_packages,
                       allow_trl_kernels=True)
    if len(file_edits) + len(new_files) > max_files:
        raise ValueError(f"proposal exceeds max_files={max_files}")


def preflight_overlay(trl_repo: Path, proposal: GrpoProposal, *,
                      extra_sources=None, extra_packages=None, max_files=16) -> dict[str, str]:
    """Validate a GRPO proposal against targets and AST guards without copying files."""
    source = trl_repo.resolve()
    extras = extra_sources or {}
    packages = _validate_extra_packages(source, "trl", extra_packages)
    file_edits = proposal.normalized_file_edits()
    new_files = normalize_new_files(
        proposal.new_files if proposal.new_files is not None else {}, file_edits,
        package_name="trl", extra_packages=packages, allow_trl_kernels=True,
    )
    if not file_edits and not new_files:
        raise ValueError("expected an allowed target and nonempty edits")
    if proposal.target_file and not _is_allowed_package_file(proposal.target_file, "trl", extras, packages):
        raise ValueError("expected an allowed target and nonempty edits")
    for target, edits in file_edits.items():
        if not _is_allowed_package_file(target, "trl", extras, packages):
            raise ValueError(f"disallowed target file: {target}")
        _validate_edit_list(edits)
    _validate_new_files(new_files, file_edits, source, extra_packages=packages, max_files=max_files)
    if file_edits or extras:
        validate_targets(source, file_edits or extras, "trl", extras, allow_namespace_package=True,
                         extra_packages=packages)
    return guarded_edits(source, file_edits, new_files, "trl", extras, packages)


def apply_overlay(trl_repo: Path, proposal: GrpoProposal, overlay_dir: Path, *,
                  extra_sources=None, extra_packages=None, max_files=16) -> Path:
    """Return the primary edited file in a private, importable source tree."""
    source = trl_repo.resolve()
    extras = extra_sources or {}
    packages = _validate_extra_packages(source, "trl", extra_packages)
    edited_contents = preflight_overlay(
        source, proposal, extra_sources=extras, extra_packages=packages, max_files=max_files,
    )

    # Legacy standalone callers may reuse an output containing only a TRL copy.
    destination = overlay_dir / "trl"
    if not extras and not packages and destination.exists():
        if (overlay_dir.resolve() != normalize_system_aliases(overlay_dir.absolute())
                or overlay_dir.is_symlink() or destination.is_symlink() or not destination.is_dir()
                or (source / "trl").is_symlink() or destination.resolve().is_relative_to(source / "trl")
                or (source / "trl").is_relative_to(destination.resolve()) or len(list(overlay_dir.iterdir())) != 1):
            raise ValueError("unsafe TRL destination")
        shutil.rmtree(destination)
    _write_overlay(source, overlay_dir, "trl", extras, edited_contents, extra_packages=packages)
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
        first_divergent_step=verdict.first_divergent_step,
        param_dtype=verdict.candidate.param_dtype, input_sha256=verdict.candidate.input_sha256,
        rank_evidence=verdict.candidate.rank_evidence,
        early_stopped_steady=verdict.candidate.early_stopped_steady,
        steady_steps_observed=verdict.candidate.steady_steps_observed,
    )


class GrpoExecutionAdapter(GrpoAdapter):
    """Bind a single run's user callbacks and training contract to the shared loop."""

    arm_names = ("baseline", "candidate", "rollback")
    keep_failed_overlay = True
    for_execution = None  # This instance already owns the run callbacks.
    allow_namespace_package = True

    def __init__(self, spec, work, config_dir, *, config=None, propose_fn=None, run_trial_fn=None,
                 scheduler_queue=None, device_pool=None):
        self.spec = spec
        self.work = Path(work).resolve()
        self.config = config or GrpoLoopConfig()
        self.proposal_attempts = self.config.director_retries + 1
        self.run_trial_fn = run_trial_fn
        self.precheck = scheduler_queue is None and device_pool is None
        self.profile = None
        self._local = threading.local()
        if propose_fn is None:
            if config_dir is None:
                raise ValueError("expected config_dir or propose_fn")
            propose_fn = astra_proposer(Path(config_dir), spec.source_root, trace_dir=self.work / "api-traces",
                                        workload_hint=f"mode={spec.mode}")
        self.proposer = propose_fn

    def targets(self, spec, requested):
        if requested is not None:
            return tuple(requested)
        catalog = list_package_files(spec.source_root, package_name="trl")
        targets = tuple(f for f in GRPO_TARGET_FILES if f in catalog)
        if spec.mode == "kernel-bench" and self.run_trial_fn is None:
            allowed = (GRPO_TARGET_FILES[:2] if spec.kernel in ("both", "auto")
                       else (f"trl/kernels/{spec.kernel}.py",))
            targets = tuple(f for f in targets if f in allowed)
            if not targets:
                raise ValueError("no matching GRPO kernel target")
        targets = targets or tuple(catalog[:len(GRPO_TARGET_FILES)])
        return (*targets, *self.extra_sources(spec))

    def stage2_spec(self, spec):
        return self.config.confirmation(spec)

    def summary_fields(self, spec):
        fields = dict(_stage_settings(spec), mode=spec.mode, per_device_batch_size=spec.per_device_batch_size,
                      num_generations=spec.num_generations, optim=spec.optim, beta=spec.beta,
                      gradient_accumulation_steps=spec.gradient_accumulation_steps, dtype=spec.dtype,
                      reward_fn=spec.reward_fn, max_loss_rel_diff=spec.max_loss_rel_diff,
                      max_grad_rel_diff=spec.max_grad_rel_diff, min_speedup=spec.min_speedup)
        if spec.mode == "kernel-bench":
            fields["kernel"] = spec.kernel
        return fields

    def snapshot_inputs(self, spec):
        return dict(model_dir=spec.model_dir, train_file=spec.train_file)

    def snapshot(self, work, **kwargs):
        return record_run_snapshot(work, **kwargs, probe_external=self.requires_cuda(self.spec)
                                   and self.run_trial_fn is None)

    @staticmethod
    def artifact_root(node_id, round_idx):
        return f"round_{round_idx:02d}"

    @staticmethod
    def requires_cuda(spec):
        return spec.mode != "synthetic"

    def require_free(self, spec):
        if self.run_trial_fn is None and spec.min_free_mem_mib > 0:
            busy = check_gpus_free(spec.devices, spec.min_free_mem_mib)
            if busy:
                raise HardwareBusy(f"gpu_busy_external: {busy}")

    def baseline(self, spec, work, controller, tracker, scheduler_queue, task_id, device_pool):
        if spec.mode != "grpo-trainer" or self.run_trial_fn is not None:
            return None

        def measure(settings):
            _admit(controller)
            self.require_free(settings)
            power = GpuPowerMonitor(settings.devices)
            directory = work / "baseline_profile"
            tracker.register_trial_start("base", task_id=task_id, label="baseline_profile", parent_ids=[],
                                         devices=settings.devices, root=directory, overlay=None)
            status = "INVALID"
            try:
                publish = tracker.update_arm("base", "baseline_profile", arm_dir=directory, monitor=power)
                with power:
                    measurement = _run_driver(settings, directory, None)
                publish(power.live_snapshot(20))
                validate_baseline(settings, measurement)
                status = "PASS"
                return dict(gpu_telemetry=power.summary(), leased_devices=list(settings.devices),
                            tokens_per_s=measurement.tokens_per_s, steady_tokens_per_s=measurement.steady_tokens_per_s,
                            step_time_ms=measurement.step_time_ms, steady_step_time_ms=measurement.steady_step_time_ms,
                            peak_mem_mib=measurement.peak_mem_mib, grad_norm=measurement.grad_norm,
                            profile=measurement.profile)
            finally:
                tracker.register_trial_end("base", status=status)

        self.profile = run_on_devices(scheduler_queue, task_id, "base", (), "baseline_profile",
                                      spec, measure, device_pool)
        return self.profile

    def propose(self, config, traces, source, targets, context, controller, api_retries, *,
                allow_package_reads, extra_sources=None, extra_packages=None):
        if self.precheck:
            self.require_free(self.spec)
        idx = context["round"]
        fn = self.proposer
        # The public proposer stores source windows and attempt numbers in its
        # closure. Isolate siblings, retaining those windows across retries.
        if inspect.isfunction(fn) and hasattr(fn, "for_run"):
            if getattr(self._local, "round", None) != idx:
                self._local.fn = fn.for_run(self.work, source)
                self._local.round = idx
            fn = self._local.fn
        files = tuple(targets)
        if allow_package_reads:
            catalog = context.get("package_files") or list_package_files(
                source, package_name="trl", extra_sources=extra_sources, extra_packages=extra_packages)
            files = tuple(dict.fromkeys((*files, *catalog)))
        context.setdefault("package_files", list(files))
        context.setdefault("assigned_skills", {})
        peek_guidance(self.work, context)
        for hook, args in (
            ("set_mailbox", (self.work,)),
            ("configure_run", (self.spec.mode, context["hardware"], controller)),
            ("set_staged_verification", (context["staged_verification"],)),
            ("set_baseline_profile", (self.profile,)),
            ("set_node_context", (context,)),
            ("set_source_root", (source,)),
            ("set_source_scope", (extra_sources, extra_packages, allow_package_reads)),
            ("set_retry_feedback", (context.get("retry_feedback"),)),
            ("set_time_budget", (controller.snapshot_dict() if controller else None,)),
        ):
            callback = getattr(fn, hook, None)
            if callable(callback):
                callback(*args)
        proposal = fn(idx, context["history"], files)
        if isinstance(proposal, dict):
            if proposal.get("action") == "stop" or abstention(proposal):
                return proposal
            proposal = _parse_proposal_payload(proposal, source, extra_sources=extra_sources,
                                               extra_packages=extra_packages)
        if not isinstance(proposal, GrpoProposal) or not isinstance(proposal.name, str):
            raise ValueError("invalid proposal")
        result = {k: v for k, v in asdict(proposal).items() if v is not None}
        # The common loop consumes a map of every touched file. Do not apply
        # the legacy single-file edit list a second time.
        result.update(file_edits=proposal.normalized_file_edits(), edits=[])
        return result

    @staticmethod
    def preflight_proposal(source, proposal, targets, *, allow_package_edits,
                           extra_sources=None, extra_packages=None):
        patch = _parse_proposal_payload(proposal, source, extra_sources=extra_sources, extra_packages=extra_packages)
        if not allow_package_edits:
            if patch.new_files:
                raise ValueError("new files outside explicit targets")
            if any(f not in targets for f in patch.normalized_file_edits()):
                raise ValueError("proposal outside available targets")
        preflight_overlay(source, patch, extra_sources=extra_sources, extra_packages=extra_packages)

    @staticmethod
    def apply_proposal(source, proposal, overlay, targets, *, allow_package_edits,
                       extra_sources=None, extra_packages=None):
        patch = _parse_proposal_payload(proposal, source, extra_sources=extra_sources, extra_packages=extra_packages)
        if not allow_package_edits:
            if patch.new_files:
                raise ValueError("new files outside explicit targets")
            if any(f not in targets for f in patch.normalized_file_edits()):
                raise ValueError("proposal outside available targets")
        apply_overlay(source, patch, overlay, extra_sources=extra_sources, extra_packages=extra_packages)

    def bind_trial(self, spec, source, overlay, proposal, parent_rows):
        if spec.mode != "kernel-bench" or self.run_trial_fn is not None:
            return spec
        changed = {name for name in proposal.get("file_edits", {}) if name in GRPO_TARGET_FILES[:2]
                   and (source / name).read_bytes() != (overlay / name).read_bytes()}
        bound = bind_kernel_spec(spec, changed)
        if any(row.get("kernel", bound.kernel) != bound.kernel for row in parent_rows):
            raise ValueError("parent measured with a different benchmark")
        return bound

    def run_arm(self, spec, work_dir, overlay, **kwargs):
        if self.run_trial_fn is not None:
            return self.run_trial_fn(overlay)
        return _run_driver(spec, work_dir, overlay)

    @staticmethod
    def judge_bcb(spec, trial, overlay):
        verdict = evaluate_grpo_bcb(spec, trial, overlay)
        result = _stage_result(spec, verdict)
        result.update(kernel=spec.kernel, device=verdict.candidate.device, _raw_verdict=asdict(verdict))
        if verdict.grad_rel_diff is not None:
            result["grad_rel_diff"] = verdict.grad_rel_diff
        for name in ("candidate", "baseline"):
            profile = getattr(verdict, name).profile
            if profile is not None:
                result[name + "_profile"] = profile
        return result

    @staticmethod
    def comparable_speedups(result, reference):
        if result.get("kernel") != reference.get("kernel"):
            raise IncomparableMetrics("kernel_mismatch")
        basis = reference["metric_basis"]
        current = result[basis + "_speedup"]
        if current is None or not result[basis + "_valid"]:
            problem = "missing" if current is None else "invalid"
            raise IncomparableMetrics(f"{problem}_{basis}_metric")
        return basis, current, reference[basis + "_speedup"]

    @staticmethod
    def record(root, row, raw):
        """Keep the standalone GRPO trajectory reader compatible with the common journal."""
        proposal_path = root / "proposal.json"
        proposal = json.loads(proposal_path.read_bytes()) if proposal_path.is_file() else None
        if proposal:
            row["target_file"] = proposal.get("target_file") or row["files"][0]
            if proposal.get("target_file") in proposal.get("file_edits", {}):
                proposal["edits"] = proposal["file_edits"].pop(proposal["target_file"])
        row.setdefault("name", None)
        row.setdefault("error", row["reasons"][-1] if row["status"] == "INVALID" and row["reasons"] else None)
        row.setdefault("diagnostic", row.get("traceback_excerpt"))
        if "gpu_busy_external" in row["reasons"] and not row["stage1_screen"]:
            _save(root / "not_started.json", dict(reason="gpu_busy_external", proposal=proposal))
        trajectories = root.parent / "trajectories"
        trajectories.mkdir(exist_ok=True)
        overlay_path = str(root / "overlay" / row["target_file"]) if proposal else None
        _save(trajectories / (root.name + ".json"), dict(row, proposal=proposal, verdict=raw or None,
                                                         overlay_path=overlay_path))


def run_grpo_loop(
    spec: GrpoWorkloadSpec, work_dir: Path, propose_fn=None, *, run_trial_fn=None,
    config_dir=None, workload_ref=None, api_retries=2,
    config: GrpoLoopConfig | None = None, clock=time.monotonic,
    scheduler_queue=None, task_id="grpo", branches_per_wave=None, device_pool=None,
    live_observe=None, live_observe_delay_s=25.0, live_observe_interval_s=60.0,
    max_live_consults_per_wave=2, max_midflight_branches_per_wave=2, rolling_replenish=None, resume_from=None, memory_dir=None,
) -> GrpoLoopSummary:
    """Run GRPO through the same planning, scheduling and promotion path as all adapters."""
    config = config or GrpoLoopConfig()
    if branches_per_wave is None:
        branches_per_wave = 3 if config_dir is not None else 1
    if (config_dir is None and branches_per_wave > 1 and inspect.isfunction(propose_fn)
            and hasattr(propose_fn, "for_run")):
        config_dir = propose_fn.config_dir
    if config.screen_min_speedup is not None:
        spec = replace(spec, screen_min_speedup=config.screen_min_speedup)
    adapter = GrpoExecutionAdapter(spec, work_dir, config_dir, config=config, propose_fn=propose_fn,
                                   run_trial_fn=run_trial_fn, scheduler_queue=scheduler_queue,
                                   device_pool=device_pool)
    if live_observe is None:
        live_observe = run_trial_fn is None and config_dir is not None
    result = unified_loop.run_unified_loop(
        spec, work_dir, config_dir, adapter=adapter, targets=config.target_files,
        max_rounds=config.max_rounds, duration_s=config.duration_s, grace_s=config.grace_s,
        unlimited=config.unlimited, max_stagnant_waves=config.max_stagnant_rounds,
        chain_best=config.chain_best, api_retries=api_retries, task_id=task_id,
        scheduler_queue=scheduler_queue, device_pool=device_pool, clock=clock,
        branches_per_wave=branches_per_wave, workload_ref=workload_ref, snapshot_fn=adapter.snapshot,
        live_observe=live_observe, live_observe_delay_s=live_observe_delay_s,
        live_observe_interval_s=live_observe_interval_s, max_live_consults_per_wave=max_live_consults_per_wave,
        max_midflight_branches_per_wave=max_midflight_branches_per_wave, rolling_replenish=rolling_replenish, resume_from=resume_from, memory_dir=memory_dir)
    result["best_name"] = next((row.get("name") for row in result["history"]
                                if row.get("node_id") == result["best_node_id"]), None)
    if result["termination"] == "stagnation":
        result["termination"] = "max_stagnant_rounds"
    summary_type = _TimedGrpoLoopSummary if "time_budget" in result else GrpoLoopSummary
    return summary_type(**{field.name: result[field.name] for field in fields(summary_type) if field.name in result})


def _parse_proposal_payload(data: dict, source_root: Path | None = None, *,
                            extra_sources=None, extra_packages=None, max_files=16) -> GrpoProposal:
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
    targets = set(file_edits)
    if proposal.target_file:
        targets.add(proposal.target_file)
    packages = _validate_extra_packages(source_root, "trl", extra_packages)
    if not all(_is_allowed_package_file(name, "trl", extra_sources, packages) for name in targets):
        raise ValueError("disallowed target file")
    _validate_new_files(
        normalize_new_files(
            proposal.new_files if proposal.new_files is not None else {}, file_edits,
            package_name="trl", extra_packages=packages, allow_trl_kernels=True,
        ),
        file_edits, source_root, extra_packages=extra_packages, max_files=max_files,
    )
    if not file_edits and not proposal.new_files:
        raise ValueError("proposal contains no edits")
    return proposal


def astra_proposer(
    config_dir: Path, trl_repo: Path, *, trace_dir: Path | None = None, workload_hint: str = "",
    max_read_turns: int = 6, inline_source_limit_bytes: int = 45_000, extra_sources=None,
    extra_packages=None, max_files=16,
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
    allow_package_reads = False

    def set_source_scope(sources, packages, allow_reads):
        nonlocal extra_sources, extra_packages, allow_package_reads
        extra_sources, extra_packages, allow_package_reads = sources, packages, allow_reads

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
            packages = _validate_extra_packages(root, "trl", extra_packages)

            def resolve(name):
                approved = _is_allowed_package_file(name, "trl", extra_sources, packages)
                # A standalone caller may explicitly provide a top-level Python file.
                if not approved and not (isinstance(name, str) and "/" not in name and name in available_files):
                    raise ValueError(f"disallowed read file: {name}")
                path = _source_path(root, name, extra_sources, packages)
                if not path.is_file() or path.resolve() != path:
                    raise ValueError(f"disallowed read file: {name}")
                return path

            paths = {name: resolve(name) for name in available_files}
            focus = node_context.get("target_files") or available_files[:len(GRPO_TARGET_FILES)]
            inline_mode = sum(path.stat().st_size for path in paths.values()) <= inline_source_limit_bytes
            opened_windows: dict[str, list[dict]] = round_windows.setdefault(idx, {})
            sources = {f: path.read_text(encoding="utf-8") for f, path in paths.items() if inline_mode or f in focus}
            outlines = {f: {"lines": len(text.splitlines()), "symbols": _outline_source(text)}
                        for f, text in sources.items()} if not inline_mode else None

            from agent_framework.pilots.unified_loop import _search_packages, _symbol_window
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
                _admit(controller)
                answer = _call_model(prompt, idx, attempt, turn)
                trace["raw_response_len"] += len(answer)
                parsed = parse_json_reply(answer, allow_reads=not must_propose)
                trace["turns"].append({"turn": turn, "action": parsed.get("action", "propose"), "len": len(answer)})

                if isinstance(parsed, dict) and parsed.get("action") == "search" and not must_propose:
                    if not allow_package_reads:
                        raise ValueError("disallowed package search")
                    res = _search_packages(
                        root, parsed.get("pattern", ""), "trl", packages, parsed.get("package"),
                        extra_sources=extra_sources,
                    )
                    opened_windows.setdefault("_search", []).append(res)
                    continue

                if isinstance(parsed, dict) and parsed.get("action") == "read" and not must_propose:
                    reqs = parsed.get("requests")
                    if not isinstance(reqs, list) or not reqs:
                        raise ValueError("empty read requests")
                    for req in reqs[:4]:
                        fpath = req.get("file")
                        if fpath not in paths and not allow_package_reads:
                            raise ValueError(f"disallowed read file: {fpath}")
                        path = resolve(fpath)
                        text = path.read_text(encoding="utf-8")
                        if "symbol" in req and "start_line" not in req:
                            content = _symbol_window(text, req["symbol"])
                            opened_windows.setdefault(fpath, []).append({
                                "symbol": req["symbol"],
                                "content": content or _window(text, 1, 200),
                            })
                        else:
                            s_line = int(req.get("start_line", 1))
                            e_line = int(req.get("end_line", s_line + 200))
                            opened_windows.setdefault(fpath, []).append({
                                "start_line": s_line,
                                "end_line": e_line,
                                "content": _window(text, s_line, e_line),
                            })
                    continue

                if parsed.get("action") == "stop" or abstention(parsed):
                    return parsed
                proposal = _parse_proposal_payload(parsed, root, extra_sources=extra_sources,
                                                   extra_packages=extra_packages, max_files=max_files)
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
                              max_read_turns=max_read_turns, inline_source_limit_bytes=inline_source_limit_bytes,
                              extra_sources=extra_sources, extra_packages=extra_packages, max_files=max_files)

    propose.for_run = for_run
    propose.config_dir = config_dir
    propose.set_mailbox = set_mailbox
    propose.configure_run = configure_run
    propose.set_node_context = set_node_context
    propose.set_staged_verification = set_staged_verification
    propose.set_source_root = set_source_root
    propose.set_source_scope = set_source_scope
    propose.set_baseline_profile = set_baseline_profile
    propose.set_retry_feedback = set_retry_feedback
    propose.set_time_budget = set_time_budget
    return propose


def _demo(root, chain_best=False):
    repo = root / "repo"
    target = repo / GRPO_TARGET_FILES[0]
    target.parent.mkdir(parents=True)
    (repo / "trl/__init__.py").touch()
    target.write_text("tile = 1\n", encoding="utf-8")
    spec = GrpoWorkloadSpec("", "", str(repo), sys.executable, mode="synthetic")

    def propose(idx, history, files):
        old = next((r["round"] + 1 for r in reversed(history) if r["promoted"]), 1) if chain_best else 1
        return GrpoProposal(f"tile-{idx + 1}", files[0], [{"old": str(old), "new": str(idx + 1)}])

    def trial(overlay):
        rate = 100
        if overlay:
            tile = int((overlay / GRPO_TARGET_FILES[0]).read_text().split()[-1])
            rate = {2: 102, 3: 110, 4: 106}[tile]
        return GrpoMeasurement(rate, 10, 0, 1, [1] * 4, 4)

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
