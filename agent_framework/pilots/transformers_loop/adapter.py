"""Transformers execution hooks for the shared optimization loop."""

import json
from dataclasses import asdict
from pathlib import Path

from ...task_registry import TaskAdapter
from ..llm_inputs import validate_prompts
from ..worker_launch import discover_companions

DEFAULT_TARGETS = ("transformers/cache_utils.py",)


def resolve_targets(spec, targets=None):
    """Use the loaded model's implementation when available, never guess a model family."""
    if targets is not None:
        return tuple(targets)

    source = spec.source_root
    try:
        config = json.loads((Path(spec.model_dir) / "config.json").read_bytes()) if spec.model_dir else {}
    except (OSError, ValueError):
        config = {}

    candidates = []
    if isinstance(config, dict):
        for section in (config.get("text_config"), config):
            model_type = section.get("model_type") if isinstance(section, dict) else None
            model = model_type.replace("-", "_") if isinstance(model_type, str) else ""
            if model.isidentifier():
                name = f"transformers/models/{model}/modeling_{model}.py"
                if (source / name).is_file():
                    candidates.append(name)
                    break
    candidates.extend((*DEFAULT_TARGETS, "transformers/generation/utils.py"))
    existing = tuple(name for name in candidates if (source / name).is_file())
    return existing or ("transformers/__init__.py",)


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
                prompts_verified=len(m.token_ids), generated_tokens=sum(map(len, m.token_ids)),
                peak_by_device_mib=m.peak_by_device_mib, placement=m.placement,
                early_stopped_steady=m.early_stopped_steady,
                steady_prompts_observed=m.steady_prompts_observed)


def _check_hardware(operation, *args, **kwargs):
    from ..unified_loop import HardwareBusy
    from . import loop

    try:
        return operation(*args, **kwargs)
    except loop.GpuBusy as exc:
        raise HardwareBusy(f"gpu_busy: {exc}") from exc


class TransformersAdapter(TaskAdapter):
    name = "transformers"

    @property
    def spec_type(self):
        from .evaluator import TransformersWorkloadSpec
        return TransformersWorkloadSpec

    @property
    def default_targets(self):
        return DEFAULT_TARGETS

    def targets(self, spec, requested):
        return resolve_targets(spec, requested)

    def checkout(self, spec):
        return spec.checkout

    def package(self, spec):
        return "transformers"

    def extra_packages(self, spec):
        if getattr(self, "run_trial_fn", None) is not None or getattr(spec, "mode", None) == "synthetic":
            return {}
        return discover_companions(getattr(spec, "python_bin", ""), spec.source_root, self.package(spec))

    def validate(self, spec, targets):
        super().validate(spec, targets)
        confirmation = self.stage2_spec(spec)
        validate_prompts(spec, max(spec.num_prompts, confirmation.num_prompts if confirmation else 0))

    @property
    def loop(self):
        from .loop import run_transformers_loop
        return run_transformers_loop

    propose_fn = None

    def artifact_root(self, node_id, round_idx):
        return f"round_{round_idx:04d}"

    def summary_fields(self, spec):
        return dict(**_stage_settings(spec), generation_length=spec.max_new_tokens,
                    device_map=spec.device_map, min_speedup=spec.min_speedup)

    def snapshot_inputs(self, spec):
        return dict(model_dir=spec.model_dir, train_file=spec.train_file)

    def propose(self, config, traces, source, targets, context, controller, api_retries, *,
                allow_package_reads, extra_packages=None):
        from . import loop

        args = (config, traces, source, targets, context, controller, api_retries)
        if self.propose_fn is not None:
            return self.propose_fn(*args)
        return loop._propose(*args, allow_package_reads=allow_package_reads, extra_packages=extra_packages)

    def preflight_proposal(self, source, proposal, targets, *, allow_package_edits, extra_packages=None):
        from ..source_overlay import preflight_overlay

        patch = dict(proposal)
        for key in ("diagnosis", "rationale"):
            if not isinstance(patch.pop(key, ""), str):
                raise ValueError("invalid proposal text")
        preflight_overlay(source, patch, targets, package_name="transformers",
                          extra_packages=extra_packages, allow_package_edits=allow_package_edits)

    def apply_proposal(self, source, proposal, overlay, targets, *, allow_package_edits, extra_packages=None):
        from . import loop
        from ..unified_loop import apply_proposal

        return apply_proposal(source, proposal, overlay, targets, "transformers", extra_packages=extra_packages,
                              allow_package_edits=allow_package_edits, apply_fn=loop.apply_overlay)

    def require_free(self, spec):
        from . import loop

        _check_hardware(loop.require_free, spec)

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False):
        from . import loop

        return _check_hardware(loop.run_transformers_subprocess, spec, work_dir, overlay, bwrap=bwrap)

    def judge_bcb(self, spec, trial, overlay):
        from . import loop

        verdict = loop.evaluate_transformers_bcb(spec, trial, overlay)
        return dict(_stage_result(spec, verdict), _raw_verdict=asdict(verdict))
