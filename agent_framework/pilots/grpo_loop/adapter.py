"""Registration and preflight for local training and kernel measurements."""

import math
from pathlib import Path
import sys

from ...task_registry import TaskAdapter, _options
from ..llm_inputs import validate_prompts
from ..worker_launch import discover_companions

GRPO_PIPELINE = "_pipeline/grpo_pipeline.py"
GRPO_COMPANIONS = ("transformers", "vllm")


def _validate_grpo(spec, config, custom_trial, extra_sources, extra_packages):
    from .loop import GRPO_TARGET_FILES
    from ..source_overlay import list_package_files, validate_targets

    if (spec.mode not in ("synthetic", "kernel-bench", "grpo-trainer")
            or spec.mode == "kernel-bench" and spec.kernel not in ("auto", "both", "chunked_logprob", "logprob_entropy")
            or not all(type(v) is int and v >= 1 for v in (
                spec.max_steps, spec.min_steady_steps, spec.per_device_batch_size,
                spec.num_generations, spec.max_completion_length))
            or not all(math.isfinite(v) and v > 0 for v in (
                spec.timeout_s, spec.min_speedup, spec.max_mem_overhead_ratio))
            or not all(math.isfinite(v) and v >= 0 for v in (
                spec.min_free_mem_mib, spec.max_loss_rel_diff, spec.max_grad_rel_diff, spec.max_baseline_drift))):
        raise ValueError("invalid GRPO workload")
    repo = Path(spec.trl_repo).resolve()
    targets = config.target_files if config.target_files is not None else list_package_files(repo, package_name="trl")
    try:
        validate_targets(repo, targets, "trl", extra_sources, allow_namespace_package=True,
                         extra_packages=extra_packages)
    except ValueError as exc:
        raise ValueError("missing or unsafe GRPO target") from exc
    if spec.mode == "kernel-bench" and not custom_trial:
        kernels = set(GRPO_TARGET_FILES[:2])
        if spec.kernel not in ("auto", "both"):
            kernels = {f"trl/kernels/{spec.kernel}.py"}
        if not kernels.intersection(targets) or (
                spec.kernel == "both" and not all((repo / f).is_file() for f in kernels)):
            raise ValueError("no matching GRPO kernel target")


class GrpoAdapter(TaskAdapter):
    name = "grpo"

    def package(self, spec):
        return "trl"

    def extra_sources(self, spec):
        if spec.mode != "grpo-trainer":
            return {}
        path = Path(__file__).resolve().parents[1] / "eval_pipelines" / "grpo_pipeline.py"
        return {GRPO_PIPELINE: path}

    def extra_packages(self, spec):
        if spec.mode != "grpo-trainer" or getattr(self, "run_trial_fn", None) is not None:
            return {}
        return discover_companions(spec.python_bin, spec.source_root, *GRPO_COMPANIONS)

    def targets(self, spec, requested):
        if requested is not None:
            return tuple(requested)
        return (*self.default_targets, *self.extra_sources(spec))

    def for_execution(self, spec, work, config_dir, scheduler_queue=None, device_pool=None):
        from .loop import GrpoExecutionAdapter
        return GrpoExecutionAdapter(spec, work, config_dir, scheduler_queue=scheduler_queue, device_pool=device_pool)

    @property
    def spec_type(self):
        from . import GrpoWorkloadSpec
        return GrpoWorkloadSpec

    @property
    def default_targets(self):
        from . import GRPO_TARGET_FILES
        return GRPO_TARGET_FILES

    def checkout(self, spec):
        return Path(spec.trl_repo).resolve()

    def prepare(self, kwargs, work):
        from . import GrpoLoopConfig
        if "targets" in kwargs:
            kwargs["target_files"] = kwargs.pop("targets")
        defaults = dict(model_dir="", train_file="", python_bin=sys.executable)
        raw = kwargs.get("spec")
        if isinstance(raw, dict) and "batch_size" in raw:
            kwargs["spec"] = raw.copy()
            kwargs.setdefault("batch_size", kwargs["spec"].pop("batch_size"))
        if "batch_size" in kwargs:
            defaults["per_device_batch_size"] = kwargs.pop("batch_size")
        spec = _options(self.spec_type, kwargs, "spec", **defaults)
        config = kwargs["config"] = _options(GrpoLoopConfig, kwargs, "config")
        for key in ("run_trial_fn", "propose_fn"):
            if kwargs.get(key) is not None and not callable(kwargs[key]):
                raise ValueError("invalid " + key)
        self.validate(spec, config, kwargs.get("run_trial_fn") is not None)
        self._preflight(spec, work, kwargs)
        return spec, kwargs

    def validate(self, spec, config, custom_trial=False):
        if not spec.devices:
            raise ValueError("invalid GPU indices")
        _validate_grpo(spec, config, custom_trial, self.extra_sources(spec),
                       {} if custom_trial else self.extra_packages(spec))
        if spec.mode == "grpo-trainer" and not custom_trial:
            confirmation = self.stage2_spec(spec, config)
            steps = max(spec.max_steps, confirmation.max_steps if confirmation else 0)
            count = steps * spec.per_device_batch_size * len(spec.devices) * spec.gradient_accumulation_steps
            validate_prompts(spec, count, training=True)

    def stage2_spec(self, spec, config=None):
        from . import GrpoLoopConfig
        return (config or GrpoLoopConfig()).confirmation(spec)

    def run_arm(self, spec, work_dir, overlay, **kwargs):
        from . import run_trl_subprocess
        return run_trl_subprocess(spec, work_dir, overlay)

    def judge_bcb(self, *args):
        from . import evaluate_grpo_bcb
        return evaluate_grpo_bcb(*args)

    @property
    def loop(self):
        from . import run_grpo_loop
        return run_grpo_loop

    def run_loop(self, spec, **kwargs):
        return self.loop(spec, **kwargs)
