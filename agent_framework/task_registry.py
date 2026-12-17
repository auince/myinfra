"""Task adapters are registered as classes and instantiated once per run.

Custom adapters may implement prepare/run_loop for a standalone pilot or use
the shared source-overlay loop by supplying run_arm and judge_bcb.
"""

from __future__ import annotations

import inspect
import math
import re
import shutil
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable

from .time_budget import loop_budget

_ADAPTERS = {}


def register_adapter(name, adapter_cls, *, overwrite=False):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][\w.-]*", name):
        raise ValueError("invalid adapter name")
    if not isinstance(adapter_cls, type):
        raise TypeError("expected an adapter class")
    if name in _ADAPTERS and not overwrite:
        raise ValueError(f"adapter already registered: {name}")
    _ADAPTERS[name] = adapter_cls


def get_adapter(name):
    if name not in _ADAPTERS:
        raise ValueError("unknown task adapter")
    return _ADAPTERS[name]()


def list_adapters():
    return sorted(_ADAPTERS)


def _options(cls, kwargs, key, **defaults):
    raw = kwargs.pop(key, {})
    # Never mutate a caller's nested options when applying CLI overrides.
    overrides = {item.name: kwargs.pop(item.name) for item in fields(cls) if item.name in kwargs}
    if isinstance(raw, cls):
        options = {**vars(raw), **overrides}
    else:
        options = {**defaults, **raw, **overrides}
    for name in ("devices", "target_files"):
        value = options.get(name)
        if value is not None:
            options[name] = tuple(str(v).strip() for v in (value.split(",") if isinstance(value, str) else value))
    return cls(**options)


def _validate_grpo(spec, config, custom_trial):
    from .pilots.grpo_loop.loop import GRPO_TARGET_FILES
    from .pilots.source_overlay import list_package_files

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
    available = {t for t in targets if (repo / t).is_file() and (repo / t).resolve() == repo / t}
    if not available or config.target_files is not None and available != set(targets):
        raise ValueError("missing or unsafe GRPO target")
    if spec.mode == "kernel-bench" and not custom_trial:
        kernels = set(GRPO_TARGET_FILES[:2])
        if spec.kernel not in ("auto", "both"):
            kernels = {f"trl/kernels/{spec.kernel}.py"}
        if not kernels.intersection(available) or (
                spec.kernel == "both" and not all((repo / f).is_file() for f in kernels)):
            raise ValueError("no matching GRPO kernel target")


def _validate_prompts(spec, count, *, training=False):
    from .pilots.grpo_loop.bench_driver import load_deterministic_prompts, load_training_columns

    if not spec.model_dir or not Path(spec.train_file).is_file():
        raise ValueError("expected a model and a local training file")
    model = Path(spec.model_dir)
    if (model.is_absolute() or model.exists()) and not model.is_dir():
        raise ValueError("invalid local model directory")
    load = load_training_columns if training else load_deterministic_prompts
    load(Path(spec.train_file), count)


@dataclass(frozen=True)
class GenericWorkloadSpec:
    """Operator-supplied trial and independent judge for a Python source package."""

    source_root: Path
    package_name: str
    run_arm_fn: Callable | None = None
    judge_bcb_fn: Callable | None = None
    devices: tuple[str, ...] = ()
    min_speedup: float = 1.02
    screen_min_speedup: float | None = None
    num_images: int | None = None
    python_bin: str = sys.executable
    assessment: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "source_root", Path(self.source_root).resolve())
        if not self.package_name.isidentifier():
            raise ValueError("expected a Python package name")
        if self.num_images is not None and (type(self.num_images) is not int or self.num_images < 1):
            raise ValueError("invalid image count")

    def confirmation(self):
        return self


class TaskAdapter:
    """Source-package adapter. Override spec_type, run_arm and judge_bcb for a new engine.

    prepare returns (workload, loop_options) without starting any hardware or
    network work. Adapters with a different execution model can override both
    prepare and run_loop. Each instance belongs to just one scheduled task.
    """

    name = "generic"
    default_targets = ()
    spec_type = GenericWorkloadSpec

    def prepare(self, kwargs, work):
        """Convert manifest options into a workload and validate before starting any workers."""
        spec = _options(self.spec_type, kwargs, "spec")
        kwargs["duration_s"], kwargs["max_rounds"], kwargs["unlimited"] = loop_budget(
            kwargs.get("duration_s"), kwargs.get("max_rounds"), kwargs.get("unlimited", False))
        kwargs["targets"] = self.targets(spec, kwargs.get("targets"))
        self.validate(spec, kwargs["targets"])
        self._preflight(spec, work, kwargs)
        return spec, kwargs

    def _preflight(self, spec, work, kwargs):
        from .pilots.qwen3_loop.transport import validate_provider_config

        if (any(not d.isascii() or not d.isdecimal() or str(int(d)) != d for d in spec.devices)
                or len(set(spec.devices)) != len(spec.devices)):
            raise ValueError("invalid GPU indices")
        if kwargs.get("run_trial_fn") is None and not shutil.which(spec.python_bin):
            raise ValueError("missing Python executable")
        repo = self.checkout(spec)
        if work.is_relative_to(repo) or repo.is_relative_to(work):
            raise ValueError("keep run and checkout directories separate")
        if kwargs.get("propose_fn") is None and not kwargs.get("config_dir"):
            raise ValueError("missing config_dir")
        if kwargs.get("config_dir"):
            validate_provider_config(kwargs["config_dir"])
        inspect.signature(self.loop).bind(spec, work_dir=work, scheduler_queue=None, **kwargs)

    def checkout(self, spec):
        return spec.source_root

    def package(self, spec):
        return spec.package_name

    def targets(self, spec, requested):
        return tuple(requested) if requested is not None else self.default_targets

    def extra_sources(self, spec) -> dict[str, Path]:
        return {}

    def validate(self, spec, targets):
        from .pilots.source_overlay import validate_targets
        validate_targets(spec.source_root, targets, self.package(spec), extra_sources=self.extra_sources(spec))
        if type(self).run_arm is TaskAdapter.run_arm and not callable(spec.run_arm_fn):
            raise ValueError("missing generic trial function")
        if type(self).judge_bcb is TaskAdapter.judge_bcb and not callable(spec.judge_bcb_fn):
            raise ValueError("missing generic judge function")

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False):
        if spec.devices:
            try:
                import torch
            except ImportError:
                raise ValueError("cuda_unavailable") from None
            if not torch.cuda.is_available():
                raise ValueError("cuda_unavailable")
        return spec.run_arm_fn(spec, work_dir, overlay)

    def judge_bcb(self, spec, trial, overlay):
        return spec.judge_bcb_fn(spec, trial, overlay)

    def stage2_spec(self, spec):
        return spec.confirmation()

    def snapshot_inputs(self, spec):
        return {}

    def summary_fields(self, spec):
        return {k: v for k, v in vars(spec).items() if isinstance(v, (int, bool, float))}

    @property
    def loop(self):
        from .pilots.unified_loop import run_unified_loop
        return run_unified_loop

    def run_loop(self, spec, **kwargs):
        return self.loop(spec, adapter=self, **kwargs)


class TransformersAdapter(TaskAdapter):
    name = "transformers"

    @property
    def spec_type(self):
        from .pilots.transformers_loop.evaluator import TransformersWorkloadSpec
        return TransformersWorkloadSpec

    @property
    def default_targets(self):
        from .pilots.transformers_loop.loop import DEFAULT_TARGETS
        return DEFAULT_TARGETS

    def targets(self, spec, requested):
        from .pilots.transformers_loop.loop import resolve_targets
        return resolve_targets(spec, requested)

    def checkout(self, spec):
        return spec.checkout

    def package(self, spec):
        return "transformers"

    def validate(self, spec, targets):
        super().validate(spec, targets)
        confirmation = self.stage2_spec(spec)
        _validate_prompts(spec, max(spec.num_prompts, confirmation.num_prompts if confirmation else 0))

    def run_arm(self, *args, **kwargs):
        from .pilots.transformers_loop.evaluator import run_transformers_subprocess
        return run_transformers_subprocess(*args, **kwargs)

    def judge_bcb(self, *args):
        from .pilots.transformers_loop.evaluator import evaluate_transformers_bcb
        return evaluate_transformers_bcb(*args)

    @property
    def loop(self):
        from .pilots.transformers_loop.loop import run_transformers_loop
        return run_transformers_loop

    def run_loop(self, spec, **kwargs):
        return self.loop(spec, **kwargs)


class YoloAdapter(TaskAdapter):
    name = "yolo"

    @property
    def spec_type(self):
        from .pilots.vision_pilot.yolo_loop import YoloWorkloadSpec
        return YoloWorkloadSpec

    @property
    def default_targets(self):
        from .pilots.vision_pilot.yolo_loop import DEFAULT_TARGETS
        return DEFAULT_TARGETS

    def package(self, spec):
        return "ultralytics"

    def extra_sources(self, spec):
        from .pilots.vision_pilot.yolo_loop import EXTRA_SOURCES
        return EXTRA_SOURCES.copy()

    def validate(self, spec, targets):
        from .pilots.vision_pilot.yolo_loop import validate_scope
        validate_scope(targets, spec.source_root)
        super().validate(spec, targets)
        if not Path(spec.weights).is_file() or spec.images_dir and not Path(spec.images_dir).is_dir():
            raise ValueError("invalid weights or images directory")

    def run_arm(self, *args, **kwargs):
        from .pilots.vision_pilot.yolo_loop import run_yolo_subprocess
        return run_yolo_subprocess(*args, **kwargs)

    def judge_bcb(self, *args):
        from .pilots.vision_pilot.yolo_loop import evaluate_yolo_bcb
        return evaluate_yolo_bcb(*args)

    def snapshot_inputs(self, spec):
        return dict(weights=spec.weights, images_dir=spec.images_dir)

    def summary_fields(self, spec):
        return dict(super().summary_fields(spec), dtype=spec.dtype)

    @property
    def loop(self):
        from .pilots.vision_pilot.yolo_loop import run_yolo_loop
        return run_yolo_loop


class GrpoAdapter(TaskAdapter):
    name = "grpo"

    @property
    def spec_type(self):
        from .pilots.grpo_loop import GrpoWorkloadSpec
        return GrpoWorkloadSpec

    @property
    def default_targets(self):
        from .pilots.grpo_loop import GRPO_TARGET_FILES
        return GRPO_TARGET_FILES

    def checkout(self, spec):
        return Path(spec.trl_repo).resolve()

    def prepare(self, kwargs, work):
        from .pilots.grpo_loop import GrpoLoopConfig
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
        _validate_grpo(spec, config, custom_trial)
        if spec.mode == "grpo-trainer" and not custom_trial:
            confirmation = self.stage2_spec(spec, config)
            steps = max(spec.max_steps, confirmation.max_steps if confirmation else 0)
            count = steps * spec.per_device_batch_size * len(spec.devices) * spec.gradient_accumulation_steps
            _validate_prompts(spec, count, training=True)

    def stage2_spec(self, spec, config=None):
        from .pilots.grpo_loop import GrpoLoopConfig
        return (config or GrpoLoopConfig()).confirmation(spec)

    def run_arm(self, spec, work_dir, overlay, **kwargs):
        from .pilots.grpo_loop import run_trl_subprocess
        return run_trl_subprocess(spec, work_dir, overlay)

    def judge_bcb(self, *args):
        from .pilots.grpo_loop import evaluate_grpo_bcb
        return evaluate_grpo_bcb(*args)

    @property
    def loop(self):
        from .pilots.grpo_loop import run_grpo_loop
        return run_grpo_loop

    def run_loop(self, spec, **kwargs):
        return self.loop(spec, **kwargs)


for _cls in (GrpoAdapter, TransformersAdapter, YoloAdapter, TaskAdapter):
    register_adapter(_cls.name, _cls)
