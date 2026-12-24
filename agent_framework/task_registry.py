"""Task adapters are registered as classes and instantiated once per run.

Supply a workload, run_arm and judge_bcb to use the shared source optimization loop.
"""

from __future__ import annotations

import inspect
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
    python_bin: str = sys.executable
    assessment: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "source_root", Path(self.source_root).resolve())
        if not self.package_name.isidentifier():
            raise ValueError("expected a Python package name")

    def confirmation(self):
        return self


class TaskAdapter:
    """Source-package adapter. Override spec_type, run_arm and judge_bcb for a new engine.

    prepare returns (workload, loop_options) without starting any hardware or
    network work. Execution specifics belong to the adapter. Each instance belongs to just one scheduled task.
    """

    name = "generic"
    default_targets = ()
    spec_type = GenericWorkloadSpec

    def prepare(self, kwargs, work):
        """Convert manifest options into a workload and validate before starting any workers."""
        spec = _options(self.spec_type, kwargs, "spec")
        kwargs["duration_s"], kwargs["max_rounds"], kwargs["unlimited"] = loop_budget(
            kwargs.get("duration_s"), kwargs.get("max_rounds"), kwargs.get("unlimited", False))
        # Keep implicit focus files distinct from an explicit allowlist at the loop boundary.
        if kwargs.get("targets") is not None:
            kwargs["targets"] = tuple(kwargs["targets"])
        self.validate(spec, self.targets(spec, kwargs.get("targets")))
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
        if requested is not None:
            return tuple(requested)
        return self.default_targets or (f"{self.package(spec)}/__init__.py",)

    def extra_sources(self, spec) -> dict[str, Path]:
        return {}

    def extra_packages(self, spec) -> dict[str, Path]:
        return {}

    def validate(self, spec, targets):
        from .pilots.source_overlay import validate_targets
        validate_targets(spec.source_root, targets, self.package(spec), extra_sources=self.extra_sources(spec),
                         extra_packages=self.extra_packages(spec))
        if type(self).run_arm is TaskAdapter.run_arm and not callable(spec.run_arm_fn):
            raise ValueError("missing generic trial function")
        if type(self).judge_bcb is TaskAdapter.judge_bcb and not callable(spec.judge_bcb_fn):
            raise ValueError("missing generic judge function")

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False):
        # The callback may use a separate interpreter. The loop checks its device receipt.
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


# Preserve the original import paths for integrations using the public classes.
from .pilots.grpo_loop.adapter import GrpoAdapter
from .pilots.transformers_loop.adapter import TransformersAdapter
from .pilots.vision_pilot.adapter import YoloAdapter

register_adapter(TaskAdapter.name, TaskAdapter)
