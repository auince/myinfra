"""Detection task inputs, verification contract, and driver binding."""

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from ...task_registry import TaskAdapter
from ..source_overlay import _is_allowed_package_file, _validate_extra_packages
from ..stage_gate import validate_screen_options
from ..worker_launch import discover_companions


PIPELINE = "_pipeline/yolo_pipeline.py"
EXTRA_SOURCES = {PIPELINE: Path(__file__).resolve().parents[1] / "eval_pipelines/yolo_pipeline.py"}

DEFAULT_TARGETS = (
    "ultralytics/nn/modules/block.py", "ultralytics/nn/modules/conv.py",
    "ultralytics/nn/modules/head.py", "ultralytics/utils/ops.py", PIPELINE,
)


@dataclass(frozen=True)
class YoloWorkloadSpec:
    ultralytics_repo: str
    weights: str
    images_dir: str | None = None
    python_bin: str = sys.executable
    devices: tuple[str, ...] = ("0",)
    num_images: int = 8
    imgsz: int = 640
    dtype: str = "auto"
    warmup: int = 3
    repeats: int = 15
    batch_size: int = 1
    timeout_s: float = 420
    early_stop_steady: bool = False
    min_steady_batches: int = 6
    confirm_repeats: int = 60
    confirm_batch_size: int = 4
    confirm_min_steady_batches: int = 6
    confirm_timeout_s: float = 900
    min_iou_match: float = 0.98
    max_p95_regression: float = 0.25
    allow_empty_detections: bool = False
    min_speedup: float = 1.02
    screen_min_speedup: float | None = None

    def __post_init__(self):
        validate_screen_options(vars(self), allow_default=True)
        if (self.dtype not in ("auto", "fp16", "fp32") or self.warmup < 0
                or not self.devices or not all(d.isdecimal() for d in self.devices)
                or min(self.num_images, self.imgsz, self.repeats, self.batch_size,
                       self.min_steady_batches, self.confirm_batch_size, self.confirm_min_steady_batches) < 1
                or not 0 <= self.max_p95_regression < math.inf
                or type(self.allow_empty_detections) is not bool
                or self.confirm_repeats < 0 or not 0 < self.min_iou_match <= 1
                or not all(math.isfinite(x) and x > 0 for x in (
                    self.timeout_s, self.confirm_timeout_s, self.min_speedup))):
            raise ValueError("invalid YOLO workload")

    @property
    def source_root(self):
        return Path(self.ultralytics_repo).resolve()

    def assessment_contract(self):
        return dict(primary_metric="fps", unit="images/s", direction="higher_is_better",
                    quality=dict(min_iou_match=self.min_iou_match, max_p95_regression=self.max_p95_regression),
                    coverage=dict(unique_images=self.num_images, batch_size=self.batch_size,
                                  confirmation_batch_size=self.confirm_batch_size),
                    timing="decoded image batch through final detections")

    def validate_confirmation(self, result):
        count = result.get("unique_images_verified")
        if type(count) is not int or count < self.num_images:
            raise ValueError("incomplete_image_coverage")

    def confirmation(self):
        if not self.confirm_repeats:
            return None
        batches = math.ceil(self.num_images / self.confirm_batch_size)
        return replace(self, repeats=max(batches, self.confirm_repeats), batch_size=self.confirm_batch_size,
                       timeout_s=self.confirm_timeout_s, early_stop_steady=True,
                       min_steady_batches=self.confirm_min_steady_batches, confirm_repeats=0)


def validate_scope(targets, source=None, extra_packages=None):
    if source is not None and (source / PIPELINE).exists():
        raise ValueError("checkout shadows the frozen YOLO pipeline source")
    packages = _validate_extra_packages(source, "ultralytics", extra_packages)
    if not all(_is_allowed_package_file(name, "ultralytics", EXTRA_SOURCES, packages) for name in targets):
        raise ValueError("invalid YOLO target")


class YoloAdapter(TaskAdapter):
    name = "yolo"

    @property
    def spec_type(self):
        return YoloWorkloadSpec

    @property
    def default_targets(self):
        return DEFAULT_TARGETS

    def package(self, spec):
        return "ultralytics"

    def extra_sources(self, spec):
        return EXTRA_SOURCES.copy()

    def extra_packages(self, spec):
        if getattr(self, "run_trial_fn", None) is not None or getattr(spec, "mode", None) == "synthetic":
            return {}
        return discover_companions(getattr(spec, "python_bin", ""), spec.source_root, self.package(spec))

    def validate(self, spec, targets):
        validate_scope(targets, spec.source_root, self.extra_packages(spec))
        super().validate(spec, targets)
        if not Path(spec.weights).is_file() or spec.images_dir and not Path(spec.images_dir).is_dir():
            raise ValueError("invalid weights or images directory")

    def run_arm(self, *args, **kwargs):
        from .yolo_loop import run_yolo_subprocess
        return run_yolo_subprocess(*args, **kwargs)

    def judge_bcb(self, *args):
        from .yolo_loop import evaluate_yolo_bcb
        return evaluate_yolo_bcb(*args)

    def snapshot_inputs(self, spec):
        return dict(weights=spec.weights, images_dir=spec.images_dir)

    def summary_fields(self, spec):
        return dict(super().summary_fields(spec), dtype=spec.dtype)

    @property
    def loop(self):
        from .yolo_loop import run_yolo_loop
        return run_yolo_loop
