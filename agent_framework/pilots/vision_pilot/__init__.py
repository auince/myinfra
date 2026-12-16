"""Standalone vision inference pilot and iterative optimization loop."""

_LOOP_EXPORTS = ("VisionLoopConfig", "VisionLoopSummary", "VisionProposal", "run_vision_loop")

_YOLO_EXPORTS = ("YoloWorkloadSpec", "run_yolo_loop", "run_yolo_subprocess", "evaluate_yolo_bcb")

__all__ = [
    "VisionWorkloadSpec", "VisionMeasurement", "VisionVerdict",
    "benchmark_callable", "box_iou", "compare_detections", "evaluate_bcb",
    *_LOOP_EXPORTS, *_YOLO_EXPORTS,
]


def __getattr__(name):
    # Keep CLI modules unloaded until their APIs are requested.
    if name in _YOLO_EXPORTS:
        from . import yolo_loop

        return getattr(yolo_loop, name)
    if name in _LOOP_EXPORTS:
        from . import loop

        return getattr(loop, name)
    if name in __all__:
        from . import pilot

        return getattr(pilot, name)
    raise AttributeError(name)
