"""Standalone vision inference pilot. Run the pilot module with --demo."""

__all__ = [
    "VisionWorkloadSpec", "VisionMeasurement", "VisionVerdict",
    "benchmark_callable", "box_iou", "compare_detections", "evaluate_bcb",
]


def __getattr__(name):
    # Keep the CLI module unloaded until an API is requested.
    if name in __all__:
        from . import pilot

        return getattr(pilot, name)
    raise AttributeError(name)
