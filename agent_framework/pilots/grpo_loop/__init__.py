"""GRPO optimization pilot. Import loop lazily to support python -m ...loop."""

from .evaluator import (
    GrpoMeasurement, GrpoVerdict, GrpoWorkloadSpec, evaluate_grpo_bcb, run_trl_subprocess,
)

__all__ = [
    "GrpoMeasurement", "GrpoVerdict", "GrpoWorkloadSpec", "evaluate_grpo_bcb",
    "run_trl_subprocess", "GRPO_TARGET_FILES", "GrpoLoopConfig", "GrpoLoopSummary",
    "GrpoProposal", "apply_overlay", "astra_proposer", "run_grpo_loop",
]


def __getattr__(name):
    if name in __all__:
        from . import loop
        return getattr(loop, name)
    raise AttributeError(name)
