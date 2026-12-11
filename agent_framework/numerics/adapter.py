"""Adapter contract for workload instrumentation and numerical recording."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class Objects:
    """Container describing instrumented model, optimizer, EMA, and sync state."""

    models: dict[str, Any] = field(default_factory=dict)
    optimizers: dict[str, Any] = field(default_factory=dict)
    ema: dict[str, Any] = field(default_factory=dict)
    sync: dict[str, Any] = field(default_factory=dict)
    capture_outputs: tuple[str, ...] = ()
    count_forwards: bool = True


class Adapter:
    """Base interface implemented by workload adapters under numerical verification."""

    name: str = "adapter"

    def __init__(self) -> None:
        self._case: dict[str, Any] = {}
        self._stand_in: bool = False

    def configure(self, case: dict[str, Any]) -> None:
        """Configure the adapter for the given test case before building state."""
        self._case = dict(case)

    def build(self, seed: int, golden: bool = False) -> None:
        """Initialize deterministic models, optimizers, and runtime state."""
        raise NotImplementedError(f"{type(self).__name__}.build() must be implemented")

    def objects(self) -> Objects:
        """Return instrumented objects and output/sync capture configuration."""
        raise NotImplementedError(f"{type(self).__name__}.objects() must be implemented")

    def save_state(self, path: str | Path) -> None:
        """Persist adapter state for checkpoint/restore or cross-run verification."""
        raise NotImplementedError(f"{type(self).__name__}.save_state() must be implemented")

    def load_state(self, path: str | Path) -> None:
        """Restore persisted adapter state from disk."""
        raise NotImplementedError(f"{type(self).__name__}.load_state() must be implemented")

    def inputs(self, case: dict[str, Any]) -> Iterable[Any]:
        """Yield or return deterministic per-step input batches for the case."""
        raise NotImplementedError(f"{type(self).__name__}.inputs() must be implemented")

    def step(self, batch: Any) -> dict[str, Any] | None:
        """Run one workload step; zero_grad before backward so grads remain inspectable."""
        raise NotImplementedError(f"{type(self).__name__}.step() must be implemented")

    def invariants(self) -> dict[str, Any]:
        """Return exact workload invariants (e.g. per_rank_batch, batch_size, lr)."""
        return {}

    def stand_in_mode(self, enabled: bool = False) -> None:
        """Toggle deterministic reference stand-in mode for isolating N1 modules."""
        self._stand_in = bool(enabled)
