"""Offline measurement adapters. No tool registration or live engine access."""

from pathlib import Path

from .validation import validate_launch, validate_observation

__all__ = ["create_backend", "validate_launch", "validate_observation"]


class _Backend:
    """Keep the CPU demonstration out of the trusted tool path."""

    def __init__(self, context):
        fields = ("task_id", "run_id", "attempt_id", "state_dir")
        if any(not isinstance(context.get(k), str) or not context[k].strip() for k in fields):
            raise ValueError("missing measurement context")
        if not Path(context["state_dir"]).is_absolute():
            raise ValueError("expected absolute state_dir")
        self.scope = tuple(context[k] for k in fields)

    def call(self, tool_name: str, arguments: dict) -> dict:
        # No verified process, independent evaluator or isolated runner in this version.
        return {"ok": False, "error": {"code": "unavailable", "retryable": False,
                                      "message": "Trusted measurement backend unavailable"}}


def create_backend(context: dict):
    return _Backend(context)
