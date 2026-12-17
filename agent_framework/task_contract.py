"""Adapter-owned public facts shared by every role. No implicit dump of paths or environment."""
from copy import deepcopy
import json


def task_context(workload):
    """Snapshot the public description before asynchronous planning."""
    return deepcopy(workload)


def assessment(adapter, spec):
    describe = getattr(adapter, "assessment_contract", None)
    if describe is not None:
        facts = describe(spec)
    elif callable(getattr(spec, "assessment_contract", None)):
        facts = spec.assessment_contract()
    else:
        facts = getattr(spec, "assessment", None) or {}
    if not isinstance(facts, dict):
        raise ValueError("assessment contract must be an object")
    # Reject accidental non-serializable values at admission, before an API call.
    result = json.loads(json.dumps(facts, allow_nan=False))
    result.setdefault("min_speedup", spec.min_speedup)
    result.setdefault("primary_metric", "speedup")
    result.setdefault("unit", "×")
    result.setdefault("direction", "higher_is_better")
    return result
