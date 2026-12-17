"""Shared admission rules for the short screen and independent confirmation."""

import math
import subprocess

from ..director_chat import clean_text


LAYERS = ("L1", "L2", "L3", "L4", "L5", "L6")
_LAYER_NAMES = ("logic", "semantics", "graph", "subgraph", "operator", "hardware")


def normalize_layer(value) -> str | None:
    if isinstance(value, str):
        for layer, name in zip(LAYERS, _LAYER_NAMES):
            if value.lower() in (layer.lower(), name, f"{layer.lower()}_{name}"):
                return layer
    return None


SCREEN_FIELDS = frozenset({"screen_min_speedup", "escalate_to_stage2"})


def validate_screen_options(options, *, allow_default=False):
    if type(options.get("escalate_to_stage2", False)) is not bool:
        raise ValueError("escalate_to_stage2 must be a boolean")
    if "screen_min_speedup" in options:
        value = options["screen_min_speedup"]
        if allow_default and value is None:
            return
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("screen_min_speedup must be a finite number")


def screen_threshold(min_speedup, confirmation, requested):
    """A single-stage measurement always uses the final acceptance threshold."""
    if not math.isfinite(min_speedup) or min_speedup <= 0:
        raise ValueError("min_speedup must be finite and positive")
    if confirmation is None:
        return min_speedup
    if requested is None:
        return min(1.005, min_speedup)
    return min(min_speedup, max(0.99, requested))


def escalation_reason(screen, force, *, improved=True):
    """Only a speed shortfall can be waived. Keep all evaluator guards intact."""
    if not screen["correctness_ok"]:
        return None
    passed = screen["status"] == "PASS"
    speed_only = screen["status"] == "REJECT" and screen["reasons"] == ["insufficient_speedup"]
    if force and (passed or speed_only) and screen["speedup"] >= 0.99:
        return "escalate_to_stage2"
    if passed and improved:
        return "screen_pass"
    return None


class PrematureStop(ValueError):
    """The Director must propose a candidate before it can end a run."""


def require_evaluation(history):
    # Invalid proposals and baseline profiles do not count as evaluated candidates.
    if not any(row["stage1_screen"] is not None for row in history):
        raise PrematureStop("cannot stop before evaluating at least one real candidate")


def retry_suffix(context):
    return f"_attempt_{context['attempt']}" if "attempt" in context else ""


def request_decision(request, context, history, *, validate_stop=None, validate_plan=None):
    """Retry malformed replies and premature stops within the same round."""
    for attempt in range(1, 4):
        try:
            proposal = request(context)
            if proposal.get("action") == "stop":
                if validate_stop is None or not any(r.get("gpu_attempted") for r in history):
                    require_evaluation(history)
                if validate_stop is not None:
                    validate_stop(proposal)
            elif validate_plan is not None:
                validate_plan(proposal)
            return proposal
        except (ValueError, TypeError, KeyError) as exc:
            if attempt == 3:
                raise
            context = dict(context, retry_feedback=clean_text(str(exc))[:600], attempt=attempt + 1)


def failure_reason(exc):
    """The standalone CUDA drivers reserve exit 78 for placement failures."""
    if ((isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 78)
            or isinstance(exc, ValueError) and str(exc) == "cuda_unavailable"):
        return "cuda_unavailable"
    return type(exc).__name__


def resolve_parent_ids(obj, parents, default=()):
    """Branches inherit the plan unless they explicitly choose a parent."""
    ids = obj.get("parent_ids")
    if "parent_ids" in obj and (not isinstance(ids, list) or not 1 <= len(ids) <= 2):
        raise ValueError("expected one or two parent_ids")
    for key in ("parent_id", "merge_with"):
        if key in obj and (not isinstance(obj[key], str) or obj[key] not in parents):
            raise ValueError("invalid director parent")
    if ids is None:
        ids = [obj["parent_id"]] if "parent_id" in obj else list(default)
    if not ids or any(not isinstance(p, str) or p not in parents for p in ids):
        raise ValueError("invalid director parent")
    if "merge_with" in obj:
        ids = [*ids, obj["merge_with"]]
    if len(ids) > 2 or len(set(ids)) != len(ids):
        raise ValueError("expected distinct parents")
    return [p for p in ids if p != "base"] or ["base"]


def validate_director_plan(plan, parents):
    """Validate selections separately from the immutable optimizer edit schema."""
    validate_screen_options(plan)

    def selections(obj, keys):
        if obj.get("layer") is not None and normalize_layer(obj["layer"]) is None:
            raise ValueError("invalid optimization layer")
        files = obj.get("target_files", [])
        if not isinstance(files, list) or not all(isinstance(n, str) and n for n in files):
            raise ValueError("invalid target_files")
        for key in keys:
            names = obj.get(key, [])
            if not isinstance(names, list) or not all(
                    isinstance(n, str) and n.strip() and len(n) <= 128 for n in names):
                raise ValueError("expected a list of skill names")

    selections(plan, ("director_skills", "optimizer_skills", "skill_ids"))
    branches = plan.get("branches")
    selected = resolve_parent_ids(plan, parents)
    if (not isinstance(branches, list)
            or not isinstance(plan.get("reason"), str) or not plan["reason"].strip()):
        raise ValueError("invalid director plan")
    if plan.get("action") == "stop" and not branches:
        return
    if plan.get("action") != "branch" or not branches:
        raise ValueError("invalid director action")
    required = {"focus", "hypothesis", "instructions"}
    optional = {"skills", "skill_ids", "layer", "parent_id", "parent_ids", "merge_with", "target_files"}
    for branch in branches:
        if (not isinstance(branch, dict) or set(branch) - optional != required
                or not all(isinstance(branch[k], str) and branch[k].strip() for k in required)):
            raise ValueError("invalid director branch")
        resolve_parent_ids(branch, parents, selected)
        selections(branch, ("skills", "skill_ids"))
