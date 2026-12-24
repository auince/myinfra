"""Shared admission rules for the short screen and independent confirmation."""

import math
import re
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


def evaluated(row, stage):
    result = row.get(stage)
    return isinstance(result, dict) and result.get("status") in ("PASS", "REJECT")


def require_evaluation(history):
    if not any(evaluated(row, "stage1_screen") for row in history):
        raise PrematureStop("cannot stop before evaluating at least one real candidate")


class IncomparableMetrics(ValueError):
    """An adapter could not express both measurements on the same basis."""


def beats_reference(result, reference, *, project=None, minimum=None, record_parent=False):
    """Compare like-for-like speedups. Only a chained search requires a relative margin."""
    if reference is None:
        return True
    if project is None:
        basis, current, previous = "speedup", result["speedup"], reference["speedup"]
    else:
        try:
            basis, current, previous = project(result, reference)
        except IncomparableMetrics as exc:
            result["promotion_blocked_reason"] = str(exc)
            return False
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (current, previous)):
        result["promotion_blocked_reason"] = "invalid_comparison"
        return False
    ratio = current / previous
    if record_parent:
        result.update(parent_best_speedup=previous, parent_metric_basis=basis,
                      speedup_vs_parent=round(ratio, 4))
    return current > previous and (minimum is None or ratio >= minimum)


def confirmed_pass(row):
    """One promotion rule for all loops. Keep the original stage receipts untouched."""
    if row.get("status") != "PASS":
        return False
    screen = row.get("stage1_screen")
    final = row.get("stage2_realistic")
    if final is None:
        row.update(status="SCREEN_ONLY", reasons=["confirmation_disabled"])
        return False
    if (not evaluated(row, "stage1_screen") or screen.get("correctness_ok") is not True
            or not isinstance(final, dict) or final.get("status") != "PASS"
            or final.get("correctness_ok") is not True or final.get("reasons")):
        row.update(status="INVALID", reasons=["inconsistent_confirmation"])
        return False
    return True


def validate_stop_evidence(plan, history):
    """A screen may end screening, never establish convergence."""
    kind = plan.get("stop_kind", "converged")
    if kind == "blocked":
        evidence = [r for r in history if (
            r.get("status") == "INVALID" and r.get("reasons")
            or any(isinstance(r.get(k), dict) and r[k].get("status") == "INVALID"
                   for k in ("stage1_screen", "stage2_realistic")))]
    elif kind == "screened":
        evidence = [r for r in history if evaluated(r, "stage1_screen")
                    and r.get("stage2_realistic") is None
                    and (r["stage1_screen"]["status"] == "REJECT" or r.get("status") in ("SCREEN_ONLY", "REJECT"))]
    elif kind == "converged":
        require_evaluation(history)
        evidence = [r for r in history if evaluated(r, "stage1_screen") and evaluated(r, "stage2_realistic")]
    else:
        raise PrematureStop("expected stop_kind converged, screened or blocked")
    eligible = {r["node_id"] for r in evidence if r.get("node_id")}
    ids = plan.get("evidence_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(k, str) and k in eligible for k in ids):
        message = f"{kind} requires explicit evidence_ids from eligible measurements or failures"
        if eligible:
            message += f'; set "evidence_ids" to a non-empty subset of {sorted(eligible)[:12]}'
        else:
            message += f" (no eligible nodes for {kind} yet)"
        raise PrematureStop(message)
    plan["stop_kind"] = kind


def abstention(proposal):
    if not isinstance(proposal, dict):
        return None
    if proposal.get("action") == "skip" or (
            any(k in proposal for k in ("file_edits", "new_files"))
            and not proposal.get("edits")
            and all(proposal.get(k, {}) == {} for k in ("file_edits", "new_files"))):
        reason = proposal.get("reason") or proposal.get("diagnosis") or "optimizer_abstained"
        return clean_text(reason)[:600] or "optimizer_abstained"
    return None


class OptimizerAbstained(Exception):
    """A well-formed negative decision must not consume retry or hardware budget."""


def retry_suffix(context):
    return f"_attempt_{context['attempt']}" if "attempt" in context else ""


def request_decision(request, context, history, *, validate_stop=None, validate_plan=None, max_attempts=3):
    """Retry malformed replies and premature stops within the same round."""
    for attempt in range(1, max_attempts + 1):
        try:
            proposal = request(context)
            if proposal.get("action") == "stop":
                if validate_stop is None:
                    require_evaluation(history)
                else:
                    validate_stop(proposal)
            elif validate_plan is not None:
                validate_plan(proposal)
            return proposal
        except (ValueError, TypeError, KeyError) as exc:
            if attempt == max_attempts:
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


def branch_parents(plan, branch, parents, *, chain_best, best_id):
    """Bind both the ordinary and live plan to the same selection snapshot."""
    if chain_best:
        return [best_id]
    return resolve_parent_ids(branch, parents, resolve_parent_ids(plan, parents))


def modified_files(history, ids, files):
    inherited = (name for row in history if row.get("node_id") in ids
                 for name in row.get("modified_files", row.get("files", [])))
    return sorted({*inherited, *files})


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
    if (not isinstance(branches, list)
            or not isinstance(plan.get("reason"), str) or not plan["reason"].strip()):
        raise ValueError("invalid director plan")
    if plan.get("action") == "stop" and not branches:
        return
    if plan.get("action") != "branch" or not branches:
        raise ValueError("invalid director action")
    selected = resolve_parent_ids(plan, parents)
    required = {"focus", "hypothesis", "instructions"}
    optional = {"skills", "skill_ids", "layer", "parent_id", "parent_ids", "merge_with", "target_files"}
    for branch in branches:
        if (not isinstance(branch, dict) or set(branch) - optional != required
                or not all(isinstance(branch[k], str) and branch[k].strip() for k in required)):
            raise ValueError("invalid director branch")
        resolve_parent_ids(branch, parents, selected)
        selections(branch, ("skills", "skill_ids"))


_VALID_INSPECT_TOOLS = ("query_live_telemetry", "query_process_and_log",
                        "query_memory_compute_profile", "query_source_window",
                        "query_stage_breakdown", "query_package_files")


def validate_package_query(package, prefix="", pattern="", limit=80):
    if (not isinstance(package, str) or not package.isidentifier() or len(package) > 128
            or type(limit) is not int or not 1 <= limit <= 200):
        raise ValueError("invalid package or file limit")
    for value in (prefix, pattern):
        if (not isinstance(value, str) or len(value) > 256 or not value.isprintable()
                or "\\" in value or value.startswith("/") or ".." in value or "//" in value):
            raise ValueError("unsafe file filter")


def validate_symbol(symbol):
    if (not isinstance(symbol, str) or len(symbol) > 128
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", symbol)):
        raise ValueError("invalid symbol")


def validate_inspect_action(plan):
    if (not isinstance(plan, dict) or plan.get("action") != "inspect"
            or not isinstance(plan.get("reason"), str) or not plan["reason"].strip()
            or not isinstance(plan.get("queries"), list) or not 1 <= len(plan["queries"]) <= 4):
        raise ValueError("expected inspect reason and 1-4 queries")
    if set(plan) - {"action", "reason", "queries", "director_skills"}:
        raise ValueError("inspect supports director_skills only; assign optimizer skills in a branch plan")
    names = plan.get("director_skills", [])
    if not isinstance(names, list) or not all(isinstance(k, str) and k.strip() and len(k) <= 128 for k in names):
        raise ValueError("expected a list of director skill names")
    for query in plan["queries"]:
        if not isinstance(query, dict) or query.get("tool") not in _VALID_INSPECT_TOOLS:
            raise ValueError("invalid inspection tool")
        if query["tool"] == "query_package_files":
            if "package" not in query or set(query) - {"tool", "package", "prefix", "pattern", "limit"}:
                raise ValueError("invalid inspection arguments")
            validate_package_query(**{k: v for k, v in query.items() if k != "tool"})
            continue
        source = query["tool"] == "query_source_window"
        numbers = {"start_line", "end_line"} if source else (
            {"tail_lines"} if query["tool"] == "query_process_and_log" else set())
        strings = {"file", "node_id", "symbol"} if source else {"node_id"}
        if (set(query) - numbers - strings - {"tool"}
                or ("file" if source else "node_id") not in query
                or any(type(query[k]) is not int for k in numbers.intersection(query))
                or any(not isinstance(query[k], str) or not query[k].strip()
                       for k in strings.intersection(query))):
            raise ValueError("invalid inspection arguments")
        if "symbol" in query:
            validate_symbol(query["symbol"])
        if source and (query.get("start_line", 1) < 1
                       or query.get("end_line", 220) < query.get("start_line", 1)):
            raise ValueError("invalid source range")


def validate_live_observe_decision(plan, parents):
    if not isinstance(plan, dict) or not isinstance(plan.get("reason"), str) or not plan["reason"].strip():
        raise ValueError("expected live decision reason")
    action = plan.get("action")
    if action == "inspect":
        validate_inspect_action(plan)
    elif action == "dispatch":
        validate_director_plan(dict(plan, action="branch"), parents)
    elif action != "continue":
        raise ValueError("invalid live decision")
