"""Read-only timing diagnostics. No replacement, numerical or final decision."""

from copy import deepcopy

from agent_framework.bench import timing


def screen_timing(plan, *, original, best, candidate):
    """Keep both comparisons and the distinct inputs. Only for controlled diagnostics."""
    roles = {"original": original, "best": best, "candidate": candidate}
    for row in roles.values():
        for field in ("task_id", "run_id", "revision_id", "build_id", "timing_boundary"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"missing diagnostic {field}")
        if row["task_id"] != plan["task_id"] or row["timing_boundary"] != plan["timing_boundary"]:
            raise ValueError("different task or timing boundary")
        for field in ("revision_id", "build_id", "run_id"):
            if row["run"].get(field) != row[field]:
                raise ValueError(f"observation {field} mismatch")
    if candidate["run_id"] in (original["run_id"], best["run_id"]):
        raise ValueError("candidate reused a control run")
    comparisons = {}
    for label, control in (("original", original), ("best", best)):
        measured = timing.assess(plan, control["run"])
        if not measured.gate.passed:
            comparisons[label] = {"control": measured.summary(), "comparison": None}
            continue
        decision = timing.development_time(
            plan, candidate["run"], baseline_mean=float(measured.stats.average),
            baseline_spread=float(measured.stats.spread),
        )
        comparisons[label] = {"control": measured.summary(), "comparison": decision}
    return {"roles": deepcopy(roles), "relative_to": comparisons, "formal": "blocked"}
