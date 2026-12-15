"""Summarize one complete, trusted learning.report result from standard input.

This offline view checks the arithmetic against every wave. Verifying original
artifacts remains the job of learning.report on the trusted site.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict

from . import learning

_MODES = ("disabled", "cold", "replayed")
_PAIRS = (("cold", "disabled"), ("replayed", "cold"), ("replayed", "disabled"))
_HOUR_NS = 3600 * 10**9


def _require(condition):
    if not condition:
        raise ValueError("inconsistent learning report")


def _checked(source):
    """Never select winners or silently discard a wave to manufacture a match."""
    _require(type(source["version"]) is int and source["version"] == 1)
    _require(source["causal"] is False and type(source["excluded"]) is dict)
    _require(type(source["waves"]) is list and type(source["strata"]) is list)
    rows = defaultdict(list)
    runs, epochs, verdicts = {}, Counter(), set()
    for w in source["waves"]:
        run, mode = w["run"], w["mode"]
        _require(learning._RUN.fullmatch(run) and mode in _MODES and run not in source["excluded"])
        _require(w["scope"] and w["layer"] and learning._HASH.fullmatch(w["context"]))
        _require(set(w["methods"]) == (set() if mode == "disabled" else {"director", "optimizer"}))
        _require(type(w["elapsed_ns"]) is int and w["elapsed_ns"] > 0)
        _require(type(w["epoch"]) is int and w["epoch"] == epochs[run] + 1)
        epochs[run] += 1
        _require(type(w["sources"]) is list and bool(w["sources"]) == (mode == "replayed"))
        _require(
            all(
                ref in runs and runs[ref][0] == w["scope"] and runs[ref][1] != "disabled"
                for ref in w["sources"]
            )
        )
        hashes = w["archive_sha256"]
        _require(set(hashes) == {"summary.json", "tree.db", "journal.jsonl"})
        _require(all(learning._HASH.fullmatch(h) for h in hashes.values()))
        identity = (w["scope"], mode, w["sources"], hashes)
        _require(runs.setdefault(run, identity) == identity)
        _require(all(type(n) is int and n >= 0 for n in w["api"].values()))
        _require(w["api"]["director_calls"] > 0)
        for role in ("director", "optimizer"):
            seen = w["api"].get(role + "_history_calls", 0)
            _require(seen <= w["api"].get(role + "_calls", 0) and (not seen or mode == "replayed"))
        for s in w["samples"]:
            _require(s["status"] in ("PASS", "REJECT", "BUILD_REJECT", "INVALID"))
            fast = s.get("fast_rejected", False)
            _require(type(fast) is bool and (not fast or s["status"] == "REJECT"))
            valid = s["status"] in ("PASS", "REJECT") and not fast
            _require(s.get("replayed", valid) is valid)
            _require(("verdict_sha256" in s) == valid)
            if valid:
                key = s["verdict_sha256"]
                _require(learning._HASH.fullmatch(key) and key not in verdicts)
                verdicts.add(key)
        rows[w["scope"], w["layer"]].append(w)
    _require(len(rows) == len(source["strata"]))
    for ((scope, layer), waves), saved in zip(sorted(rows.items()), source["strata"], strict=True):
        rebuilt = learning._stratum(scope, layer, waves)
        rebuilt["options"] = learning.verification_options(rebuilt)
        _require(learning.digest(rebuilt) == learning.digest(saved))
        yield rebuilt, waves


def _runs(waves):
    """Keep complete run contributions, including failed calls and empty waves."""
    result = defaultdict(Counter)
    for w in waves:
        counts = result[w["run"]]
        counts["elapsed_ns"] += w["elapsed_ns"]
        counts["calls"] += w["api"]["director_calls"] + w["api"].get("optimizer_calls", 0)
        counts["history"] += w["api"].get("optimizer_history_calls", 0)
        for s in w["samples"]:
            counts["assigned"] += 1
            counts["fast_rejected"] += s.get("fast_rejected", False)
            counts["valid"] += "verdict_sha256" in s
            counts["passed"] += s["status"] == "PASS"
            counts["build_rejected"] += s["status"] == "BUILD_REJECT"
    return result


def _rates(c):
    return {
        "valid_per_hour": _HOUR_NS * c["valid"] / c["elapsed_ns"],
        "calls_per_valid": c["calls"] / c["valid"],
        "pass_pct": 100 * c["passed"] / c["valid"],
        "valid_pct": 100 * c["valid"] / c["assigned"],
        "build_reject_pct": 100 * c["build_rejected"] / c["assigned"],
    }


def _difference(a, b):
    x, y = _rates(a), _rates(b)
    return {k: round(value - y[k], 6) for k, value in x.items()}


def _compare(left, right, groups, runs, incomplete):
    a, b = groups[left], groups[right]
    reasons = []
    if incomplete:
        # Excluded trees have no trusted scope. They could be missing controls.
        reasons.append("excluded_runs")
    if not a["runs"] or not b["runs"]:
        reasons.append("missing_group")
    elif min(a["valid_runs"], b["valid_runs"]) < 2:
        reasons.append("fewer_than_two_valid_runs_per_group")
    if a["legacy_calls"] or b["legacy_calls"]:
        reasons.append("legacy_receipts")
    if left == "replayed" and a["exposed_runs"] < a["runs"]:
        reasons.append("unconfirmed_worker_exposure")
    if len(set(a["contexts"] + b["contexts"])) > 1:
        reasons.append("different_run_context")
    if len(set(a["method_sets"] + b["method_sets"])) > 1:
        reasons.append("different_method_selection")
    if reasons:
        return {
            "state": "withheld",
            "reasons": reasons,
            "difference": None,
            "leave_one_run_out": None,
        }

    # Pool counts, never average per-wave rates. Drop one whole run on one
    # side at a time to preserve the dependence among its waves and nodes.
    x, y = (sum(runs[k].values(), Counter()) for k in (left, right))
    point = _difference(x, y)
    changes = [_difference(x - c, y) for c in runs[left].values()]
    changes.extend(_difference(x, y - c) for c in runs[right].values())
    spread = {}
    for key in point:
        values = [row[key] for row in changes]
        spread[key] = {"min": min(values), "max": max(values)}
    return {"state": "observed", "reasons": [], "difference": point, "leave_one_run_out": spread}


def report(source):
    """Describe within-scope, within-layer differences only, never causal gains."""
    strata = []
    available = 0
    try:
        for item, waves in _checked(source):
            groups, runs = {}, {}
            for mode in _MODES:
                subset = [w for w in waves if w["mode"] == mode]
                by_run = runs[mode] = _runs(subset)
                groups[mode] = dict(
                    item["groups"][mode],
                    run_ids=sorted(by_run),
                    fast_rejected=sum(c["fast_rejected"] for c in by_run.values()),
                    valid_runs=sum(c["valid"] > 0 for c in by_run.values()),
                    exposed_runs=sum(c["history"] > 0 for c in by_run.values()),
                    contexts=sorted({w["context"] for w in subset}),
                    method_sets=sorted(
                        {learning.digest(w["methods"]) for w in subset if w["methods"]}
                    ),
                )
            comparisons = {
                f"{left}_minus_{right}": _compare(
                    left, right, groups, runs, bool(source["excluded"])
                )
                for left, right in _PAIRS
            }
            available += sum(v["state"] == "observed" for v in comparisons.values())
            strata.append(
                {
                    "scope": item["scope"],
                    "layer": item["layer"],
                    "groups": groups,
                    "comparisons": comparisons,
                }
            )
        return {
            "version": 1,
            "source_sha256": learning.digest(source),
            "causal": False,
            "observed_comparisons": available,
            "excluded_counts": dict(Counter(source["excluded"].values())),
            "strata": strata,
            "notes": [
                "差值按前组减后组计算，百分率差值的单位为百分点。请求数包含计费未确认的调用，不能换算为金额。",
                "有效结果为独立复判后的 PASS 和 REJECT。快速拒绝单独计数。通过率分母为有效结果数。每小时产量使用累计总控时间。",
                "敏感性范围每次剔除一棵树在本层的全部记录，保留其他树已经接收的经验。该范围不能当作置信区间。",
                "运行可能共享历史。投递无法证明采纳，观察差异不能证明因果，也不能外推至其他任务或环境。",
            ],
        }
    except (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("inconsistent learning report") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(
            json.dumps(
                report(json.load(sys.stdin)), ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        )
    except (ValueError, OSError, RecursionError):
        parser.error("invalid learning report")


if __name__ == "__main__":
    main()
