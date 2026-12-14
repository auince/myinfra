"""Independent Qwen3-4B pilot check. Standard library only, no model imports.

Keep the verifier and evidence outside the candidate's writable directories.
A pilot PASS covers only the measured workload. It neither certifies #6 nor
performs task quality, logprob noninferiority, long-run or REAL_PATH checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

ROLES = ("b1", "c", "b2")
MAX_SPREAD = Fraction(1, 10)
MIN_SPEEDUP = Fraction(102, 100)
MAX_P95_FACTOR = Fraction(110, 100)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value, label, minimum=1):
    check(type(value) is int and minimum <= value < 2**63, label)
    return value


def digest(value, label):
    check(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), label)
    return value


def unique(pairs):
    data = dict(pairs)
    check(len(data) == len(pairs), "duplicate key in evidence")
    return data


def load(path):
    check(path.is_file() and not path.is_symlink(), f"missing or linked file {path.name}")
    data = path.read_bytes()
    parsed = json.loads(data, object_pairs_hook=unique)
    json.dumps(parsed, allow_nan=False)
    check(isinstance(parsed, dict), f"invalid record {path.name}")
    return parsed, hashlib.sha256(data).hexdigest()


def spread(samples):
    return (max(samples) - min(samples)) / median(samples)


def p95(samples):
    return sorted(samples)[math.ceil(len(samples) * 0.95) - 1]


def compare(metrics, result):
    """Follow #35: compare with the midpoint and preserve exact boundary tests."""
    baseline, candidate, rollback = (metrics[r] for r in ROLES)
    controls = [baseline["tps"], rollback["tps"]]
    reference = mean(controls)
    drift = spread(controls)
    noise = max(baseline["spread"], rollback["spread"], drift)
    threshold = max(MIN_SPEEDUP, 1 + 2 * noise)
    speedup = candidate["tps"] / reference
    result.update(
        baseline_tps=float(reference), candidate_tps=float(candidate["tps"]),
        speedup=float(speedup), baseline_drift=float(drift),
        baseline_spread=float(noise), threshold=float(threshold),
    )
    for role in ROLES:
        check(metrics[role]["spread"] <= MAX_SPREAD, f"{role} window spread > 10%")
    check(drift <= MAX_SPREAD, "baseline drift > 10%")
    if speedup <= threshold:
        result["reasons"].append("throughput did not exceed the noise-adjusted threshold")
    result["latency"] = {}
    for name, measured in candidate["p95"].items():
        control = mean([baseline["p95"][name], rollback["p95"][name]])
        limit = control * MAX_P95_FACTOR
        result["latency"][name] = dict(
            baseline_ms=float(control), candidate_ms=float(measured), limit_ms=float(limit)
        )
        if measured > limit:
            result["reasons"].append(f"{name} P95 > 110% of baseline")


POLICY = dict(windows=5, requests=64, output_tokens=24, concurrency=4)
ABSOLUTE_MS = {"ttft": 260, "tpot": 65}


def validate_plan(plan, judge_hash):
    for name, fixed in POLICY.items():
        check(integer(plan[name], name) == fixed, f"unexpected {name}")
    for field in ("workload_sha256", "base_sha256", "candidate_sha256"):
        digest(plan[field], field)
    check(plan["base_sha256"] != plan["candidate_sha256"], "candidate is unchanged")
    check(isinstance(plan["gpu_uuid"], str) and plan["gpu_uuid"].strip(), "GPU UUID missing")
    if "judge_sha256" in plan:
        check(plan["judge_sha256"] == judge_hash, "judge hash mismatch")


def validate_ids(ids, label, *, holdout=False):
    check(isinstance(ids, list) and ids, f"{label} missing outputs")
    if not holdout:
        check(len(ids) == POLICY["requests"], f"{label} incomplete request count")
    for row in ids:
        check(isinstance(row, list) and row, f"{label} empty output")
        if not holdout:
            check(len(row) == POLICY["output_tokens"], f"{label} wrong output length")
        check(all(type(tok) is int and 0 <= tok < 2**31 for tok in row),
              f"{label} invalid token ID")


def milliseconds(seq, label):
    check(isinstance(seq, list) and len(seq) == POLICY["requests"],
          f"{label} incomplete latency samples")
    check(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in seq),
          f"{label} invalid latency sample")
    return [Fraction(str(v)) for v in seq]


def summarize(role, run, plan):
    label = f"{role}:"
    integer(run["pid"], f"{label} invalid pid")
    check(isinstance(run["instance"], str) and run["instance"].strip(),
          f"{label} missing instance")
    start = integer(run["start_ns"], f"{label} invalid process start")
    end = integer(run["end_ns"], f"{label} invalid process end")
    for field in ("gpu_uuid", "workload_sha256"):
        check(run[field] == plan[field], f"{label} mismatched {field}")
    expected = plan["candidate_sha256" if role == "c" else "base_sha256"]
    check(run["source_sha256"] == expected == run["loaded_sha256"],
          f"{label} source or loaded module mismatch")
    windows = run["windows"]
    check(isinstance(windows, list) and len(windows) == POLICY["windows"],
          f"{label} wrong window count")
    rates = []
    latency = {"ttft": [], "tpot": []}
    previous = start
    for idx, window in enumerate(windows):
        label = f"{role} window {idx}:"
        left = integer(window["start_ns"], f"{label} invalid start")
        right = integer(window["end_ns"], f"{label} invalid end")
        check(previous <= left < right <= end, f"{label} invalid time order")
        previous = right
        validate_ids(window["ids"], label)
        ttft = milliseconds(window["ttft_ms"], f"{label} TTFT")
        tpot = milliseconds(window["tpot_ms"], f"{label} TPOT")
        # First-to-last token service must fit both wall time and the
        # concurrency limit. Allow 1 ms per request for rounded reporting.
        span_ms = Fraction(right - left, 1_000_000)
        active = [a + (len(row) - 1) * b for a, b, row in zip(ttft, tpot, window["ids"])]
        check(max(active) <= span_ms + 1 and
              sum(active) <= POLICY["concurrency"] * span_ms + len(active),
              f"{label} inconsistent request or window duration")
        latency["ttft"].extend(ttft)
        latency["tpot"].extend(tpot)
        tokens = sum(len(row) for row in window["ids"])
        rates.append(Fraction(tokens * 1_000_000_000, right - left))

    if "holdout_ids" in run:
        validate_ids(run["holdout_ids"], f"{role} holdout:", holdout=True)
    stats = dict(spread=spread(rates), tps=mean(rates),
                 p95={key: p95(samples) for key, samples in latency.items()})
    summary = dict(
        pid=run["pid"], instance=run["instance"], loaded_sha256=expected,
        window_tps=[float(rate) for rate in rates],
        tps=float(stats["tps"]), spread=float(stats["spread"]),
        ttft_p95_ms=float(stats["p95"]["ttft"]),
        tpot_p95_ms=float(stats["p95"]["tpot"]),
        requests=len(latency["ttft"]), tokens=len(latency["ttft"]) * POLICY["output_tokens"],
        holdout_requests=len(run.get("holdout_ids", [])),
    )
    return stats, summary


def match_outputs(runs, result):
    controls = runs["b1"]["windows"]
    candidate = runs["c"]["windows"]
    rollback = runs["b2"]["windows"]
    mismatches = 0
    for idx, (before, trial, after) in enumerate(zip(controls, candidate, rollback)):
        check(before["ids"] == controls[0]["ids"] == after["ids"],
              f"baseline outputs not repeatable at window {idx}")
        mismatches += sum(a != b for a, b in zip(before["ids"], trial["ids"]))
    result["mismatched_requests"] = mismatches
    if mismatches:
        result["reasons"].append("greedy token IDs changed")
    if any("holdout_ids" in data for data in runs.values()):
        check(all("holdout_ids" in data for data in runs.values()), "incomplete holdout evidence")
        check(runs["b1"]["holdout_ids"] == runs["b2"]["holdout_ids"],
              "baseline holdout IDs changed")
        result["holdout_match"] = runs["c"]["holdout_ids"] == runs["b1"]["holdout_ids"]
        if not result["holdout_match"]:
            result["reasons"].append("holdout token IDs changed")


def decide(plan, runs, result):
    validate_plan(plan, result["judge_sha256"])
    metrics = {}
    for role in ROLES:
        metrics[role], result["runs"][role] = summarize(role, runs[role], plan)
    for field in ("pid", "instance"):
        check(len({run[field] for run in runs.values()}) == 3, f"reused {field}")
    check(runs["b1"]["end_ns"] <= runs["c"]["start_ns"] and
          runs["c"]["end_ns"] <= runs["b2"]["start_ns"], "runs overlap or out of order")
    match_outputs(runs, result)
    compare(metrics, result)
    for key, limit in ABSOLUTE_MS.items():
        result["latency"][key]["absolute_limit_ms"] = limit
        for role in ("b1", "b2"):
            check(metrics[role]["p95"][key] <= limit,
                  f"{role} baseline {key} P95 exceeds {limit} ms")
        if metrics["c"]["p95"][key] > limit:
            result["reasons"].append(f"candidate {key} P95 exceeds {limit} ms")
    result["status"] = "REJECT" if result["reasons"] else "PASS"


def evaluate(plan_path, b1_path, c_path, b2_path):
    result = dict(
        scope="qwen3-4b-vllm-stream-pilot", formal=False, acceptance_eligible=False,
        status="INVALID", reasons=[], runs={}, evidence_sha256={},
    )
    try:
        result["judge_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        plan, result["evidence_sha256"]["plan"] = load(Path(plan_path))
        runs = {}
        for role, path in zip(ROLES, (b1_path, c_path, b2_path)):
            runs[role], result["evidence_sha256"][role] = load(Path(path))
        decide(plan, runs, result)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        result["reasons"].append(f"{type(exc).__name__}: {exc}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", *ROLES):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = evaluate(args.plan, args.b1, args.c, args.b2)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return {"PASS": 0, "REJECT": 1, "INVALID": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
