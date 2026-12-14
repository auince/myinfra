"""Pure reductions of raw request and cache records, with no SLO or gate decisions."""

from collections import Counter
from math import ceil


def _cache(samples):
    def delta(key):
        if not samples or samples[0]["phase"] != "before" or samples[-1]["phase"] != "after":
            return None
        values = [s.get(key) for s in samples]
        if None in values or any(b < a for a, b in zip(values, values[1:])):
            return None
        return values[-1] - values[0]

    kv = [s["kv"] for s in samples if s["phase"] == "during" and s.get("kv") is not None]
    hits, queries = delta("hits"), delta("queries")
    return {
        "kv_cache_peak_util": max(kv, default=None),
        "prefix_cache_hit_rate": hits / queries if queries and hits is not None and hits <= queries else None,
        "preemption_count": delta("preemptions"),
    }


def summarize(raw):
    rows = raw["requests"]
    good = [r for r in rows if r["status"] == "successful"]
    counts = Counter(r["status"] for r in rows)
    wall = (raw["end_ns"] - raw["start_ns"]) / 1e9 if raw["end_ns"] is not None else None
    failures = counts["failed"] + counts["timed_out"]
    output = sum(r["completion_tokens"] for r in good)
    metrics = {
        "window_s": wall, "offered_requests": len(rows), "successful_requests": len(good),
        "failed_requests": counts["failed"], "timed_out_requests": counts["timed_out"],
        "cancelled_requests": sum(r["reason"] == "cancelled" for r in rows),
        "zero_token_requests": sum(r["reason"] == "zero_tokens" for r in rows),
        "empty_stream_requests": sum(r["reason"] == "empty_stream" for r in rows),
        "unknown_token_requests": sum(r["completion_tokens"] is None for r in rows),
        "error_rate": failures / len(rows) if rows else None,
        "output_tokens": output, "output_tok_s": output / wall if good and wall else None,
        "slo_passed": None, "logprob_cos_sim_min": None, "logprob_max_abs_diff": None,
        **_cache(raw["cache_samples"]),
    }
    ttft, tpot, itl = [], [], []
    for row in good:
        # Multi-ID deltas do not expose individual arrival times. No interpolation.
        if any(e["count"] != 1 for e in row["events"]):
            continue
        times = [e["at_ns"] for e in row["events"]]
        ttft.append(times[0] - row["arrival_ns"])
        if len(times) >= 2:
            tpot.append((times[-1] - times[0]) / (len(times) - 1))
            itl.extend(b - a for a, b in zip(times, times[1:]))
    metrics["coalesced_requests"] = len(good) - len(ttft)
    for metric, samples in (("ttft", ttft), ("tpot", tpot), ("itl", itl)):
        samples.sort()
        metrics[metric + "_samples"] = len(samples)
        for p in (50, 95, 99):
            value = samples[ceil(len(samples) * p / 100) - 1] / 1e6 if samples else None
            metrics[f"{metric}_p{p}_ms"] = value
    return metrics


def timing_input(raw, metrics):
    """The #16 integration point. The shared harness owns conservation and timing gates."""
    counts = ("offered_requests", "successful_requests", "failed_requests",
              "timed_out_requests", "zero_token_requests")
    return {
        "run_id": raw["run_id"], "workload_sha256": raw["workload_sha256"],
        "mode": raw["mode"], "clock": raw["clock"], "problem": raw["problem"],
        "start_ns": raw["start_ns"], "end_ns": raw["end_ns"],
        "output_tokens": metrics["output_tokens"],
        "counts": {name: metrics[name] for name in counts},
    }


def compare_outputs(windows, trace):
    """Compare independent greedy outputs by frozen request, excluding all timing data."""
    result = {"greedy_exact_match_rate": None, "different_ordinals": [], "complete": False}
    if (len(windows) != 2 or windows[0]["run_id"] == windows[1]["run_id"] or
            windows[0].get("source_binding") != windows[1].get("source_binding") or
            windows[0]["workload_sha256"] != windows[1]["workload_sha256"]):
        return result
    for window in windows:
        if window["problem"] or len(window["requests"]) != len(trace):
            return result
        for expected, row in zip(trace, window["requests"]):
            if (row["ordinal"] != expected["ordinal"] or
                    row["request_sha256"] != expected["request_sha256"] or
                    row["status"] != "successful" or not row["output_sha256"]):
                return result
    different = [a["ordinal"] for a, b in zip(windows[0]["requests"], windows[1]["requests"])
                 if a["output_sha256"] != b["output_sha256"]]
    return {"greedy_exact_match_rate": (len(trace) - len(different)) / len(trace),
            "different_ordinals": different, "complete": True}
