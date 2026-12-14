"""A display-only, sealed v0 projection. No trainer payloads or judge verdicts."""

from .capture import utc
from .config import METRIC, integer, require

UNITS = {"loss": "1", "learning_rate": "1", METRIC: "token/s"}


def monitor_attempt(kind, start, end, samples, gpu_ids, total):
    require(kind in ("simulated", "replay"), "offline events cannot be live")
    base = {"run_id": start["run_id"], "attempt_id": start["attempt_id"]}
    envelope = {"schema_version": "v0", "data_kind": kind}
    events = []
    resume = start.get("resumed_from")
    if resume:
        resume = {key: resume[key] for key in ("attempt_id", "global_step")}

    def emit(event_kind, at, **fields):
        utc(at)
        events.append({**base, "seq": len(events) + 1, "timestamp_utc": at, "source": "trl",
                       "kind": event_kind, **fields})

    if resume:
        emit("resume", start["timestamp_utc"], resumed_from=resume, global_step=resume["global_step"])
    current = resume["global_step"] if resume else None
    for sample in samples:
        step = integer(sample["global_step"], "global_step", 1)
        current = step if current is None else max(step, current)
        for name, unit in UNITS.items():
            if name not in sample:
                continue
            value = sample[name]
            extra = {}
            if value is None:
                extra["missing_reason"] = sample.get("missing_reasons", {}).get(name) or "not_reported"
            if name == METRIC:
                extra.update(timing_scope="end_to_end", stat="step", window=sample["window"],
                             loss_completion_tokens=sample["loss_completion_tokens"],
                             wall_s=sample["wall_s"])
            emit("metric", sample["timestamp_utc"], metric=name, value=value, unit=unit,
                 phase=sample["phase"], global_step=step, **extra)
    original = end["status"]
    failed = original in ("failed_retryable", "failed_fatal")
    summary = {
        **base, "type": "training", "model": "Qwen3-4B", "modality": "text", "mode": "training",
        "status": "failed" if failed else original, "original_status": original,
        "retryable": original == "failed_retryable" if failed else None,
        "phase": samples[-1]["phase"] if samples else None, "gpu_ids": gpu_ids,
        "started_at": start["timestamp_utc"], "updated_at": end["timestamp_utc"],
        "finished_at": end["timestamp_utc"], "progress": {"current": current, "total": total,
                                                          "unit": "steps"},
        "freshness": "ended", "last_sample_at": samples[-1]["timestamp_utc"] if samples else None,
        "optimization_result": "unevaluated", "failure_reason": end.get("failure_reason"),
    }
    selected = {**summary, "resumed_from": resume, "last_seq": len(events)}
    return {
        "detail": {**envelope, "summary": summary, "attempts": [selected],
                   "selected_attempt_id": base["attempt_id"], "selected": selected,
                   "final_result": None},
        "page": {**envelope, "events": events, "first_available_seq": 1 if events else None,
                 "last_seq": len(events), "next_after_seq": len(events),
                 "has_more": False, "sealed": True},
    }


def project(result, capture):
    samples = []
    start = capture.start["timestamp_utc"]
    commits = {s["global_step"]: s["timestamp_utc"] for s in capture.saves}
    for step in capture.steps:
        # Keep loss at update time. Save-inclusive throughput is only known at commit.
        common = {"phase": "train", "global_step": step["global_step"],
                  "missing_reasons": step["missing_reasons"]}
        samples.append({**common, "timestamp_utc": step["timestamp_utc"],
                        "loss": step["loss"], "learning_rate": step["learning_rate"]})
        end = commits.get(step["global_step"], step["timestamp_utc"])
        samples.append({**common, "timestamp_utc": end, METRIC: step[METRIC],
                        "window": {"start": start, "end": end}, "wall_s": step["wall_s"],
                        "loss_completion_tokens": step["loss_completion_tokens"]})
        start = end
    for row in capture.evaluations:
        samples.append({"phase": "eval", "global_step": row["global_step"],
                        "timestamp_utc": row["timestamp_utc"], "loss": row.get("eval_loss"),
                        "missing_reasons": {"loss": row.get("missing_reason")}})
    samples.sort(key=lambda s: (utc(s["timestamp_utc"]), s["global_step"]))
    return monitor_attempt(result["data_kind"], capture.start, capture.end, samples,
                           result["provenance"]["gpu_uuids"], result["workload"]["steps"])


def simulated_r7():
    """Sparse monitor fixture only. Never feed sparse observations into B0."""
    def stamp(second):
        return f"2026-01-01T00:00:{second:02}Z"

    first = monitor_attempt(
        "simulated", {"run_id": "R7", "attempt_id": "A1", "timestamp_utc": stamp(0)},
        {"status": "failed_retryable", "timestamp_utc": stamp(2), "failure_reason": "interrupted"},
        [{"timestamp_utc": stamp(1), "global_step": 40, "loss": 0.8, "phase": "train"}],
        [], None,
    )
    second = monitor_attempt(
        "simulated", {"run_id": "R7", "attempt_id": "A2", "timestamp_utc": stamp(3),
                      "resumed_from": {"attempt_id": "A1", "global_step": 40}},
        {"status": "succeeded", "timestamp_utc": stamp(7)},
        [{"timestamp_utc": stamp(4), "global_step": 42, "loss": 0.62, "phase": "train"},
         {"timestamp_utc": stamp(5), "global_step": 42, "loss": 0.71, "phase": "eval"},
         {"timestamp_utc": stamp(6), "global_step": 43, "loss": None, "phase": "train",
          "missing_reasons": {"loss": "sample_gap"}}], [], None,
    )
    detail = second["detail"]
    detail["attempts"].insert(0, first["detail"]["selected"])
    return {"detail": detail, "pages": {"A1": first["page"], "A2": second["page"]}}
