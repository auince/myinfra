"""Validate a sealed attempt log and compute raw quantities for B0 and timing."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from statistics import mean

from agent_framework.schemas import (
    canonical_digest, validate_finite_number, validate_sha256,
)

from .config import METRIC, PEAKS, integer, label, require


@dataclass
class Capture:
    start: dict
    end: dict
    steps: list[dict]
    evaluations: list[dict]
    saves: list[dict]
    training: dict
    memory: dict
    incomplete: list[str]
    consumed: dict[str, int]


def utc(value):
    require(label(value, "timestamp_utc").endswith("Z") and "T" in value, "expected UTC with Z")
    return datetime.fromisoformat(value)


def _positions(items, dp_size, consumed, step, version):
    """One complete mask vector per completion per replica, no aggregate counters."""
    if items is None:
        return None, None, None
    require(isinstance(items, list) and items, "expected completion records")
    seen, replicas, ranks = {}, set(), set()
    lags = Counter()
    count = 0
    for item in items:
        cid = label(item["completion_id"], "completion_id")
        dp, tp, pp = (integer(item[k], k) for k in ("dp_rank", "tp_rank", "pp_rank"))
        require(dp < dp_size, "unexpected DP rank")
        ranks.add(dp)
        replica = cid, dp, tp, pp
        require(replica not in replicas, "duplicate completion on same replica")
        replicas.add(replica)
        masks = []
        for key in ("completion_mask", "attention_mask", "loss_mask"):
            mask = item[key]
            require(isinstance(mask, list) and mask and all(
                type(bit) is int and bit in (0, 1) for bit in mask
            ), f"invalid {key}")
            masks.append(mask)
        require(len(set(map(len, masks))) == 1, "misaligned masks")
        sampled = item.get("rollout_version")
        if sampled is not None:
            integer(sampled, "rollout_version")
        identity = dp, masks, sampled
        if cid in seen:
            require(seen[cid] == identity, "conflicting TP/PP copy or duplicate DP ownership")
            continue
        require(cid not in consumed, "reconsumed completion after update or resume")
        seen[cid] = identity
        consumed[cid] = step
        count += sum(all(bits) for bits in zip(*masks))
        if sampled is not None and version is not None:
            require(sampled <= version, "future rollout_version")
            lags[str(version - sampled)] += 1
    require(len(ranks) == dp_size, "missing DP contributions")
    return count, len(seen), dict(lags) if lags.total() == len(seen) else None


def _memory(raw, devices):
    require(isinstance(raw, dict) and raw.keys() <= set(devices), "unexpected memory GPU")
    result = {}
    for uuid in devices:
        peaks = raw.get(uuid, {})
        require(isinstance(peaks, dict) and peaks.keys() <= set(PEAKS), "unexpected memory peak")
        result[uuid] = {}
        for name in PEAKS:
            value = peaks.get(name)
            if value is not None:
                require(validate_finite_number(value, field=name) >= 0, f"negative {name}")
            result[uuid][name] = value
    return result


def _resume(start, parent):
    resume = start.get("resumed_from")
    if resume is None:
        require(parent is None, "unexpected parent")
        return 0, {}, None
    require(parent is not None and parent.end["status"] in ("failed_retryable", "cancelled"),
            "missing or ineligible resume source")
    require(parent.start["attempt_id"] == resume["attempt_id"] != start["attempt_id"]
            and parent.start["run_id"] == start["run_id"]
            and parent.start["binding_sha256"] == start["binding_sha256"],
            "resume identity mismatch")
    boundary = integer(resume["global_step"], "resume step", 1)
    save = next((s for s in parent.saves if s["global_step"] == boundary), None)
    require(save is not None and resume["checkpoint_sha256"] == save["checkpoint_sha256"],
            "resume requires matching committed checkpoint")
    require(utc(parent.end["timestamp_utc"]) <= utc(start["timestamp_utc"]), "overlapping attempts")
    require(all(s["loss_completion_tokens"] is not None for s in parent.steps
                if s["global_step"] <= boundary), "unknown ownership before resume")
    consumed = {cid: n for cid, n in parent.consumed.items() if n <= boundary}
    return boundary, consumed, save.get("policy_version")


def _step(row, dp, devices, consumed, n, version, now):
    count, accepted, lag = _positions(row.get("completions"), dp, consumed, n, version)
    drops = row.get("drop_counts_by_reason")
    if drops is not None:
        require(isinstance(drops, dict), "expected drop_counts_by_reason object")
        for reason, value in drops.items():
            integer(value, label(reason, "drop reason"))
    raw_memory = row.get("memory_by_gpu_mib")
    memory = _memory({} if raw_memory is None else raw_memory, devices)
    reasons = row.get("missing_reasons", {})
    require(isinstance(reasons, dict), "expected missing_reasons object")
    step = {k: row.get(k) for k in ("global_step", "timestamp_utc", "loss", "learning_rate",
                                   "policy_version", "drop_counts_by_reason")}
    step.update(loss_completion_tokens=count, accepted_completions=accepted,
                policy_lag_histogram=lag, memory_by_gpu_mib=memory,
                end_ns=now, missing_reasons={})
    for key, value in step.items():
        if value is None:
            step["missing_reasons"][key] = label(reasons.get(key, "not_reported"), key)
    for gpu, peaks in memory.items():
        for key, value in peaks.items():
            if value is None:
                step["missing_reasons"][f"memory_by_gpu_mib.{gpu}.{key}"] = "not_reported"
    return step


def analyze(plan, records, parent=None):
    """Parse one attempt. Monotonic offsets are local to this attempt only."""
    rows = list(records)
    for row in rows:
        canonical_digest(row)
    require(len(rows) >= 2 and rows[0]["kind"] == "start" and rows[-1]["kind"] == "end",
            "expected one sealed attempt")
    start, end = rows[0], rows[-1]
    require(start["binding_sha256"] == canonical_digest(plan), "wrong arm or changed frozen inputs")
    label(start["run_id"], "run_id")
    label(start["attempt_id"], "attempt_id")
    require(end["status"] in ("succeeded", "failed_retryable", "failed_fatal", "cancelled",
                              "invalid", "blocked"), "unknown terminal status")
    if end["status"] != "succeeded":
        label(end.get("failure_reason"), "failure_reason")
    spec = plan["spec"]
    dp = spec["task_profile"]["inputs"]["params"]["trainer_dp_size"]
    devices = plan["gpu_uuids"]
    boundary, consumed, previous_version = _resume(start, parent)
    steps, evaluations, saves = [], [], []
    last_ns, last_utc = -1, utc(start["timestamp_utc"])
    number = boundary
    for row in rows:
        now = integer(row["monotonic_ns"], "monotonic_ns")
        timestamp = utc(row["timestamp_utc"])
        require(now >= last_ns and timestamp >= last_utc, "clock regression")
        require(all(row.get(k, start[k]) == start[k] for k in ("run_id", "attempt_id")),
                "mixed attempt log")
        for key in ("loss", "eval_loss", "learning_rate"):
            if row.get(key) is not None:
                value = validate_finite_number(row[key], field=key)
                require(key != "learning_rate" or value >= 0, "negative learning_rate")
        if row is start or row is end:
            last_ns, last_utc = now, timestamp
            continue
        n = integer(row["global_step"], "global_step", 1)
        kind = row["kind"]
        if kind == "step":
            require(n == number + 1 and n <= spec["steps"], "skipped, repeated or extra update")
            require(now > last_ns, "nonpositive update interval")
            number = n
            version = row.get("policy_version")
            if version is not None:
                integer(version, "policy_version")
                require(previous_version is None or version >= previous_version, "policy rollback")
                previous_version = version
            step = _step(row, dp, devices, consumed, n, version, now)
            steps.append(step)
        elif kind == "eval":
            require(n == number and steps, "evaluation outside update")
            evaluations.append(row)
        elif kind == "save":
            require(n == number and steps and (not saves or n > saves[-1]["global_step"]),
                    "save outside update or duplicate save")
            require(steps[-1]["end_ns"] <= integer(row["start_ns"], "save.start_ns") <= now,
                    "save outside measured interval")
            validate_sha256(row["checkpoint_sha256"], field="checkpoint_sha256")
            if row.get("policy_version") is not None:
                version = integer(row["policy_version"], "saved policy_version")
                require(previous_version is None or version >= previous_version, "saved version rollback")
                previous_version = version
            steps[-1]["end_ns"] = now
            saves.append(row)
        else:
            raise ValueError(f"unexpected capture kind {kind}")
        last_ns, last_utc = now, timestamp

    training, memory, issues = _summary(spec, devices, steps, saves, boundary, number, start)
    return Capture(start, end, steps, evaluations, saves, training, memory, issues, consumed)


def _summary(spec, devices, steps, saves, boundary, number, start):
    issues = []
    if boundary:
        issues.append("continuation_only")
    if number != spec["steps"]:
        issues.append("incomplete_updates")
    expected = {n for n in range(boundary + 1, number + 1) if n % spec["save_steps"] == 0}
    if number == spec["steps"]:
        expected.add(number)
    committed = {s["global_step"] for s in saves}
    if expected != committed:
        issues.append("save_schedule_mismatch")
    start_ns = start["monotonic_ns"]
    for step in steps:
        seconds = (step["end_ns"] - start_ns) / 1e9
        count = step["loss_completion_tokens"]
        step.update(start_ns=start_ns, wall_s=seconds)
        if step["global_step"] in expected - committed:
            step[METRIC] = None
            step["missing_reasons"][METRIC] = "missing_committed_save"
        elif count is None:
            step[METRIC] = None
            step["missing_reasons"][METRIC] = "missing_loss_masks"
        else:
            step[METRIC] = count / seconds
        start_ns = step["end_ns"]
    saved = saves and saves[-1]["global_step"] == number == spec["steps"]
    wall = (start_ns - start["monotonic_ns"]) / 1e9 if saved else None
    tokens = None
    if steps and all(s["loss_completion_tokens"] is not None for s in steps):
        tokens = sum(s["loss_completion_tokens"] for s in steps)
    if tokens is None:
        issues.append("missing_loss_masks")
    elif not boundary and number == spec["steps"] and tokens != spec["train_token_budget"]:
        issues.append("token_budget_mismatch")

    def combined(key):
        if not steps or any(s[key] is None for s in steps):
            return None
        total = Counter()
        for step in steps:
            total.update(step[key])
        return dict(total)

    drops = combined("drop_counts_by_reason")
    offered = None
    if drops is not None and tokens is not None:
        offered = sum(s["accepted_completions"] for s in steps) + sum(drops.values())
    memory = _memory({}, devices)
    for uuid in devices:
        for key in PEAKS:
            samples = [s["memory_by_gpu_mib"][uuid][key] for s in steps]
            if samples and None not in samples:
                memory[uuid][key] = max(samples)
    training = {
        "loss_completion_tokens": tokens, "wall_s": wall,
        METRIC: tokens / wall if wall and tokens is not None and not issues else None,
        "step_mean_s": mean(s["wall_s"] for s in steps) if steps else None,
        "policy_lag_histogram": combined("policy_lag_histogram"),
        "drop_counts_by_reason": drops, "offered_completions": offered,
        "stale_drop_fraction": drops.get("stale", 0) / offered if offered else None,
        "completed_updates": len(steps),
    }
    return training, memory, issues
