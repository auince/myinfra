"""Verify the separate path transcript after acceptance, without running a workload."""

from agent_framework.schemas import canonical_digest

from .evidence import decode, fields, identifier, require, Refusal


def _training(archive, processes, events):
    save, resume = events
    fields(save, "process step checkpoint_sha256 state_sha256")
    fields(resume, "process from_step next_step checkpoint_sha256 state_sha256 continuity")
    processes.verify(save["process"], "save")
    processes.verify(resume["process"], "restore")
    archive.blob(save["checkpoint_sha256"])
    state = fields(decode(archive.blob(save["state_sha256"])),
                   "weights optimizer scheduler rng cursor groups policy_version")
    for key in state.values():
        archive.blob(key)
    require(save["checkpoint_sha256"] == resume["checkpoint_sha256"]
            and save["state_sha256"] == resume["state_sha256"]
            and save["checkpoint_sha256"] != save["state_sha256"], "restore_binding")
    require(all(type(n) is int for n in (save["step"], resume["from_step"], resume["next_step"]))
            and save["step"] == resume["from_step"] == 2 and resume["next_step"] == 3
            and resume["continuity"] is True, "resume_steps")


def _inference(processes, events):
    event, = events
    fields(event, "process requests cache drained released")
    process = event["process"]
    processes.verify(process, "serve")
    requests = event["requests"]
    require(type(requests) is list and len(requests) >= 2, "concurrency_missing", "blocked")
    seen = set()
    latest_end = 0
    overlap = False
    for request in requests:
        fields(request, "request_id start_ns end_ns completed")
        key = identifier(request["request_id"])
        first, last = request["start_ns"], request["end_ns"]
        require(key not in seen and request["completed"] is True and type(first) is type(last) is int
                and process["start_ns"] <= first < last <= process["end_ns"], "request_trace")
        seen.add(key)
    for request in sorted(requests, key=lambda row: row["start_ns"]):
        overlap |= request["start_ns"] < latest_end
        latest_end = max(latest_end, request["end_ns"])
    require(overlap, "no_concurrency")
    before, invalidate, after = event["cache"]
    for row in event["cache"]:
        fields(row, "event key generation at_ns")
        identifier(row["key"])
        identifier(row["generation"])
        require(type(row["at_ns"]) is int, "cache_time")
    require([r["event"] for r in event["cache"]] == ["hit", "invalidate", "miss"]
            and before["key"] == invalidate["key"] == after["key"]
            and before["generation"] == invalidate["generation"] != after["generation"]
            and process["start_ns"] <= before["at_ns"] < invalidate["at_ns"]
            < after["at_ns"] <= process["end_ns"], "cache_invalidation")
    require(event["drained"] is True and event["released"] is True, "shutdown")


def real_path(archive, rules, processes):
    """Only a bound, explicit path failure is eligible for one same-session repair."""
    report = fields(archive.record("real_path", "real_path"),
                    "check_sha256 kind status events processes_sha256")
    kind = rules["workload"]["kind"]
    require(report["check_sha256"] == archive.pins["check"] and report["kind"] == kind
            and report["processes_sha256"] == archive.pins["path_processes"], "path_binding")
    events = report["events"]
    require(type(events) is list and events, "missing_real_path", "blocked")
    observed = archive.record("path_processes", "inspector")
    require(observed == dict(events_sha256=canonical_digest({"events": events})), "path_inspection")
    if report["status"] == "failed":
        phases = ("save", "restore") if kind == "training" else ("serve",)
        require(len(events) <= len(phases), "failed_path_order")
        for i, event in enumerate(events):
            processes.verify(event["process"], phases[i], failed=i == len(events) - 1)
        raise Refusal("path_failed", "ERROR")
    require(report["status"] == "succeeded", "path_pending", "blocked")
    if kind == "training":
        _training(archive, processes, events)
    else:
        _inference(processes, events)
