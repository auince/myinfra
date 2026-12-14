"""Read-only projection of shared Service.task_status and Inspector.inspect records."""

import re

from agent_framework.schemas import canonical_digest, validate_workload_spec

from .evidence import fields, identifier, require, verifier_sha256


def candidate_request(request):
    fields(request, "request_id tree config latest_check_ref")
    for value in request.values():
        identifier(value)
    return request


def expected_candidate(scope):
    return dict(request_id=scope["request_id"], tree=scope["candidate"]["revision_id"],
                config=scope["candidate"]["config_sha256"], latest_check_ref=scope["latest_check_ref"])


def _version(archive, version):
    fields(version, "revision_id repos build_id proof_id generation timing_id "
                    "source_sha256 build_sha256 config_sha256")
    for name in ("revision_id", "build_id", "proof_id", "generation", "timing_id"):
        identifier(version[name])
    repos = version["repos"]
    require(type(repos) is list and repos, "repos")
    ids = []
    for item in repos:
        fields(item, "repo_id commit tree")
        ids.append(identifier(item["repo_id"]))
        for key in ("commit", "tree"):
            require(re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", item[key]), "git_object")
    require(ids == sorted(set(ids)), "repos")
    for name in ("source_sha256", "build_sha256", "config_sha256"):
        archive.blob(version[name])


def validate_handoff(archive, request, rules):
    scope = fields(archive.scope, "task_id run_id attempt_id session_id request_id "
                   "judge_sha256 original best candidate latest_check_ref producers")
    for name in ("task_id", "run_id", "attempt_id", "session_id", "request_id", "latest_check_ref"):
        identifier(scope[name])
    producers = fields(scope["producers"], "controller inspector timing numerics auditor owner judge real_path")
    actors = {identifier(v) for v in producers.values()}
    require(len(actors) == len(producers) and scope["session_id"] not in actors, "independence")
    fields(rules, "workload data_sha256 plan min_speedup verifier_sha256")
    require(rules["verifier_sha256"] == verifier_sha256(), "unfrozen_verifier", "blocked")
    spec = validate_workload_spec(rules["workload"])
    archive.blob(rules["data_sha256"])
    plan = rules["plan"]
    metric = spec["primary_metric"]
    if isinstance(metric, dict):
        require(plan["higher_is_better"] is metric["higher_is_better"], "metric_direction")
    require(plan["kind"] == spec["kind"] and plan["workload_sha256"] == canonical_digest(spec)
            and type(plan["per_rank_batch"]) is int and plan["per_rank_batch"] == spec["per_rank_batch"]
            and len(plan["gpu_uuids"]) == spec["target_world_size"], "workload")
    original, best, candidate = (scope[key] for key in ("original", "best", "candidate"))
    for version in (original, best, candidate):
        _version(archive, version)
    require(candidate["timing_id"] != original["timing_id"], "candidate_is_baseline")
    require(request == expected_candidate(scope), "wrong_candidate")

    identity = {k: scope[k] for k in ("task_id", "run_id", "attempt_id")}
    workload = spec["workload_id"]
    status = archive.record("task_status", "controller")
    progress = status["progress"]
    refs = progress["references"][workload]
    require(all(status[k] == v for k, v in identity.items())
            and status["revision_id"] == candidate["revision_id"] and status["repos"] == candidate["repos"]
            and progress["verified"] is True and progress["build_id"] == candidate["build_id"]
            and type(progress["unresolved"]) is int and progress["unresolved"] == 0
            and refs["baseline_id"] == original["timing_id"]
            and (refs["best_id"] == best["timing_id"] or (refs["best_id"] is None and best == original)),
            "stale_handoff")
    # The public service omits active generation and failed-remeasurement state.
    # An independent snapshot from the controller must supply both latest IDs.
    latest = archive.record("latest", "controller")
    require(latest == dict(generation=candidate["generation"], timing_id=candidate["timing_id"],
                           check_id=scope["latest_check_ref"]), "stale_measurement", "blocked")

    def inspect(name, version, eid, operation):
        row = archive.record(name, "inspector")
        expected = {**identity, **{k: version[k] for k in ("repos", "build_id", "revision_id", "proof_id")},
                    "workload_id": workload, "operation": operation, "evidence_id": eid,
                    "timing_id": candidate["timing_id"] if operation == "check" else None,
                    "baseline_id": None if version == original else original["timing_id"]}
        require(row["registered"] is True and row["process_verified"] is True and row["final"] is False
                and all(row[k] == value for k, value in expected.items())
                and row.get("mode") == ("normal" if operation == "check" else None), "development_evidence")
        identifier(row["request_id"])

    seen = {}
    for name, version in (("original", original), ("best", best), ("candidate", candidate)):
        eid = version["timing_id"]
        require(seen.setdefault(eid, version) == version, "conflicting_version")
        inspect(name, version, eid, "time")
    require(scope["latest_check_ref"] not in seen, "reused_check")
    inspect("normal", candidate, scope["latest_check_ref"], "check")
