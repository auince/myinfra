"""Bind private, independently collected review records to registered process evidence."""

from copy import deepcopy
import time

from agent_framework.schemas import canonical_digest


def verified(service, db):
    build = db.execute("SELECT * FROM build").fetchone()
    if (not build or not build["proof"] or service.reason("source_status")
            or build["snapshot"] != canonical_digest(service._snapshot())):
        return None
    return build


def inspect(service, db, evidence_id):
    """Re-read the private projection. Never reconstruct a trial from a public summary."""
    row = db.execute("SELECT rowid, * FROM evidence WHERE id=? AND active=1", (evidence_id,)).fetchone()
    if not row or service.reason(row["tool"]) or not service.adapters.inspector:
        return None
    public = service.journal.resolve_evidence(evidence_id)
    record = service.adapters.inspector.inspect(evidence_id)
    if not isinstance(record, dict):
        return None
    expected = {**service.journal.identity, **public["snapshot"], "evidence_id": evidence_id,
                "build_id": row["artifact"], "workload_id": row["workload"], "proof_id": row["proof"],
                "timing_id": row["timing"], "operation": public["operation"], "mode": row["mode"]}
    if (record.get("process_verified") is not True or record.get("registered") is not True
            or record.get("final") is not False or any(record.get(k) != v for k, v in expected.items())
            or canonical_digest({"request_id": record.get("request_id")}) != row["request_key"]):
        return None
    return row, public, deepcopy(record.get("experience"))


def passed(public):
    summary = public["summary"]
    flags = [summary[k] for k in ("passed", "correct") if k in summary]
    return bool(flags) and all(value is True for value in flags) and not summary.get("pending")


def current_pair(service, db, offer, args, records):
    """Check provenance only. The experience library determines the outcome."""
    build = verified(service, db)
    if (not build or len(records) != 2 or not all(records)
            or not db.execute("SELECT 1 FROM changed WHERE target_generation=? AND snapshot=?",
                              (offer["generation"], build["snapshot"])).fetchone()):
        return False
    (timing, _, trial), (normal, check, review) = records
    quick = db.execute("SELECT id FROM evidence WHERE active=1 AND mode='quick' "
                       "AND generation=? AND workload=?", (build["generation"], timing["workload"])).fetchone()
    first = quick and inspect(service, db, quick[0])
    if (not first or not passed(first[1]) or not passed(check)
            or not first[0]["rowid"] < timing["rowid"] < normal["rowid"]
            or timing["tool"] != "bench_run" or normal["tool"] != "check_run"
            or normal["mode"] != "normal" or normal["timing"] != timing["id"]
            or normal["workload"] != timing["workload"]
            or any(row["generation"] != build["generation"] for row in (timing, normal))):
        return False
    now = time.time()
    for row, record, kind in ((timing, trial, "trial"), (normal, review, "review")):
        if (not isinstance(record, dict) or record.get("kind") != kind
                or record.get("evidence_id") != row["id"] or record.get("authorized") is not True
                or record.get("simulated") is not False
                or any(record.get(k) != v for k, v in service.journal.identity.items())
                or not offer["viewed"] <= record.get("observed_at", 0) <= now < record.get("expires_at", 0)):
            return False
    cfg = service.config["experience"]
    reuse = {"skill_id": args["skill_id"], "version": args["version"], "candidate_id": offer["candidate_id"]}
    expected = {"revision_id": build["revision"], "build_id": build["artifact"], "reuse": reuse,
                "profile_sha256": offer["profile_sha256"], "edit_sha256": offer["edit_sha256"],
                "workload_sha256": cfg["current"]["workload_sha256"]}
    measured = {k: expected[k] for k in ("revision_id", "build_id", "workload_sha256")}
    return (all(trial.get(k) == v for k, v in expected.items()) and trial.get("attempted") is True
            and trial.get("share_code") is False and review.get("mode") == "normal"
            and review.get("timing_id") == timing["id"]
            and review.get("retested_sha256") == canonical_digest(measured)
            and build["revision"] != cfg["current"]["revision_id"]
            and build["artifact"] != cfg["current"]["build_id"]
            and review["observed_at"] >= trial["observed_at"]
            and review.get("trial_sha256") == canonical_digest(trial)
            and review.get("independent") is True)
