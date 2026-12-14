"""Private integration points. No evaluator, workloads or plug-ins in the CLI."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

from agent_framework.schemas.contracts import canonical_digest

from .receipts import failure, project
from .registry import TOOLS


class Backend(Protocol):
    def call(self, tool_name: str, arguments: dict) -> dict: ...


class Inspector(Protocol):
    """Independent trusted reader of job isolation, process and judge records."""

    def authorize(self, expected: dict) -> bool: ...
    def inspect(self, evidence_id: str) -> dict | None: ...


@dataclass(frozen=True)
class Adapters:
    measurement: Backend | None = None
    judge: Backend | None = None
    inspector: Inspector | None = None
    skills: Backend | None = None
    kernel: Backend | None = None


def latest(db, workload, tool, build, *, timing=None):
    row = db.execute(
        """SELECT id FROM evidence WHERE active=1 AND workload=? AND tool=? AND revision=?
           AND artifact=? AND proof=? AND generation=? AND timing IS ? AND mode IS ?
           ORDER BY rowid DESC LIMIT 1""",
        (workload, tool, build["revision"], build["artifact"], build["proof"], build["generation"],
         timing, "normal" if timing else None),
    ).fetchone()
    return row[0] if row else None


def _attested(record, evidence_id, expected):
    return (isinstance(record, dict) and record.get("evidence_id") == evidence_id
            and record.get("process_verified") is True and record.get("registered") is True
            and record.get("final") is False
            and all(k in record and record[k] == v for k, v in expected.items()))


def live_profile(db, inspector, identity, snapshot, build, evidence_id):
    """Recheck an existing registration without executing or authorizing a new job."""
    row = db.execute(
        """SELECT e.request_key, e.workload, p.baseline FROM evidence e
           JOIN profile_links p ON p.request_key=e.request_key AND p.evidence_id=e.id
           WHERE e.id=? AND e.tool='profile_run' AND e.active=1
           AND e.revision=? AND e.artifact=? AND e.proof=? AND e.generation=?""",
        (evidence_id, build["revision"], build["artifact"], build["proof"], build["generation"]),
    ).fetchone()
    if not row:
        return False
    record = inspector.inspect(evidence_id)
    expected = {**identity, **snapshot, "build_id": build["artifact"], "proof_id": build["proof"],
                "workload_id": row["workload"], "operation": TOOLS["profile_run"].operation,
                "baseline_id": row["baseline"], "timing_id": None, "final": False}
    return (_attested(record, evidence_id, expected)
            and canonical_digest({"request_id": record.get("request_id")}) == row["request_key"])


def measure(db, adapters, identity, snapshot, build, name, args, repos, cancelled):
    workload = args["workload_id"]
    reference = db.execute("SELECT original FROM reference WHERE workload=?", (workload,)).fetchone()
    if not reference and any(repo["commit"] != repos[repo["repo_id"]]["commit"]
                             for repo in snapshot["repos"]):
        return failure("invalid_evidence")
    timing = None
    if args.get("mode") == "normal":
        timing = latest(db, workload, "bench_run", build)
        if not timing:
            return failure("invalid_evidence")

    # A failed remeasurement must not leave the previous successful timing
    # or normal check eligible as the latest outcome. Keep the audit evidence.
    if name in ("bench_run", "check_run"):
        with db:
            db.execute("UPDATE evidence SET active=0 WHERE generation=? AND workload=? "
                       "AND tool=? AND mode IS ?", (build["generation"], workload, name, args.get("mode")))
    expected = {**identity, **args, **snapshot, "proof_id": build["proof"],
                "operation": TOOLS[name].operation, "final": False,
                "baseline_id": reference[0] if reference else None, "timing_id": timing}
    if adapters.inspector.authorize(deepcopy(expected)) is not True:
        return failure("unavailable", "Trusted workload isolation or acceptance is missing.")
    if cancelled():
        return failure("cancelled")
    result = project(name, args, adapters.measurement.call(name, args.copy()), repos)
    if not result["ok"]:
        return result
    evidence_id = result["data"]["evidence_id"]
    if db.execute("SELECT 1 FROM evidence WHERE id=?", (evidence_id,)).fetchone():
        return failure("invalid_evidence")
    # Only a trusted reader can attest an actual job's loaded files and process
    # tree. env_verify, client parameters and tool output cannot supply this.
    record = adapters.inspector.inspect(evidence_id)
    if not _attested(record, evidence_id, expected):
        return failure("invalid_evidence")
    result["data"].update(snapshot=snapshot, revision_id=args["revision_id"], proof_id=build["proof"],
                          build_id=args["build_id"], workload_id=workload,
                          operation=expected["operation"], timing_id=timing)
    if "mode" in args:
        result["data"]["mode"] = args["mode"]
    return result


def compare(db, judge, args, build):
    base, candidate = args["baseline_id"], args["candidate_id"]
    ref = db.execute("SELECT * FROM reference WHERE original=?", (base,)).fetchone()
    if not ref or base == candidate or latest(db, ref["workload"], "bench_run", build) != candidate:
        return failure("invalid_evidence")
    check = latest(db, ref["workload"], "check_run", build, timing=candidate)
    if not check:
        return failure("invalid_evidence")
    # The independent judge must confirm the exact inputs and the prior best
    # considered by its decision. A keep is never a final acceptance.
    raw = judge.call("compare_runs", args.copy())
    result = project("compare_runs", args, raw, {})
    if result["ok"]:
        expected = {"baseline_id": base, "candidate_id": candidate,
                    "check_id": check, "previous_best_id": ref["best"]}
        if any(k not in raw["data"] or raw["data"][k] != v for k, v in expected.items()):
            return failure("invalid_evidence")
        result["data"].update(expected)
    return result
