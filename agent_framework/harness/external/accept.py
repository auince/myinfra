"""External acceptance of one sealed round. No numerical or timing algorithms here."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from agent_framework.schemas import canonical_digest, validate_finite_number

from .evidence import decode, fields, final_marker, read, require, Refusal


ROLES = ("baseline", "candidate", "rebaseline")


def replay(plan, observations, root):
    """Re-run #16 on archived data. Child PIDs only prove separation during replay."""
    try:
        from agent_framework.bench.timing import run_bcb
    except ImportError as exc:
        raise Refusal("timing_unavailable", "blocked") from exc
    child = [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("replay.py").resolve())]
    with TemporaryDirectory(dir=root) as tmp:
        for role, observed in zip(ROLES, observations, strict=True):
            Path(tmp, role).write_text(json.dumps(observed, allow_nan=False))
        return run_bcb(plan, [*child, "baseline"], [*child, "candidate"], cwd=tmp, timeout_s=10)


class Processes:
    """Compare independent load observations to pinned inputs and ordered job lifetimes."""

    def __init__(self, scope, rules):
        self.scope = scope
        self.rules = rules
        self.end = 0
        self.pids = []

    def verify(self, event, phase, version="candidate", *, failed=False):
        fields(event, "phase pid start_ns end_ns exit_code loaded data_sha256 workload_sha256 "
                      "judge_sha256 gpu_uuids")
        require(event["phase"] == phase and event["loaded"] == self.scope[version]
                and event["data_sha256"] == self.rules["data_sha256"]
                and event["workload_sha256"] == self.rules["plan"]["workload_sha256"]
                and event["gpu_uuids"] == self.rules["plan"]["gpu_uuids"]
                and event["judge_sha256"] == self.scope["judge_sha256"], "loaded_identity")
        pid, start, end = event["pid"], event["start_ns"], event["end_ns"]
        require(all(type(v) is int for v in (pid, start, end, event["exit_code"]))
                and pid > 0 and pid not in self.pids and self.end <= start < end, "process_order")
        require(failed or event["exit_code"] == 0, "process_failed", "ERROR")
        self.end = end
        self.pids.append(pid)


def _measure(archive, rules, processes):
    rows = archive.record("measurements", "inspector")
    require(type(rows) is list and len(rows) == 3, "missing_stage", "blocked")
    for role, item in zip(ROLES, rows, strict=True):
        fields(item, "process observation")
        processes.verify(item["process"], role, "candidate" if role == "candidate" else "original")
        require(type(item["observation"]) is dict and item["observation"], "empty_measurement")
    saved = fields(archive.record("timing", "timing"),
                   "measurements_sha256 mode pids verdict speedup")
    require(saved["mode"] == "bcb" and saved["pids"] == processes.pids
            and all(type(pid) is int for pid in saved["pids"])
            and saved["measurements_sha256"] == archive.pins["measurements"], "timing_binding")
    with final_marker(archive.root, archive.binding):
        calculated = replay(rules["plan"], [row["observation"] for row in rows], archive.root)
    archive.recheck()
    verdict = calculated["verdict"]
    if verdict in ("ERROR", "INVALID", "blocked"):
        raise Refusal("timing_replay", verdict)
    require(calculated["mode"] == "bcb" and list(calculated["runs"]) == list(ROLES)
            and len({r["pid"] for r in calculated["runs"].values()}) == 3
            and saved["verdict"] == verdict and saved["speedup"] == calculated["speedup"],
            "timing_mismatch")
    require(verdict != "no_benefit", "timing_gate", "no_benefit")
    require(verdict == "benefit", "timing_unknown", "blocked")
    speedup = validate_finite_number(saved["speedup"])
    minimum = validate_finite_number(rules["min_speedup"])
    require(minimum > 0, "missing_target", "blocked")
    require(speedup >= minimum, "below_target", "no_benefit")
    return speedup


def _compare(calibration, candidate):
    try:
        from agent_framework.numerics import compare
    except ImportError as exc:
        raise Refusal("numerics_unavailable", "blocked") from exc
    return compare(calibration, candidate)


def _grade(archive, kind):
    report = fields(archive.record("grade", "numerics"),
                    "timing_sha256 gate2 gate3 tier_measured target_kernel exact_metadata "
                    "rounding_reference report_sha256")
    require(report["timing_sha256"] == archive.pins["timing"], "numerics_binding")
    candidate = archive.record("numerical_sample", "inspector")
    require(candidate["run_id"] == archive.scope["run_id"] and candidate["kind"] == kind,
            "numeric_run")
    frozen = decode(read(archive.root / "ws" / "numerics" / "calibration.json"))
    expected = decode(archive.blob(report["report_sha256"]))
    observed = _compare(frozen, candidate)
    require(canonical_digest(observed) == canonical_digest(expected), "numerics_mismatch")
    if observed.get("status") == "ERROR":
        raise Refusal("numerical_error", "ERROR")
    if observed.get("verdict") == "different":
        raise Refusal("numerical_difference", "INCORRECT")
    require(observed.get("verdict") == "equivalent" and observed["observed_impact"]["grade"] is None,
            "numerical_uncertainty", "blocked")
    tier = report["tier_measured"]
    if tier == "N5":
        raise Refusal("workload_violation", "INCORRECT")
    if tier == "N4":
        raise Refusal("separate_workload", "blocked")
    require(tier in ("N0", "N1", "N2"), "unapproved_tier", "blocked")
    require(report["exact_metadata"] is True, "metadata", "INCORRECT")
    require(report["target_kernel"] is True, "kernel_unverified", "blocked")
    if tier == "N0":
        require(observed["match"] == "bitwise" and report["gate2"] == "PASS"
                and report["gate3"] in ("not_applicable", "PASS"),
                "bitwise_gate", "INCORRECT")
        return None
    require(report["gate2"] == "escalated" and report["gate3"] == "PASS", "gate3", "INCORRECT")
    if tier == "N2":
        require(report["rounding_reference"] is True, "rounding_reference", "blocked")
    approval = archive.record("approval", "auditor" if tier == "N1" else "owner")
    require(approval == {"grade_sha256": archive.pins["grade"],
                         "action": "review_no_downcast" if tier == "N1" else "signed_off"},
            "approval_missing", "blocked")
    return archive.pins["approval"]


def accept(archive, rules):
    processes = Processes(archive.scope, rules)
    speedup = _measure(archive, rules, processes)
    check = fields(archive.record("check", "judge"),
                   "status final quick n1 skip_timing invalid_run_signatures_hit speedup "
                   "judge_sha256 timing_sha256 grade_sha256 approval_sha256")
    require(check["final"] is True and all(check[key] is False for key in ("quick", "n1", "skip_timing"))
            and check["invalid_run_signatures_hit"] == []
            and check["judge_sha256"] == archive.scope["judge_sha256"]
            and check["timing_sha256"] == archive.pins["timing"]
            and check["grade_sha256"] == archive.pins["grade"], "not_final")
    status = check["status"]
    if status in ("INCORRECT", "ERROR", "no_benefit", "INVALID", "pending"):
        raise Refusal("judge_result", "blocked" if status == "pending" else status)
    require(status == "PASS" and validate_finite_number(check["speedup"]) == speedup,
            "result_mismatch")
    require(check["approval_sha256"] == _grade(archive, rules["workload"]["kind"]), "approval_binding")
    archive.recheck()
    return processes
