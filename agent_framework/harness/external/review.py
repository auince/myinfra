"""Trusted host entry. The optimizer receives only submit and result via its controller."""

import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path

from agent_framework.schemas import canonical_digest

from .accept import accept
from .evidence import (
    Archive, Refusal, decode, digest, directory, fields, identifier, private_root, read, require, unchanged,
)
from .handoff import candidate_request, expected_candidate, validate_handoff
from .real_path import real_path


def outcome(status, reason, repair=False):
    return dict(status=status, reason=reason, production="blocked", repair=repair)


def _guard(action):
    try:
        return action()
    except Refusal as exc:
        return outcome(exc.status, exc.reason)
    except (FileNotFoundError, KeyError):
        return outcome("blocked", "missing_evidence")
    except (ValueError, TypeError, RecursionError, AttributeError, IndexError, OverflowError):
        return outcome("INVALID", "malformed_evidence")
    except (OSError, RuntimeError):
        return outcome("ERROR", "review_failed")


def _revision(archive, previous):
    """Only replay the same candidate under an approved, non-relaxing revision."""
    require(previous is not None, "prior_required", "blocked")
    old = previous._pinned()
    before, after = old.scope, archive.scope
    old.recheck()
    require(before["task_id"] == after["task_id"] and before["run_id"] != after["run_id"]
            and before["request_id"] != after["request_id"]
            and before["judge_sha256"] != after["judge_sha256"]
            and before["producers"]["owner"] == after["producers"]["owner"], "revision_identity")
    for role in ("candidate", "original"):
        for key in ("repos", "config_sha256", "source_sha256", "build_sha256"):
            require(before[role][key] == after[role][key], "revision_candidate")
            if key.endswith("_sha256"):
                old.blob(before[role][key])
    for filename in ("harness/contract.json", "ws/numerics/calibration.json"):
        require(read(old.root / filename) == read(archive.root / filename), "rule_change", "blocked")
    journal = read(archive.root / "ws/task/judge_changes.md")
    approval = archive.record("change", "owner")
    require(before["judge_sha256"].encode() in journal and approval == dict(
        previous_assignment=previous.pin, previous_judge_sha256=before["judge_sha256"],
        judge_sha256=after["judge_sha256"], journal_sha256=sha256(journal).hexdigest(),
        action="non_relaxing_revision"), "revision_approval", "blocked")
    old.recheck()


def _evaluate(archive, request, previous):
    unchanged(archive.root, archive.scope["judge_sha256"])
    rules = decode(read(archive.root / "harness" / "contract.json"))
    validate_handoff(archive, request, rules)
    if previous is not None or "change" in archive.pins:
        _revision(archive, previous)
    processes = accept(archive, rules)
    real_path(archive, rules, processes)
    return outcome("offline_verified", "synthetic_replay_only")


def _output(root, create):
    for name in ("runs", "final"):
        root = root / name
        if create:
            root.mkdir(mode=0o700, exist_ok=True)
        private_root(root)
    return root


def _write(path, data):
    # Interrupted exclusive writes deliberately block reuse of that slot.
    with path.open("xb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())


def _history(folder):
    records = []
    for slot in ("initial", "repair"):
        path = folder / slot
        if not path.exists():
            break
        row = fields(decode(read(path)), "receipt sha256")
        require(canonical_digest(row["receipt"]) == row["sha256"], "receipt_changed")
        records.append(row["receipt"])
    return records


def _lineage(scope):
    return canonical_digest({k: scope[k] for k in (
        "task_id", "run_id", "attempt_id", "session_id", "producers", "judge_sha256", "original")})


def _verify_saved(archive, folder, receipt):
    require(receipt["assignment"] == sha256(archive.raw).hexdigest()
            and receipt["binding"] == archive.binding, "round_changed")
    for key in receipt["used"]:
        archive.blob(key)
    archive.recheck()
    if receipt["check"] is not None:
        require(receipt["slot"] in ("latest", "repaired") and receipt["check"] == archive.pins["check"],
                "result_changed")
        path = directory(folder / receipt["slot"])
        require(read(path / "check.json") == archive.blob(receipt["check"]), "result_changed")
    result = fields(receipt["result"], "status reason production repair")
    require(result["production"] == "blocked" and result["status"] in
            ("offline_verified", "ERROR", "INVALID", "INCORRECT", "blocked", "no_benefit"),
            "result_changed")
    return result


class ExternalReview:
    """Construct only outside the optimizer process. Pin is out of band, not read from ws."""

    def __init__(self, root, assignment_sha256, *, previous=None):
        self.root = Path(root)
        self.pin = assignment_sha256
        self.previous = previous

    def _pinned(self):
        archive = Archive(self.root)
        require(sha256(archive.raw).hexdigest() == digest(self.pin), "untrusted_assignment")
        return archive

    def submit(self, request):
        return _guard(lambda: self._access(candidate_request(request)["request_id"], request))

    def result(self, request_id):
        return _guard(lambda: self._access(identifier(request_id), None))

    def _access(self, request_id, request):
        private_root(self.root)
        lock = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if request else fcntl.LOCK_SH)
            archive = self._pinned()
            scope = archive.scope
            require(request_id == scope["request_id"], "unknown_request")
            folder = _output(self.root, request is not None)
            history = _history(folder)
            for prior in history:
                if prior["request"]["request_id"] == request_id:
                    require(request is None or prior["request"] == request, "request_conflict")
                    return _verify_saved(archive, folder, prior)
            require(request is not None, "not_reviewed", "blocked")
            require(request == expected_candidate(scope), "wrong_candidate")
            if history:
                first = history[0]
                require(len(history) == 1 and first["result"]["repair"] is True
                        and first["lineage"] == _lineage(scope)
                        and first["request"]["latest_check_ref"] != request["latest_check_ref"]
                        and first["candidate_timing"] != scope["candidate"]["timing_id"],
                        "repair_denied")
            result = _guard(lambda: _evaluate(archive, request, self.previous))
            archive.recheck()
            if result["reason"] == "path_failed" and not history:
                result["repair"] = True
            slot = "latest" if not history else "repaired"
            check = None
            if archive.pins.get("real_path") in archive.used:
                check = archive.pins["check"]
                path = folder / slot
                path.mkdir(mode=0o700)
                _write(path / "check.json", archive.blob(check))
            receipt = dict(assignment=self.pin, binding=archive.binding, lineage=_lineage(scope),
                           request=request, candidate_timing=scope["candidate"]["timing_id"],
                           result=result, used=sorted(archive.used), check=check, slot=slot)
            stored = dict(receipt=receipt, sha256=canonical_digest(receipt))
            _write(folder / ("repair" if history else "initial"),
                   json.dumps(stored, allow_nan=False).encode())
            return result
        finally:
            os.close(lock)
