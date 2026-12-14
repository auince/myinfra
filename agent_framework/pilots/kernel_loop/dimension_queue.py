"""Persist one missing-evidence request per role. Only the independent judge can pass a trial."""

import hashlib
import json
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path

from .verifier import ROLES

_DIMENSIONS = ("correctness", "throughput", "latency")


def _check(ok):
    if not ok:
        raise ValueError("invalid dimension retest evidence")


def _sha(value):
    _check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def _encode(data):
    try:
        raw = json.dumps(
            data, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid dimension report") from exc
    _check(json.loads(raw) == data)
    return raw


def _validate(report):
    _check(type(report) is dict and report.get("formal") is False)
    _check(report.get("acceptance_eligible") is False)
    _sha(report.get("evidence_sha256"))
    _sha(report.get("binding_sha256"))
    if "task_sha256" in report:
        tasks = report["task_sha256"]
        _check(type(tasks) is dict and set(tasks) == set(ROLES))
        for value in tasks.values():
            _sha(value)
    rows = report.get("dimensions")
    _check(type(rows) is dict and set(rows) == set(_DIMENSIONS))
    missing = []
    for name in _DIMENSIONS:
        row = rows[name]
        _check(type(row) is dict and row.get("status") in ("PASS", "REJECT", "INVALID", "MISSING"))
        _check(type(row.get("metrics")) is dict and type(row.get("reasons")) is list)
        _check(all(type(reason) is str for reason in row["reasons"]))
        if row["status"] == "MISSING":
            roles = row.get("missing_roles")
            _check(type(roles) is list and roles and all(role in ROLES for role in roles))
            _check(len(roles) == len(set(roles)))
            missing.append(name)
    _encode(report)
    if "supplemental_evidence_sha256" in report:
        _check(report.get("supplemental_unresolved") == missing and report.get("retest") == [])
    else:
        retest = report.get("retest")
        _check(
            type(retest) is list
            and len(retest) == len(missing)
            and all(d in retest for d in missing)
        )
    return missing


def plan(report):
    """A role is relaunched at most once even when several dimensions need its evidence."""
    missing = _validate(report)
    if "supplemental_evidence_sha256" in report or "requested" in report:
        return {}
    jobs = {}
    for role in ROLES:
        targets = [d for d in missing if role in report["dimensions"][d]["missing_roles"]]
        if targets:
            jobs[role] = targets
    return jobs


def _publish(target, raw):
    # Workers can only discover a completely written record. Never follow an existing link.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
            os.link(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def enqueue(work, report):
    """Publish the original first, then its exclusive queue entry if evidence is missing."""
    work = Path(work)
    if work.is_symlink() or not work.is_dir() or ".." in work.parts:
        raise ValueError("invalid dimension work directory")
    jobs = plan(report)
    original, queue = work / "dimensions.json", work / "dimension-retest.json"
    if os.path.lexists(queue):
        raise FileExistsError("dimension retest already queued")
    raw = _encode(report)
    _publish(original, raw)
    if jobs:
        entry = {
            "version": 1,
            "requested": jobs,
            "binding_sha256": report["binding_sha256"],
            "evidence_sha256": report["evidence_sha256"],
            "dimensions_sha256": hashlib.sha256(raw).hexdigest(),
        }
        if "task_sha256" in report:
            entry["task_sha256"] = report["task_sha256"]
        _publish(queue, _encode(entry))
    return jobs


def merge(original, supplemental, requested):
    """Use only complete missing rows. Keep unresolved rows for audit without requeueing."""
    jobs = plan(original)
    _check(jobs and type(requested) is dict and requested == jobs)
    _validate(supplemental)
    _check("supplemental_evidence_sha256" not in supplemental)
    _check(supplemental.get("requested") == jobs)
    _check(supplemental["binding_sha256"] == original["binding_sha256"])
    before, after = original["evidence_sha256"], supplemental["evidence_sha256"]
    _check(before != after)
    if "task_sha256" in original or "task_sha256" in supplemental:
        _check("task_sha256" in original and "task_sha256" in supplemental)
        for role in ROLES:
            changed = original["task_sha256"][role] != supplemental["task_sha256"][role]
            _check(changed == (role in jobs))
    if "dimension_task_sha256" in supplemental:
        _check("task_sha256" in original)
        bindings = {}
        for name in original["retest"]:
            targets = {r for r in jobs if name in jobs[r]}
            if targets != set(jobs):
                bindings[name] = {
                    r: (supplemental if r in targets else original)["task_sha256"][r] for r in ROLES
                }
        _check(bindings and supplemental["dimension_task_sha256"] == bindings)
        _check(
            after
            == hashlib.sha256(
                _encode(
                    [
                        supplemental["binding_sha256"],
                        supplemental["task_sha256"],
                        supplemental["dimensions"],
                        bindings,
                    ]
                )
            ).hexdigest()
        )
    rows = deepcopy(original["dimensions"])
    sources = dict.fromkeys(_DIMENSIONS, before)
    unresolved = []
    for name in _DIMENSIONS:
        if rows[name]["status"] != "MISSING":
            continue
        replacement = supplemental["dimensions"][name]
        if replacement["status"] in ("PASS", "REJECT"):
            # Even when reading legacy records, an unrelated supplemental role
            # cannot change a retained role's measurements in a missing row.
            previous = rows[name]["metrics"].get("runs", {})
            current = replacement["metrics"].get("runs", {})
            _check(type(previous) is dict and type(current) is dict)
            for role in ROLES:
                if role not in rows[name]["missing_roles"] and role in previous:
                    _check(role in current and _encode(previous[role]) == _encode(current[role]))
            rows[name] = deepcopy(replacement)
            sources[name] = after
        else:
            unresolved.append(name)
    merged = {
        "dimensions": rows,
        "binding_sha256": original["binding_sha256"],
        "original_evidence_sha256": before,
        "supplemental_evidence_sha256": after,
        "sources": sources,
        "requested": jobs,
        "supplemental_unresolved": unresolved,
        "retest": [],
        "ready_for_judge": all(row["status"] == "PASS" for row in rows.values()),
        "formal": False,
        "acceptance_eligible": False,
    }
    if "task_sha256" in original:
        merged["task_sha256"] = dict(original["task_sha256"])
        merged["supplemental_task_sha256"] = dict(supplemental["task_sha256"])
    if "dimension_task_sha256" in supplemental:
        merged["supplemental_dimension_task_sha256"] = deepcopy(
            supplemental["dimension_task_sha256"]
        )
    merged["evidence_sha256"] = hashlib.sha256(_encode(merged)).hexdigest()
    return merged
