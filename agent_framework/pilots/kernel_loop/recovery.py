"""Recover a spoiled rollback once, never select among valid control scores."""

import hashlib
import json
import os
import re

from . import verifier as v
from .observe import SiteUnsafe, TrialFailed, event, save, sha
from .verifier import MAX_JSON


def _check(ok):
    if not ok:
        raise ValueError("invalid control recovery")


def _regular(path):
    _check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= MAX_JSON)
    return path


def _capture(site, task, *, expected=None):
    folder = site.root / "scratch" / task
    receipt = _regular(site.root / (task + ".control"))
    log = receipt.read_text().splitlines()
    _check(any(line.startswith(site.device[:12] + " acquired ") for line in log))
    _check(site.device[:12] + " released" in log)
    clean = json.loads(_regular(folder / "clean").read_bytes())
    ctx = json.loads(_regular(folder / "run-context.json").read_bytes())
    lease = int(_regular(folder / "lease").read_text())
    _check(clean["code"] == 0 and 0 < lease < clean["time_ns"] and ctx["attempt_id"] == task)
    files = {p.name: sha(_regular(p)) for p in folder.glob("*.json")}
    files.update(clean=sha(folder / "clean"), lease=sha(folder / "lease"), control=sha(receipt))
    if expected is not None:
        # Rebind the exact file set to the raw role digest just reconstructed by replay.
        view = {
            (task + ".control" if name == "control" else f"scratch/{task}/{name}"): value
            for name, value in files.items()
        }
        _check(v._digest(view) == expected)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return ctx, lease, clean["time_ns"], digest


def _proof(site, prior, task, base, inspect, *, merged=None):
    _check(re.fullmatch(r"UR[A-Z][0-9]+R1", prior))
    bad = inspect(site.root, prior)
    _check(bad["status"] == "INVALID")
    status = inspect(site.root, task)["status"]
    before = merged["task_sha256"]["b2"] if merged is not None else None
    after = merged["supplemental_task_sha256"]["b2"] if merged is not None else None
    previous, _, end, first_digest = _capture(site, prior, expected=before)
    current, start, _, new_digest = _capture(site, task, expected=after)
    _check(end < start and previous["run_id"] != current["run_id"])
    _check(current["framework_commit"] == base)
    for field in ("target", "workload_sha256", "deployment_sha256", "framework_commit"):
        _check(previous[field] == current[field])
    # Even an unusable supplement must match the replay before UX is allowed.
    if merged is not None and status == "INVALID":
        return None
    _check(status == "READY")
    return {
        "prior": prior,
        "task": task,
        "device": site.device,
        "prior_sha256": first_digest,
        "recovered_sha256": new_digest,
        "prior_reasons": bad["reasons"],
    }


def receipt(site, prior, key, base, inspect):
    """Keep historical UX receipts identical, including runs which also have a UDL."""
    return _proof(site, prior, "UX" + key.upper(), base, inspect)


def supplemental_first(task, key):
    """Only a different council job in this same tree can own the preceding UDL."""
    return bool(
        isinstance(task, str)
        and re.fullmatch(r"[a-z][0-9]{6,9}r1", key)
        and re.fullmatch(rf"UDL{key[:-7].upper()}[0-9]{{5}}R1", task)
        and task != "UDL" + key.upper()
    )


def _events(work):
    return [
        json.loads(line, object_pairs_hook=v._unique)
        for line in v._read(_regular(work / "journal.jsonl")).splitlines()
    ]


def _supplement(site, work, prior, base, inspect):
    """Replay one predecessor only. It may itself have had UDL as b1.

    The dispatcher can already have returned the device before the main thread
    writes the prior outcome. Only the device worker's closed records are needed.
    """
    from . import retest

    task = "UDL" + prior[2:]
    key = work.name.lower() + "r1"
    _check(
        supplemental_first(task, key)
        and work.name[:-5] == work.parent.name
        and prior == "UR" + task[3:]
    )
    folder = work.parent / prior[2:-2]
    _check(not folder.is_symlink())
    final = folder / "dimensions-final.json"
    present = any(
        os.path.lexists(path)
        for path in (site.root / "scratch" / task, site.root / (task + ".control"))
    )
    if not present:
        # A missing role is different from a completed role whose raw data disappeared.
        if os.path.lexists(final):
            _check("b2" not in v._load(_regular(final))["requested"])
        if os.path.lexists(folder / "journal.jsonl"):
            _check(
                not any(
                    r["event"] in ("dimension.start", "dimension.end") and r["role"] == "b2"
                    for r in _events(folder)
                )
            )
        return None
    _check(folder.resolve(strict=True) == folder and folder.is_dir())
    for name in (
        "dimensions.json",
        "dimension-retest.json",
        "retest-started.json",
        "supplemental.json",
        "dimensions-final.json",
    ):
        _check(_regular(folder / name).stat().st_nlink == 1)
    source = prior[2:].lower()
    events = _events(folder)
    (ids,) = [r["ids"] for r in events if r["event"] == "verifier.start"]
    _check(len(ids) == 3 and ids[1:] == ["UC" + source.upper(), prior])
    (observation,) = [
        s["observation"] for s in v._load(work.parent / "sites.json") if s["device"] == site.device
    ]
    retest._site(site.root, observation)
    merged = retest.replay(folder, site.root, source, tuple(ids), site.device)
    requested = merged["requested"]
    ticket_sha = v._sha(folder / "dimension-retest.json")
    claim = {"requested": requested, "ticket_sha256": ticket_sha}
    _check(
        "b2" in requested and v._digest(v._load(folder / "retest-started.json")) == v._digest(claim)
    )
    _check(
        [
            (r["event"], r["role"], r.get("dimensions"))
            for r in events
            if r["event"] in ("dimension.start", "dimension.end")
        ]
        == [
            (event_name, role, requested[role] if event_name == "dimension.start" else None)
            for role in v.ROLES
            if role in requested
            for event_name in ("dimension.start", "dimension.end")
        ]
    )
    # A faithfully recorded supplemental run may still lack token clocks.
    # Its score, and the candidate's verdict, never enter the choice of control.
    proof = _proof(site, prior, task, base, inspect, merged=merged)
    if proof is None:
        return None
    proof.update(
        kind="supplement",
        evidence_sha256=merged["evidence_sha256"],
        ticket_sha256=ticket_sha,
        donor_sha256=merged["supplemental_task_sha256"]["b2"],
    )
    return proof


def reused_receipt(site, work, prior, marker, inspect):
    """Verify the recorded choice, never retroactively switch an old UX to a newer UDL."""
    key = work.name.lower() + "r1"
    _check(
        marker["prior"] == prior
        and marker["task"] == "UDL" + prior[2:]
        and not os.path.lexists(site.root / "scratch" / ("UX" + key.upper()))
        and not os.path.lexists(site.root / ("UX" + key.upper() + ".control"))
    )
    base = v._load(_regular(site.root / ("build-" + key) / "build.json"))["base"]
    proof = _supplement(site, work, prior, base, inspect)
    _check(proof is not None and marker["receipt_sha256"] == v._digest(proof))
    return proof


def reuse_marker(work):
    if work is None or not os.path.lexists(work / "journal.jsonl"):
        return None
    records = [r for r in _events(work) if r["event"] == "control.recovery.ready"]
    _check(len(records) <= 1)
    if records:
        _check(isinstance(records[0]["task"], str))
        if records[0]["task"].startswith("UDL"):
            return records[0]
    return None


def recover(site, work, key, base, inspect, launch):
    prior = site.first
    if not prior.startswith(("UR", "UDL")):
        return None
    if prior.startswith("UR") and inspect(site.root, prior)["status"] == "READY":
        return None
    task = "UDL" + prior[2:] if prior.startswith("UR") else prior
    try:
        # After a failed candidate the same confirmed control is carried forward.
        if prior.startswith("UDL"):
            _check(_supplement(site, work, "UR" + prior[3:], base, inspect) is not None)
            return None
        proof = _supplement(site, work, prior, base, inspect)
        if proof is not None:
            _check(
                not os.path.lexists(site.root / "scratch" / ("UX" + key.upper()))
                and not os.path.lexists(site.root / ("UX" + key.upper() + ".control"))
            )
            event(
                work,
                "control.recovery.ready",
                prior=prior,
                task=task,
                receipt_sha256=v._digest(proof),
            )
        else:
            task = "UX" + key.upper()
            event(work, "control.recovery.start", prior=prior, task=task)
            launch(site.root, task)
            proof = receipt(site, prior, key, base, inspect)
            event(work, "control.recovery.ready", prior=prior, task=task)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        v._Invalid,
        TrialFailed,
        SiteUnsafe,
    ) as exc:
        event(work, "control.recovery.failed", prior=prior, task=task)
        pause = site.root / "PAUSED.json"
        if not pause.exists():
            save(pause, {"task": task, "reason": "control_recovery_failed"})
        raise SiteUnsafe("control recovery failed") from exc
    site.first = task
    return proof
