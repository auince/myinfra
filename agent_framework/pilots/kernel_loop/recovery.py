"""Recover a spoiled rollback once, never select among valid control scores."""

import hashlib
import json
import re

from .observe import SiteUnsafe, TrialFailed, event, save, sha
from .verifier import MAX_JSON


def _check(ok):
    if not ok:
        raise ValueError("invalid control recovery")


def _regular(path):
    _check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= MAX_JSON)
    return path


def _capture(site, task):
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
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return ctx, lease, clean["time_ns"], digest


def receipt(site, prior, key, base, inspect):
    """Reconstruct the exact proof on the original site, even for a later failed trial."""
    task = "UX" + key.upper()
    _check(re.fullmatch(r"UR[A-Z][0-9]+R1", prior))
    bad = inspect(site.root, prior)
    _check(bad["status"] == "INVALID" and inspect(site.root, task)["status"] == "READY")
    previous, _, end, first_digest = _capture(site, prior)
    current, start, _, new_digest = _capture(site, task)
    _check(end < start and previous["run_id"] != current["run_id"])
    _check(current["framework_commit"] == base)
    for field in ("target", "workload_sha256", "deployment_sha256", "framework_commit"):
        _check(previous[field] == current[field])
    return dict(
        prior=prior,
        task=task,
        device=site.device,
        prior_sha256=first_digest,
        recovered_sha256=new_digest,
        prior_reasons=bad["reasons"],
    )


def recover(site, work, key, base, inspect, launch):
    prior = site.first
    if not prior.startswith("UR") or inspect(site.root, prior)["status"] == "READY":
        return None
    task = "UX" + key.upper()
    event(work, "control.recovery.start", prior=prior, task=task)
    try:
        launch(site.root, task)
        proof = receipt(site, prior, key, base, inspect)
    except (OSError, ValueError, TypeError, KeyError, TrialFailed, SiteUnsafe) as exc:
        event(work, "control.recovery.failed", prior=prior, task=task)
        pause = site.root / "PAUSED.json"
        if not pause.exists():
            save(pause, dict(task=task, reason="control_recovery_failed"))
        raise SiteUnsafe("control recovery failed") from exc
    event(work, "control.recovery.ready", prior=prior, task=task)
    site.first = task
    return proof
