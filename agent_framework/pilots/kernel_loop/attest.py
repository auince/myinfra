"""Confirm generated entry points in a separate Kineto recording after timing."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from . import kernel_capture
from .audit import audit, replay
from .dispatch import Site
from .evidence import artifacts, matches
from .fastsite import _check_source
from .multi_evidence import entries
from .observe import SiteUnsafe, TrialFailed, event, launch, require_cleanup, save, sha
from .planner import load
from .profile import rank
from .recovery import _capture, _regular, supplemental_first
from .verifier import JUDGE_SHA256, _digest, _load


def hits(names, prof):
    return matches(names, prof)


def _check(ok):
    if not ok:
        raise ValueError("invalid kernel attestation")


def _measurement(root, work, label, meta, *, outcome=None):
    """Bind the tested source and closed rollback to the independently replayed verdict."""
    from .recall import _bind_run

    proof = root / ("proof-" + label)
    verdict = replay(root, label)
    if outcome is not None:
        _check(outcome["label"] == label and outcome["launched"] is True)
        _check(outcome["source_sha256"] == meta["source_sha256"])
        _check(outcome["formal"] is False and outcome["acceptance_eligible"] is False)
        for field in ("status", "candidate_tps", "baseline_tps", "speedup", "threshold"):
            _check(outcome[field] == verdict[field])
    plan = _load(_regular(proof / "plan.json"))
    device = plan["gpu_uuid"]
    _check(
        verdict["status"] in ("PASS", "REJECT")
        and verdict["judge_sha256"] == plan["judge_sha256"] == JUDGE_SHA256
        and plan["base_sha256"] == meta["base_sha256"]
        and plan["candidate_sha256"] == meta["source_sha256"]
        and verdict["evidence_sha256"]
        == {k: sha(_regular(proof / (k + ".json"))) for k in ("plan", "b1", "c", "b2")}
    )
    (site_record,) = [
        s for s in _load(_regular(work.parent / "sites.json")) if s["device"] == device
    ]
    site = Site(root, device, site_record["observation"], site_record["baseline"])
    _check(site.first == "UB" + site.observation)
    pins = _check_source(root, site.observation)
    candidate, rollback = "UC" + label.upper(), "UR" + label.upper()
    journal = map(json.loads, _regular(work / "journal.jsonl").read_bytes().splitlines())
    (tasks,) = [row["ids"] for row in journal if row["event"] == "verifier.start"]
    _check(
        len(tasks) == 3
        and tasks[1:] == [candidate, rollback]
        and (
            tasks[0] == "UB" + site.observation
            or re.fullmatch(r"U[RX][A-Z][0-9]{6,9}R1", tasks[0])
            or supplemental_first(tasks[0], label)
        )
    )
    contexts, closed, digests = [], 0, []
    for role, task in zip(("b1", "c", "b2"), tasks, strict=True):
        _bind_run(root, proof, role, task, device, meta, plan)
        require_cleanup(root, task, 0)
        ctx, start, end, digest = _capture(site, task)
        _check(
            closed < start and ctx["framework_commit"] == meta["commit" if role == "c" else "base"]
        )
        closed = end
        contexts.append(ctx)
        digests.append(digest)
    runs = {ctx["run_id"] for ctx in contexts}
    _check(len(runs) == 3)
    return site, contexts[1], runs, closed, _digest([pins, meta, verdict, digests])


def _loaded(folder, parts):
    processes = _load(_regular(folder / "process-begin.json"))["processes"]
    (engine,) = [r for r in processes if r["role"] == "engine"]
    _check(type(engine["pid"]) is int and engine["pid"] > 0)
    record = _load(_regular(folder / f"modules-{engine['pid']}.json"))
    _check(record["instance"] == engine["instance"])
    for row, _, _ in parts:
        name = row["file"]
        module = record["modules"][name[:-3].replace("/", ".")]
        _check(module["path"].endswith("/" + name) and module["sha256"] == row["source_sha256"])


def _attest_node(root, work, label, run, *, outcome=None):
    _check(
        re.fullmatch(r"[A-Z][0-9]{6,9}", work.name)
        and label == work.name.lower() + "r1"
        and all(p.is_dir() and p.resolve(strict=True) == p for p in (root, work))
    )
    target = work / "kernel-attestation.json"
    archived = os.path.lexists(target)
    objects = artifacts(root, "UC" + label.upper(), label)
    if outcome is not None:
        _check(archived and run is None and _digest(objects) == _digest(outcome["artifacts"]))
    names = objects["new_symbols"]
    if not names:
        _check(not archived)
        return {"state": "no_new_symbols"}
    build = root / ("build-" + label)
    meta = _load(_regular(build / "build.json"))
    repo = root / ("checkout-" + label)
    source = root.parents[1] / "vllm"
    parts = entries(build, meta, source, checkout=repo)
    site, trial, runs, closed, identity = _measurement(root, work, label, meta, outcome=outcome)
    task = "UPROF" + label.upper()
    folder = root / "scratch" / task
    if not archived:
        _check(run is not None and not (work.parent / "STOP").exists())
        _check(not any(os.path.lexists(p) for p in (folder, root / (task + ".control"))))
        rows = _regular(work / "journal.jsonl").read_bytes().splitlines()
        _check(not any(json.loads(row)["event"] == "kernel_attest.start" for row in rows))
        event(work, "kernel_attest.start")
        run(root, task, repo)
        require_cleanup(root, task, 0)
        # The independent range has its own process, scratch, lease and cleanup.
        _check(meta == _load(_regular(build / "build.json")))
        _check(identity == _measurement(root, work, label, meta)[-1])
        entries(build, meta, source, checkout=repo)
    else:
        require_cleanup(root, task, 0)
    capture, start, _, lease_digest = _capture(site, task)
    _check(
        start > closed
        and capture["run_id"] not in runs
        and all(capture[k] == trial[k] for k in ("framework_commit", "target", "workload_sha256"))
    )
    lines = _regular(root / (task + ".control")).read_text().splitlines()
    (acquired,) = [i for i, s in enumerate(lines) if s.startswith(site.device[:12] + " acquired ")]
    (released,) = [i for i, s in enumerate(lines) if s == site.device[:12] + " released"]
    _check(acquired < released)
    _loaded(folder, parts)
    (path,) = (folder / "prof").glob("*.pt.trace.json.gz")
    _check(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1)
    pid = (
        kernel_capture.engine_pid(root, work, label, site, meta, outcome)
        if outcome is not None
        else None
    )
    profile = kernel_capture.trace(path, engine=pid)
    counts = matches(names, profile)
    matched = sum(n > 0 for n in counts.values())
    receipt = {
        "version": 1,
        "measurement_sha256": identity,
        "capture_sha256": lease_digest,
        "trace_sha256": profile["trace_sha256"],
        "artifacts_sha256": _digest(objects),
        "counts": {hashlib.sha256(k.encode()).hexdigest(): n for k, n in counts.items()},
    }
    if not archived:
        save(target, receipt)
        event(work, "kernel_attest.done", symbols=len(names), matched=matched, receipt=sha(target))
    _check(_digest(_load(_regular(target))) == _digest(receipt))
    return {
        "state": "observed" if matched else "unmatched",
        "symbols": len(names),
        "matched": matched,
        "invocations": sum(counts.values()),
        "trace_sha256": profile["trace_sha256"],
        "receipt_sha256": sha(target),
    }


def attest_node(root, work, label, *, run=launch):
    """Called while the council owns a site, after timed B-C-B. run=None only replays."""
    try:
        return _attest_node(Path(root), Path(work), label, run)
    except SiteUnsafe:
        if run is None:
            raise ValueError("invalid kernel attestation") from None
        raise SiteUnsafe("kernel probe cleanup unavailable") from None
    except TrialFailed:
        raise TrialFailed("kernel probe unsuccessful") from None
    except Exception:  # noqa: BLE001 - caller never receives site data or subprocess output
        raise ValueError("invalid kernel attestation") from None


def replay_node(root, work, label):
    """Strict replay of a closed council probe. Missing evidence can never trigger a launch."""
    try:
        root, work = Path(root), Path(work)
        _check(re.fullmatch(r"[A-Z][0-9]{1,4}", work.parent.name))
        _check(re.fullmatch(work.parent.name + r"[0-9]{5}", work.name))
        path = _regular(work / "outcome.json")
        before = sha(path)
        row = _load(path)
        _check(row["kernel_probe"]["state"] in ("observed", "unmatched"))
        result = _attest_node(root, work, label, run=None, outcome=row)
        _check(_digest(row["kernel_probe"]) == _digest(result) and sha(_regular(path)) == before)
        return result
    except Exception:  # noqa: BLE001 - never relay evidence paths, symbols or subprocess diagnostics
        raise ValueError("invalid kernel replay") from None


def attest(root, name, run=launch):
    report = audit(root, name)
    if report["stop"] == "not_finished":
        raise ValueError("finish measurements first")
    work = root / name
    obs = load(work / "observation.json")
    if any(sha(root / p) != v for p, v in obs["inputs"].items()):
        raise ValueError("site drift")
    for row in report["attempts"]:
        if not row.get("replay"):
            continue
        turn = row["turn"]
        label = row["label"]
        meta = load(root / ("build-" + label) / "build.json")
        repo = root / ("checkout-" + label)
        entries(root / ("build-" + label), meta, root.parents[1] / "vllm", checkout=repo)
        if meta["source_sha256"] != row["source_sha256"]:
            raise ValueError("changed candidate")
        target = work / f"trace{turn}.json"
        task = f"UPROF{name}R{turn}"
        symbols = row["objects"]["new_symbols"]
        if not symbols:
            row["instrumentation"] = "no_new_symbols"
            continue
        if not target.exists():
            event(work, "kernel_replay.start", task=task, turn=turn)
            run(root, task, repo)
            (path,) = (root / "scratch" / task / "prof").glob("*.pt.trace.json.gz")
            prof = rank(path)
            save(target, prof)
        else:
            (path,) = (root / "scratch" / task / "prof").glob("*.pt.trace.json.gz")
            prof = load(target)
            if sha(path) != prof["trace_sha256"]:
                raise ValueError("trace drift")
        counts = hits(symbols, prof)
        row["kernel_invocations"] = counts
        row["trace_sha256"] = prof["trace_sha256"]
        event(work, "kernel_replay.done", turn=turn, counts=counts)
    save(work / "audit.json", report)
    event(work, "audit.done", attempts=len(report["attempts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument(
        "--replay-node",
        type=Path,
        metavar="WORK",
        help="read-only replay of council label NAME inside WORK",
    )
    args = parser.parse_args()
    os.umask(0o077)
    if args.replay_node is not None:
        try:
            print(
                json.dumps(replay_node(args.root.resolve(), args.replay_node.resolve(), args.name))
            )
        except (ValueError, OSError, RuntimeError):
            parser.error("invalid kernel replay")
    else:
        attest(args.root.resolve(), args.name)
