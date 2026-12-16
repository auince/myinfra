"""Read a sealed council run as advisory history. Never execute a candidate or trust a cache."""

import json
import math
import re
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path

from . import admission, feedback, nsys_probe, supplement_recovery
from .coordinator import Ledger
from .dispatch import Site
from .layers import LAYERS, LAYER_KEYS, annotate, stage_view
from .materialize import _apply
from .memory import is_fast_rejected, replay_bundle, transition_records
from .observe import sha
from .planner import _feedback, decode, fetch
from .recovery import receipt, reuse_marker, reused_receipt
from .resilience import SEALED_TERMINATIONS, StagnationTracker, call_limit, opening_epoch
from .roles import _time_budget, parse_batch
from .topup import OUTCOMES, extra_prefix, extra_suffix, rolling, supplement
from .verifier import JUDGE_SHA256, MAX_JSON, ROLES, _Invalid, _reason, inspect_baseline


def _require(ok):
    if not ok:
        raise ValueError("invalid council history")


def _file(path):
    _require(path.resolve() == path and path.is_file() and path.stat().st_size <= MAX_JSON)
    return path


def _load(path):
    return json.loads(_file(path).read_bytes())


class _Archive(Ledger):
    """Reuse the exact ledger projection without the live constructor's schema writes."""

    def __init__(self, folder):
        path = _file(folder / "tree.db")
        self._db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        try:
            self._db.execute("PRAGMA trusted_schema=OFF")
            (settings,) = self._db.execute("SELECT run_id,limits,version FROM settings")
            self._run_id, limits, version = settings
            _require(self._run_id == folder.name and version == 1)
            self._limits = json.loads(limits)
        except Exception:
            self.close()
            raise


def _host_stop(folder, summary, data, journal, epochs, start_epoch):
    """Verify the final host decision against every sealed completion prefix."""
    reason = summary["termination"]
    kind = "director.time_budget" if reason == "time_budget" else "director.early_stop"
    stops = [i for i, r in enumerate(journal) if r["event"] == kind]
    _require(len(stops) == 1)
    position = stops[0]
    stop = journal[position]
    last = start_epoch + len(epochs) - 1
    _require(type(stop.get("epoch")) is int and stop["epoch"] == last)
    # Prefetch can still drain after the final decision, but no work may follow.
    _require(all(r["event"].startswith("cache.") for r in journal[position + 1 : -1]))
    scheduling = summary.get("scheduling", {})
    tracker = None
    if reason == "time_budget":
        target, elapsed, grace = (stop.get(k) for k in ("target_s", "elapsed_s", "grace_s"))
        _require(
            all(type(n) is int for n in (target, elapsed, grace))
            and elapsed >= target > 0 and grace >= 0
            and all(type(scheduling.get(k)) is int for k in ("duration_s", "elapsed_s", "grace_s"))
            and scheduling["duration_s"] == target
            and scheduling["grace_s"] == grace
            and scheduling["elapsed_s"] >= elapsed
        )
    else:
        count = stop.get("stagnant_epochs")
        limit = scheduling.get("max_stagnant_epochs", count)
        _require(
            epochs and stop.get("reason") == "stagnation"
            and type(limit) is int and type(count) is int and limit == count > 0
        )
        initial = summary.get("initial_stagnant_epochs", 0)
        _require(type(initial) is int and 0 <= initial < limit)
        tracker = StagnationTracker(limit, initial=initial)
    if (folder / "checkpoint.json").exists():
        checkpoint = _load(folder / "checkpoint.json")
        _require(
            checkpoint.get("termination") == reason
            and checkpoint.get("epoch") == last
            and checkpoint.get("used") == summary["used"]
        )
    completed = {}
    current = None
    for row in journal[:position]:
        kind = row["event"]
        if kind == "director.request":
            current = row["epoch"]
        elif kind == "node.finished":
            _require(row["node"] not in completed)
            completed[row["node"]] = (current, row["status"])
    own = [n for n in data["nodes"] if n["decision_id"]]
    _require(len(completed) == len(own))
    counts = Counter(n["decision_id"] for n in own)
    if not epochs:
        # Setup can consume the entire duration before a director request.
        _require(not own and not data["decisions"] and not data["costs"]["calls"])
        return
    decisions = []
    nodes = [n for n in data["nodes"] if not n["decision_id"]]
    for epoch in epochs:
        prefix = f"d{epoch}-"
        wave = [d for d in data["decisions"] if d["decision_id"].startswith(prefix)]
        results = [n for n in own if n["decision_id"].startswith(prefix)]
        if not wave:
            _require(
                epoch == last and reason == "time_budget" and not results
                and any(r["event"] == "director.unassigned" and r["epoch"] == last
                        and r["consultation"] == 0 for r in journal)
            )
        _require(all(counts[d["decision_id"]] == d["count"] for d in wave))
        _require(all(completed.get(n["node_id"]) == (epoch, n["status"]) for n in results))
        decisions.extend(wave)
        nodes.extend(results)
        sealed = _load(folder / f"epoch{epoch}.json")
        _require(sealed.get("decisions") == decisions and sealed.get("nodes") == nodes)
        if tracker is not None:
            passed = sum(n["status"] == "PASS" for n in results)
            _require(tracker.record_epoch(passed) == (epoch == epochs[-1]))
    _require(all(sealed.get(k) == v for k, v in data.items()))


def _opening(folder, summary, journal, start_epoch):
    path = folder / f"director{start_epoch}" / "snapshot.json"
    opening = _load(path) if path.is_file() else {}
    if "start_epoch" in opening:
        _require(type(opening["start_epoch"]) is int and opening["start_epoch"] == start_epoch)
    resumed = next((r for r in journal if r["event"] == "director.resumed"), {})
    _require(summary.get("initial_stagnant_epochs", 0) == resumed.get("initial_stagnant_epochs", 0))
    if opening:
        _require(opening.get("initial_stagnant_epochs", 0) == resumed.get("initial_stagnant_epochs", 0))
    if not opening and summary["termination"] == "time_budget":
        _require(not any(r["event"] == "director.request" for r in journal))
        _require(summary.get("resumed_from") == resumed.get("resumed_from"))
    else:
        if "resumed_from" in summary or "resumed_from" in resumed:
            source = summary.get("resumed_from", resumed.get("resumed_from"))
            _require(opening.get("resumed_from") == source == resumed.get("resumed_from", source))
        _require(summary.get("resume_parents") == opening.get("resume_parents"))
    if "current_layer" not in summary:
        return None
    # Old snapshots predate start_layer. The stage is only a candidate: the
    # ledger projection and every transition in _orders must still agree.
    if opening:
        _require(isinstance(opening.get("stage"), dict))
        candidate = opening["stage"].get("key")
    else:
        # Ledger-only coverage predates director snapshots.
        candidate = LAYER_KEYS[0]
    start_layer = summary.get("start_layer", opening.get("start_layer", candidate))
    _require(start_layer in LAYER_KEYS)
    _require(not opening or candidate == start_layer)
    _require(opening.get("start_layer", start_layer) == start_layer)
    _require(resumed.get("start_layer", start_layer) == start_layer)
    return start_layer


def _sealed(folder, *, audit=False):
    with _Archive(folder) as ledger:
        data = ledger.snapshot()
    summary = _load(folder / "summary.json")
    journal = list(map(json.loads, _file(folder / "journal.jsonl").read_bytes().splitlines()))
    _require(journal and sum(r["event"] == "director.finished" for r in journal) == 1)
    start_epoch = opening_epoch(summary, journal)
    start_layer = _opening(folder, summary, journal, start_epoch)
    layered = start_layer is not None
    if layered:
        data = annotate(data, start_layer=start_layer)
    # Old releases did not serialize outcome_seq. Retain SQLite's ordering internally.
    for name, value in data.items():
        if name == "nodes" and all("outcome_seq" not in n for n in summary[name]):
            value = [{k: v for k, v in n.items() if k != "outcome_seq"} for n in value]
        # Old summaries used the ledger's state, which only reflects explicit
        # director stops. New ones also account for host-side termination.
        if name == "state" and value == "running":
            terminal = "stopped" if summary["termination"] in SEALED_TERMINATIONS else "interrupted"
            _require(summary[name] in (value, terminal))
        else:
            _require(summary[name] == value)
    own = [n for n in data["nodes"] if not n["history"] and n["node_id"] != "root"]
    used = len(own)
    limit = summary.get("scheduling", {}).get("max_files", 1)
    _require(type(limit) is int and 1 <= limit <= (3 if layered else 1))
    _require(all(len(n["files"]) <= limit for n in own))
    end = journal[-1]
    reason = summary["termination"]
    _require(
        end["event"] == "director.finished"
        and end["jobs"] == summary["used"] == used
        and end["reason"] == reason
        and (reason in SEALED_TERMINATIONS or (audit and reason == "director_failed"))
    )
    epochs = [r["epoch"] for r in journal if r["event"] == "director.request"]
    _require(all(type(i) is int and i == start_epoch + n for n, i in enumerate(epochs)))
    _require(not any(r["event"] == "queue.cancelled" for r in journal))
    _require(sum(r["event"] == "director.failed" for r in journal) == (reason == "director_failed"))
    if start_epoch != 1 or reason in ("stagnation", "time_budget"):
        # A stop directive or failed consultation does not produce an epoch file.
        completed = epochs[:-1] if reason in ("director", "director_failed") else epochs
        files = {p.name for p in folder.glob("epoch*.json")}
        _require(epochs or reason == "time_budget")
        _require(files == {f"epoch{i}.json" for i in completed})
    if reason == "director_failed":
        failure = journal[-2]
        _require(
            failure["event"] == "director.failed"
            and failure["reason"] in ("ValueError", "TransportError", "CapacityTimeout")
        )
        _require(failure["epoch"] == start_epoch + len(list(folder.glob("epoch*.json"))))
    if reason in ("stagnation", "time_budget"):
        _host_stop(folder, summary, data, journal, epochs, start_epoch)
    if reason != "stagnation":
        _require(not any(r["event"] == "director.early_stop" for r in journal))
    if reason != "time_budget":
        _require(not any(r["event"] == "director.time_budget" for r in journal))
    _require((reason == "director") == (data["state"] == "stopped"))
    if reason == "budget":
        scheduling = summary.get("scheduling", {})
        attempts = scheduling.get("director_attempts", 1) if "duration_s" in scheduling else 1
        _require(data["limits"]["calls"] == call_limit(used, len(LAYERS), attempts))
    _require(all(n["status"] in ("PASS", "REJECT", "BUILD_REJECT", "INVALID") for n in own))
    _require(
        {n["node_id"] for n in own}
        == {folder.name.lower() + f"{num:05d}r1" for num in range(1, used + 1)}
    )
    if layered:
        data["start_layer"] = start_layer
    else:
        for row in own + data["decisions"]:
            row["layer"] = "flat"
    if "resume_parents" in summary:
        parents = summary["resume_parents"]
        history = {n["node_id"] for n in data["nodes"] if n["history"]}
        _require(isinstance(parents, dict) and parents.keys() <= history)
        _require(all(re.fullmatch("[0-9a-f]{64}", h) for h in parents.values()))
        data["resume_parents"] = parents
    data.update(termination=reason, used=used, start_epoch=start_epoch, state=summary["state"])
    return data, own


def _observation(root, name):
    _require(re.fullmatch("[A-Z][0-9]{1,8}", name))
    obs = _load(root / name / "observation.json")
    _require(obs["baseline"] == "UB" + name)
    _require(sha(_file(root / name / "profile.json")) == obs["profile_sha256"])
    ctx = _load(root / "scratch" / obs["baseline"] / "run-context.json")
    _require(ctx["attempt_id"] == obs["baseline"])
    return obs, tuple(ctx[k] for k in ("target", "framework_commit", "workload_sha256"))


def _controls(folder, sites):
    entries = _load(folder / "sites.json")
    by_device = {e["device"]: e for e in entries}
    _require(sites and len(by_device) == len(entries) == len(sites) == len({s.root for s in sites}))
    _require(set(by_device) == {s.device for s in sites})
    controls = {}
    for site in sites:
        record = by_device[site.device]
        old, context = _observation(site.root, record["observation"])
        current, live = _observation(site.root, site.observation)
        _require(context == live and old["inputs"] == current["inputs"] and old["inputs"])
        for name, digest in old["inputs"].items():
            path = site.root / name
            _require(path.is_relative_to(site.root) and sha(_file(path)) == digest)
        _require(
            old["profile_sha256"] == record["profile_sha256"]
            and old["baseline"] == record["baseline"]
        )
        perf = inspect_baseline(site.root, old["baseline"])
        _require(perf["status"] == "READY" and perf["tps"] == record["throughput"])
        controls[site.root] = old["baseline"]
    return controls


def _unassigned(folder, journal, scheduling):
    """Verify the saved decision at admission time, including a paid but unused reply."""
    result = {}
    current = None
    for row in journal:
        kind = row["event"]
        if kind == "director.request":
            current = row["epoch"]
        elif kind == "director.supplement":
            _require(current not in result)
        elif kind == "director.unassigned":
            epoch, number = row["epoch"], row["consultation"]
            _require(type(epoch) is int and epoch == current and epoch not in result)
            _require(type(number) is int and 0 <= number <= 200 and row["reason"] == "time_budget")
            suffix = extra_suffix(number) if number else ""
            director = folder / f"director{epoch}{suffix}"
            snap = _time_budget(_load(director / "snapshot.json")["time_budget"])
            _require(row["snapshot_sha256"] == sha(_file(director / "snapshot.json")))
            proposal = director / "proposal.json"
            _require(row["proposal_sha256"] == (sha(_file(proposal)) if proposal.exists() else None))
            elapsed, avg = row["elapsed_s"], row["avg_trial_s"]
            _require(all(type(n) in (float, int) and math.isfinite(n) for n in (elapsed, avg)))
            _require(avg > 0 and snap["elapsed_s"] <= round(elapsed) <= scheduling["elapsed_s"])
            _require(snap["target_s"] == scheduling["duration_s"])
            _require(snap["target_s"] - elapsed <= (avg * 0.5 if number else 0))
            result[epoch] = number
    return result


def _orders(folder, data, own, index):
    """Verify actions and assignments against their historical stage, not the current one."""
    journal = list(map(json.loads, _file(folder / "journal.jsonl").read_bytes().splitlines()))
    reopened = supplement_recovery.recoveries(journal)
    orders = {}
    prior = dict(nodes=[], decisions=[])
    epoch = data["start_epoch"]
    start_layer = data.get("start_layer", LAYER_KEYS[0])
    groups = Counter(n["decision_id"] for n in own)
    scheduling = _load(folder / "summary.json").get("scheduling", {})
    elapsed = 0
    refused = _unassigned(folder, journal, scheduling)

    def verify_time(snapshot):
        nonlocal elapsed
        _require(("time_budget" in snapshot) == ("duration_s" in scheduling))
        if "time_budget" in snapshot:
            timing = _time_budget(snapshot["time_budget"])
            _require(
                timing["target_s"] == scheduling["duration_s"]
                and timing["grace_s"] == scheduling["grace_s"]
                and elapsed <= timing["elapsed_s"] <= scheduling["elapsed_s"]
            )
            elapsed = timing["elapsed_s"]

    while len(orders) < len(data["decisions"]) or epoch in refused:
        director = folder / f"director{epoch}"
        snapshot = _load(director / "snapshot.json")
        stage = (
            stage_view(prior, index, start_layer=start_layer) if "current_layer" in data else None
        )
        if stage:
            _require(snapshot.get("start_layer", start_layer) == start_layer)
        _require(snapshot["round"] == epoch and snapshot.get("stage") == stage)
        verify_time(snapshot)
        late = refused.pop(epoch, None)
        if late == 0:
            _require(data["termination"] == "time_budget" and len(orders) == len(data["decisions"]))
            _require("progress" not in snapshot)
            epoch += 1
            break
        batch = parse_batch(_load(director / "proposal.json")["text"], snapshot)
        _require("progress" not in snapshot and batch)
        wave = {}

        def register(items, prefix="", *, assigned_stage=stage):
            for i, action in enumerate(items, 1):
                did = f"d{epoch}-{prefix}{i}"
                decision = data["decisions"][len(orders)]
                _require(
                    decision
                    == dict(action, decision_id=did, layer=stage["key"] if stage else "flat")
                )
                _require(groups[did] == action["count"])
                orders[did] = (action, assigned_stage)
                wave[did] = action
                prior["decisions"].append(decision)

        register(batch)
        opening_count = sum(item["count"] for item in batch)
        last_count = -1
        next_device_count = 0
        number = 1
        recovery = reopened.pop(epoch, 0)
        failed = None
        # A recovery ending in [] or another failure has no new decision ID.
        # Its evidence must still be checked before this tree is reusable.
        # An unassigned supplement has no decision ID, even when sent after
        # a successful recovery. Replay every consultation up to that prefix.
        tail = max(recovery, late or 0)
        while number <= tail or len(orders) < len(data["decisions"]):
            following = data["decisions"][len(orders) : len(orders) + 1]
            prefix = extra_prefix(number)
            marker = (
                re.fullmatch(rf"d{epoch}-x(?:(\d+)-)?1", following[0]["decision_id"])
                if following
                else None
            )
            if not marker and number > tail:
                break
            target = int(marker[1] or 1) if marker else None
            _require(number <= (target or tail) <= 200)
            if "defer_interval" in snapshot:
                _require(number < sum(d["count"] for d in wave.values()))
            second = folder / f"director{epoch}{extra_suffix(number)}"
            extra = _load(second / "snapshot.json")
            count = sum(g[k] for g in extra["progress"] for k in OUTCOMES)
            finished = sorted(
                (n for n in own if n["decision_id"] in wave), key=lambda n: n["outcome_seq"]
            )
            _require(last_count < count <= len(finished))
            if "lookahead" in snapshot:
                expected = rolling(
                    snapshot,
                    wave,
                    finished[:count],
                    number,
                    approved=opening_count,
                    previous_valid=supplement_recovery.valid(finished[: max(0, last_count)]),
                )
            else:
                _require(number == 1)
                expected = supplement(snapshot, batch, finished[:count])
            device_count = supplement_recovery.devices(finished[:count])
            _require(device_count >= next_device_count)
            if "pacing" in snapshot:
                # Rebuild the cap from the sealed prefix and archived sensor sample.
                _require(expected is not None)
                prefix_rows = finished[:count]
                if snapshot.get("admission", {}).get("version") == 4:
                    prefix_rows = []
                    for node in finished[:count]:
                        if node["status"] in ("PASS","REJECT"):
                            work = folder / node["node_id"][:-2].upper()
                            result = _load(work / "outcome.json")
                            if "dimension_review" in result:
                                node = {**node,"dimension_status": result["dimension_review"]["status"]}
                        prefix_rows.append(node)
                expected = feedback.update(
                    expected,
                    snapshot,
                    prefix_rows,
                    extra["hardware"],
                    extra["pacing"]["queued"],
                    device_count,
                )
            _require(expected is not None)
            if number == recovery:
                _require(failed is not None)
                request = supplement_recovery.verify(folder, failed, extra, finished, journal)
                with _Archive(folder) as ledger:
                    _require(
                        ledger._db.execute(
                            "SELECT calls FROM charges WHERE id=?", (request,)
                        ).fetchall()
                        == [(1,)]
                    )
                expected["after_failure"] = extra["after_failure"]
            # Wall time and trial durations are observed again at consultation.
            verify_time(extra)
            if "time_budget" in extra:
                expected["time_budget"] = extra["time_budget"]
            _require(extra == expected)
            if number == recovery - 1:
                _require(number != target and "defer_interval" in snapshot)
                failed = extra
                next_device_count = device_count + snapshot["defer_interval"]
            else:
                if (
                    number == recovery
                    and not marker
                    and any(
                        r["event"] == "supplement.skipped"
                        and r.get("epoch") == epoch
                        and r.get("consultation") == number
                        for r in journal
                    )
                ):
                    break
                _require(not (second / "transport.json").exists())
                approvals = parse_batch(_load(second / "proposal.json")["text"], extra)
                if number == late:
                    _require(approvals and not marker and number >= recovery)
                    break
                _require(bool(approvals) == (number == target))
                if "defer_interval" in snapshot:
                    next_device_count = device_count + (
                        1 if approvals else snapshot["defer_interval"]
                    )
                else:
                    _require(approvals)
                register(approvals, prefix, assigned_stage=extra.get("stage"))
            last_count = count
            number += 1
        prior["nodes"] = [n for n in own if n["decision_id"] in orders]
        epoch += 1
    _require(not reopened and not refused)
    requests = sum(r["event"] == "director.request" for r in journal)
    if requests or data["start_epoch"] != 1:
        _require(
            requests == epoch - data["start_epoch"] + (data["termination"] == "director_failed")
        )
    return orders


def _bind_run(root, proof, role, task, device, meta, plan):
    record = _load(proof / (role + ".json"))
    scratch = root / "scratch" / task
    ctx = _load(scratch / "run-context.json")
    _require(record["gpu_uuid"] == device and record["workload_sha256"] == plan["workload_sha256"])
    _require(record["commit"] == meta["commit" if role == "c" else "base"])
    _require(
        record["source_sha256"]
        == record["loaded_sha256"]
        == meta["source_sha256" if role == "c" else "base_sha256"]
    )
    _require(ctx["attempt_id"] == task and ctx["run_id"] == record["run_id"])
    _require(record["raw_sha256"] == {p.name: sha(_file(p)) for p in scratch.glob("*.json")})


def _measured(site, first, work, row, node, index):
    from .council import checked_trial, description, patch_record

    root, key = site.root, node["node_id"]
    proof, build = root / ("proof-" + key), root / ("build-" + key)
    _require(row["label"] == key and row["launched"] is True and row["turn"] == 1)
    _file(root / "judge.py")
    verdict = _load(proof / "verdict.json")
    _require(
        verdict["judge_sha256"] == JUDGE_SHA256
        and verdict["formal"] is False
        and verdict["acceptance_eligible"] is False
    )
    _require(
        verdict["evidence_sha256"]
        == {k: sha(_file(proof / (k + ".json"))) for k in ("plan", *ROLES)}
    )
    reasons = [_reason(s) for s in verdict["reasons"]]
    _require(reasons == row["reasons"] and bool(reasons) == (row["status"] == "REJECT"))
    checked = checked_trial(root, dict(row, reasons=reasons))
    _require(all(node[k] == v for k, v in checked.items()))
    _require(
        all(row[k] == verdict[k] for k in ("candidate_tps", "baseline_tps", "threshold", "speedup"))
    )
    plan, meta = _load(proof / "plan.json"), _load(build / "build.json")
    _require(plan["gpu_uuid"] == site.device and plan["judge_sha256"] == JUDGE_SHA256)
    joint = "files" in meta
    _require(meta["base_sha256"] == plan["base_sha256"])
    _require(meta["source_sha256"] == plan["candidate_sha256"] == row["source_sha256"])
    proposal = _load(work / "decision1.json")
    _require(re.fullmatch("round1-call[1-4]", proposal["request"]))
    raw = _file(work / proposal["request"] / "proposal.json")
    _require(
        sha(raw)
        == proposal["response_sha256"]
        == meta["response_sha256"]
        == sha(_file(root / (key + ".json")))
    )
    decision = decode(_load(raw)["text"], max_files=3 if joint else 1)
    _require(decision["action"] == "edit" and decision == proposal["decision"])
    _require(all(node[k] == v for k, v in description(decision).items()))
    if joint:
        parts = replay_bundle(root, key, meta, decision, index=index, layer=node["layer"])
        _require(node["files"] == [r["file"] for r, _, _, _ in parts])
    else:
        name = meta["file"]
        _require(node["files"] == [name] and index[name] == meta["base_sha256"])
        source = fetch(root.parents[1] / "vllm", index, [name])[name]
        _require(
            _apply(source, decision["edits"]).encode() == _file(build / "edited.py").read_bytes()
        )
    _file(build / "candidate.patch")
    for role, task in zip(
        ROLES, (first, "UC" + work.name + "R1", "UR" + work.name + "R1"), strict=True
    ):
        _bind_run(root, proof, role, task, site.device, meta, plan)
    return patch_record(root, key)


def _recover_control(sites, controls, row, key, work=None):
    task = "UX" + key.upper()
    attempts = [s for s in sites if (s.root / "scratch" / task).exists()]
    marker = reuse_marker(work)
    if marker is not None:
        _require(not attempts and row["status"] != "BUILD_REJECT" and "recovery" in row)
        task = marker["task"]
        _require(re.fullmatch(r"UDL[A-Z][0-9]{6,9}R1", task))
        (site,) = [s for s in sites if (s.root / "scratch" / task).is_dir()]
        proof = reused_receipt(site, work, controls[site.root], marker, inspect_baseline)
        _require(row["recovery"] == proof)
        controls[site.root] = task
        return site.root
    if not attempts and "recovery" not in row:
        return None
    _require(len(attempts) == 1 and row["status"] != "BUILD_REJECT")
    site = attempts[0]
    root = site.root
    base = _load(root / ("build-" + key) / "build.json")["base"]
    expected = receipt(site, controls[root], key, base, inspect_baseline)
    _require(row["recovery"] == expected)
    controls[root] = task
    return root


def checkpoint_parents(folder, selected, sites, index):
    """Rebuild rollback order for a checkpoint, even when no summary was written."""
    controls = _controls(folder, sites)
    with _Archive(folder) as source:
        nodes = source.snapshot()["nodes"]
    own = [n for n in nodes if n["decision_id"] and n["outcome_seq"] is not None]
    records = {}
    for node in sorted(own, key=lambda n: n["outcome_seq"]):
        key = node["node_id"]
        _require(re.fullmatch(rf"{folder.name.lower()}[0-9]{{5}}r1", key))
        work = folder / key[:-2].upper()
        row = _load(work / "outcome.json")
        _require(row["status"] == node["status"])
        recovered = _recover_control(sites, controls, row, key, work)
        rollback = "UR" + key.upper()
        if key in selected:
            _require(node["status"] in ("PASS", "REJECT") and not is_fast_rejected(node))
            _require(all(node[k] == selected[key][k] for k in (
                "optimizer", "parents", "files", "principle", "summary",
                "status", "metrics", "review", "reasons",
            )))
            (site,) = [s for s in sites if (s.root / ("proof-" + key)).is_dir()]
            _require(recovered is None or recovered == site.root)
            stage = _load(work / "lineage.json")["brief"].get("stage")
            node["layer"] = stage["key"] if stage else "flat"
            records[key] = _measured(site, controls[site.root], work, row, node, index)
            if len(records) == len(selected):
                break
        if node["status"] != "BUILD_REJECT" and not is_fast_rejected(node):
            for site in sites:
                if (site.root / "scratch" / rollback / "run-context.json").is_file():
                    _require(recovered is None or recovered == site.root)
                    controls[site.root] = rollback
    _require(records.keys() == selected.keys())
    return records


def _admission_prefixes(journal):
    """Bind V3 queue depth at submission, before asynchronous director I/O starts."""
    prefixes = {}
    queued = set()
    epoch = completed = valid = previous = number = 0
    for row in journal:
        kind = row["event"]
        if kind == "director.request":
            _require(not queued)
            epoch = row["epoch"]
            completed = valid = previous = number = 0
        elif kind == "queued":
            _require(row["node"] not in queued)
            queued.add(row["node"])
        elif kind == "node.finished":
            _require(row["node"] in queued)
            queued.remove(row["node"])
            completed += 1
            valid += row["status"] in ("PASS", "REJECT")
        elif kind == "director.supplement":
            number += 1
            _require(row["epoch"] == epoch and row["consultation"] == number)
            _require(row["completed"] == completed)
            prefixes[epoch, number] = (
                len(queued),
                completed,
                valid,
                previous,
                row["device_results"],
            )
            previous = valid
    return prefixes


def _guidance(folder, sites):
    settings = _load(folder / "summary.json")
    binding = settings.get("guidance")
    scheduling = settings.get("scheduling", {})
    _require(type(scheduling) is dict)
    low_water = scheduling.get("low_water", False)
    _require(type(low_water) is bool)
    # V1 histories predate the summary version. All later summaries pin it.
    version = scheduling.get("admission_version", 1)
    _require(type(version) is int and version in admission.VERSIONS)
    _require(low_water or "admission_version" not in scheduling)
    journal = map(json.loads, _file(folder / "journal.jsonl").read_bytes().splitlines())
    if version >= 3:
        journal = list(journal)
        prefixes = _admission_prefixes(journal)
    else:
        prefixes = {}
    samples = [row for row in journal if row["event"] == "director.resources"]
    if binding is None:
        _require(not low_water and not samples and not (folder / "nsight.json").exists())
        _require(
            all(
                {"pacing", "admission", "hardware"}.isdisjoint(_load(f))
                for f in folder.glob("director*/snapshot.json")
            )
        )
        return None
    records = None
    if binding["capture"] is not None:
        name = binding["capture"]
        archived = _load(folder / "sites.json")
        by_id = {s.device: s.root for s in sites}
        records = feedback.traces(
            [
                nsys_probe.read(by_id[s["device"]], name, s["observation"], s["device"])
                for s in archived
            ]
        )
        _require(_load(folder / "nsight.json") == dict(capture=name, sites=records))
    digests = {
        path.parent.name: sha(_file(path)) for path in folder.glob("director*/snapshot.json")
    }
    _require(digests or (settings["termination"] == "time_budget" and not settings["used"]))
    _require(digests == binding["snapshots"])
    _require(Counter(v["digest"] for v in samples) == Counter(digests.values()))
    by_digest = {v["digest"]: v for v in samples}
    for key in digests:
        snap = _load(folder / key / "snapshot.json")
        pace = snap["pacing"]
        row = by_digest[digests[key]]
        _require(
            row["epoch"] == snap["round"] and row["consultation"] == snap.get("consultation", 0)
        )
        _require(all(row[k] == v for k, v in pace.items()))
        _require(("admission" in snap) == low_water)
        if low_water:
            _require(admission.version(snap["admission"], supplement="progress" in snap) == version)
        if version >= 3 and "progress" in snap:
            _require(
                prefixes.pop((snap["round"], snap["consultation"]), None)
                == (
                    pace["queued"],
                    pace["completed"],
                    pace["valid"],
                    snap["admission"]["previous_valid"],
                    pace["device_results"],
                )
            )
        _require(snap.get("nsight") == records)
        _require(pace["max_width"] == scheduling["width"])
        _require(pace["max_reserve"] == scheduling["reserve"])
        _require(snap["queue"]["devices"] == len(sites))
        feedback.project(snap)
    _require(not prefixes)
    return records


def read_council(folder: Path, sites: list[Site], index: dict[str, str]) -> tuple[dict, dict]:
    """Read only this run's own outcomes. Imported ancestors never become new evidence."""
    try:
        folder = folder.absolute()
        _require(re.fullmatch("[A-Z][0-9]{1,4}", folder.name))
        # Failed directors remain inspectable for audit, never for publishing or learning.
        data, own = _sealed(folder, audit=True)
        controls = _controls(folder, sites)
        traces = _guidance(folder, sites)
        orders = _orders(folder, data, own, index)
        patches = {}
        for node in sorted(own, key=lambda n: n["outcome_seq"]):
            key = node["node_id"]
            work = folder / key[:-2].upper()
            order, stage = orders[node["decision_id"]]
            row = _load(work / "outcome.json")
            lineage = _load(work / "lineage.json")
            brief = lineage["brief"]
            _require(node["parents"] == order["parents"] and row["status"] == node["status"])
            _require(
                all(brief[k] == order[k] for k in ("action", "count", "parents", "instructions"))
            )
            _require(brief.get("stage") == stage and brief.get("nsight") == traces)
            inputs = [p for p in node["parents"] if p != "root"]
            _require(len(inputs) == len(lineage["inputs"]))
            for parent, digest in zip(inputs, lineage["inputs"], strict=True):
                if parent in patches:
                    _require(digest == patches[parent]["sha256"])
                elif parent in data.get("resume_parents", {}):
                    _require(digest == data["resume_parents"][parent])
            rollback = "UR" + work.name + "R1"
            recovered = _recover_control(sites, controls, row, key, work)
            if row.get("fast_rejected") is True:
                # Keep the assignment for accounting, without a patch or a new control.
                _require(is_fast_rejected(node) and node["reasons"] == row["reasons"])
                for site in sites:
                    _require(not (site.root / ("proof-" + key)).exists())
                    _require(not (site.root / "scratch" / rollback).exists())
                continue
            if "dimension_review" in row or (work / "dimensions.json").exists():
                from .dimension_review import verify_saved

                (bound,) = [s for s in sites if (s.root / "scratch" / rollback).is_dir()]
                verify_saved(bound.root, work, row, 1, controls[bound.root], bound.device)
            if node["status"] in ("PASS", "REJECT"):
                (site,) = [s for s in sites if (s.root / ("proof-" + key)).exists()]
                _require(recovered is None or recovered == site.root)
                if stage:
                    _require(node["files"] and set(node["files"]) <= set(stage["eligible_files"]))
                else:
                    _require(len(node["files"]) == 1)
                patches[key] = _measured(site, controls[site.root], work, row, node, index)
                if "kernel_probe" in row and row["kernel_probe"] != {"state": "unverified"}:
                    from .attest import attest_node

                    _require(attest_node(site.root, work, key, run=None) == row["kernel_probe"])
                controls[site.root] = rollback
            else:
                _require(not node["metrics"] and node["review"] is None)
                if node["status"] == "INVALID":
                    for site in sites:
                        if (site.root / "scratch" / rollback / "run-context.json").is_file():
                            _require(recovered is None or recovered == site.root)
                            controls[site.root] = rollback
                # Only project approved, matching diagnostic codes. Never reuse failed edit text.
                _require(node["reasons"] == row["reasons"])
                codes = _feedback(row, {})["reasons"]
                node.update(
                    principle="Unavailable",
                    summary="Unavailable",
                    files=[],
                    reasons=codes or [node["status"]],
                )
        return dict(data, nodes=own, transitions=transition_records(data)), patches
    except (
        OSError,
        AttributeError,
        RecursionError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        sqlite3.Error,
        subprocess.SubprocessError,
        _Invalid,
    ) as exc:
        raise ValueError("invalid council history") from exc
