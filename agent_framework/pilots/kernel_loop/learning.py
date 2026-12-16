"""C13. Read-only, scope-matched accounting for council memory.

Trust the same site and frozen judge as recall. Never run a candidate, call a
model, write to the memory index or select trials by outcome.
"""

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from .dispatch import Site
from .library import MAX_RUNS, digest, scope_key
from .memory import deliveries, is_fast_rejected
from .observe import sha
from .planner import catalog
from .recall import _file, _load, read_council
from .resilience import SEALED_TERMINATIONS, opening_epoch
from .trace_archive import director_request

_RUN = re.compile(r"[A-Z][0-9]{1,4}")
_HASH = re.compile("[0-9a-f]{64}")
_ROLES = ("director", "optimizer")
_GROUPS = ("disabled", "enabled", "cold", "replayed", "resumed")
_INVALID = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    AttributeError,
    IndexError,
    RecursionError,
    subprocess.SubprocessError,
)


def _require(ok):
    if not ok:
        raise ValueError("inconsistent learning evidence")


@dataclass
class _Tree:
    path: Path
    scope: str
    index: dict
    state: dict
    patches: dict
    summary: dict
    events: list

    @property
    def policy(self):
        return self.summary["memory"]


def _open(folder, sites):
    summary = _load(folder / "summary.json")
    policy = _load(folder / "memory-policy.json")
    _require(policy == summary["memory"] and type(policy["enabled"]) is bool)
    _require(summary["termination"] in SEALED_TERMINATIONS)
    archived = _load(folder / "sites.json")
    by_device = {s.device: s for s in sites}
    _require(len(archived) == len(sites) == len(by_device))
    _require(set(by_device) == {v["device"] for v in archived})
    group = []
    index = workload = None
    for record in archived:
        root = by_device[record["device"]].root
        name = record["observation"]
        _require(re.fullmatch("[A-Z][0-9]{1,8}", name) and record["baseline"] == "UB" + name)
        site = Site(root, record["device"], name, record["baseline"])
        group.append(site)
        inputs = _load(root / name / "observation.json")["inputs"]
        inputs = {k: v for k, v in inputs.items() if k != "bin/run.py"}
        _require(workload is None or workload == inputs)
        workload = inputs
        local = catalog(root, site.first, root.parents[1] / "vllm")
        index = local if index is None else {k: v for k, v in index.items() if local.get(k) == v}
    scope = scope_key(group, workload, index, "current_layer" in summary)
    _require(policy["scope"] == (scope if policy["enabled"] else None))
    refs = policy["recalled"]
    _require(type(refs) is list and len(refs) == len(set(refs)) <= MAX_RUNS)
    _require(not refs or policy["enabled"])
    state, patches = read_council(folder, sites, index)
    _require(state["run_id"] == folder.name and state["used"] == len(state["nodes"]))
    events = list(map(json.loads, _file(folder / "journal.jsonl").read_bytes().splitlines()))
    _require([r["run"] for r in events if r["event"] == "memory.replayed"] == refs)
    _require(events and type(events[-1]["ts_ns"]) is int)
    measured = {
        n["node_id"]
        for n in state["nodes"]
        if n["status"] in ("PASS", "REJECT") and not is_fast_rejected(n)
    }
    _require(set(patches) == measured)
    return _Tree(folder, scope, index, state, patches, summary, events)


def _epoch(key):
    return int(re.fullmatch(r"d([1-9][0-9]*)-.*", key)[1])


def _has_retry_receipt(folder, base):
    """A timeout can leave a snapshot, but no evidence of a second API call."""
    receipts = ("role.json", "request.json", "proposal.json", "transport.json")
    return any(
        (path / name).exists()
        for pattern in (f"failed-{base}-*", f"{base}-attempt*")
        for path in folder.glob(pattern)
        for name in receipts
    )


def _requests(tree):
    """Bind API calls and node completions to the same accounting windows."""
    nodes = {n["node_id"]: n for n in tree.state["nodes"]}
    periods, calls, closed, results = {}, {}, set(), {}
    selection = {}
    unpaid_deadline = None
    folders = {}
    first = opening_epoch(tree.summary, tree.events)
    current = first - 1
    for row in tree.events:
        kind, stamp = row["event"], row["ts_ns"]
        _require(type(stamp) is int and 0 < stamp <= tree.events[-1]["ts_ns"])
        if kind == "director.request":
            current += 1
            _require(type(row["epoch"]) is int and row["epoch"] == current)
            periods[current] = stamp
            base = f"director{current}"
            attempt = 0
            director_started = legacy_retry = False
        elif kind in ("director.retry", "director.validation_retry"):
            _require(periods and row["epoch"] == current and not legacy_retry)
            key = director_request(base, attempt)
            attempt += 1
            if kind == "director.retry" and row["reason"] == "CapacityTimeout":
                # Waiting for capacity can time out before a billable call starts.
                _require(key not in calls)
                continue
            _require(key in closed)
            suffix = f"val{row['attempt'] + 1}" if kind == "director.validation_retry" else attempt
            folders[key] = f"failed-{base}-{suffix}"
        elif (kind == "director.unassigned" and row["consultation"] == 0
              and row["proposal_sha256"] is None):
            _require(tree.summary["termination"] == "time_budget" and row["epoch"] == current)
            unpaid_deadline = current
        elif kind == "memory.selected":
            _require(row["epoch"] not in selection)
            selection[row["epoch"]] = row
        elif kind == "api.start":
            key = row["request"]
            _require(periods and key not in calls)
            if row["role"] == "director":
                epoch = current
                if key == director_request(base, attempt):
                    _require(not legacy_retry)
                    folders[key] = base
                elif key == base and attempt:
                    # Before attempt IDs, a wait-only retry kept the original name.
                    # A second primary receipt would make that attribution ambiguous.
                    # Supplements have independent IDs, clocks and receipts.
                    _require(not director_started and not _has_retry_receipt(tree.path, base))
                    legacy_retry = True
                else:
                    _require(re.fullmatch(rf"{base}-extra[0-9]*", key))
                director_started = True
            else:
                match = re.fullmatch(r"([A-Z][0-9]{6,9})/round1-call[1-4]", key)
                _require(match and row["role"] == "optimizer")
                epoch = _epoch(nodes[match[1].lower() + "r1"]["decision_id"])
            _require(epoch == current)
            calls[key] = (epoch, row["role"], stamp)
        elif kind == "api.end":
            key = row["request"]
            epoch, role, start = calls[key]
            _require(
                key not in closed
                and start <= stamp
                and role == row["role"]
                and epoch == current
            )
            closed.add(key)
        elif kind == "node.finished":
            label = row["node"]
            _require(periods and label not in results)
            _require(_epoch(nodes[label]["decision_id"]) == current)
            results[label] = row["status"]
    _require(results == {key: n["status"] for key, n in nodes.items()})
    _require(calls.keys() == closed and len(calls) == tree.state["costs"]["calls"])
    if not periods and tree.summary["termination"] == "time_budget":
        # A deadline during setup produces no exposure or trial samples.
        _require(not selection and not nodes and not calls)
        return
    _require(periods and selection.keys() == (periods.keys() if tree.policy["enabled"] else set()))
    periods[first] = tree.events[0]["ts_ns"]
    ends = list(periods.values())[1:] + [tree.events[-1]["ts_ns"]]
    for (number, start), end in zip(periods.items(), ends, strict=True):
        _require(end > start)
        wave = [
            (key, role, folders.get(key, key))
            for key, (epoch, role, _) in calls.items()
            if epoch == number
        ]
        if number == unpaid_deadline and not wave:
            # The shared-slot wait expired before any API exposure.
            continue
        _require(number == unpaid_deadline or any(folder == f"director{number}" for _, _, folder in wave))
        yield number, end - start, wave, selection.get(number)


def _exposure(tree, epoch, sources, chosen, calls):
    """Reconstruct both deliveries from the preceding sealed waves only."""
    snapshot = _load(tree.path / f"director{epoch}" / "snapshot.json")
    stage = snapshot.get("stage")
    layer = stage["key"] if stage else "flat"
    expected, external, methods = {}, {}, {}
    if chosen:
        prior = {
            "run_id": tree.path.name,
            "decisions": [d for d in tree.state["decisions"] if _epoch(d["decision_id"]) < epoch],
            "nodes": [n for n in tree.state["nodes"] if _epoch(n["decision_id"]) < epoch],
        }

        def materialize(history):
            return deliveries(prior, tree.patches, history, stage, tree.index)

        expected = dict(zip(_ROLES, materialize(sources), strict=True))
        local = dict(zip(_ROLES, materialize([]), strict=True)) if sources else expected
        for role, package in expected.items():
            _require(chosen[role] == package.receipt())
            external[role] = local[role].payload != package.payload
            methods[role] = [
                {k: m[k] for k in ("skill_id", "sha256", "lines")}
                for m in package.read(role)["methods"]
            ]
    stats = Counter()
    versions = set()
    for key, role, folder in calls:
        path = tree.path / folder
        receipt, request = _load(path / "role.json"), _load(path / "request.json")
        _require(receipt.get("request", folder) == key)
        _require(receipt["role"] == role and _HASH.fullmatch(receipt["skill_sha256"]))
        _require(_HASH.fullmatch(request["prompt_sha256"]))
        if "prompt_sha256" in receipt:
            _require(receipt["prompt_sha256"] == request["prompt_sha256"])
        else:
            stats["legacy_calls"] += 1
        versions.add((role, receipt["skill_sha256"], digest(request["model"])))
        if chosen:
            _require(receipt["memory"] == chosen[role])
            _require(_load(path / "memory.json") == expected[role].read(role))
        else:
            _require("memory" not in receipt and not (path / "memory.json").exists())
        failed = (path / "transport.json").exists()
        _require(failed != (path / "proposal.json").exists())
        if failed:
            _require(_load(path / "transport.json")["billing"] == "unconfirmed")
            stats["unconfirmed_calls"] += 1
        elif external.get(role):
            stats[role + "_history_calls"] += 1
        stats[role + "_calls"] += 1
    return layer, methods, sorted(versions), stats, expected


def _implementation(scope, node, patch):
    _require(patch["technique"] and _HASH.fullmatch(patch["source_sha256"]))
    files = patch["files"] if "files" in patch else [patch["file"]]
    _require(files == node["files"] and _HASH.fullmatch(patch["sha256"]))
    return digest([scope, node["layer"], files, patch["technique"]["base"], patch["source_sha256"]])


def _samples(tree, epoch, layer, expected, historic, delivered):
    examples = set()
    if delivered and expected:
        examples = {v["reference"] for v in expected["optimizer"].read("optimizer")["lessons"]}
    prior = {
        _implementation(tree.scope, n, patches[n["node_id"]])
        for state, patches in historic
        for n in state["nodes"]
        if n["node_id"] in patches and n["review"]["verdict_sha256"] in examples
    }
    for node in tree.state["nodes"]:
        if _epoch(node["decision_id"]) != epoch:
            continue
        _require(node["layer"] == layer)
        key, status = node["node_id"], node["status"]
        row = {"node": key, "status": status}
        if is_fast_rejected(node):
            row["fast_rejected"] = True
        elif status in ("PASS", "REJECT"):
            proof = node["review"]
            _require(proof["replayed"] is True and proof["status"] == status)
            patch = tree.patches[key]
            identity = _implementation(tree.scope, node, patch)
            _require(_HASH.fullmatch(proof["verdict_sha256"]))
            row.update(
                verdict_sha256=proof["verdict_sha256"],
                patch_sha256=patch["sha256"],
                implementation=identity,
                speedup=node["metrics"]["speedup"],
                threshold=node["metrics"]["threshold"],
                repeated_example=identity in prior,
            )
        yield row


def _waves(tree, archive):
    sources = []
    for ref in tree.policy["recalled"]:
        other = archive[ref]
        _require(other.scope == tree.scope and other.policy["enabled"])
        _require(other.events[-1]["ts_ns"] < tree.events[0]["ts_ns"])
        sources.append((other.state, other.patches))
    inherited = bool(tree.summary.get("resume_parents"))
    mode = "disabled" if not tree.policy["enabled"] else "replayed" if sources else "cold"
    if inherited and mode == "cold":
        mode = "resumed"
    evidence = {
        name: sha(_file(tree.path / name)) for name in ("summary.json", "journal.jsonl", "tree.db")
    }
    for epoch, elapsed, calls, chosen in _requests(tree):
        layer, methods, versions, stats, deliveries_by_role = _exposure(
            tree, epoch, sources, chosen, calls
        )
        samples = list(
            _samples(
                tree, epoch, layer, deliveries_by_role, sources, stats["optimizer_history_calls"]
            )
        )
        yield {
            "run": tree.path.name,
            "scope": tree.scope,
            "epoch": epoch,
            "archive_sha256": evidence,
            "sources": tree.policy["recalled"],
            "layer": layer,
            "mode": mode,
            "inherited_parents": inherited,
            "elapsed_ns": elapsed,
            "api": dict(stats),
            "methods": methods,
            "context": digest(
                [
                    # Actual elapsed time is an outcome, not a scheduling parameter.
                    {k: v for k, v in tree.summary["scheduling"].items() if k != "elapsed_s"},
                    versions,
                    "guidance" in tree.summary,
                    bool(tree.summary.get("guidance", {}).get("capture")),
                    any(n["history"] for n in tree.summary["nodes"]),
                ]
            ),
            "receipts": {r: d.receipt()["sha256"] for r, d in deliveries_by_role.items()},
            "samples": samples,
        }


def _ratio(a, b):
    return round(a / b, 6) if b else None


def _totals(waves):
    trials = [n for w in waves for n in w["samples"]]
    status = Counter(n["status"] for n in trials)
    checked = [n for n in trials if "verdict_sha256" in n]
    valid = len(checked)
    elapsed = sum(w["elapsed_ns"] for w in waves)
    requests = Counter()
    for w in waves:
        requests.update(w["api"])
    calls = requests["director_calls"] + requests["optimizer_calls"]
    return {
        "runs": len({w["run"] for w in waves}),
        "waves": len(waves),
        "assigned": len(trials),
        "valid": valid,
        "passed": status["PASS"],
        "build_rejected": status["BUILD_REJECT"],
        "invalid": status["INVALID"],
        "distinct_verdicts": len({n["verdict_sha256"] for n in checked}),
        "distinct_implementations": len({n["implementation"] for n in checked}),
        "repeated_examples": sum(n["repeated_example"] for n in checked),
        "median_speedup": median(n["speedup"] for n in checked) if checked else None,
        "median_margin": median(n["speedup"] - n["threshold"] for n in checked)
        if checked
        else None,
        "wall_s": round(elapsed / 1e9, 6),
        "valid_per_hour": _ratio(valid * 3600 * 10**9, elapsed),
        "valid_pct": _ratio(valid * 100, len(trials)),
        "pass_pct": _ratio(status["PASS"] * 100, valid),
        "build_reject_pct": _ratio(status["BUILD_REJECT"] * 100, len(trials)),
        "calls": calls,
        "calls_per_valid": _ratio(calls, valid),
        **{
            k: requests[k]
            for k in (
                "director_history_calls",
                "optimizer_history_calls",
                "unconfirmed_calls",
                "legacy_calls",
            )
        },
    }


def _contrast(left, right, groups, rows):
    a, b = groups[left], groups[right]
    limits = []
    if not a["runs"] or not b["runs"]:
        limits.append("missing_group")
    elif min(a["runs"], b["runs"]) < 2:
        limits.append("single_run")
    if not a["valid"] or not b["valid"]:
        limits.append("no_valid_verdict")
    if a["legacy_calls"] or b["legacy_calls"]:
        limits.append("legacy_receipts")
    if left == "replayed" and not a["optimizer_history_calls"]:
        limits.append("no_external_worker_exposure")
    selected = [r for r in rows if r["mode"] in (left, right) or left == "enabled"]
    if len({r["context"] for r in selected}) > 1:
        limits.append("different_run_context")
    if len({digest(r["methods"]) for r in selected if r["methods"]}) > 1:
        limits.append("different_method_selection")
    fields = (
        "valid_per_hour",
        "valid_pct",
        "pass_pct",
        "build_reject_pct",
        "calls_per_valid",
        "median_speedup",
        "median_margin",
    )
    return {
        "difference": {
            k: round(a[k] - b[k], 6) if a[k] is not None and b[k] is not None else None
            for k in fields
        },
        "limitations": limits,
        "causal": False,
    }


def _stratum(scope, layer, rows):
    groups = {
        g: _totals(
            [w for w in rows if w["mode"] == g or g == "enabled" and w["mode"] != "disabled"]
        )
        for g in _GROUPS
    }
    return {
        "scope": scope,
        "layer": layer,
        "groups": groups,
        "enabled_minus_disabled": _contrast("enabled", "disabled", groups, rows),
        "replayed_minus_cold": _contrast("replayed", "cold", groups, rows),
    }


def verification_options(stratum):
    """Return numeric gaps for a director. No experiments, prompts or budget authority."""
    groups = stratum["groups"]
    return {
        "missing_groups": [g for g in ("disabled", "cold", "replayed") if not groups[g]["runs"]],
        "valid_runs_needed": [
            g for g in ("disabled", "cold", "replayed") if not groups[g]["valid"]
        ],
        "check_external_delivery": not groups["replayed"]["optimizer_history_calls"],
        "matched_retests": groups["replayed"]["repeated_examples"],
        "advisory_only": True,
    }


def report(directory, sites):
    """Include every council in one archive. Reject both sides of reused verdicts."""
    directory = Path(directory).absolute()
    _require(directory.resolve() == directory and directory.is_dir() and sites)
    _require(all(re.fullmatch("[A-Z][0-9]{1,8}", s.observation) for s in sites))
    archive, excluded, proofs = {}, {}, defaultdict(set)
    for folder in sorted(directory.iterdir()):
        if not _RUN.fullmatch(folder.name) or not folder.is_dir():
            continue
        if folder.is_symlink() or not (folder / "summary.json").is_file():
            excluded[folder.name] = "not_sealed"
            continue
        try:
            tree = _open(folder, sites)
            archive[folder.name] = tree
            for node in tree.state["nodes"]:
                if node["node_id"] in tree.patches:
                    proofs[node["review"]["verdict_sha256"]].add(folder.name)
        except _INVALID:
            excluded[folder.name] = "unverified_tree"
    for owners in proofs.values():
        if len(owners) > 1:
            excluded.update(dict.fromkeys(owners, "reused_verdict"))
    waves = []
    for name, tree in sorted(archive.items(), key=lambda kv: kv[1].events[-1]["ts_ns"]):
        if name in excluded:
            continue
        try:
            _require(not excluded.keys() & set(tree.policy["recalled"]))
            checked = list(_waves(tree, archive))
            waves.extend(checked)
        except _INVALID:
            excluded[name] = "unverified_exposure"
    strata = defaultdict(list)
    for wave in waves:
        strata[wave["scope"], wave["layer"]].append(wave)
    batches = [_stratum(scope, layer, rows) for (scope, layer), rows in sorted(strata.items())]
    for entry in batches:
        entry["options"] = verification_options(entry)
    return {
        "version": 1,
        "causal": False,
        "excluded": excluded,
        "limitations": [
            "observational",
            "dependent_runs",
            "unknown_token_and_billing_cost",
            "delivery_is_not_adoption",
        ],
        "strata": batches,
        "waves": waves,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--site", nargs=3, action="append", required=True, metavar=("ROOT", "UUID", "OBSERVATION")
    )
    args = parser.parse_args()
    try:
        sites = [Site(Path(root).resolve(), device, obs, "") for root, device, obs in args.site]
        print(json.dumps(report(args.directory.resolve(), sites), sort_keys=True, allow_nan=False))
    except _INVALID:
        parser.error("unavailable learning evidence")


if __name__ == "__main__":
    main()
