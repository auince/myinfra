"""Offline C11/C12 coverage of one sealed council.

Without sites only the ledger's own claims are counted. Supplying every site
requires complete council replay, including its frozen judge and any referenced
independent traces. Counts are per child unless explicitly labelled. A merge
denotes a two-parent assignment. Semantic adoption is outside this report.
No model, candidate, compiler, profiler or accelerator is launched.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from .attest import replay_node
from .coordinator import _outcome
from .dispatch import Site
from .evidence import artifacts
from .layers import LAYERS
from .memory import is_fast_rejected
from .observe import sha
from .planner import catalog
from .recall import _file, _load, _sealed, read_council
from .roles import validate_directive
from .verifier import _digest

_LAYERS = tuple(layer.key for layer in LAYERS)


def _check(condition):
    if not condition:
        raise ValueError("inconsistent coverage evidence")


def _reviewed(node):
    return node["status"] in ("PASS", "REJECT") and not is_fast_rejected(node)


def _lineage(data, own):
    """Validate cross-links even for a ledger-only report. Exclude imported trials."""
    orders = {}
    for row in data["decisions"]:
        decision = {k: v for k, v in row.items() if k not in ("decision_id", "layer")}
        orders[row["decision_id"]] = validate_directive(decision)
    assigned = Counter(n["decision_id"] for n in own)
    _check(assigned == Counter({key: item["count"] for key, item in orders.items()}))
    nodes = {n["node_id"]: n for n in data["nodes"]}
    _check(nodes["root"]["status"] == "BASELINE")
    proofs = set()
    for n in own:
        key, status = n["node_id"], n["status"]
        # A skipped rollback has no judge threshold or verdict. Its dispatch still counts.
        if not is_fast_rejected(n):
            _outcome(key, status, n["metrics"], n["reasons"], n["review"])
        _check(n["parents"] == orders[n["decision_id"]]["parents"])
        for parent in n["parents"]:
            p = nodes[parent]
            _check(parent == "root" or _reviewed(p))
            _check(p["outcome_seq"] < n["outcome_seq"])
        files = n["files"]
        _check(type(files) is list and len(set(files)) == len(files))
        if _reviewed(n):
            proof = n["review"]["verdict_sha256"]
            _check(files and proof not in proofs)
            proofs.add(proof)
    return {key for key, n in nodes.items() if n["history"]}


def _branches(rows, imported):
    children = Counter(parent for n in rows for parent in n["parents"])
    merges = [n for n in rows if len(n["parents"]) == 2]
    return {
        "nodes": len(rows),
        "fork_points": sum(count >= 2 for count in children.values()),
        "max_children": max(children.values(), default=0),
        "distinct_non_root_parents": len(children.keys() - {"root"}),
        "non_root_children": sum("root" not in n["parents"] for n in rows),
        "imported_parent_children": sum(bool(imported.intersection(n["parents"])) for n in rows),
        "merges": len(merges),
        "local_parent_merges": sum(imported.isdisjoint(n["parents"]) for n in merges),
        "multi_file": sum(len(n["files"]) >= 2 for n in rows),
        "multi_file_merges": sum(len(n["files"]) >= 2 for n in merges),
    }


def _index(folder, sites):
    """Reconstruct the intersection at the recorded observations, as in council.run."""
    roots = {s.device: s.root for s in sites}
    _check(len({r.parents[1] for r in roots.values()}) == 1)
    index = None
    for record in _load(folder / "sites.json"):
        root = roots[record["device"]]
        obs = record["observation"]
        _check(re.fullmatch("[A-Z][0-9]{1,8}", obs) and record["baseline"] == "UB" + obs)
        local = catalog(root, "UB" + obs, root.parents[1] / "vllm")
        index = local if index is None else {k: v for k, v in index.items() if local.get(k) == v}
    _check(index is not None)
    return index


def _objects(root, work, key, row):
    """Join trace hits to *the same* cubin symbol. A module name is insufficient."""
    objects = artifacts(root, "UC" + key.upper(), key)
    _check(_digest(objects) == _digest(row["artifacts"]))
    names = {hashlib.sha256(k.encode()).hexdigest() for k in objects["new_symbols"]}
    compiled = {hashlib.sha256(v["symbol"].encode()).hexdigest() for v in objects["compiled"]}
    _check(compiled <= names)
    result = Counter(
        new_symbols=int(bool(names)),
        cubin=int(bool(compiled)),
        native_module=int(bool(objects.get("native_objects"))),
    )
    probe = row.get("kernel_probe", {})
    state = probe.get("state")
    if state in ("observed", "unmatched"):
        # read_council already reconstructed the entire receipt with run=None.
        path = _file(work / "kernel-attestation.json")
        _check(sha(path) == probe["receipt_sha256"])
        receipt = _load(path)
        _check(receipt["artifacts_sha256"] == _digest(objects))
        counts = receipt["counts"]
        _check(names and counts.keys() == names)
        _check(all(type(count) is int and count >= 0 for count in counts.values()))
        hits = {name for name, count in counts.items() if count}
        _check(receipt["trace_sha256"] == probe["trace_sha256"])
        _check(bool(hits) == (state == "observed"))
        for field, value in (
            ("symbols", len(names)),
            ("matched", len(hits)),
            ("invocations", sum(counts.values())),
        ):
            _check(type(probe[field]) is int and probe[field] == value)
        result.update(
            trace=1,
            trace_hit=int(bool(hits)),
            trace_miss=int(not hits),
            cubin_and_same_symbol_hit=int(bool(compiled & hits)),
        )
    elif names:
        _check(state in (None, "unverified"))
        result["trace_unverified" if state else "trace_missing"] = 1
    else:
        _check(state in (None, "no_new_symbols"))
    return result


def _replay(folder, sites, own, reviewed):
    before = {
        n["node_id"]: sha(_file(folder / n["node_id"][:-2].upper() / "outcome.json")) for n in own
    }
    data, patches = read_council(folder, sites, _index(folder, sites))
    _check(patches.keys() == {n["node_id"] for n in reviewed})
    _check([n for n in data["nodes"] if _reviewed(n)] == reviewed)
    totals = Counter()
    recovered = 0
    for n in data["nodes"]:
        key = n["node_id"]
        work = folder / key[:-2].upper()
        row = _load(work / "outcome.json")
        _check(sha(_file(work / "outcome.json")) == before[key])
        recovered += "recovery" in row
        if not _reviewed(n):
            continue
        (site,) = [s for s in sites if (s.root / ("proof-" + key)).exists()]
        _check(row["status"] == n["status"] and row["label"] == key)
        probe = row.get("kernel_probe", {})
        if probe.get("state") in ("observed", "unmatched"):
            _check(_digest(replay_node(site.root, work, key)) == _digest(probe))
        else:
            _check(not os.path.lexists(work / "kernel-attestation.json"))
        totals.update(_objects(site.root, work, key, row))
    return {
        "paired_rollbacks": len(reviewed),
        "kernel_replay": (
            "no_new_symbols"
            if not totals["new_symbols"]
            else "incomplete"
            if totals["trace"] < totals["new_symbols"]
            else "replayed"
        ),
        "recovered_controls": recovered,
        "objects_and_traces": {
            name: totals[name]
            for name in (
                "new_symbols",
                "cubin",
                "native_module",
                "trace",
                "trace_hit",
                "trace_miss",
                "trace_missing",
                "trace_unverified",
                "cubin_and_same_symbol_hit",
            )
        },
    }


def report(directory, sites=()):
    """Return only aggregate observations. Never downgrade a failed site replay."""
    try:
        folder = Path(directory).absolute()
        _check(re.fullmatch("[A-Z][0-9]{1,4}", folder.name))
        data, own = _sealed(folder)
        imported = _lineage(data, own)
        reviewed = [n for n in own if _reviewed(n)]
        site_results = _replay(folder, sites, own, reviewed) if sites else None
        layered = "current_layer" in data
        stages = {}
        for layer in _LAYERS if layered else ("flat",):
            nodes = [n for n in own if n["layer"] == layer]
            stages[layer] = {
                "directives": sum(d["layer"] == layer for d in data["decisions"]),
                "assigned": len(nodes),
                "reviewed": sum(_reviewed(n) for n in nodes),
                "passed": sum(n["status"] == "PASS" for n in nodes),
            }
        return {
            "version": 1,
            "termination": data["termination"],
            "acceptance_eligible": False,
            "evidence": "site_replay" if sites else "ledger_observations_only",
            "assignments": _branches(own, imported),
            "reviewed": _branches(reviewed, imported),
            "layers": stages,
            "layers_with_assignments": sum(s["assigned"] > 0 for s in stages.values())
            if layered
            else 0,
            "layers_with_reviews": sum(s["reviewed"] > 0 for s in stages.values())
            if layered
            else 0,
            "site_replay": site_results,
        }
    except Exception:  # noqa: BLE001 - never relay evidence paths or judge diagnostics
        raise ValueError("unavailable coverage evidence") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--site", nargs=3, action="append", default=[], metavar=("ROOT", "UUID", "OBSERVATION")
    )
    args = parser.parse_args()
    try:
        sites = [Site(Path(p).resolve(), device, obs, "") for p, device, obs in args.site]
        print(json.dumps(report(args.directory, sites), sort_keys=True, allow_nan=False))
    except (ValueError, OSError, RuntimeError):
        parser.error("unavailable coverage evidence")


if __name__ == "__main__":
    main()
