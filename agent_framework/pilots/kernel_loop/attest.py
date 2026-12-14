"""Confirm generated entry points in a separate Kineto recording after timing."""

import argparse
import os
import re
from pathlib import Path

from .audit import audit
from .observe import event, launch, save, sha
from .planner import load
from .profile import rank


def hits(names, prof):
    return {
        sym: sum(
            row["n"]
            for row in prof["kernels"]
            if re.search(r"(?<!\w)" + re.escape(sym) + r"(?!\w)", row["name"])
        )
        for sym in names
    }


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
        file = repo / meta["file"]
        if (
            file.resolve() != file
            or not file.is_relative_to(repo)
            or sha(file) != row["source_sha256"]
        ):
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
    args = parser.parse_args()
    os.umask(0o077)
    attest(args.root.resolve(), args.name)
