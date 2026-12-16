"""Consume only missing, identity-bound dimension tickets. No optimizer or score selection."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dimension_queue as queue
from . import dimensions
from . import verifier as v
from .observe import TrialFailed, event, launch, save
from .resilience import SEALED_TERMINATIONS


def _check(ok):
    if not ok:
        raise ValueError("unverified supplemental evidence")


def _site(root, observation):
    _check(re.fullmatch("[A-Z][0-9]{1,8}", observation))
    record = v._load(v._folder(root / observation) / "observation.json")
    names = {
        "bin/" + k
        for k in (
            "requests.json",
            "holdout.json",
            "queue-plan.json",
            "reference.json",
            "run.py",
            "trial.py",
            "tracing.py",
        )
    } | {"judge.py", "extract.py"}
    _check(record["baseline"] == "UB" + observation and set(record["inputs"]) == names)
    _check(all(v._sha(root / name) == digest for name, digest in record["inputs"].items()))
    v._pins(root)


def _verify_ticket(folder, original):
    saved = v._load(folder / "dimensions.json")
    _check(v._digest(saved) == v._digest(original))
    jobs = queue.plan(original)
    ticket = v._load(folder / "dimension-retest.json")
    expected = dict(
        version=1,
        requested=jobs,
        dimensions_sha256=v._sha(folder / "dimensions.json"),
        **{k: original[k] for k in ("evidence_sha256", "binding_sha256", "task_sha256")},
    )
    _check(jobs and v._digest(ticket) == v._digest(expected))
    return jobs


def _collect(root, label, tasks, device, requested):
    replacements = {
        role: dimensions.PREFIX[role] + label.upper() for role in v.ROLES if role in requested
    }
    value = dimensions.assess(root, label, *tasks, device, replacements=replacements)
    value["requested"] = requested
    return value


def replay(folder, root, label, tasks, device):
    """Re-read original and supplemental raw records. No device or API is accessed."""
    original = dimensions.assess(root, label, *tasks, device)
    requested = _verify_ticket(folder, original)
    extra = _collect(root, label, tasks, device, requested)
    saved = v._load(folder / "supplemental.json")
    if "dimension_task_sha256" in extra and "dimension_task_sha256" not in saved:
        # Legacy mixed-role receipts have no per-axis hashes. Check the freshly
        # reconstructed bindings first, then require byte-equivalent scores
        # under the old digest. Never re-run the old pooled scoring algorithm.
        queue.merge(original, extra, requested)
        del extra["dimension_task_sha256"]
        extra["evidence_sha256"] = v._digest(
            [extra["binding_sha256"], extra["task_sha256"], extra["dimensions"]]
        )
    _check(v._digest(extra) == v._digest(saved))
    merged = queue.merge(original, extra, requested)
    _check(v._digest(merged) == v._digest(v._load(folder / "dimensions-final.json")))
    return merged


def consume(folder, root, label, tasks, device, observation, *, stops=(), run=launch):
    """One additional isolated invocation per missing role, with a single-use claim."""
    original = dimensions.assess(root, label, *tasks, device)
    requested = _verify_ticket(folder, original)
    _site(root, observation)
    dimensions._build(root, label, checkout="c" in requested)
    jobs = {r: dimensions.PREFIX[r] + label.upper() for r in v.ROLES if r in requested}
    for task in jobs.values():
        _check(
            not os.path.lexists(root / (task + ".control"))
            and not os.path.lexists(root / "scratch" / task)
        )
    if any(p.exists() for p in stops):
        return None
    save(
        folder / "retest-started.json",
        dict(requested=requested, ticket_sha256=v._sha(folder / "dimension-retest.json")),
    )
    for role, task in jobs.items():
        if any(p.exists() for p in stops):
            return None
        _site(root, observation)
        event(folder, "dimension.start", role=role, dimensions=requested[role])
        try:
            if role == "c":
                run(root, task, root / ("checkout-" + label))
            else:
                run(root, task)
        except TrialFailed:
            event(folder, "dimension.failed", role=role)
            return None
        event(folder, "dimension.end", role=role)
    _site(root, observation)
    extra = _collect(root, label, tasks, device, requested)
    merged = queue.merge(original, extra, requested)
    save(folder / "supplemental.json", extra)
    save(folder / "dimensions-final.json", merged)
    return replay(folder, root, label, tasks, device)


def record(folder, root, label, tasks, device, observation, *, stops=(), execute=True):
    """Score original evidence, persist even the failures, and optionally consume a ticket."""
    original = dimensions.assess(root, label, *tasks, device)
    requested = queue.enqueue(folder, original)
    merged = None
    if requested and execute:
        try:
            merged = consume(folder, root, label, tasks, device, observation, stops=stops)
        except (ValueError, v._Invalid, KeyError, TypeError):
            event(folder, "dimension.unverified")
            # Only keep the original if its complete binding still matches.
            fresh = dimensions.assess(root, label, *tasks, device)
            _verify_ticket(folder, fresh)
            _check(
                v._digest(original) == v._digest(fresh)
                and not os.path.lexists(folder / "dimensions-final.json")
            )
    stats = merged or original
    return dict(
        status={k: stats["dimensions"][k]["status"] for k in dimensions.KEYS},
        requested=requested,
        completed=merged is not None,
        evidence_sha256=stats["evidence_sha256"],
        formal=False,
        acceptance_eligible=False,
    )


def backfill(runs, sites, output, *, limit=0):
    """One serialized queue per site, for complete, terminal trees only."""
    from .dimension_report import iter_trials

    _check(type(limit) is int and 0 <= limit <= 200 and sites and runs)
    _check(
        output.resolve() == output.absolute()
        and len(set(runs)) == len(runs)
        and len({r.name for r in runs}) == len(runs)
    )
    for p in [*runs, *sites]:
        _check(
            p.resolve(strict=True) == p
            and not p.is_relative_to(output)
            and not output.is_relative_to(p)
        )
    from .recall import _sealed

    plans = {}
    for tree in runs:
        _check(re.fullmatch("[A-Z][0-9]{1,4}", tree.name))
        state, _ = _sealed(tree, audit=True)
        _check(state["termination"] in (*SEALED_TERMINATIONS, "director_failed"))
        plans[tree] = list(iter_trials(tree, list(sites)))
    output.mkdir(mode=0o700)
    counts = Counter()
    pending = defaultdict(list)
    for tree, trials in plans.items():
        parent = output / tree.name
        parent.mkdir(mode=0o700)
        for root, work, label, tasks, device in trials:
            folder = parent / work.name
            folder.mkdir(mode=0o700)
            try:
                status = record(folder, root, label, tasks, device, sites[root], execute=False)
            except (ValueError, v._Invalid):
                counts["assessment_unavailable"] += 1
                continue
            counts["assessed"] += 1
            for k, decision in status["status"].items():
                counts[k + "_" + decision] += 1
            if status["requested"]:
                copies = len(status["requested"])
                counts["requested"] += copies
                if counts["requested"] <= limit:
                    pending[root].append((folder, label, tasks, device))
    save(output / "planned.json", dict(counts))

    def drain(root):
        results = Counter()
        for folder, label, tasks, device in pending[root]:
            merged = consume(
                folder, root, label, tasks, device, sites[root], stops=(output / "STOP",)
            )
            if merged:
                results["replayed"] += 1
                for key in dimensions.KEYS:
                    if key in {d for values in merged["requested"].values() for d in values}:
                        results[
                            "supplemental_" + key + "_" + merged["dimensions"][key]["status"]
                        ] += 1
        return results

    with ThreadPoolExecutor(max_workers=len(sites)) as pool:
        for done in pool.map(drain, pending):
            counts.update(done)
    save(output / "summary.json", dict(counts))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--site", nargs=2, action="append", required=True, metavar=("ROOT", "OBSERVATION")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-launches",
        type=int,
        default=0,
        help="zero is a read-only review of the trial records",
    )
    args = parser.parse_args()
    os.umask(0o077)
    sites = {Path(p).absolute(): name for p, name in args.site}
    _check(len(sites) == len(args.site))
    result = backfill(
        [r.absolute() for r in args.runs], sites, args.output.absolute(), limit=args.max_launches
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
