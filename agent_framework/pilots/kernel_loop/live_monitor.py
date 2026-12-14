"""Inspect a live council run for repeated proposals, drift and health problems."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from .c10_c12_audit import _events, _read, audit_run


def _candidate(directory, outcome):
    """Read one candidate per worker, even if several decisions were saved."""
    digest = outcome.get("source_sha256")
    for path in sorted(directory.glob("decision*.json"), reverse=True):
        data = _read(path)
        decision = data.get("decision", data)
        if not isinstance(decision, dict) or decision.get("action", "edit") != "edit":
            continue
        changes = decision.get("changes") or [decision]
        files = {item.get("file") for item in changes if isinstance(item, dict)}
        if files and all(files):
            digest = digest or decision.get("source_sha256") or data.get("source_sha256")
            if not digest:
                for row in _events(directory):
                    if row.get("event") == "build.ready":
                        digest = row.get("source_sha256")
            return tuple(sorted(files)), digest
    return (), None


def _trajectory(run_dir):
    layers = {}
    finished = {}
    events = Counter()
    last = current_layer = None
    for row in _events(run_dir):
        kind = row.get("event")
        events[kind] += 1
        if isinstance(row.get("ts_ns"), int):
            last = row["ts_ns"]
        if kind == "directive":
            current_layer = row.get("layer")
        elif kind == "reserved":
            layers[row["node"]] = row.get("layer") or current_layer
        elif kind == "node.finished":
            node = row.get("node", len(finished))
            finished[node] = row.get("status")
            layers[node] = row.get("layer") or layers.get(node, current_layer)

    proposals = Counter()
    targets = {}
    for directory in sorted(run_dir.iterdir()):
        if not directory.is_dir():
            continue
        # Council worker C10600001 is recorded as node c10600001r1.
        node = directory.name
        key = node.lower() + "r1"
        if key in finished or key in layers:
            node = key
        outcome = _read(directory / "outcome.json")
        if outcome.get("status"):
            finished.setdefault(node, outcome["status"])
        if outcome.get("layer"):
            layers[node] = outcome["layer"]
        files, digest = _candidate(directory, outcome)
        targets[node] = files
        if files and digest:
            proposals[files, digest] += 1

    counts = defaultdict(Counter)
    streaks = {}
    repeated = set()
    # Completion order can differ from reservation order on concurrent sites.
    for node, status in finished.items():
        if layer := layers.get(node):
            counts[layer][status] += 1
        files = targets.get(node, ()) if status in ("REJECT", "BUILD_REJECT", "INVALID") else ()
        streaks = {name: streaks.get(name, 0) + 1 for name in files}
        repeated.update(name for name, n in streaks.items() if n >= 4)

    repetition = [
        f"{n} identical candidates for {', '.join(files)}"
        for (files, _), n in proposals.items() if n >= 3
    ]
    if repeated:
        repetition.append(f"4+ consecutive failures on {', '.join(sorted(repeated))}")
    return events, last, counts, repetition


def inspect_live_run(
    run_dir: Path, *, site_dirs: list[Path] = (), now_ns: int | None = None,
    stall_threshold_s: float = 600.0,
) -> dict:
    audit = audit_run(run_dir, site_dirs=site_dirs)
    metrics = audit["c10"]
    events, last, counts, repetition = _trajectory(run_dir)
    alerts = []
    actions = []

    def flag(code, severity, detail, action):
        alerts.append(dict(code=code, severity=severity, detail=detail))
        actions.append(action)

    builds = metrics["build_rejects"]
    trials = metrics["total_trials"]
    reasons = audit["c12"]["preflight_rejections"]
    issues = [f"{reason} ({n})" for reason, n in reasons.items() if n >= 3]
    if builds >= 3 and builds >= trials:
        issues.insert(0, f"{builds} build rejects against {trials} trials")
    if issues:
        flag(
            "REPEATED_BUILD_REJECT", "WARN", "; ".join(issues),
            "Review build errors and preflight hints before retrying edits.",
        )

    stagnant = [
        f"{layer}: {rows['REJECT']} rejects without a pass"
        for layer, rows in counts.items() if rows["REJECT"] >= 6 and not rows["PASS"]
    ]
    if stagnant:
        flag(
            "LAYER_STAGNATION", "WARN", "; ".join(stagnant),
            "Review the layer's failed hypotheses and select a different hotspot.",
        )
    if repetition:
        flag(
            "PROPOSAL_REPETITION", "WARN", "; ".join(repetition),
            "Compare prior edits and redirect the optimizer to a different approach.",
        )

    retries, failures = events["director.retry"], events["director.failed"]
    if retries >= 2 or failures:
        flag(
            "API_FAILURE_SPIKE", "ALERT", f"{retries} director retries, {failures} failures",
            "Check director errors, API availability and rate limits.",
        )
    if last is not None and not (run_dir / "summary.json").exists():
        age = ((time.time_ns() if now_ns is None else now_ns) - last) / 1e9
        if age > stall_threshold_s:
            flag(
                "STALLED_RUN", "ALERT", f"Last council event was {age:.1f}s ago",
                "Check active workers and the last journal event for blocked work.",
            )

    util = metrics["gpu_util_mean_pct"]
    if util is not None and util < 40:
        flag(
            "GPU_UNDERUTILIZED", "WARN", f"Mean GPU utilization is {util:.1f}%",
            "Check device queues and time spent waiting for proposals or builds.",
        )

    critical = any(item["severity"] == "ALERT" for item in alerts)
    status = "ALERT" if critical else "WARN" if alerts else "HEALTHY"
    return dict(
        run=run_dir.name, status=status, alerts=alerts,
        metrics=audit, recommended_actions=actions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--site", type=Path, action="append", default=[])
    parser.add_argument("--stall-s", type=float, default=600.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = inspect_live_run(args.run_dir, site_dirs=args.site, stall_threshold_s=args.stall_s)
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return
    print(f"{report['run']}: {report['status']}")
    for alert, action in zip(report["alerts"], report["recommended_actions"]):
        print(f"[{alert['severity']}] {alert['code']}: {alert['detail']}")
        print(f"  {action}")


if __name__ == "__main__":
    main()
