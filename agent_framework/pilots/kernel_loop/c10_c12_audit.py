"""Report live council throughput, GPU samples and layer coverage without a summary."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


MARKERS = ("@triton.jit", "triton.language", "load_inline")
VALID = ("PASS", "REJECT")


def _object(text):
    try:
        value = json.loads(text)
    except (ValueError, UnicodeError):
        # A writer may still be appending the last record.
        return {}
    return value if isinstance(value, dict) else {}


def _read(path):
    try:
        return _object(path.read_bytes())
    except FileNotFoundError:
        return {}


def _events(directory):
    try:
        with (directory / "journal.jsonl").open("rb") as stream:
            for line in stream:
                if row := _object(line):
                    yield row
    except FileNotFoundError:
        return


def _kernel_candidate(path):
    data = _read(path)
    decision = data.get("decision", data)
    if not isinstance(decision, dict) or decision.get("action", "edit") != "edit":
        return False
    for change in decision.get("changes") or [decision]:
        for edit in change.get("edits", []):
            replacement = edit.get("new")
            if isinstance(replacement, str) and any(m in replacement for m in MARKERS):
                return True
    return False


def _gpu_mean(site_dirs, tasks):
    total = 0.0
    count = 0
    for site in set(site_dirs):
        for task in tasks:
            try:
                with (site / f"{task}.mem").open("rb") as stream:
                    for line in stream:
                        try:
                            timestamp, memory, util = line.split()
                            int(timestamp)
                            float(memory)
                            sample = float(util)
                        except ValueError:
                            continue
                        if math.isfinite(sample):
                            total += sample
                            count += 1
            except FileNotFoundError:
                continue
    return total / count if count else None


def audit_run(run_dir: Path, *, site_dirs: list[Path] = ()) -> dict:
    """Use council completions for trial counts and worker journals for device events."""
    statuses = Counter()
    layers = Counter()
    reasons = Counter()
    tasks = set()
    first = last = None
    fast_nodes = set()
    task_nodes = {}
    council_tasks = set()
    anonymous_fast = 0
    candidates = 0
    best = None

    # Worker journals are separate from the council clock. Include workers
    # still planning or running, even when outcome.json has not appeared.
    workers = sorted(path for path in run_dir.iterdir() if path.is_dir())
    for directory in [run_dir, *workers]:
        for row in _events(directory):
            kind = row.get("event")
            if directory == run_dir and isinstance(row.get("ts_ns"), int):
                last = row["ts_ns"]
                if first is None:
                    first = last
            if kind == "node.finished":
                statuses[row.get("status")] += 1
            elif kind == "candidate.fast_reject":
                task = row.get("task")
                if not isinstance(task, str):
                    task = None
                if directory != run_dir:
                    fast_nodes.add(directory.name)
                    if task:
                        task_nodes[task] = directory.name
                elif isinstance(row.get("node"), str) and row["node"]:
                    fast_nodes.add(row["node"])
                elif task:
                    council_tasks.add(task)
                else:
                    anonymous_fast += 1
            elif kind in ("candidate.start", "rollback.start"):
                task = row.get("task")
                if isinstance(task, str) and task and Path(task).name == task:
                    tasks.add(task)
                    if directory != run_dir:
                        task_nodes[task] = directory.name
            elif kind == "directive" and row.get("layer"):
                layers[row["layer"]] += 1
            elif kind == "agent.preflight_rejected":
                reasons[row.get("reason", "unknown")] += 1

        if directory == run_dir:
            continue
        outcome = _read(directory / "outcome.json")
        if outcome.get("fast_rejected") is True:
            fast_nodes.add(directory.name)
        if outcome.get("status") in VALID:
            speedup = outcome.get("speedup")
            if isinstance(speedup, (float, int)) and math.isfinite(speedup):
                best = speedup if best is None else max(best, speedup)
        candidates += sum(_kernel_candidate(p) for p in directory.glob("decision*.json"))

    elapsed = (last - first) / 1e9 if first is not None else 0.0
    valid = statuses["PASS"] + statuses["REJECT"]
    # Aggregated events can precede worker journals. Runner names tasks UC<node>R<turn>.
    for task in council_tasks:
        match = re.fullmatch(r"UC(.+)R\d+", task)
        fast_nodes.add(task_nodes.get(task, match[1] if match else task))
    # Unkeyed council events may duplicate worker records.
    fast = max(len(fast_nodes), anonymous_fast)
    total = max(valid + statuses["INVALID"], fast)
    return {
        "c10": {
            "total_trials": total,
            "fast_rejected": fast,
            "full_bcb_trials": max(0, total - fast),
            "build_rejects": statuses["BUILD_REJECT"],
            "elapsed_s": elapsed,
            "effective_trials_per_hour": valid / elapsed * 3600 if elapsed > 0 else 0.0,
            "gpu_util_mean_pct": _gpu_mean(site_dirs, tasks),
        },
        "c12": {
            "layers_dispatched": dict(layers),
            "triton_or_cuda_candidates": candidates,
            "preflight_rejections": dict(reasons),
            "passes": statuses["PASS"],
            "best_speedup": best,
        },
    }


def _comparison_metrics(report):
    c10, c12 = report["c10"], report["c12"]
    layers = c12["layers_dispatched"]
    return {
        "effective_trials_per_hour": c10["effective_trials_per_hour"],
        "gpu_util_mean_pct": c10["gpu_util_mean_pct"],
        "fast_rejected": c10["fast_rejected"],
        "build_rejects": c10["build_rejects"],
        "triton_or_cuda_candidates": c12["triton_or_cuda_candidates"],
        "l4_to_l6_directives": sum(layers.get(k, 0) for k in ("subgraph", "operator", "hardware")),
    }


def compare_runs(before_dir: Path, after_dir: Path, *, site_dirs: list[Path] = ()) -> dict:
    """Return both audits and after-minus-before changes."""
    before = audit_run(before_dir, site_dirs=site_dirs)
    after = audit_run(after_dir, site_dirs=site_dirs)
    old, new = _comparison_metrics(before), _comparison_metrics(after)
    delta = {
        key: None if old[key] is None or value is None else value - old[key]
        for key, value in new.items()
    }
    return {"before": before, "after": after, "delta": delta}


def format_comparison(diff: dict) -> str:
    def display(value):
        if value is None:
            return "—"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    before = _comparison_metrics(diff["before"])
    after = _comparison_metrics(diff["after"])
    lines = ["| Metric | Before | After | Delta |", "| --- | ---: | ---: | ---: |"]
    for key, change in diff["delta"].items():
        lines.append(f"| {key} | {display(before[key])} | {display(after[key])} | {display(change)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("run_dir", type=Path, nargs="?")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--site", type=Path, action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.compare:
        report = compare_runs(*args.compare, site_dirs=args.site)
    else:
        report = audit_run(args.run_dir, site_dirs=args.site)
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return
    if args.compare:
        print(format_comparison(report))
        return
    for section, metrics in report.items():
        print(section.upper())
        for key, value in metrics.items():
            print(f"  {key} = {json.dumps(value, sort_keys=True)}")


if __name__ == "__main__":
    main()
