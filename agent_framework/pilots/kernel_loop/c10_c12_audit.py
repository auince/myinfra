"""Report live council throughput, GPU samples and layer coverage without a summary."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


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
    council_fast = 0
    worker_fast = 0
    candidates = 0
    best = None

    # Worker journals are separate from the council clock. Include workers
    # still planning or running, even when outcome.json has not appeared.
    workers = sorted(path for path in run_dir.iterdir() if path.is_dir())
    for directory in [run_dir, *workers]:
        fast_events = 0
        for row in _events(directory):
            kind = row.get("event")
            if directory == run_dir and isinstance(row.get("ts_ns"), int):
                last = row["ts_ns"]
                if first is None:
                    first = last
            if kind == "node.finished":
                statuses[row.get("status")] += 1
            elif kind == "candidate.fast_reject":
                fast_events += 1
            elif kind in ("candidate.start", "rollback.start"):
                task = row.get("task")
                if isinstance(task, str) and task and Path(task).name == task:
                    tasks.add(task)
            elif kind == "directive" and row.get("layer"):
                layers[row["layer"]] += 1
            elif kind == "agent.preflight_rejected":
                reasons[row.get("reason", "unknown")] += 1

        if directory == run_dir:
            council_fast = fast_events
            continue
        outcome = _read(directory / "outcome.json")
        # Backfill only workers missing the event, including mixed-version runs.
        worker_fast += fast_events or int(outcome.get("fast_rejected") is True)
        if outcome.get("status") in VALID:
            speedup = outcome.get("speedup")
            if isinstance(speedup, (float, int)) and math.isfinite(speedup):
                best = speedup if best is None else max(best, speedup)
        candidates += sum(_kernel_candidate(p) for p in directory.glob("decision*.json"))

    elapsed = (last - first) / 1e9 if first is not None else 0.0
    valid = statuses["PASS"] + statuses["REJECT"]
    total = valid + statuses["INVALID"]
    # A council journal may also contain aggregated worker events.
    fast = max(council_fast, worker_fast)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--site", type=Path, action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = audit_run(args.run_dir, site_dirs=args.site)
    if args.json:
        print(json.dumps(report, sort_keys=True))
        return
    for section, metrics in report.items():
        print(section.upper())
        for key, value in metrics.items():
            print(f"  {key} = {json.dumps(value, sort_keys=True)}")


if __name__ == "__main__":
    main()
