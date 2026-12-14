"""Run iterative vision proposals against a fixed inference baseline."""

import argparse
import json
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .pilot import VisionWorkloadSpec, evaluate_bcb


@dataclass
class VisionProposal:
    name: str
    candidate_fn: object
    rationale: str = ""
    patch_text: str = ""


@dataclass
class VisionLoopConfig:
    max_rounds: int = 8
    max_stagnant_rounds: int = 3
    detection_mode: bool = False


@dataclass
class VisionLoopSummary:
    model_name: str
    rounds_run: int
    passes: int
    rejects: int
    invalids: int
    best_name: str | None
    best_speedup: float
    termination: str
    history: list[dict]


def run_vision_loop(
    spec: VisionWorkloadSpec,
    baseline_fn,
    inputs,
    propose_fn,
    work_dir: Path,
    *,
    config: VisionLoopConfig | None = None,
    sync_fn=None,
) -> VisionLoopSummary:
    """Give the proposer a one-based index and a snapshot of prior verdicts.

    A None proposal ends the run without counting a completed round.
    The journal accumulates runs, while summary.json describes the latest run.
    """
    config = config or VisionLoopConfig()
    work_dir.mkdir(parents=True, exist_ok=True)
    history = []
    counts = Counter()
    best_name = None
    best_speedup = 0.0
    stagnant = 0
    termination = "max_rounds"

    with (work_dir / "journal.jsonl").open("a", encoding="utf-8") as journal:
        def emit(event, **fields):
            record = {"event": event, **fields}
            print(json.dumps(record, allow_nan=False), file=journal, flush=True)

        for round_idx in range(1, config.max_rounds + 1):
            emit("round.start", round=round_idx)
            entry = {"round": round_idx, "name": None}
            try:
                proposal = propose_fn(round_idx, deepcopy(history))
                if proposal is None:
                    termination = "proposer_stop"
                    break

                entry.update(
                    name=proposal.name,
                    rationale=proposal.rationale,
                    patch_text=proposal.patch_text,
                )
                verdict = evaluate_bcb(
                    spec,
                    baseline_fn,
                    proposal.candidate_fn,
                    inputs,
                    sync_fn=sync_fn,
                    detection_mode=config.detection_mode,
                )
                entry.update(
                    status=verdict.status,
                    speedup=verdict.speedup,
                    correctness_ok=verdict.correctness_ok,
                    iou_match=verdict.iou_match,
                    reasons=verdict.reasons,
                )
            except Exception as exc:
                entry.update(
                    status="INVALID",
                    speedup=0.0,
                    reasons=[f"{type(exc).__name__}: {exc}"],
                )

            history.append(entry)
            emit("round.verdict", **entry)
            status = entry["status"]
            counts[status] += 1
            if status == "PASS":
                stagnant = 0
                if best_name is None or entry["speedup"] > best_speedup:
                    best_name = entry["name"]
                    best_speedup = entry["speedup"]
            else:
                stagnant += 1
                if 0 < config.max_stagnant_rounds <= stagnant:
                    termination = "stagnation"
                    break

        summary = VisionLoopSummary(
            model_name=spec.model_name,
            rounds_run=len(history),
            passes=counts["PASS"],
            rejects=counts["REJECT"],
            invalids=counts["INVALID"],
            best_name=best_name,
            best_speedup=best_speedup,
            termination=termination,
            history=history,
        )
        payload = asdict(summary)
        (work_dir / "summary.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        emit("loop.done", **{k: v for k, v in payload.items() if k != "history"})
    return summary


def _demo_loop():
    def model(delay):
        def infer(inputs):
            time.sleep(delay)
            return inputs

        return infer

    delays = (0.008, 0.004, 0.002)

    def propose(round_idx, history):
        return VisionProposal(f"round{round_idx}", model(delays[round_idx - 1]))

    with TemporaryDirectory() as directory:
        return run_vision_loop(
            VisionWorkloadSpec("synthetic", warmup=0, repeats=3),
            model(0.006),
            [[0, 0, 10, 10, 0.9, 1]],
            propose,
            Path(directory),
            config=VisionLoopConfig(max_rounds=len(delays), detection_mode=True),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-loop", action="store_true", help="run three synthetic rounds")
    args = parser.parse_args()
    if args.demo_loop:
        print(json.dumps(asdict(_demo_loop()), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
