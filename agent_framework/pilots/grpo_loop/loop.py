"""Bounded GRPO proposal loop with independent overlays and trial artifacts."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluator import GrpoMeasurement, GrpoWorkloadSpec, evaluate_grpo_bcb, run_trl_subprocess

GRPO_TARGET_FILES = (
    "trl/kernels/chunked_logprob.py",
    "trl/kernels/logprob_entropy.py",
    "trl/kernels/chunked_divergence.py",
    "trl/generation/weight_transfer.py",
    "trl/trainer/grpo_trainer.py",
)


@dataclass
class GrpoProposal:
    name: str
    target_file: str
    edits: list[dict]
    rationale: str = ""
    diagnosis: str = ""


@dataclass
class GrpoLoopConfig:
    max_rounds: int = 6
    max_stagnant_rounds: int = 3
    director_retries: int = 2


@dataclass
class GrpoLoopSummary:
    rounds_run: int
    passes: int
    rejects: int
    invalids: int
    best_name: str | None
    best_speedup: float
    termination: str
    history: list[dict]


def apply_overlay(trl_repo: Path, proposal: GrpoProposal, overlay_dir: Path) -> Path:
    """Return the edited file in a fresh, importable copy of the TRL package."""
    target = proposal.target_file
    if target not in GRPO_TARGET_FILES or not proposal.edits:
        raise ValueError("expected an allowed target and nonempty edits")
    source = trl_repo / target
    if not source.resolve().is_relative_to(trl_repo.resolve()):
        raise ValueError("target outside repository")
    original = edited = source.read_text(encoding="utf-8")
    for edit in proposal.edits:
        old, new = edit.get("old"), edit.get("new")
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise ValueError("expected old and new strings")
        if edited.count(old) != 1:
            raise ValueError("edit must match exactly once")
        edited = edited.replace(old, new, 1)
    if edited == original:
        raise ValueError("unchanged candidate")
    compile(edited, target, "exec")

    # A partial namespace tree would be shadowed by the baseline's __init__.py.
    package = trl_repo / "trl"
    if overlay_dir.resolve().is_relative_to(package.resolve()):
        raise ValueError("overlay inside source package")
    shutil.copytree(package, overlay_dir / "trl", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    output = overlay_dir / target
    output.write_text(edited, encoding="utf-8")
    return output


def _safe_json(value):
    """Preserve failed measurements without emitting nonstandard JSON numbers."""
    if isinstance(value, dict):
        return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _save(path, data):
    path.write_text(json.dumps(_safe_json(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_grpo_loop(
    spec: GrpoWorkloadSpec, work_dir: Path, propose_fn, *, run_trial_fn=None,
    config: GrpoLoopConfig | None = None,
) -> GrpoLoopSummary:
    config = config or GrpoLoopConfig()
    repo = Path(spec.trl_repo)
    available = tuple(f for f in GRPO_TARGET_FILES if (repo / f).is_file())
    trajectories = work_dir / "trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    history = []
    counts = dict(PASS=0, REJECT=0, INVALID=0)
    best_name, best_speedup = None, 0.0
    stagnant = 0
    termination = "max_rounds"
    for idx in range(1, config.max_rounds + 1):
        root = work_dir / f"round_{idx:02d}"
        overlay = root / "overlay"
        arms = iter(("baseline", "candidate", "rollback"))

        def trial(path):
            return run_trl_subprocess(spec, root / next(arms), path)

        record = dict(round=idx, proposal=None, verdict=None, overlay_path=None, error=None)
        row = dict(round=idx, name=None, status="INVALID", speedup=0.0, reasons=[], error=None)
        try:
            for attempt in range(config.director_retries + 1):
                try:
                    proposal = propose_fn(idx, history, available)
                    if isinstance(proposal, dict):
                        proposal = GrpoProposal(**proposal)
                    if not isinstance(proposal, GrpoProposal) or not isinstance(proposal.name, str):
                        raise ValueError("invalid proposal")
                    record["proposal"] = asdict(proposal)
                    json.dumps(record["proposal"])
                    break
                except Exception:
                    record["proposal"] = None
                    if attempt == config.director_retries:
                        raise
            row.update(name=proposal.name, target_file=proposal.target_file)
            record["overlay_path"] = str(apply_overlay(repo, proposal, overlay))
            verdict = evaluate_grpo_bcb(spec, run_trial_fn or trial, overlay)
            record["verdict"] = asdict(verdict)
            row.update(status=verdict.status, speedup=verdict.speedup, reasons=verdict.reasons,
                       loss_rel_diff=verdict.loss_rel_diff)
        except Exception as exc:
            # Provider and subprocess exception messages may include credentials.
            record["error"] = row["error"] = type(exc).__name__

        counts[row["status"]] += 1
        stagnant += 1
        if row["status"] == "PASS" and (best_name is None or row["speedup"] > best_speedup):
            best_name, best_speedup = row["name"], row["speedup"]
            stagnant = 0
        history.append(_safe_json(row))
        _save(trajectories / f"round_{idx:02d}.json", {**record, "status": row["status"]})
        with (work_dir / "journal.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(history[-1], allow_nan=False) + "\n")
        if stagnant >= config.max_stagnant_rounds:
            termination = "max_stagnant_rounds"
            break

    summary = GrpoLoopSummary(len(history), counts["PASS"], counts["REJECT"], counts["INVALID"],
                              best_name, best_speedup, termination, history)
    _save(work_dir / "summary.json", asdict(summary))
    return summary


def astra_proposer(config_dir: Path, trl_repo: Path):
    from agent_framework.pilots.qwen3_loop.transport import complete

    def propose(idx, history, available_files):
        sources = {f: (trl_repo / f).read_text(encoding="utf-8") for f in available_files}
        prompt = (
            "Optimize Qwen3-4B TRL GRPO throughput on two L40 GPUs while preserving loss, "
            "training semantics and measurement integrity. Return only one JSON object with "
            "name, target_file, diagnosis, rationale and edits (array of exact unique old/new "
            "string pairs). Each candidate starts from original source. Avoid repeated attempts.\n"
            + json.dumps(dict(round=idx, history=history, sources=sources))
        )
        with TemporaryDirectory() as scratch:
            answer = complete(config_dir, prompt, Path(scratch))
        return GrpoProposal(**json.loads(answer))

    return propose


def _demo(root):
    target = root / GRPO_TARGET_FILES[0]
    target.parent.mkdir(parents=True)
    target.write_text("tile = 1\n", encoding="utf-8")
    spec = GrpoWorkloadSpec("", "", str(root), sys.executable)

    def propose(idx, history, files):
        return GrpoProposal(f"tile-{idx + 1}", files[0], [{"old": "1", "new": str(idx + 1)}])

    rates = iter((102, 110, 106))

    def trial(overlay):
        return GrpoMeasurement(next(rates) if overlay else 100, 10, 0, 1, [1] * 4, 4)

    return run_grpo_loop(spec, root / "work", propose, run_trial_fn=trial,
                         config=GrpoLoopConfig(max_rounds=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.parse_args()
    with TemporaryDirectory() as directory:
        print(json.dumps(asdict(_demo(Path(directory)))))
