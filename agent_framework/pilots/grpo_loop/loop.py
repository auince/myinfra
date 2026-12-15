"""Bounded GRPO proposal loop with optional best-parent chaining."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory

from .evaluator import GrpoMeasurement, GrpoWorkloadSpec, evaluate_grpo_bcb, run_trl_subprocess
from .monitor import inspect_grpo_run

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
    target_files: tuple[str, ...] | None = None
    chain_best: bool = False

    def __post_init__(self):
        for path in self.target_files or ():
            if path not in GRPO_TARGET_FILES:
                raise ValueError(f"unknown GRPO target: {path}")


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
    targets = GRPO_TARGET_FILES if config.target_files is None else config.target_files
    available = tuple(f for f in targets if (repo / f).is_file())
    trajectories = work_dir / "trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    history = []
    counts = dict(PASS=0, REJECT=0, INVALID=0)
    best_name, best_speedup = None, 0.0
    best_overlay = None
    stagnant = 0
    termination = "max_rounds"
    for idx in range(1, config.max_rounds + 1):
        root = work_dir / f"round_{idx:02d}"
        overlay = root / "overlay"
        arms = iter(("baseline", "candidate", "rollback"))

        def trial(path):
            return run_trl_subprocess(spec, root / next(arms), path)

        record = dict(round=idx, proposal=None, verdict=None, overlay_path=None, error=None)
        row = dict(round=idx, name=None, status="INVALID", speedup=0.0, reasons=[], error=None,
                   candidate_peak_mem_mib=None, baseline_peak_mem_mib=None)
        base_repo = repo
        try:
            if config.chain_best and best_overlay is not None:
                base_repo = best_overlay
                set_source_root = getattr(propose_fn, "set_source_root", None)
                if callable(set_source_root):
                    set_source_root(base_repo)
            for attempt in range(config.director_retries + 1):
                try:
                    proposal = propose_fn(idx, history, available)
                    if isinstance(proposal, dict):
                        proposal = GrpoProposal(**proposal)
                    if not isinstance(proposal, GrpoProposal) or not isinstance(proposal.name, str):
                        raise ValueError("invalid proposal")
                    if proposal.target_file not in available:
                        raise ValueError("proposal outside available targets")
                    record["proposal"] = asdict(proposal)
                    json.dumps(record["proposal"])
                    break
                except Exception:
                    record["proposal"] = None
                    if attempt == config.director_retries:
                        raise
            row.update(name=proposal.name, target_file=proposal.target_file)
            record["overlay_path"] = str(apply_overlay(base_repo, proposal, overlay))
            verdict = evaluate_grpo_bcb(spec, run_trial_fn or trial, overlay)
            record["verdict"] = asdict(verdict)
            row.update(status=verdict.status, speedup=verdict.speedup, reasons=verdict.reasons,
                       loss_rel_diff=verdict.loss_rel_diff,
                       candidate_peak_mem_mib=verdict.candidate.peak_mem_mib,
                       baseline_peak_mem_mib=verdict.baseline.peak_mem_mib)
            if getattr(verdict, "grad_rel_diff", None) is not None:
                row["grad_rel_diff"] = verdict.grad_rel_diff
        except Exception as exc:
            # Provider and subprocess exception messages may include credentials.
            record["error"] = row["error"] = type(exc).__name__

        counts[row["status"]] += 1
        stagnant += 1
        if row["status"] == "PASS" and (best_name is None or row["speedup"] > best_speedup):
            best_name, best_speedup = row["name"], row["speedup"]
            best_overlay = overlay
            stagnant = 0
        history.append(_safe_json(row))
        _save(trajectories / f"round_{idx:02d}.json", {**record, "status": row["status"]})
        with (work_dir / "journal.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(history[-1], allow_nan=False) + "\n")
        _save(work_dir / "monitor.json", inspect_grpo_run(work_dir))
        if stagnant >= config.max_stagnant_rounds:
            termination = "max_stagnant_rounds"
            break

    summary = GrpoLoopSummary(len(history), counts["PASS"], counts["REJECT"], counts["INVALID"],
                              best_name, best_speedup, termination, history)
    _save(work_dir / "summary.json", asdict(summary))
    return summary


def astra_proposer(
    config_dir: Path, trl_repo: Path, *, trace_dir: Path | None = None, workload_hint: str = "",
):
    from agent_framework.pilots.qwen3_loop.transport import complete

    attempts = {}
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)

    source_root = trl_repo

    def set_source_root(root: Path):
        nonlocal source_root
        source_root = root

    def request(idx, history, available_files):
        sources = {f: (source_root / f).read_text(encoding="utf-8") for f in available_files}
        prompt = (
            "Optimize Qwen3-4B TRL GRPO throughput on L40 GPUs IN-PLACE on TRL's existing "
            "implementation without adding framework complexity. Cover both rollout and training "
            "hotspots as applicable while keeping public APIs, inputs, outputs, loss, and "
            "training semantics 100% drop-in compatible with official TRL. Return only one JSON "
            "object with name, target_file, diagnosis, rationale and edits (array of exact unique "
            "old/new string pairs). Edit the supplied sources. Avoid repeated attempts.\n"
            + json.dumps(dict(round=idx, workload=workload_hint, history=history, sources=sources))
        )
        with TemporaryDirectory() as scratch:
            return complete(config_dir, prompt, Path(scratch))

    def propose(idx, history, available_files):
        attempt = attempts[idx] = attempts.get(idx, 0) + 1
        trace = dict(round=idx, attempt=attempt, target_files=available_files, raw_response_len=0)
        try:
            answer = request(idx, history, available_files)
            trace["raw_response_len"] = len(answer)
            fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", answer, re.I | re.S)
            proposal = GrpoProposal(**json.loads(fenced.group(1) if fenced else answer))
            # Only retain proposal fields, never transport metadata or extra edit keys.
            if not all(isinstance(v, str) for v in (
                proposal.name, proposal.target_file, proposal.diagnosis, proposal.rationale
            )) or not isinstance(proposal.edits, list):
                raise ValueError("invalid proposal fields")
            for edit in proposal.edits:
                if (not isinstance(edit, dict) or set(edit) != {"old", "new"}
                        or not all(isinstance(v, str) for v in edit.values())):
                    raise ValueError("invalid proposal edit")
            trace["parsed_proposal"] = asdict(proposal)
            return proposal
        except Exception as exc:
            trace["error_type"] = type(exc).__name__
            raise
        finally:
            if trace_dir is not None:
                _save(trace_dir / f"api_round_{idx:02d}_attempt_{attempt:02d}.json", trace)

    propose.set_source_root = set_source_root
    return propose


def _demo(root, chain_best=False):
    target = root / GRPO_TARGET_FILES[0]
    target.parent.mkdir(parents=True)
    target.write_text("tile = 1\n", encoding="utf-8")
    spec = GrpoWorkloadSpec("", "", str(root), sys.executable)

    def propose(idx, history, files):
        old = str(idx) if chain_best else "1"
        return GrpoProposal(f"tile-{idx + 1}", files[0], [{"old": old, "new": str(idx + 1)}])

    rates = iter((102, 110, 106))

    def trial(overlay):
        return GrpoMeasurement(next(rates) if overlay else 100, 10, 0, 1, [1] * 4, 4)

    return run_grpo_loop(spec, root / "work", propose, run_trial_fn=trial,
                         config=GrpoLoopConfig(max_rounds=3, chain_best=chain_best))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--demo", action="store_true")
    action.add_argument("--run", type=Path, metavar="WORK_DIR")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--trl-repo", type=Path, default=Path.cwd())
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--mode", choices=("kernel-bench", "grpo-trainer", "synthetic"),
                        default="kernel-bench")
    parser.add_argument("--kernel", default="auto")
    parser.add_argument("--targets", help="comma-separated TRL source paths")
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--chain-best", action="store_true",
                        help="Apply proposals on top of the fastest passing overlay")
    parser.add_argument("--max-stagnant-rounds", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--timeout-s", type=float, default=420.0)
    args = parser.parse_args(argv)
    if args.demo:
        with TemporaryDirectory() as directory:
            summary = _demo(Path(directory), chain_best=args.chain_best)
    else:
        if args.config is None:
            parser.error("--run requires --config")
        targets = None if args.targets is None else tuple(t.strip() for t in args.targets.split(","))
        try:
            config = GrpoLoopConfig(max_rounds=args.max_rounds,
                                    max_stagnant_rounds=args.max_stagnant_rounds,
                                    target_files=targets, chain_best=args.chain_best)
        except ValueError as exc:
            parser.error(str(exc))
        options = {}
        if any(field.name == "kernel" for field in fields(GrpoWorkloadSpec)):
            options["kernel"] = args.kernel
        spec = GrpoWorkloadSpec(
            model_dir=args.model_dir, train_file=args.train_file, trl_repo=str(args.trl_repo.resolve()),
            python_bin=args.python, devices=tuple(d.strip() for d in args.devices.split(",")),
            mode=args.mode, max_steps=args.max_steps, per_device_batch_size=args.batch_size,
            num_generations=args.num_generations, max_completion_length=args.max_completion_length,
            min_speedup=args.min_speedup, timeout_s=args.timeout_s, **options,
        )
        propose = astra_proposer(
            args.config, args.trl_repo, trace_dir=args.run / "traces",
            workload_hint=f"mode={args.mode} devices={args.devices} kernel={args.kernel}",
        )
        summary = run_grpo_loop(spec, args.run, propose, config=config)
    print(json.dumps(asdict(summary), allow_nan=False))


if __name__ == "__main__":
    main()
