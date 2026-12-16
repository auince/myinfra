"""Read-only status and offline replay of the independent evidence for a MyInfra cycle."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from .evidence import artifacts
from .observe import sha
from .planner import load
from .verifier import JUDGE_SHA256, inspect_baseline


def replay(root, label):
    if not re.fullmatch(r"[a-z][0-9]+r[0-9]+", label):
        raise ValueError("bad proof name")
    proof = root / ("proof-" + label)
    judge = root / "judge.py"
    if sha(judge) != JUDGE_SHA256:
        raise ValueError("changed judge")
    plan = load(proof / "plan.json")
    build = root / ("build-" + label) / "build.json"
    if "bundle" in plan or (build.is_file() and "files" in load(build)):
        from .bundle_judge import check_saved

        check_saved(root, label)
    if "host_tasks" in plan:
        from . import pid_namespace

        try:
            pid_namespace.check_saved(root, proof, plan)
        except Exception as exc:
            raise ValueError("invalid host process evidence") from exc
    args = [str(proof / (k + ".json")) for k in ("plan", "b1", "c", "b2")]
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-S", str(judge), *args],
        timeout=60,
        env={},
        capture_output=True,
    )
    result = json.loads(run.stdout)
    if (
        run.returncode != {"PASS": 0, "REJECT": 1, "INVALID": 2}.get(result["status"])
        or result != load(proof / "verdict.json")
        or run.stderr
    ):
        raise ValueError("verdict drift")
    return result


def winner(records):
    return max(
        (
            r
            for r in records
            if r.get("launched") is True and r.get("passed") is True and r["status"] == "PASS"
        ),
        key=lambda r: r["speedup"],
        default=None,
    )


def validate_saved(root, work, entry, turn, first, device=None):
    marker = work / f"attempt{turn}"
    if (
        entry["turn"] != turn
        or marker.is_symlink()
        or marker.read_text() != first
        or type(entry["launched"]) is not bool
        or entry.get("passed", False) is not (entry["status"] == "PASS")
    ):
        raise ValueError("inconsistent history")
    if not entry["launched"]:
        if entry["status"] != "BUILD_REJECT" or entry["control"] != first:
            raise ValueError("unmeasured verdict")
        return
    name = work.name
    label = name.lower() + "r" + str(turn)
    rollback = f"UR{name}R{turn}"
    task = f"UC{name}R{turn}"
    if entry["label"] != label or entry["status"] not in {"PASS", "REJECT", "INVALID"}:
        raise ValueError("wrong trial")
    from .dimension_review import verify_saved

    verify_saved(root, work, entry, turn, first, device)
    if entry["status"] == "INVALID":
        if entry["control"] not in (first, rollback):
            raise ValueError("wrong control")
        return
    if entry["control"] != rollback:
        raise ValueError("rollback mismatch")
    verdict = replay(root, label)
    if verdict["status"] != entry["status"] or any(
        verdict[k] != entry[k] for k in ("speedup", "threshold", "candidate_tps", "baseline_tps")
    ):
        raise ValueError("verdict mismatch")
    proof = root / ("proof-" + label)
    build = root / ("build-" + label)
    meta = load(build / "build.json")
    if "files" in meta:
        from .multi_evidence import entries

        entries(build, meta, root.parents[1] / "vllm")
        plan = load(proof / "plan.json")
        if plan["bundle"]["tasks"] != [first, task, rollback]:
            raise ValueError("joint trial mismatch")
    elif meta["source_sha256"] != sha(build / "edited.py"):
        raise ValueError("build mismatch")
    if (
        meta["source_sha256"] != entry["source_sha256"]
        or meta["patch_sha256"] != sha(build / "candidate.patch")
        or meta["response_sha256"] != sha(root / (label + ".json"))
    ):
        raise ValueError("build mismatch")
    for role, attempt in zip(("b1", "c", "b2"), (first, task, rollback)):
        record = load(proof / (role + ".json"))
        folder = root / "scratch" / attempt
        ctx = load(folder / "run-context.json")
        if (
            ctx["attempt_id"] != attempt
            or ctx["run_id"] != record["run_id"]
            or (device is not None and record["gpu_uuid"] != device)
            or record["source_sha256"] != meta["source_sha256" if role == "c" else "base_sha256"]
            or record["raw_sha256"] != {f.name: sha(f) for f in folder.glob("*.json")}
        ):
            raise ValueError("saved raw evidence mismatch")
    return verdict


def audit(root, name):
    if not re.fullmatch("[A-Z][0-9]{1,8}", name):
        raise ValueError("bad cycle")
    work = root / name
    obs = load(work / "observation.json")
    report = dict(
        cycle=name,
        formal=False,
        deployed=False,
        attempts=[],
        baseline=inspect_baseline(root, obs["baseline"]),
        kernels=load(work / "profile.json")["num_kernels"],
    )
    final = work / "result.json"
    report["stop"] = load(final)["stop"] if final.is_file() else "not_finished"
    public = []
    first = obs["baseline"]
    for file in sorted(work.glob("feedback*.json"), key=lambda p: int(p.stem[8:])):
        entry = load(file)
        turn = len(public) + 1
        if file.name != f"feedback{turn}.json" or file.is_symlink():
            raise ValueError("non-sequential feedback")
        verdict = validate_saved(root, work, entry, turn, first)
        first = entry["control"]
        public.append({k: v for k, v in entry.items() if k != "prior_proposal"})
        row = {k: entry[k] for k in ("turn", "launched", "status", "reasons")}
        report["attempts"].append(row)
        if not row["launched"]:
            continue
        label = entry["label"]
        if label != name.lower() + "r" + str(turn):
            raise ValueError("wrong turn")
        task = f"UC{name}R{turn}"
        row.update(
            label=label, source_sha256=entry["source_sha256"], objects=artifacts(root, task, label)
        )
        if row["status"] not in {"PASS", "REJECT"}:
            continue
        row.update(
            {
                k: verdict[k]
                for k in (
                    "baseline_tps",
                    "candidate_tps",
                    "speedup",
                    "threshold",
                    "latency",
                    "mismatched_requests",
                    "holdout_match",
                )
            }
        )
        row["replay"] = True
    if final.is_file():
        result = load(final)
        if result["trials"] != public or result["best"] != winner(public):
            raise ValueError("summary mismatch")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve(), args.name), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
