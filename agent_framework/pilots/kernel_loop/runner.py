"""Bounded, feedback-driven optimization of a frozen MyInfra pilot."""

import argparse
import json
import math
import os
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from . import pid_namespace
from .artifact_cache import ContentAddressedBuildCache, compute_cache_key
from .audit import validate_saved, winner
from .evidence import artifacts
from .kernel_preflight import PreflightResult, PreflightSpec, auto_preflight_candidate, run_preflight
from .materialize import _check_path, materialize, materialize_many
from .observe import TrialFailed, collect, event, launch, save, sha
from .plan_stage import generate
from .planner import decode, load
from .verifier import inspect_baseline, verify


def _checkout(source, repo, decision):
    """Private Git objects and full index, only the overlay inputs on disk.

    The launcher reads the tracked diff and mounts the changed files individually.
    Literal anchored paths avoid checking out unrelated modules in every worker.
    No linked worktree, shared object directory or candidate state is reused.
    """
    changes = decision.get("changes", [decision])
    paths = []
    for change in changes:
        path = change.get("file")
        _check_path(path)
        paths.append(path)
    if not 1 <= len(paths) <= 3 or len({p.lower() for p in paths}) != len(paths):
        raise ValueError("invalid checkout scope")
    if os.path.lexists(repo) or not Path(source).is_dir():
        raise ValueError("expected a fresh checkout from a local source")
    env = {
        "PATH": os.defpath,
        "HOME": os.devnull,
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    git = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"]
    subprocess.run(
        [
            *git,
            "clone",
            "--local",
            "--single-branch",
            "--no-tags",
            "--no-hardlinks",
            "--no-checkout",
            "--quiet",
            "-c",
            "core.sparseCheckout=true",
            "-c",
            "core.sparseCheckoutCone=false",
            "--",
            str(Path(source).absolute()),
            str(repo),
        ],
        check=True,
        timeout=90,
        env=env,
    )
    # Do not use 'git sparse-checkout set': it creates worktree-specific
    # configuration, which the materializer deliberately rejects.
    info = repo / ".git" / "info"
    info.mkdir(exist_ok=True)
    if info.resolve(strict=True) != info or os.path.lexists(repo / ".git/objects/info/alternates"):
        raise ValueError("non-independent clone")
    with (info / "sparse-checkout").open("x", encoding="ascii") as out:
        out.writelines("/" + path + "\n" for path in sorted(paths))
    subprocess.run([*git, "read-tree", "-mu", "HEAD"], cwd=repo, check=True, timeout=90, env=env)
    return len(paths)


def prepare(root, source, work, turn, config, history, *, index=None, max_files=1):
    return prepare_with_cache(
        root, source, work, turn, config, history, index=index, max_files=max_files
    )


def gate_with_preflight(work, label, spec: PreflightSpec, *, runner_fn=run_preflight) -> PreflightResult:
    """Only PROMOTE_TO_E2E should proceed to the launcher."""
    res = runner_fn(spec)
    event(
        work, "preflight.done", label=label, status=res.status, decision=res.decision,
        speedup=res.speedup, max_abs_err=res.max_abs_err,
    )
    save(work / f"preflight-{label}.json", asdict(res))
    return res


def prepare_with_cache(
    root, source, work, turn, config, history, *,
    build_cache: ContentAddressedBuildCache | None = None, toolchain=None, index=None, max_files=1,
    auto_preflight: bool = False,
):
    plan = work / f"decision{turn}.json"
    if not plan.exists():
        generate(root, source, work, config, history, turn)
    data = load(plan)
    if not re.fullmatch(f"round{turn}-call[1-4]", data["request"]):
        raise ValueError("request identity")
    raw = work / data["request"] / "proposal.json"
    if sha(raw) != data["response_sha256"]:
        raise ValueError("proposal digest")
    reply = load(raw)
    decision = decode(reply["text"], max_files=max_files)
    if decision != data["decision"]:
        raise ValueError("decision changed")
    if decision["action"] == "stop":
        return None
    if decision["action"] != "edit":
        raise ValueError("expected edit")
    label = work.name.lower() + "r" + str(turn)
    repo = root / ("checkout-" + label)
    build = root / ("build-" + label)
    with (root / (label + ".json")).open("xb") as out:
        out.write(raw.read_bytes())
    begin = time.monotonic_ns()
    checked = _checkout(source, repo, decision)
    checkout_ns = time.monotonic_ns() - begin
    hit = False
    if build_cache is not None:
        if os.path.lexists(build):
            raise ValueError("expected fresh build directory")

        def git(*args, data=b""):
            return subprocess.check_output(
                ["git", "-c", "core.hooksPath=/dev/null", *args], cwd=repo, input=data,
                env={"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
                timeout=90,
            )

        changes = decision["changes"] if "changes" in decision else [
            {k: decision[k] for k in ("file", "edits")}
        ]
        base = git("rev-parse", "HEAD").strip()
        sources = {"base": base, "changes": json.dumps(changes, sort_keys=True)}
        for change in changes:
            name = change["file"]
            path = repo / name
            if path.resolve(strict=True) != path.absolute():
                raise ValueError("unsafe source path")
            sources[name] = path.read_bytes()
            if "changes" in decision and (type(index) is not dict or index.get(name) != sha(path)):
                raise ValueError("source drift")
        key = compute_cache_key(sources, toolchain or {})
        hit = build_cache.export(key, build)
        pack = build / "candidate.pack"
    if hit:
        meta = load(build / "build.json")
        git("unpack-objects", "-q", data=pack.read_bytes())
        pack.unlink()
        git("switch", "-q", "--detach", meta["commit"])
    elif "changes" in decision:
        meta = materialize_many(repo, decision["changes"], build, index=index)
    else:
        meta = materialize(repo, {k: decision.get(k) for k in ("file", "edits")}, build)
    if auto_preflight:
        res = auto_preflight_candidate(repo, meta)
        event(work, "preflight.auto", label=label, status=res.status, decision=res.decision)
        if res.decision != "PROMOTE_TO_E2E":
            raise ValueError(f"kernel preflight rejected: {res.status}")
    if build_cache is not None:
        if not hit:
            # The launcher's checkout needs the candidate commit and its new trees/blobs.
            revisions = meta["commit"].encode() + b"\n^" + base + b"\n"
            pack.write_bytes(git("pack-objects", "--stdout", "--revs", data=revisions))
            try:
                build_cache.put(key, build)
            finally:
                pack.unlink()
        meta["cache_hit"] = hit
        event(work, "build.cache", hit=hit, key=key, label=label)
    meta.update(
        response_sha256=data["response_sha256"], model=reply["model"], response=reply["response"]
    )
    (build / "build.json").write_text(json.dumps(meta, sort_keys=True))
    if any(h.get("source_sha256") == meta["source_sha256"] for h in history):
        raise ValueError("duplicate source")
    event(
        work,
        "build.ready",
        checkout_files=checked,
        checkout_ns=checkout_ns,
        prepare_ns=time.monotonic_ns() - begin,
        turn=turn,
        label=label,
        **(
            {"file": meta["file"]}
            if "file" in meta
            else {"files": [r["file"] for r in meta["files"]]}
        ),
        source_sha256=meta["source_sha256"],
        commit=meta["commit"],
    )
    return label, repo, meta


def runtime_failure(root, task):
    # Return only a failure class. Candidate output and model prompts stay local.
    path = root / (task + ".log")
    if not path.is_file() or path.is_symlink():
        return ["site_trial_failed"]
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 180000))
        text = stream.read().decode(errors="replace")
    known = (
        "output_mismatch",
        "CompilationError",
        "OutOfResources",
        "CUDA error",
        "TritonError",
        "AssertionError",
        "ImportError",
        "KeyError",
        "TypeError",
        "ValueError",
        "NameError",
        "AttributeError",
        "NotImplementedError",
        "request_failure",
        "server_unavailable",
    )
    return [s for s in known if s in text] or ["site_trial_failed"]


def _positive_tps(data):
    value = data["tps"]
    if isinstance(value, bool):
        raise ValueError("invalid tps")
    tps = float(value)
    if not math.isfinite(tps) or tps <= 0:
        raise ValueError("invalid tps")
    return tps


def run_one(
    root, work, turn, first, prepared, device, run=launch, judge=verify, *,
    fast_reject_margin=None, inspect=inspect_baseline,
):
    if fast_reject_margin is not None and not (
        isinstance(fast_reject_margin, (int, float))
        and not isinstance(fast_reject_margin, bool)
        and fast_reject_margin >= 0
    ):
        raise ValueError("fast_reject_margin must be a non-negative number")
    label, repo, meta = prepared
    candidate = f"UC{work.name}R{turn}"
    rollback = f"UR{work.name}R{turn}"
    result = dict(turn=turn, label=label, launched=True, source_sha256=meta["source_sha256"])
    event(work, "candidate.start", turn=turn, task=candidate)
    try:
        run(root, candidate, repo)
    except TrialFailed:
        result.update(status="INVALID", reasons=runtime_failure(root, candidate))
        return result, first
    result["artifacts"] = artifacts(root, candidate, label)
    if fast_reject_margin is not None:
        try:
            base_tps = _positive_tps(inspect(root, first))
            cand_tps = _positive_tps(inspect(root, candidate))
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            pass  # Unusable measurements require full verification.
        else:
            speedup = cand_tps / base_tps
            if speedup < 1.0 + fast_reject_margin:
                metrics = dict(baseline_tps=base_tps, candidate_tps=cand_tps, speedup=speedup)
                event(
                    work, "candidate.fast_reject", turn=turn, task=candidate,
                    margin=fast_reject_margin, **metrics,
                )
                result.update(
                    status="REJECT", passed=False, fast_rejected=True,
                    reasons=["fast_reject_insufficient_speedup"], **metrics,
                )
                return result, first
    event(work, "rollback.start", turn=turn, task=rollback)
    run(root, rollback)
    event(work, "verifier.start", turn=turn, ids=[first, candidate, rollback])
    result.update(judge(root, label, first, candidate, rollback, device))
    from .dimension_review import attach

    attach(result, root, work, turn, first, device)
    return result, rollback


def cycle(root, source, name, config, device, rounds, trials, resume=False):
    if not re.fullmatch("[A-Z][0-9]{1,8}", name):
        raise ValueError("bad run ID")
    if not (1 <= trials <= rounds <= 32):
        raise ValueError("bad budget")
    if not resume:
        collect(root, name)
    work = root / name
    if work.is_symlink() or (work / "result.json").exists():
        raise ValueError("invalid or finished cycle")
    obs = load(work / "observation.json")
    first = obs["baseline"]
    pid_namespace.require_current(root, first)
    history = []
    stop = "budget"
    for turn in range(1, rounds + 1):
        record = work / f"feedback{turn}.json"
        if record.exists():
            if record.is_symlink():
                raise ValueError("linked record")
            outcome = load(record)
            validate_saved(root, work, outcome, turn, first, device)
            first = outcome["control"]
        else:
            if any(sha(root / p) != v for p, v in obs["inputs"].items()):
                raise ValueError("site drift")
            if (work / "STOP").exists():
                stop = "operator_stop"
                break
            with (work / f"attempt{turn}").open("x") as marker:
                marker.write(first)
            try:
                prepared = prepare(root, source, work, turn, config, history)
            except (ValueError, SyntaxError, TypeError, KeyError) as err:
                reason = str(err)[:120] if type(err) is ValueError else type(err).__name__
                if isinstance(err, SyntaxError):
                    reason += f" on line {err.lineno}"
                outcome = dict(turn=turn, launched=False, status="BUILD_REJECT", reasons=[reason])
            else:
                if not prepared:
                    stop = "agent_stop"
                    break
                outcome, first = run_one(root, work, turn, first, prepared, device)
            decision = work / f"decision{turn}.json"
            if decision.exists():
                outcome["prior_proposal"] = load(decision)["decision"]
            outcome["control"] = first
            save(record, outcome)
            event(work, "feedback", **{k: v for k, v in outcome.items() if k != "prior_proposal"})
        history.append(outcome)
        if sum(bool(v.get("launched")) for v in history) >= trials:
            break
    public = [{k: v for k, v in h.items() if k != "prior_proposal"} for h in history]
    result = dict(
        baseline=inspect_baseline(root, obs["baseline"]),
        trials=public,
        best=winner(public),
        stop=stop,
        formal=False,
        deployed=False,
    )
    save(work / "result.json", result)
    event(
        work,
        "cycle.done",
        stop=stop,
        turns=len(history),
        passed=sum(r["status"] == "PASS" for r in public),
    )
    return result


def main():
    args = argparse.ArgumentParser()
    args.add_argument("site", type=Path)
    args.add_argument("name")
    args.add_argument("--config", type=Path, required=True)
    args.add_argument("--device", required=True)
    args.add_argument("--rounds", type=int, default=6)
    args.add_argument("--trials", type=int, default=3)
    args.add_argument("--resume", action="store_true")
    opt = args.parse_args()
    os.umask(0o077)
    site = opt.site.resolve(strict=True)
    cycle(
        site,
        site.parents[1] / "vllm",
        opt.name,
        opt.config,
        opt.device,
        opt.rounds,
        opt.trials,
        resume=opt.resume,
    )


if __name__ == "__main__":
    main()
