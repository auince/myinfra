"""Trusted site adapter for the Qwen3 loop. All timings come from fresh MyInfra runs."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import pid_namespace
from .build_window import launching
from .profile import rank


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False, sort_keys=True)


def event(work, what, **ctx):
    record = dict(event=what, ts_ns=time.time_ns(), **ctx)
    with (work / "journal.jsonl").open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f, flush=True)
    print(json.dumps(record), flush=True)


class TrialFailed(RuntimeError):
    """An unsuccessful candidate with confirmed GPU cleanup."""


class SiteUnsafe(RuntimeError):
    """The supervisor cannot prove release. Block further launches."""


def require_cleanup(root, task, code):
    state = root / "scratch" / task / "clean"
    try:
        if state.resolve() != state:
            raise ValueError("linked state")
        data = json.loads(state.read_bytes())
        if not (
            type(data["code"]) is int
            and (data["code"] == code or (data["code"] < 0 and data["code"] % 256 == code))
            and all(type(data[k]) is int and 0 <= data[k] < 500 for k in ("start", "post"))
        ):
            raise ValueError("incomplete cleanup")
    except (OSError, KeyError, ValueError, TypeError):
        raise SiteUnsafe("unconfirmed GPU release") from None
    if code:
        raise TrialFailed("site_trial_failed")


def launch(root, task, checkout=None, *, probe=None):
    if not re.fullmatch("U[A-Z0-9]{1,35}", task):
        raise ValueError("unsafe identifier")
    program = root / "bin/run.py"
    if task.startswith("UNSYS") and probe is None:
        raise ValueError("reserved profiler prefix")
    if probe is not None:
        if (
            not re.fullmatch("UNSYS[A-Z][0-9]{1,8}", task)
            or checkout is not None
            or probe != root / ("nsys-" + task[5:]) / "probe.py"
            or probe.resolve(strict=True) != probe
        ):
            raise ValueError("invalid profiler task")
        program = probe
    cmd = [sys.executable, "-B", "-u", str(program), task, "local"]
    if checkout is not None:
        cmd.append(str(checkout.resolve(strict=True)))
    if (root / "PAUSED.json").exists():
        raise SiteUnsafe("site paused pending cleanup")
    launch_attempted = False
    try:
        with launching(root, task), (root / (task + ".control")).open("xb") as out:
            launch_attempted = True
            isolated = probe is None and pid_namespace.isolated(root)
            execute = pid_namespace.run if isolated else subprocess.run
            proc = execute(
                cmd,
                cwd=root,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=420,
                env={"PATH": os.defpath, "HOME": str(Path.home())},
            )
        require_cleanup(root, task, proc.returncode)
    except (SiteUnsafe, subprocess.TimeoutExpired, OSError) as error:
        if not launch_attempted and isinstance(error, FileExistsError):
            # A control name collision leaves no device process to clean up.
            raise
        save(root / "PAUSED.json", {"task": task, "reason": type(error).__name__})
        raise SiteUnsafe("site paused pending cleanup") from None


def collect(root, name, run=launch):
    if not re.fullmatch("[A-Z][0-9]{1,8}", name):
        raise ValueError("bad run ID")
    work = root / name
    work.mkdir(mode=0o700)
    base = "UB" + name
    profiler = "UPROF" + name
    event(work, "baseline.start", task=base)
    run(root, base)
    event(work, "baseline.done", task=base)
    event(work, "profile.start", task=profiler)
    run(root, profiler)
    folder = root / "scratch" / profiler
    (trace,) = (folder / "prof").glob("*.pt.trace.json.gz")
    profile = rank(trace)
    save(work / "profile.json", profile)
    event(
        work,
        "profile.done",
        task=profiler,
        kernels=profile["num_kernels"],
        sha256=profile["trace_sha256"],
    )
    save(
        work / "observation.json",
        dict(
            baseline=base,
            profile=profiler,
            inputs={
                p: sha(root / p)
                for p in (
                    "bin/requests.json",
                    "bin/holdout.json",
                    "bin/queue-plan.json",
                    "bin/reference.json",
                    "bin/run.py",
                    "bin/trial.py",
                    "bin/tracing.py",
                    "judge.py",
                    "extract.py",
                )
            },
            profile_sha256=sha(work / "profile.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    os.umask(0o077)
    collect(args.site.resolve(), args.name)
