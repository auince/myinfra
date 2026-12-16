"""Host mapping for the Qwen pilot's per-launch bwrap PID namespaces.

The launcher owns <task>.control outside every writable sandbox. The sandbox
cannot assert a host PID. Its original process/module records use local PIDs.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from . import verifier as v

_MARKER = b"myinfra.host-engine.v1 "


def isolated(root):
    program = root / "bin/run.py"
    return (
        sys.platform == "linux" and program.is_file() and b"--unshare-pid" in program.read_bytes()
    )


def require_current(root, task):
    """Historical records remain readable, but cannot seed a new PID scope."""
    if isolated(root):
        try:
            if bindings(root, [task]):
                return
        except (OSError, v._Invalid, ValueError, KeyError, TypeError):
            pass
        raise ValueError("missing host PID evidence, collect a fresh site observation")


def _sample(launcher, proc=Path("/proc")):
    """Only inspect descendants of *our* trusted run.py, never unrelated jobs."""
    boot = (proc / "sys/kernel/random/boot_id").read_text().strip()
    pending = [(launcher, None)]
    seen, matches = set(), []
    while pending:
        pid, parent = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        folder = proc / str(pid)
        try:
            status = (folder / "status").read_bytes().splitlines()
            if parent is not None:
                (ppid,) = [int(row.split()[1]) for row in status if row.startswith(b"PPid:")]
                if ppid != parent:
                    continue
            if b"EngineCor" in (folder / "comm").read_bytes():
                (chain,) = [row.split()[1:] for row in status if row.startswith(b"NSpid:")]
                if len(chain) != 2 or int(chain[0]) != pid:
                    continue
                # Same boot clock and process-start tick used by trusted bin/linkage.py.
                ticks = (folder / "stat").read_bytes().rsplit(b")", 1)[1].split()[19].decode()
                local = int(chain[1])
                identity = v._digest(dict(pid=local, start_ticks=ticks, boot=boot))
                matches.append(
                    dict(
                        pid=pid,
                        local_pid=local,
                        instance=identity,
                        boot_sha256=v._digest(boot),
                        observed_ns=time.monotonic_ns(),
                    )
                )
            for path in folder.glob("task/*/children"):
                try:
                    pending.extend((int(child), pid) for child in path.read_bytes().split())
                except FileNotFoundError:
                    pass
        except (FileNotFoundError, ProcessLookupError):
            continue  # e.g. a short-lived device sampler
    (engine,) = matches
    return engine


def run(cmd, *, cwd, stdout, timeout, **kwargs):
    """Sample while the engine is alive. Always drain the launcher and its cleanup."""
    end = time.monotonic() + timeout
    task = cmd[4]
    begin = cwd / "scratch" / task / "process-begin.json"
    sample = None
    with subprocess.Popen(cmd, cwd=cwd, stdout=stdout, **kwargs) as child:
        try:
            while child.poll() is None:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    child.wait(timeout=remaining if sample else min(remaining, 0.25))
                except subprocess.TimeoutExpired:
                    if sample is None and begin.is_file():
                        try:
                            sample = _sample(child.pid)
                        except (OSError, ValueError, IndexError):
                            pass  # Retry while the process tree stabilizes.
        except BaseException:
            child.kill()
            raise
        if child.returncode == 0:
            # Never let failed observation silently opt into the legacy PID check.
            record = dict(task=task, engine=sample)
            stdout.write(_MARKER + json.dumps(record, sort_keys=True).encode() + b"\n")
            stdout.flush()
        return subprocess.CompletedProcess(cmd, child.returncode)


def _bound(ok):
    v._check(ok, "process_mismatch")


def _read_stamp(root, task):
    folder = v._task_dir(root, task)
    control = v._read(root / (task + ".control"))
    rows = [line[len(_MARKER) :] for line in control.splitlines() if line.startswith(_MARKER)]
    if not rows:
        return None
    _bound(len(rows) == 1)
    stamp = json.loads(rows[0], object_pairs_hook=v._unique)
    item = stamp["engine"]
    _bound(stamp["task"] == task and type(item) is dict)
    _bound(type(item["boot_sha256"]) is str and len(item["boot_sha256"]) == 64)
    _bound(all(type(item[k]) is int and item[k] > 0 for k in ("pid", "local_pid", "observed_ns")))
    ctx = v._load(folder / "run-context.json")
    _bound(ctx["attempt_id"] == task)
    for phase in ("begin", "end"):
        snapshot = v._load(folder / f"process-{phase}.json")
        (engine,) = [p for p in snapshot["processes"] if p["role"] == "engine"]
        _bound(
            snapshot["attempt_id"] == task and snapshot["run_id"] == ctx["run_id"]
            and not snapshot["unobserved"]
            and type(engine["pid"]) is int and engine["pid"] == item["local_pid"]
            and engine["instance"] == item["instance"]
        )
        if phase == "begin":
            _bound(snapshot["after_ns"] <= item["observed_ns"])
        else:
            _bound(item["observed_ns"] <= snapshot["before_ns"])
    return dict(
        item, task=task, run_id=ctx["run_id"], control_sha256=hashlib.sha256(control).hexdigest()
    )


def bindings(root, tasks):
    """Every role, including supplemental trials, must use the same PID scope."""
    rows = [_read_stamp(root, task) for task in tasks]
    if not any(rows):
        return {}
    _bound(all(rows) and len({row["boot_sha256"] for row in rows}) == 1)
    for field in ("pid", "instance", "run_id"):
        v._check(len({row[field] for row in rows}) == len(tasks), "process_reuse")
    return dict(zip(tasks, rows, strict=True))


def _project(row, stamp):
    _bound(
        row["pid"] == stamp["local_pid"] and row["instance"] == stamp["instance"]
        and row["run_id"] == stamp["run_id"] and "host_engine" not in row
    )
    return dict(row, pid=stamp["pid"], host_engine=stamp)


def project(root, proof, tasks, code):
    """Keep original extraction intact. Rejudge in a single, host-wide PID scope."""
    stamps = bindings(root, tasks)
    if not stamps:
        return code
    source = v._load(proof / "verdict.json")
    names = [str((proof / (name + ".json")).relative_to(root)) for name in ("plan", *v.ROLES)]
    v._pins(root)
    repeated, raw, err = v._execute(root, "judge.py", *names)
    _bound(not err and repeated == code and v._digest(json.loads(raw)) == v._digest(source))
    if source["status"] == "INVALID" and source["reasons"] != ["ValueError: reused pid"]:
        return code
    local = proof / "sandbox"
    local.mkdir(mode=0o700)
    for key in ("plan", *v.ROLES, "verdict"):
        name = key + ".json"
        (proof / name).rename(local / name)
    plan = v._load(local / "plan.json")
    projected = {"plan": dict(plan, host_tasks=list(tasks))}
    for role, task in zip(v.ROLES, tasks, strict=True):
        projected[role] = _project(v._load(local / (role + ".json")), stamps[task])
    for key, row in projected.items():
        with (proof / (key + ".json")).open("x") as stream:
            json.dump(row, stream, allow_nan=False, sort_keys=True)
    v._pins(root)
    code, raw, err = v._execute(root, "judge.py", *names)
    _bound(not err)
    with (proof / "verdict.json").open("xb") as stream:
        stream.write(raw)
    check_saved(root, proof, projected["plan"])
    return code


def check_saved(root, proof, plan):
    """Check the projection and the original host evidence during offline replay."""
    if "host_tasks" not in plan:
        return
    tasks = plan["host_tasks"]
    _bound(type(tasks) is list and len(tasks) == len(set(tasks)) == 3)
    stamps = bindings(root, tasks)
    _bound(bool(stamps))
    if "bundle" in plan:
        _bound(tasks == plan["bundle"]["tasks"])
        # The bundle replay compares each member to the aggregate, including
        # host_engine, after the member's source and hash have been checked.
        return
    local = v._folder(proof / "sandbox")
    _bound(plan == dict(v._load(local / "plan.json"), host_tasks=tasks))
    original = v._load(local / "verdict.json")
    for name in ("plan", *v.ROLES):
        _bound(original["evidence_sha256"][name] == v._sha(local / (name + ".json")))
    for role, task in zip(v.ROLES, tasks, strict=True):
        row = v._load(local / (role + ".json"))
        mapped = v._load(proof / (role + ".json"))
        _bound(v._digest(mapped) == v._digest(_project(row, stamps[task])))
        directory = v._task_dir(root, task)
        _bound(row["raw_sha256"] == {p.name: v._sha(p) for p in directory.glob("*.json")})
