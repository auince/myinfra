"""Continuous API host. Only the trusted launcher can supply the private deployment."""

import asyncio
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from threading import Event
from typing import Callable

from . import PROFILE_ENV, preflight
from ._loop_controller import invoke, transport
from ._loop_host import Session
from ._tree_cpu import digest, require
from .tree import ROOT

PROFILE = "continuous-loop"
API = ROOT / "agents/api-optimizer"


@dataclass(frozen=True, repr=False, kw_only=True)
class Deployment:
    """Private references only. Never unpack CLI, JSON or model fields into this object."""

    work: Path
    actor: str
    task: dict
    limits: dict
    executor: object
    api_config: Path
    authorize: Callable[[str, dict], bool]
    source: tuple[str, str] | None = None


def dependencies():
    issues = []
    if os.environ.get(PROFILE_ENV) != PROFILE:
        issues.append("continuous-loop required")
    try:
        modules = preflight(profile=PROFILE)["modules"]
        issues.extend(k for k, v in modules.items() if v["files"] != "match")
    except ValueError:
        issues.append("continuous sources not pinned")
    try:
        if importlib.metadata.version("mcp") != "2.3.0":
            issues.append("MCP version")
    except importlib.metadata.PackageNotFoundError:
        issues.append("MCP SDK")
    if not shutil.which("node") or not (API / "node_modules/@modelcontextprotocol/sdk").is_dir():
        issues.append("API dependencies")
    return issues


def _binding(deployment):
    d = deployment
    task = d.task
    require(task.keys() <= {"task_id", "run_id", "attempt_id", "goal", "workload_id", "budget",
                            "tree", "instructions", "context_bytes", "tool_output_bytes"}
            and task["tree"].keys() <= {"continuous", "tree_id", "repos", "configs",
                                        "acceptance", "analysis_concurrency"}
            and task["tree"]["continuous"] is True and d.actor and callable(d.authorize),
            "continuous API task required")
    require(d.limits.keys() <= {"rules", "policy_version", "budget", "resources", "run_seconds",
                                "analysis_seconds", "target_score"}
            and d.limits["budget"].parallel == 1 and len(d.limits["resources"]) == 1
            and tuple(d.limits["resources"][0]) == ("gpu0", "gpu1")
            and all(callable(getattr(d.executor, k, None)) for k in ("attach", "lease", "execute", "lookup")),
            "paired executor required")
    require(d.source == ("trl", "trl/trainer/grpo_trainer.py")
            and task["tree"].get("repos") == ["trl"] and "configs" not in task["tree"],
            "only the approved site boundary")
    if d.source:
        require(callable(getattr(d.executor, "source_at", None)) and d.source[0] in d.executor.repos
                and d.source[1] and not Path(d.source[1]).is_absolute()
                and ".." not in Path(d.source[1]).parts, "source authorization")
    require(d.api_config.is_absolute() and not d.api_config.is_symlink()
            and d.api_config.is_file() and d.api_config.stat().st_uid == os.geteuid()
            and not d.api_config.stat().st_mode & 0o077, "private route reference")
    return dict(task_id=task["task_id"], tree_id=task["tree"]["tree_id"], actor_id=d.actor,
                task_sha256=digest(task), root_revision_id=d.executor.root_binding["revision_id"])


@contextmanager
def ownership(work):
    require(work.is_absolute() and work.resolve(strict=True) == work and work.is_dir()
            and work.stat().st_uid == os.geteuid() and not work.stat().st_mode & 0o077,
            "private work directory")
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _exclusive_file(path, value, mode):
    if mode == "run":
        with path.open("x") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        from agent_framework.optimizer_tools.config import trusted_json
        require(digest(trusted_json(path)) == digest(value), "binding changed")


def _deployment_session(d, mode):
    binding = _binding(d)

    def permission():
        return binding == _binding(d) and d.authorize(mode, dict(binding)) is True

    require(permission(), "authorization")
    if mode == "run":
        require(not any(d.work.iterdir()), "existing task")
    else:
        require(all(not p.is_symlink() and p.exists() for p in (
            d.work / "tree.db", d.work / "controller", d.work / "trusted.json",
            d.work / "service")), "no existing task")
    task = dict(d.task, mcp=transport(d.work))
    lock = dict(binding=binding, root=d.executor.root_binding, source=d.source,
                limits=dict(d.limits, budget=asdict(d.limits["budget"])),
                code=preflight(profile=PROFILE)["modules"], route_sha256=digest(str(d.api_config)),
                host_sha256=digest([(p.name, digest(p.read_text())) for p in sorted(Path(
                    __file__).parent.glob("*.py"))]))
    _exclusive_file(d.work / "binding.json", lock, mode)
    _exclusive_file(d.work / "controller.json", task, mode)
    return Session(d.work, d.actor, task, d.executor, d.limits, source=d.source, permission=permission)


def cli(mode, work, api_config):
    require(mode in ("run", "resume"), "continuous controller only")
    return [shutil.which("node"), "cli.js", mode, "--continuous",
            "--state", str(work / "controller"), "--task", str(work / "controller.json"),
            "--api-config", str(api_config)]


async def drive(host, mode, stopping, launch):
    """Start the one runtime, seal its root and enter the internal controller once."""
    require(mode in ("run", "resume") and not stopping.is_set(), "mode")
    host.start()
    try:
        while True:
            host.check_access()
            status = host.capture()
            require(not stopping.is_set() and not host.runtime.errors
                    and not host.tree.unresolved(), "reconciliation required")
            if status["state"] != "running":
                return status
            root, = (n for n in status["nodes"] if n["node_id"] == status["root_node_id"])
            if root["execution_state"] == "succeeded":
                require(root["revision_id"] == host.params["root_revision_id"]
                        and root["score"] > 0, "missing baseline")
                break
            await asyncio.sleep(0.05)
        await launch(host, mode, stopping)
        status = host.capture()
        require(status["state"] in ("completed", "exhausted", "stopped")
                and not host.tree.unresolved() and not host.runtime.errors, "unconfirmed completion")
        return status
    except BaseException:
        if not host.revoked.is_set():
            host.stop()
        raise
    finally:
        if not host.revoked.is_set():
            host.close()


def main(argv=None, *, deployment=None):
    argv = sys.argv[1:] if argv is None else argv
    missing = dependencies()
    if type(deployment) is not Deployment:
        missing.append("trusted controller and site deployment")
    if argv not in (["run"], ["resume"]):
        missing.append("run or resume")
    result = dict(profile=PROFILE, formal="blocked", ok=False, missing=missing)
    try:
        require(not missing, "degraded")
        d = deployment
        stopping = Event()

        async def launch(host, mode, event):
            report = await invoke(host, cli(mode, d.work, d.api_config), stopping=event)
            require(report["status"] not in ("reconciliation_required", "failed_fatal",
                                             "failed_retryable"), "controller unavailable")

        with ownership(d.work):
            old = {s: signal.signal(s, lambda *_: stopping.set()) for s in (signal.SIGINT, signal.SIGTERM)}
            try:
                host = _deployment_session(d, argv[0])
                status = asyncio.run(drive(host, argv[0], stopping, launch))
                result.update(ok=True, state=status["state"], loop=status["loop"],
                              snapshot_cursor=status["snapshot_cursor"])
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
    except Exception:
        result.update(error="unavailable")
    print(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
