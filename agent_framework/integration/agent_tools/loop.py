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
import stat
import subprocess
import sys
from threading import Event
from typing import Callable

from . import DIAGNOSTIC_PROFILE, PAUSE_PROFILE, PARALLEL_PROFILE, PROFILE_ENV, SYNC_PROFILE, preflight
from ._loop_controller import endpoint, invoke, transport
from ._loop_host import Session
from ._shared import ROOT, digest, require

API = ROOT / "agents/api-optimizer"
# Choose once at process start. Never infer the lock from the installed files.
PROFILE = os.environ.get(PROFILE_ENV)
ISOLATED_PROFILES = (DIAGNOSTIC_PROFILE, SYNC_PROFILE, PARALLEL_PROFILE)
if PROFILE not in (PAUSE_PROFILE, *ISOLATED_PROFILES):
    PROFILE = None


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


def _node_ready():
    """Resolve the six imports from the actual importer directory, without loading JS."""
    node = shutil.which("node")
    if not node:
        return False
    if PROFILE not in ISOLATED_PROFILES:
        return (API / "node_modules/@modelcontextprotocol/sdk").is_dir()
    root = ROOT.parent
    modules = root / "node_modules"
    if (ROOT.name != "src" or root.stat().st_uid != os.geteuid() or root.stat().st_mode & 0o077
            or os.environ.get("NODE_OPTIONS") or os.environ.get("NODE_PATH")
            or any(os.path.lexists(p / "node_modules")
                   for p in (ROOT, API.parent, API, API / "src"))):
        return False
    imports = {
        "@modelcontextprotocol/sdk/client/index.js": "@modelcontextprotocol/sdk/dist/esm/client/index.js",
        "@modelcontextprotocol/sdk/client/stdio.js": "@modelcontextprotocol/sdk/dist/esm/client/stdio.js",
        "@earendil-works/pi-ai": "@earendil-works/pi-ai/dist/index.js",
        "@earendil-works/pi-coding-agent": "@earendil-works/pi-coding-agent/dist/index.js",
        "ajv": "ajv/dist/ajv.js",
        "smol-toml": "smol-toml/dist/index.js",
    }
    for name, version in json.loads((API / "package.json").read_text())["dependencies"].items():
        package = modules / name / "package.json"
        if package.resolve(strict=True) != package or json.loads(package.read_text())["version"] != version:
            return False
    expected = [modules / p for p in imports.values()]
    if any(p.resolve(strict=True) != p or not p.is_file() for p in expected):
        return False
    js = ("import {fileURLToPath} from 'node:url';"
          "if(process.versions.node.split('.')[0] !== '24') process.exit(1);"
          "console.log(JSON.stringify(process.argv.slice(1).map(x=>fileURLToPath(import.meta.resolve(x)))))")
    result = subprocess.check_output([node, "--input-type=module", "-e", js, *imports],
                                     cwd=API / "src", env={"PATH": os.defpath},
                                     stderr=subprocess.DEVNULL, timeout=15)
    return json.loads(result) == [str(p) for p in expected]


def dependencies():
    issues = []
    if not PROFILE or os.environ.get(PROFILE_ENV) != PROFILE:
        issues.append("explicit approved continuous profile required")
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
    try:
        # Read the package descriptor only after validating the pinned source.
        if issues or not _node_ready():
            issues.append("API dependencies")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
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
            and all(callable(getattr(d.executor, k, None)) for k in
                    ("attach", "authorized", "lease", "execute", "lookup", "lookup_attempt")),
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
    if mode == "run" and not os.path.lexists(path):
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
        return (binding == _binding(d) and d.authorize(mode, dict(binding)) is True
                and d.executor.authorized(dict(binding)) is True)

    require(permission(), "authorization")
    require(len(os.fsencode(endpoint(d.work))) < 104 and not os.path.lexists(endpoint(d.work)),
            "invalid or occupied local endpoint")
    if mode == "run":
        names = {p.name for p in d.work.iterdir()}
        # Recover only a demonstrably pre-dispatch initialization. Never delete,
        # replace or auto-upgrade even a partially written binding.
        require(not names or ("binding.json" in names and names <= {
            "binding.json", "controller.json", "tree.db", "trusted.json", "service", "public"}
            and not any(p.is_symlink() for p in d.work.iterdir())), "existing task")
    else:
        require(all(not p.is_symlink() and p.exists() for p in (
            d.work / "tree.db", d.work / "started.json", d.work / "trusted.json",
            d.work / "service")), "no existing task")
        if _controller_mode(d.work, mode) == "resume":
            _resume_guard(d.work, binding)
    task = dict(d.task, mcp=transport(d.work))
    lock = dict(binding=binding, root=d.executor.root_binding, source=d.source,
                limits=dict(d.limits, budget=asdict(d.limits["budget"])),
                code=preflight(profile=PROFILE)["modules"], route_sha256=digest(str(d.api_config)),
                host_sha256=digest([(p.name, digest(p.read_text())) for p in sorted(Path(
                    __file__).parent.glob("*.py"))]))
    _exclusive_file(d.work / "binding.json", lock, mode)
    _exclusive_file(d.work / "controller.json", task, mode)
    if mode == "resume":
        _exclusive_file(d.work / "started.json", binding, mode)
    host = Session(d.work, d.actor, task, d.executor, d.limits, source=d.source, permission=permission)
    if mode == "run":
        frame = host.capture()
        require(len(frame["nodes"]) == 1 and frame["nodes"][0]["execution_state"] == "queued"
                and not host.tree.unresolved()
                and not any(e["kind"] == "started" for e in frame["events"]), "used tree")
    return host


def _controller_mode(work, mode):
    """An attempt can be interrupted before the first controller exists."""
    intent = work / "controller-started.json"
    state = work / "controller"
    if not os.path.lexists(intent):
        require(not os.path.lexists(state), "unexpected controller")
        return "run"
    require(mode == "resume" and not intent.is_symlink() and intent.is_file()
            and not state.is_symlink() and state.is_dir(), "controller state unknown")
    journal = state / "api-optimizer"
    checkpoint = journal / "checkpoint.json"
    require(not journal.is_symlink() and not checkpoint.is_symlink() and checkpoint.is_file()
            and checkpoint.stat().st_size > 0, "checkpoint missing")
    return "resume"


def receipt_link(report, claim, reservation):
    """Cross-check one private #31 transport. No HTTP interpretation or settlement."""
    mid = reservation["model_request_id"]
    rid = reservation["request_id"]
    index = reservation["call_index"]
    kinds = [k for k in ("planning_id", "analysis_id") if claim.get(k)]
    require(len(kinds) == 1 and mid and rid and type(index) is int and index > 0, "incomplete claim")
    key, = kinds
    model, = [r for r in report["requests"] if r["request_id"] == mid]
    frame, = [f for f in report["tree"]["contexts"] if f["request_id"] == mid]
    grant, = [r for r in report["requests"] if r["request_id"] == rid]
    require(grant["name"] == "tree_claim_analysis" and grant["outcome"] == "confirmed"
            and model["name"] == "responses" and model["kind"] == key.removesuffix("_id")
            and frame["kind"] == model["kind"]
            and model[key] == frame[key] == claim[key]
            and model["call_index"] == frame["call_index"] == index
            and model["reservation_id"] == frame["reservation_id"] == rid
            and frame["claim_request_id"] == claim["claim_request_id"]
            and (rid == claim["claim_request_id"]) == (index == 1), "mismatched reservation")
    return digest([claim[key], claim["claim_request_id"], rid, index, mid, model["outcome"]])


def pending_links(report):
    unresolved = report.get("tree", {}).get("unsettled", [])
    if report.get("reason") in ("provider_rejected", "unknown_model"):
        require(unresolved, "unbound rejection")
    links = []
    for item in unresolved:
        reservation = item.get("reservation") or {}
        if reservation.get("model_request_id"):
            links.append(receipt_link(report, item, reservation))
        elif item.get("reason") in ("provider_rejected", "unknown_model"):
            raise ValueError("unconfirmed model intent")
    require(len(links) == len(set(links)), "duplicate reservation")
    return links


def _check_jobs(journal):
    """An interrupted checkpoint can precede publication of tree.unsettled."""
    for job in journal["privateState"]["tree"]["jobs"]:
        require(not job.get("model") and job.get("failure") not in
                ("provider_rejected", "unknown_model", "model_timeout", "reconcile"),
                "unresolved job")
        reservations = job["reservations"]
        last = reservations[-1]
        require(last["call_index"] == len(reservations) and job["kind"] in ("analysis", "planning"),
                "invalid job reservation")
        entries = [r for r in journal["requests"] if r["name"] == "responses"
                   and r.get("reservation_id") == last["request_id"]]
        if "model_request_id" not in last:
            require(not entries, "unlinked transport")
            continue
        receipt, = entries
        key = job["kind"] + "_id"
        receipt_link(journal, {key: job[key], "claim_request_id": job["claim_id"]}, last)
        require(receipt["request_id"] == last["model_request_id"]
                and receipt["outcome"] in ("received", "rate_limited"),
                "unconfirmed transport")


def _resume_guard(work, binding):
    """Inspect only the owned, closed #31 journal. Never call a live status command."""
    path = work / "controller/api-optimizer/checkpoint.json"
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077 and info.st_nlink == 1, "private checkpoint")
        journal = json.load(stream)
    pending_links(journal)
    _check_jobs(journal)
    require(journal["task_id"] == binding["task_id"]
            and journal["tree"]["tree_id"] == binding["tree_id"]
            and journal["status"] in ("running", "failed_retryable", "reconciliation_required")
            and journal.get("reason") not in ("unknown_model", "provider_rejected", "reconcile")
            and not any(row.get("reason") in ("unknown_model", "provider_rejected")
                        for row in journal["tree"].get("unsettled", ()))
            and not any(row["name"] == "responses" and row["outcome"] in ("sent", "provider_rejected")
                        for row in journal["requests"]),
            "controller reconciliation required")


def cli(mode, work, api_config):
    require(mode in ("run", "resume"), "continuous controller only")
    return [shutil.which("node"), "cli.js", mode, "--continuous",
            "--state", str(work / "controller"), "--task", str(work / "controller.json"),
            "--api-config", str(api_config)]


async def drive(host, mode, stopping, launch):
    """Start the one runtime, seal its root and enter the internal controller once."""
    require(mode in ("run", "resume") and not stopping.is_set(), "mode")
    if mode == "resume":
        host.reconcile_runs()
    try:
        host.start(resuming=mode == "resume")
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
    finally:
        host.disconnect(stopping)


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
            action = _controller_mode(d.work, mode)
            _exclusive_file(d.work / "controller-started.json", _binding(d), action)
            report = await invoke(host, cli(action, d.work, d.api_config), stopping=event)
            result["controller_status"] = report["status"]
            if report["status"] == "cancelled" or (report["status"] == "stopped"
                                                  and host.capture()["state"] == "running"):
                event.set()
            result["unsettled"] = len(report.get("tree", {}).get("unsettled", []))
            result["pending_links"] = pending_links(report)
            require(report["status"] == "stopped" and result["unsettled"] == 0,
                    "controller unavailable")

        with ownership(d.work):
            old = {s: signal.signal(s, lambda *_: stopping.set()) for s in (signal.SIGINT, signal.SIGTERM)}
            try:
                host = _deployment_session(d, argv[0])
                if argv[0] == "run":
                    host.check_access()
                    require(not stopping.is_set(), "stopping")
                    _exclusive_file(d.work / "started.json", _binding(d), "run")
                try:
                    status = asyncio.run(drive(host, argv[0], stopping, launch))
                finally:
                    result["drain"] = host.drain
                require(status["loop"]["reason"] != "baseline_failed"
                        and not host.runtime.errors and not host.tree.unresolved(), "unconfirmed result")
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
