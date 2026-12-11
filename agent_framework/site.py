"""Trusted L40 site entry point. Workers receive no shell or path arguments."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from threading import Event
import time
import xml.etree.ElementTree as XML

from .harness.integrity import verify
from .harness.sandbox import sandbox_command
from .store import Store, attempt_id, timestamp


PACKAGE = Path(__file__).resolve().parent
PROFILE = PACKAGE / "sites" / "l40-frp.json"
SITE_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C",
            "GIT_OPTIONAL_LOCKS": "0", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null"}


class SiteError(Exception):
    def __init__(self, code, message, status="failed_fatal"):
        super().__init__(message)
        self.code = code
        self.status = status


def host_cmd(*argv):
    return subprocess.check_output(argv, env=SITE_ENV, text=True, timeout=15).strip()


def gpu_device(profile):
    listing = host_cmd("nvidia-smi", "-i", str(profile["gpu_index"]),
                       "--query-gpu=uuid", "--format=csv,noheader")
    if listing != profile["gpu_uuid"]:
        raise SiteError("env_mismatch", "GPU 0 UUID differs from the frozen site profile")
    tree = XML.fromstring(host_cmd("nvidia-smi", "-q", "-x", "-i", listing))
    gpus = tree.findall("gpu")
    if len(gpus) != 1 or gpus[0].findtext("uuid") != listing:
        raise SiteError("env_mismatch", "Unable to map the frozen GPU UUID to a device node")
    gpu = gpus[0]
    if any("C" in (entry.findtext("type") or "C") for entry in gpu.findall("processes/process_info")):
        raise SiteError("infra_error", "GPU 0 already has a compute process", "blocked")
    return Path("/dev") / f"nvidia{int(gpu.findtext('minor_number'))}"


def commits(profile):
    actual = {}
    for name, repo in profile["repos"].items():
        prefix = ("git", "-c", f"safe.directory={repo['path']}", "-C", repo["path"])
        actual[name] = host_cmd(*prefix, "rev-parse", "HEAD")
        dirty = host_cmd(*prefix, "status", "--porcelain", "--untracked-files=normal")
        if actual[name] != repo["commit"] or dirty:
            raise SiteError("env_mismatch", f"{name} baseline has changed")
    return actual


@contextmanager
def exclusive(path, *, busy=None):
    with path.open("ab") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if busy is not None:
                raise busy from None
            yield False
        else:
            yield True


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def supervise(command, stdout, stderr, timeout_s, cancelled):
    deadline = time.monotonic() + timeout_s
    with subprocess.Popen(command, env={}, stdin=subprocess.DEVNULL, stdout=stdout,
                          stderr=stderr, start_new_session=True) as process:
        try:
            while True:
                if cancelled():
                    raise SiteError(None, "Cancellation requested", "cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SiteError("hang_timeout", "A0 probe exceeded its wall time",
                                    "failed_retryable")
                try:
                    return process.wait(timeout=min(remaining, 0.2))
                except subprocess.TimeoutExpired:
                    continue
        finally:
            stop_group(process)


def prepare_worktrees(profile, workspace):
    for name, repo in profile["repos"].items():
        tree = workspace / name
        host_cmd("git", "clone", "--quiet", "--shared", "--no-checkout", "--", repo["path"], str(tree))
        host_cmd("git", "-C", str(tree), "-c", "core.hooksPath=/dev/null",
                 "checkout", "--quiet", "--detach", repo["commit"])
        if name == "vllm":
            baseline = Path(repo["path"])
            for extension in (baseline / "vllm").rglob("*.abi3.so"):
                link = tree / extension.relative_to(baseline)
                if not link.exists():
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(extension)


def read_evidence(path):
    candidates = [line.removeprefix("A0_PROBE ") for line in path.read_text().splitlines()
                  if line.startswith("A0_PROBE ")]
    if len(candidates) != 1:
        raise SiteError("invalid_run", "Expected one A0_PROBE evidence record")
    return json.loads(candidates[0])


class SiteRunner:
    def __init__(self):
        self.profile = json.loads(PROFILE.read_text())
        self.store = Store(self.profile["state_dir"])

    def run(self, job_id, driver, stop):
        attempt_id(job_id)
        if driver not in ("site", "api", "codex"):
            raise ValueError("Unknown A0 driver")
        root = self.store.path
        with exclusive(root / f"{job_id}.lock") as acquired:
            if not acquired:
                existing = self.store.status(job_id)
                if existing is None or existing["driver"] != driver:
                    raise ValueError("A0 attempt is owned by another invocation")
                return existing
            fresh = self.store.claim(job_id, driver)
            prior = self.store.status(job_id)
            if prior["driver"] != driver:
                raise ValueError("A0 attempt already belongs to another driver")
            if not fresh and prior["status"] != "running":
                return prior

            result = {
                "task_id": "a0-l40-frp", "attempt_id": job_id, "job_id": job_id,
                "site_ref": self.profile["site_ref"], "driver": driver,
                "started_at": prior["started_at"], "harness_unchanged": False,
            }
            try:
                if not fresh:
                    raise SiteError("infra_error", "Previous attempt was interrupted", "failed_retryable")
                result.update(self.execute(job_id, stop))
                result.update(status="succeeded", error_code=None)
            except SiteError as failure:
                result.update(status=failure.status, error_code=failure.code, detail=str(failure))
            except (OSError, ValueError, subprocess.SubprocessError) as failure:
                result.update(status="failed_fatal", error_code="infra_error", detail=str(failure))
            result["finished_at"] = timestamp()
            self.store.finish(result)
            return self.store.status(job_id)

    def execute(self, job_id, stop):
        profile = self.profile
        root = self.store.path
        run = root / job_id
        run.mkdir(mode=0o700)

        def cancelled():
            return stop.is_set() or self.store.status(job_id)["cancel_requested"]

        if cancelled():
            raise SiteError(None, "Cancellation requested", "cancelled")
        try:
            digest = verify(PACKAGE)
        except (OSError, ValueError) as failure:
            raise SiteError("judge_rejected", str(failure)) from failure
        with exclusive(root / f"{profile['gpu_uuid']}.lock", busy=SiteError(
                "infra_error", "GPU 0 already leased by A0", "blocked")):
            device = gpu_device(profile)
            before = commits(profile)
            with tempfile.TemporaryDirectory(prefix=f"a0-{job_id}-", dir="/data/lch/tmp") as scratch:
                workspace = Path(scratch)
                tmp = workspace / "tmp"
                tmp.mkdir(mode=0o700)
                prepare_worktrees(profile, workspace)
                command = sandbox_command(profile, PACKAGE, tmp, workspace, device)
                with (run / "stdout.log").open("wb") as stdout, (run / "stderr.log").open("wb") as stderr:
                    code = supervise(command, stdout, stderr, profile["timeout_s"], cancelled)
                if code:
                    raise SiteError("invalid_run", f"Sandbox exited {code}. See {run / 'stderr.log'}")
            evidence = read_evidence(run / "stdout.log")
            try:
                if verify(PACKAGE) != digest:
                    raise ValueError("Frozen harness changed during the probe")
            except (OSError, ValueError) as failure:
                raise SiteError("judge_rejected", str(failure)) from failure
            if commits(profile) != before:
                raise SiteError("env_mismatch", "Baseline changed during the probe")
        return {
            "harness_unchanged": True, "judge_sha256": digest,
            "git_commits_actual": before, "audit_ref": str(run),
            "evidence": evidence,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "status", "cancel", "mcp"))
    parser.add_argument("job_id", type=attempt_id)
    parser.add_argument("--driver", choices=("api", "codex"))
    args = parser.parse_args()
    if (args.action == "mcp") != (args.driver is not None):
        parser.error("--driver is required for mcp and valid only for mcp")
    stop = Event()
    for signo in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signo, lambda *_: stop.set())
    runner = SiteRunner()
    if args.action == "mcp":
        from .mcp_server import serve
        serve(runner, args.job_id, args.driver, stop)
        return
    if args.action == "run":
        result = runner.run(args.job_id, "site", stop)
    elif args.action == "status":
        result = runner.store.status(args.job_id)
    else:
        result = {"job_id": args.job_id, "cancel_requested": runner.store.cancel(args.job_id)}
    print(json.dumps(result, sort_keys=True))
    return int(args.action == "run" and result["status"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
