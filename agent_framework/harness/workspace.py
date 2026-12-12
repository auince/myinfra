"""Controller-side workspace provisioning for a single #14 job attempt."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys

from .task_policy import (
    ENGINE_KEYS, NAME, StrictEnvError, check_site_health, digest, identifier, load_profile,
    parse_gpu_indices, private_directory, read_private, read_strict_env_file, resolve_gpu_devices,
)


SITE_ENV = {
    "PATH": "/usr/bin:/bin",
    "LC_ALL": "C",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_ALLOW_PROTOCOL": "file",
    "GIT_TERMINAL_PROMPT": "0",
}


def host_cmd(*argv: str, timeout: int = 30) -> str:
    return subprocess.check_output(argv, env=SITE_ENV, text=True, timeout=timeout,
                                   stderr=subprocess.DEVNULL).strip()


def link_vllm_abi3_extensions(baseline_vllm_repo, worktree_vllm_repo) -> list[str]:
    """Only link regular baseline extensions into a fresh, local Python worktree."""
    base = Path(baseline_vllm_repo).resolve(strict=True)
    dest = Path(worktree_vllm_repo).resolve(strict=True)
    linked = []
    if (base / "vllm").is_symlink():
        raise PermissionError("Unsafe extension source")
    for ext in sorted((base / "vllm").rglob("*.abi3.so")):
        if ext.resolve(strict=True) != ext or not ext.is_file():
            raise PermissionError("Unsafe extension")
        rel = ext.relative_to(base)
        link = dest / rel
        if link.parent.resolve() != link.parent:
            raise PermissionError("Unsafe extension destination")
        link.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(ext, start=link.parent)
        if not link.is_symlink():
            link.symlink_to(target)
        if os.readlink(link) != target or link.resolve(strict=True) != ext:
            raise PermissionError("Extension link mismatch")
        linked.append(rel.as_posix())
    return linked


def _clone_task_repo(name, repo_spec, ref_dir, cand_dir, *, native=False) -> dict:
    """Fresh provisioning only. A prior checkout (even clean) belongs to an earlier attempt."""
    source, commit = repo_spec["path"], repo_spec["commit"]
    if not Path(source).is_absolute() or not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("Expected a pinned local source")
    for path in (ref_dir, cand_dir):
        if os.path.lexists(path):
            raise FileExistsError("Refusing checkout reuse")
    for path, branch in ((ref_dir, "HEAD"), (cand_dir, "opt")):
        path.mkdir(mode=0o700)
        host_cmd("git", "-c", f"safe.directory={source}", "clone", "--quiet", "--shared",
                 "--no-checkout", "--", source, str(path), timeout=120)
        git = ("git", "-C", str(path), "-c", "core.hooksPath=/dev/null")
        mode = ("--detach",) if branch == "HEAD" else ("-b", branch)
        host_cmd(*git, "checkout", "--quiet", *mode, commit, timeout=120)
        if (host_cmd(*git, "rev-parse", "HEAD") != commit or
                host_cmd(*git, "rev-parse", "--abbrev-ref", "HEAD") != branch or
                host_cmd(*git, "status", "--porcelain", "--untracked-files=all")):
            raise PermissionError("Checkout identity or cleanliness mismatch")
    links = link_vllm_abi3_extensions(source, cand_dir) if name == "vllm" and not native else []
    return {"reference": str(ref_dir), "worktree": str(cand_dir), "commit": commit,
            "branch": "opt", "abi3_symlinks": links}


def _write_new(path: Path, data: str | bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(data.encode() if isinstance(data, str) else data)


def _mkdirs(base: Path, *parts: str) -> Path:
    for part in parts:
        base = base / identifier(part)
        base.mkdir(mode=0o700, exist_ok=True)
        private_directory(base)
    return base


@dataclass(frozen=True)
class Job:
    """Canonical host paths and guest environment. No shell or host environment expansion."""
    identity: dict
    profile: dict
    root: Path
    tmp: Path

    @property
    def ws(self) -> Path:
        return self.root / "ws"

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def build(self) -> Path:
        return self.root / "build"

    @property
    def output(self) -> Path:
        return self.ws / "runs"

    @property
    def formulation(self) -> Path:
        return self.root.with_name(self.root.name + "_formulation")

    @property
    def job_id(self) -> str:
        return digest(self.receipt)

    @cached_property
    def receipt(self) -> dict:
        # Detect a swapped tree even if its replacement has the same name, uid and mode.
        mounts = {}
        for path in (*self.directories, *self.candidates):
            st = private_directory(path).stat()
            mounts[str(path)] = [st.st_dev, st.st_ino]
        return {**self.identity, "mounts_sha256": digest(mounts)}

    @cached_property
    def read_only(self) -> tuple[Path, ...]:
        return (self.ws / "targets" / "reference", self.ws / "inputs", self.ws / "baseline",
                self.ws / "bench", self.ws / "numerics", self.ws / "task", self.output / "final",
                self.root / "harness")

    @cached_property
    def candidates(self) -> tuple[Path, ...]:
        return tuple(self.ws / name for name in self.profile["repos"])

    @cached_property
    def directories(self) -> tuple[Path, ...]:
        return (self.ws, self.ws / "targets", self.output, *self.read_only,
                self.root / "logs", self.home, self.build,
                *(self.build / d for d in ("torch_extensions", "triton", "inductor", "ccache")),
                self.tmp, self.tmp / "ipc")

    def guest(self, path: Path) -> Path:
        # Preserve the relative depth of prebuilt links in a provisioned worktree.
        if self.identity["clone_repos"]:
            return path
        return Path("/job") / path.relative_to(self.root)

    @cached_property
    def environment(self) -> dict[str, str]:
        build = self.guest(self.build)
        candidates = tuple(self.guest(p) for p in self.candidates)
        conda, cuda = self.profile["conda_env"], self.profile["cuda_home"]
        return {
            "HOME": "/home/myinfra", "TMPDIR": "/tmp", "XDG_RUNTIME_DIR": "/tmp/ipc",
            "PATH": f"{conda}/bin:{cuda}/bin:/usr/bin:/bin",
            "PYTHONPATH": os.pathsep.join(map(str, candidates)),
            **{f"WORKTREE_{p.name.upper()}": str(p) for p in candidates},
            "MYINFRA_JOB_BUILD": str(build),
            "MYINFRA_JOB_OUTPUT": str(self.guest(self.output)),
            "TORCH_EXTENSIONS_DIR": str(build / "torch_extensions"),
            "TRITON_CACHE_DIR": str(build / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(build / "inductor"),
            "CCACHE_DIR": str(build / "ccache"),
            "MAX_JOBS": str(self.identity["max_jobs"]),
            "CUDA_HOME": cuda, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "",
            "TORCH_CUDA_ARCH_LIST": "8.9", "NCCL_CUMEM_HOST_ENABLE": "0",
            "NCCL_CUMEM_ENABLE": "0", "NCCL_IB_DISABLE": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": "/tmp/hf", "VLLM_CACHE_ROOT": "/tmp/vllm", "LC_ALL": "C",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        }

    def render_environment(self) -> str:
        return "".join(f"export {key}={shlex.quote(value)}\n" for key, value in self.environment.items())


def _job(root: Path, profile: dict, *, max_jobs, tmp_base, clone_repos, native) -> Job:
    limit = profile["max_jobs_default"]
    if type(max_jobs) is not int or not 1 <= max_jobs <= limit:
        raise ValueError("Invalid job concurrency")
    if type(clone_repos) is not bool or type(native) is not bool:
        raise ValueError("Invalid job mode")
    if (root.parents[2].name != "jobs" or root.name.lower().endswith("_formulation")
            or any(c in str(root) for c in ":\r\n")):
        raise ValueError("Invalid workspace layout")
    st = root.stat()
    identity = {
        "schema": 1, "task_id": identifier(root.name),
        "run_id": identifier(root.parent.parent.name), "attempt_id": identifier(root.parent.name),
        "owner_uid": st.st_uid, "root": str(root), "directory": [st.st_dev, st.st_ino],
        "site_ref": profile["site_ref"], "profile_sha256": digest(profile),
        "target_commits": {name: spec["commit"] for name, spec in profile["repos"].items()},
        "max_jobs": max_jobs, "tmp_base": tmp_base, "clone_repos": clone_repos, "native": native,
    }
    tmp = root / "tmp" if tmp_base is None else private_directory(tmp_base) / digest(identity)
    return Job(identity, profile, root, tmp)


def load_job(task_root: str | Path, job_id: str, profile=None) -> Job:
    """Reconcile with the controller receipt, never source sandbox.env or trust caller paths."""
    root = private_directory(task_root)
    data = json.loads(read_private(root / "job.json"))
    if not isinstance(data, dict) or digest(data) != job_id:
        raise PermissionError("Job receipt mismatch")
    job = _job(root, load_profile(profile), max_jobs=data["max_jobs"], tmp_base=data["tmp_base"],
               clone_repos=data["clone_repos"], native=data["native"])
    if job.job_id != job_id:
        raise PermissionError("Job ownership, location, site or version mismatch")
    for name in ("GOAL.md", "GOAL_LINE.txt", "WORK_LOG.md", "FINAL.json"):
        read_private(job.ws / name)
    if read_private(root / "sandbox.env") != job.render_environment().encode():
        raise PermissionError("Job environment mismatch")
    return job


def init_task(work_root, task_name, profile=None, *, run_id: str, attempt_id: str,
              local_tmp_root=None, clone_repos=False, max_jobs=None, native=False) -> dict:
    """Reserve a new attempt; failures are quarantined by the absence of job.json."""
    local = load_profile(profile)
    base = private_directory(work_root)
    tmp_base = private_directory(local_tmp_root) if local_tmp_root is not None else None
    if tmp_base is not None and (tmp_base.is_relative_to(base) or base.is_relative_to(tmp_base)):
        raise PermissionError("Expected disjoint work and tmp roots")
    if identifier(task_name).lower().endswith("_formulation"):
        raise ValueError("Reserved task name")
    root = _mkdirs(base, "jobs", identifier(run_id), identifier(attempt_id)) / task_name
    root.mkdir(mode=0o700)
    job = _job(root, local, max_jobs=local["max_jobs_default"] if max_jobs is None else max_jobs,
               tmp_base=str(tmp_base) if tmp_base else None, clone_repos=clone_repos, native=native)
    job.formulation.mkdir(mode=0o700)
    for path in job.directories:
        path.mkdir(mode=0o700)

    _write_new(job.ws / "GOAL.md", f"# Task Goal: {task_name}\n")
    _write_new(job.ws / "GOAL_LINE.txt", "# Completion check against ws/runs/check.json\n")
    _write_new(job.ws / "WORK_LOG.md", f"# Work Log: {task_name}\n")
    _write_new(job.ws / "FINAL.json", json.dumps({
        "tree": "opt", "config": None, "latest_check_ref": None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")

    cloned = {}
    for candidate in job.candidates:
        if clone_repos:
            name = candidate.name
            cloned[name] = _clone_task_repo(name, local["repos"][name],
                                            job.ws / "targets/reference" / name, candidate,
                                            native=native)
        else:
            candidate.mkdir(mode=0o700)
    _write_new(root / "sandbox.env", job.render_environment())
    _write_new(root / "job.json", json.dumps(job.receipt, sort_keys=True))
    return {
        **job.receipt, "job_id": job.job_id, "task_root": str(root), "task_name": task_name,
        "ws": str(job.ws), "home": str(job.home), "output": str(job.output),
        "logs": str(root / "logs"), "harness": str(root / "harness"), "build": str(job.build),
        "local_tmp": str(job.tmp), "ipc": str(job.tmp / "ipc"),
        "formulation_dir": str(job.formulation), "sandbox_env": str(root / "sandbox.env"),
        "repos": cloned, "abi3_symlinks": cloned.get("vllm", {}).get("abi3_symlinks", []),
    }


def _engine_config(engine: str) -> tuple[str, str]:
    if engine == "codex":
        return ".codex/config.toml", ('sandbox_mode = "workspace-write"\n\n'
                                      '[model_providers.openai]\nname = "OpenAI"\n'
                                      'env_key = "OPENAI_API_KEY"\n')
    if engine == "claude":
        return ".claude/settings.json", json.dumps({"envSource": "ANTHROPIC_API_KEY"})
    folder = "agy/config" if engine == "agy" else "myinfra/api"
    return f".config/{folder}.json", json.dumps({
        "engine": engine, "auth_env_vars": sorted(ENGINE_KEYS[engine])
    })


def skill_roots(engine: str) -> tuple[str, ...]:
    return ("skills", ".codex/skills") if engine == "codex" else ("skills",)


def _home_digest(job: Job) -> str:
    files = {}
    for path in job.home.rglob("*"):
        name = str(path.relative_to(job.home))
        if stat.S_ISDIR(path.lstat().st_mode):
            private_directory(path)
            files[name] = None
        else:
            files[name] = hashlib.sha256(read_private(path)).hexdigest()
    return digest(files)


def checked_engine(job: Job) -> str:
    ready = json.loads(read_private(job.root / "home.json"))
    if (ready["job_id"] != job.job_id or ready["engine"] not in ENGINE_KEYS or
            read_private(job.root / "engine") != (ready["engine"] + "\n").encode() or
            ready["sha256"] != _home_digest(job)):
        raise PermissionError("Incomplete or changed HOME")
    return ready["engine"]


def setup_home(task_root, engine: str, *, job_id: str, skill_provider=None,
               env_file=None, skills_src=None, skill_names=None) -> dict:
    """Consume only a job-bound, already filtered bundle from a trusted controller.

    The Python-only provider supplies bytes, including its filtered index. No discovery,
    path-based copying or interpretation of skill authorization policy happens here.
    """
    if engine not in ENGINE_KEYS or any(x is not None for x in (env_file, skills_src, skill_names)):
        raise PermissionError("Unsupported HOME or source override")
    job = load_job(task_root, job_id)
    # Exclusive creation is the one-shot claim. A partial failure requires a new attempt.
    _write_new(job.root / "engine", engine + "\n")
    if any(job.home.iterdir()):
        raise PermissionError("Refusing to reuse HOME")
    files = {}
    if skill_provider is not None:
        scope = {k: job.identity[k] for k in ("task_id", "run_id", "attempt_id", "site_ref", "owner_uid")}
        scope.update(engine=engine, job_id=job_id)
        bundle = skill_provider(dict(scope))
        if bundle["scope"] != scope or "index.json" not in bundle["files"]:
            raise PermissionError("Missing or mismatched skill delivery")
        files = dict(bundle["files"])
        for name, content in files.items():
            if not isinstance(content, bytes) or not all(NAME.fullmatch(p) for p in name.split("/")):
                raise ValueError("Unsafe skill delivery")

    filename, config = _engine_config(engine)
    config_file = job.home / filename
    if engine == "agy" or engine == "api":
        (job.home / ".config").mkdir(mode=0o700)
    config_file.parent.mkdir(mode=0o700)
    _write_new(config_file, config)
    for relative in skill_roots(engine):
        target = job.home / relative
        target.mkdir(mode=0o700)
        for name, content in files.items():
            parent = _mkdirs(target, *name.split("/")[:-1])
            _write_new(parent / Path(name).name, content)
    _write_new(job.root / "home.json", json.dumps({
        "job_id": job_id, "engine": engine, "sha256": _home_digest(job),
    }))
    return {"task_root": str(job.root), "job_id": job_id, "engine": engine, "home": str(job.home),
            "config_file": str(config_file), "skill_files": len(files)}


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help for usage.\n")


def main(argv: list[str] | None = None) -> int:
    parser = SafeParser(description="Provision a fresh local workspace", allow_abbrev=False)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    init = sub.add_parser("init-task", allow_abbrev=False)
    init.add_argument("task_name")
    init.add_argument("--run-id", required=True)
    init.add_argument("--attempt-id", required=True)
    init.add_argument("--work-root", required=True)
    init.add_argument("--local-tmp-root")
    init.add_argument("--no-clone", action="store_true", help="Local scaffold only (default)")
    init.add_argument("--max-jobs", type=int)
    home = sub.add_parser("setup-home", allow_abbrev=False)
    home.add_argument("task_root")
    home.add_argument("engine", choices=ENGINE_KEYS)
    home.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "init-task":
            result = init_task(args.work_root, args.task_name, run_id=args.run_id,
                               attempt_id=args.attempt_id, local_tmp_root=args.local_tmp_root,
                               max_jobs=args.max_jobs)
        else:
            result = setup_home(args.task_root, args.engine, job_id=args.job_id)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
        print("Workspace blocked. Check identity, ownership and freshness.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
