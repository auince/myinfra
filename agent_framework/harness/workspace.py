"""Task workspace initialization, isolated HOME setup, GPU leasing, and site health checks."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import xml.etree.ElementTree as XML


DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[1] / "sites" / "l40-frp-profile.json"
TASK_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
REPO_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_ENGINES = ("codex", "claude", "agy", "api")
SITE_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LC_ALL": "C",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}


class StrictEnvError(PermissionError, ValueError):
    """Raised when an env file fails strict ownership/permission/symlink validation."""


def host_cmd(*argv: str, timeout: int = 30) -> str:
    """Execute a trusted host command with clean locale and git isolation."""
    return subprocess.check_output(argv, env=SITE_ENV, text=True, timeout=timeout).strip()


def load_profile(profile: str | Path | Mapping[str, object] | None = None) -> dict:
    """Load a site profile from path, default L40-FRP profile, or copy an existing mapping."""
    if profile is None:
        return json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    if isinstance(profile, (str, Path)):
        return json.loads(Path(profile).read_text(encoding="utf-8"))
    if isinstance(profile, Mapping):
        return dict(profile)
    raise TypeError(f"Unsupported profile type: {type(profile).__name__}")


def _validate_identifier(value: str, pattern: re.Pattern[str], label: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    if ".." in Path(value).parts:
        raise ValueError(f"Invalid {label} (path traversal): {value!r}")
    return value


def _shell_double_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("$", "\\$")
        .replace("`", "\\`")
    )
    return f'"{escaped}"'


def link_vllm_abi3_extensions(
    baseline_vllm_repo: str | Path,
    worktree_vllm_repo: str | Path,
) -> list[str]:
    """Create relative symlinks for prebuilt *.abi3.so extensions into a vLLM worktree."""
    base_root = Path(baseline_vllm_repo).resolve()
    wt_root = Path(worktree_vllm_repo).resolve()
    pkg_dir = base_root / "vllm"
    if not pkg_dir.is_dir():
        return []

    linked: list[str] = []
    for ext in sorted(pkg_dir.rglob("*.abi3.so")):
        if ext.is_dir():
            continue
        rel = ext.relative_to(base_root)
        link = wt_root / rel
        if link.exists() or link.is_symlink():
            if link.is_symlink() and link.resolve() == ext.resolve():
                linked.append(rel.as_posix())
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        rel_target = os.path.relpath(ext, start=link.parent)
        link.symlink_to(rel_target)
        linked.append(rel.as_posix())
    return linked


def _write_if_missing(path: Path, content: str) -> None:
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def _clone_task_repo(name: str, repo_spec: Mapping[str, str], ref_dir: Path, cand_dir: Path) -> dict:
    repo_path = str(repo_spec["path"])
    commit = str(repo_spec["commit"])

    if not (ref_dir / ".git").exists():
        host_cmd(
            "git",
            "-c",
            f"safe.directory={repo_path}",
            "clone",
            "--quiet",
            "--shared",
            "--no-checkout",
            "--",
            repo_path,
            str(ref_dir),
            timeout=120,
        )
        host_cmd(
            "git",
            "-C",
            str(ref_dir),
            "-c",
            "core.hooksPath=/dev/null",
            "checkout",
            "--quiet",
            "--detach",
            commit,
            timeout=120,
        )

    if not (cand_dir / ".git").exists():
        host_cmd(
            "git",
            "-c",
            f"safe.directory={repo_path}",
            "clone",
            "--quiet",
            "--shared",
            "--no-checkout",
            "--",
            repo_path,
            str(cand_dir),
            timeout=120,
        )
        host_cmd(
            "git",
            "-C",
            str(cand_dir),
            "-c",
            "core.hooksPath=/dev/null",
            "checkout",
            "--quiet",
            "-B",
            "opt",
            commit,
            timeout=120,
        )

    abi3_symlinks = link_vllm_abi3_extensions(repo_path, cand_dir) if name == "vllm" else []
    return {
        "reference": str(ref_dir),
        "worktree": str(cand_dir),
        "commit": commit,
        "branch": "opt",
        "abi3_symlinks": abi3_symlinks,
    }


def _render_sandbox_env(
    *,
    ws: Path,
    build: Path,
    local_tmp: Path,
    repos_cfg: Mapping[str, object],
    ccache_dir: str,
    max_jobs: int,
) -> str:
    worktree_vllm = str(ws / "vllm")
    worktree_trl = str(ws / "trl")
    extra_pythonpaths = [
        str(ws / name)
        for name in repos_cfg
        if name not in ("vllm", "trl")
    ]
    py_parts = ["$WORKTREE_VLLM", "$WORKTREE_TRL", *extra_pythonpaths]
    pythonpath_expr = ":".join(py_parts) + "${PYTHONPATH:+:$PYTHONPATH}"

    lines = [
        f"export WORKTREE_VLLM={_shell_double_quote(worktree_vllm)}",
        f"export WORKTREE_TRL={_shell_double_quote(worktree_trl)}",
        f'export PYTHONPATH="{pythonpath_expr}"',
        f"export MYINFRA_JOB_BUILD={_shell_double_quote(str(build))}",
        f"export TMPDIR={_shell_double_quote(str(local_tmp))}",
        'export TORCH_EXTENSIONS_DIR="$MYINFRA_JOB_BUILD/torch_extensions"',
        'export TRITON_CACHE_DIR="$MYINFRA_JOB_BUILD/triton"',
        'export TORCHINDUCTOR_CACHE_DIR="$MYINFRA_JOB_BUILD/inductor"',
        f"export CCACHE_DIR={_shell_double_quote(str(ccache_dir))}",
        f"export MAX_JOBS={int(max_jobs)}",
        "export NCCL_CUMEM_HOST_ENABLE=0",
        "export NCCL_CUMEM_ENABLE=0",
        "export NCCL_IB_DISABLE=1",
        "export VLLM_WORKER_MULTIPROC_METHOD=spawn",
        "export TOKENIZERS_PARALLELISM=false",
        "export TORCH_CUDA_ARCH_LIST=8.9",
        "",
    ]
    return "\n".join(lines)


def init_task(
    work_root: str | Path,
    task_name: str,
    profile: str | Path | Mapping[str, object] | None = None,
    *,
    local_tmp_root: str | Path | None = None,
    clone_repos: bool = True,
    repos: Mapping[str, Mapping[str, str]] | None = None,
    max_jobs: int | None = None,
) -> dict:
    """Scaffold an isolated task workspace, reference/opt worktrees, and sandbox.env."""
    _validate_identifier(task_name, TASK_NAME_RE, "task_name")
    loaded_profile = load_profile(profile)

    work_base = Path(work_root)
    task_root = work_base / task_name
    ws = task_root / "ws"
    home_dir = task_root / "home"
    logs_dir = task_root / "logs"
    harness_dir = task_root / "harness"
    build_dir = task_root / "build"
    formulation_dir = work_base / f"{task_name}_formulation"

    tmp_base = Path(
        local_tmp_root
        if local_tmp_root is not None
        else loaded_profile.get("local_tmp_default", "/data/lch/tmp")
    )
    local_tmp = tmp_base / task_name / "tmp"

    for subdir in (
        ws / "targets" / "reference",
        ws / "bench",
        ws / "numerics",
        ws / "task",
        ws / "runs",
        logs_dir,
        harness_dir,
        build_dir,
        build_dir / "torch_extensions",
        build_dir / "triton",
        build_dir / "inductor",
        formulation_dir,
    ):
        subdir.mkdir(parents=True, exist_ok=True)
    home_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    local_tmp.mkdir(mode=0o700, parents=True, exist_ok=True)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_if_missing(
        ws / "GOAL.md",
        f"# Task Goal: {task_name}\n\n"
        "Document task boundaries, workload invariants, and acceptance criteria here.\n",
    )
    _write_if_missing(
        ws / "GOAL_LINE.txt",
        "# Automated completion check expression against ws/runs/check.json\n",
    )
    _write_if_missing(
        ws / "WORK_LOG.md",
        f"# Work Log: {task_name}\n\n"
        "Record each round_id, profiling summary, single-variable switch, "
        "and time/check results with runs/ paths.\n",
    )
    _write_if_missing(
        ws / "FINAL.json",
        json.dumps(
            {
                "tree": "opt",
                "config": None,
                "latest_check_ref": None,
                "updated_at": now_iso,
            },
            indent=2,
        )
        + "\n",
    )

    repos_cfg = repos if repos is not None else loaded_profile.get("repos", {})
    for repo_name in repos_cfg:
        _validate_identifier(repo_name, REPO_NAME_RE, "repo name")

    cloned_repos: dict[str, dict] = {}
    abi3_symlinks: list[str] = []
    if clone_repos:
        for repo_name, repo_spec in repos_cfg.items():
            ref_dir = ws / "targets" / "reference" / repo_name
            cand_dir = ws / repo_name
            info = _clone_task_repo(repo_name, repo_spec, ref_dir, cand_dir)
            cloned_repos[repo_name] = info
            if repo_name == "vllm":
                abi3_symlinks = list(info["abi3_symlinks"])

    resolved_max_jobs = (
        int(max_jobs)
        if max_jobs is not None
        else int(loaded_profile.get("max_jobs_default", 8))
    )
    ccache_dir = str(loaded_profile.get("ccache_dir", "/data/lch/cache/ccache"))
    sandbox_env_path = task_root / "sandbox.env"
    sandbox_env_path.write_text(
        _render_sandbox_env(
            ws=ws,
            build=build_dir,
            local_tmp=local_tmp,
            repos_cfg=repos_cfg,
            ccache_dir=ccache_dir,
            max_jobs=resolved_max_jobs,
        ),
        encoding="utf-8",
    )

    return {
        "task_name": task_name,
        "site_ref": loaded_profile.get("site_ref"),
        "task_root": str(task_root),
        "ws": str(ws),
        "home": str(home_dir),
        "logs": str(logs_dir),
        "harness": str(harness_dir),
        "build": str(build_dir),
        "local_tmp": str(local_tmp),
        "formulation_dir": str(formulation_dir),
        "sandbox_env": str(sandbox_env_path),
        "repos": cloned_repos,
        "abi3_symlinks": abi3_symlinks,
    }


def _unquote_env_value(raw: str) -> str:
    if raw and raw[0] in ('"', "'"):
        quote = raw[0]
        chars: list[str] = []
        escaped = False
        idx = 1
        while idx < len(raw):
            ch = raw[idx]
            if quote == '"' and not escaped and ch == "\\":
                escaped = True
                idx += 1
                continue
            if quote == '"' and escaped:
                unescape_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
                chars.append(unescape_map.get(ch, "\\" + ch))
                escaped = False
                idx += 1
                continue
            if ch == quote:
                trailing = raw[idx + 1 :].strip()
                if trailing and not trailing.startswith("#"):
                    raise ValueError(f"Unexpected trailing characters after quoted env value: {raw!r}")
                return "".join(chars)
            chars.append(ch)
            idx += 1
        raise ValueError(f"Unterminated quote in env value: {raw!r}")
    return re.split(r"\s+#", raw, maxsplit=1)[0].rstrip()


def read_strict_env_file(env_file: str | Path) -> dict[str, str]:
    """Parse a KEY=VALUE env file after enforcing non-symlink and 0600-style mode checks."""
    path = Path(env_file)
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Env file does not exist: {path}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise StrictEnvError(f"Env file must not be a symlink: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise StrictEnvError(f"Env file must be a regular file: {path}")
    if (stat.S_IMODE(st.st_mode) & 0o077) != 0:
        raise StrictEnvError(
            f"Env file permissions too open ({oct(stat.S_IMODE(st.st_mode))}); "
            f"expected no group/other access (e.g. 0o600): {path}"
        )

    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[6:].lstrip()
        if "=" not in line:
            raise ValueError(f"Malformed env entry at {path}:{lineno}")
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid env variable name {key!r} at {path}:{lineno}")
        value = _unquote_env_value(raw_val.strip())
        if "\x00" in value:
            raise ValueError(f"NUL byte in env value for {key!r} at {path}:{lineno}")
        parsed[key] = value
    return parsed


def _write_engine_config(home_dir: Path, engine: str) -> Path:
    if engine == "codex":
        cfg_dir = home_dir / ".codex"
        cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg_path = cfg_dir / "config.toml"
        content = (
            "# Non-secret Codex sandbox configuration; secrets come from environment.\n"
            'approval_policy = "never"\n'
            'sandbox_mode = "workspace-write"\n\n'
            "[model_providers.openai]\n"
            'name = "OpenAI"\n'
            'env_key = "OPENAI_API_KEY"\n'
        )
    elif engine == "claude":
        cfg_dir = home_dir / ".claude"
        cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg_path = cfg_dir / "settings.json"
        content = (
            json.dumps(
                {
                    "envSource": "ANTHROPIC_API_KEY",
                    "permissions": {"defaultMode": "bypassPermissions"},
                },
                indent=2,
            )
            + "\n"
        )
    elif engine == "agy":
        cfg_dir = home_dir / ".config" / "agy"
        cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg_path = cfg_dir / "config.json"
        content = (
            json.dumps(
                {
                    "engine": "agy",
                    "auth_env_vars": ["GEMINI_API_KEY", "GOOGLE_API_KEY", "AGY_API_KEY"],
                },
                indent=2,
            )
            + "\n"
        )
    else:
        cfg_dir = home_dir / ".config" / "myinfra"
        cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cfg_path = cfg_dir / "api.json"
        content = (
            json.dumps(
                {
                    "engine": "api",
                    "auth_env_vars": ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"],
                },
                indent=2,
            )
            + "\n"
        )

    cfg_path.write_text(content, encoding="utf-8")
    os.chmod(cfg_path, 0o600)
    return cfg_path


def _copy_skills(
    skills_src: Path,
    destinations: list[Path],
    skill_names: Iterable[str] | None,
) -> list[str]:
    if not skills_src.is_dir():
        raise FileNotFoundError(f"Skills source directory does not exist: {skills_src}")

    if skill_names is None:
        selected = [
            entry.name
            for entry in sorted(skills_src.iterdir())
            if entry.is_dir() and not entry.name.startswith(".")
        ]
    else:
        if isinstance(skill_names, str):
            raw_names: Iterable[str] = [s.strip() for s in skill_names.split(",") if s.strip()]
        else:
            raw_names = skill_names
        selected = []
        for name in raw_names:
            if not name or name.startswith(".") or "/" in name or "\\" in name or ".." in Path(name).parts:
                raise ValueError(f"Invalid skill name: {name!r}")
            if not (skills_src / name).is_dir():
                raise FileNotFoundError(f"Requested skill directory not found: {skills_src / name}")
            if name not in selected:
                selected.append(name)

    for dst_root in destinations:
        dst_root.mkdir(parents=True, exist_ok=True)
        for name in selected:
            target = dst_root / name
            if target.exists() or target.is_symlink():
                shutil.rmtree(target) if target.is_dir() and not target.is_symlink() else target.unlink()
            shutil.copytree(
                skills_src / name,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    return selected


def setup_home(
    task_root: str | Path,
    engine: str,
    *,
    env_file: str | Path | None = None,
    skills_src: str | Path | None = None,
    skill_names: Iterable[str] | None = None,
) -> dict:
    """Prepare isolated sandbox HOME, engine marker, non-secret config, and skills."""
    if engine not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {VALID_ENGINES}")

    root = Path(task_root)
    home_dir = root / "home"
    home_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (home_dir / ".config").mkdir(mode=0o700, parents=True, exist_ok=True)

    env_vars: dict[str, str] = {}
    if env_file is not None:
        env_vars = read_strict_env_file(env_file)

    (root / "engine").write_text(f"{engine}\n", encoding="utf-8")
    config_file = _write_engine_config(home_dir, engine)

    copied_skills: list[str] = []
    if skills_src is not None:
        destinations = [home_dir / "skills"]
        if engine == "codex":
            destinations.append(home_dir / ".codex" / "skills")
        copied_skills = _copy_skills(Path(skills_src), destinations, skill_names)

    return {
        "task_root": str(root),
        "engine": engine,
        "home": str(home_dir),
        "config_file": str(config_file),
        "copied_skills": copied_skills,
        "env_file": str(env_file) if env_file is not None else None,
        "env_keys": sorted(env_vars.keys()),
    }


def parse_gpu_indices(gpu_indices: int | str | Iterable[int | str]) -> list[int]:
    """Parse comma/space-separated or iterable GPU indices into a validated list of ints."""
    tokens: list[int] = []
    if isinstance(gpu_indices, bool):
        raise ValueError("Boolean is not a valid GPU index")
    if isinstance(gpu_indices, int):
        raw_items: list[int | str] = [gpu_indices]
    elif isinstance(gpu_indices, str):
        raw_items = [tok for tok in re.split(r"[\s,]+", gpu_indices.strip()) if tok]
    elif isinstance(gpu_indices, Iterable):
        raw_items = list(gpu_indices)
    else:
        raise TypeError(f"Unsupported gpu_indices type: {type(gpu_indices).__name__}")

    if not raw_items:
        raise ValueError("GPU indices list cannot be empty")

    seen: set[int] = set()
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError("Boolean is not a valid GPU index")
        if isinstance(item, int):
            idx = item
        elif isinstance(item, str):
            stripped = item.strip()
            if not re.fullmatch(r"[0-9]+", stripped):
                raise ValueError(f"Invalid GPU index token: {item!r}")
            idx = int(stripped)
        else:
            raise ValueError(f"Invalid GPU index value: {item!r}")
        if idx < 0:
            raise ValueError(f"GPU index must be non-negative: {idx}")
        if idx in seen:
            raise ValueError(f"Duplicate GPU index requested: {idx}")
        seen.add(idx)
        tokens.append(idx)
    return tokens


def _devices_by_index(profile: Mapping[str, object]) -> dict[int, dict]:
    raw_devices = profile.get("devices")
    mapping: dict[int, dict] = {}
    if isinstance(raw_devices, list):
        for entry in raw_devices:
            idx = int(entry["index"])
            mapping[idx] = dict(entry)
    elif isinstance(raw_devices, Mapping):
        for key, entry in raw_devices.items():
            idx = int(entry.get("index", key))
            mapping[idx] = {**entry, "index": idx}
    else:
        raise ValueError("Profile does not define devices")
    return mapping


def _query_gpu_xml(idx: int, expected_uuid: str, host_cmd_fn) -> tuple[int, list[dict]]:
    observed_uuid = host_cmd_fn(
        "nvidia-smi",
        "-i",
        str(idx),
        "--query-gpu=uuid",
        "--format=csv,noheader",
    ).strip()
    if observed_uuid != expected_uuid:
        raise RuntimeError(
            f"GPU {idx} UUID mismatch: observed {observed_uuid!r}, expected {expected_uuid!r}"
        )

    xml_text = host_cmd_fn("nvidia-smi", "-q", "-x", "-i", observed_uuid)
    tree = XML.fromstring(xml_text)
    gpus = tree.findall("gpu")
    if len(gpus) != 1 or (gpus[0].findtext("uuid") or "").strip() != observed_uuid:
        raise RuntimeError(f"Unable to map GPU {idx} UUID {observed_uuid} to a device node")

    gpu = gpus[0]
    minor_text = gpu.findtext("minor_number")
    if minor_text is None:
        raise RuntimeError(f"Missing minor_number in nvidia-smi XML for GPU {idx}")
    minor = int(minor_text.strip())

    processes: list[dict] = []
    for entry in gpu.findall("processes/process_info"):
        proc_type = (entry.findtext("type") or "C").strip()
        processes.append(
            {
                "pid": (entry.findtext("pid") or "").strip(),
                "process_name": (entry.findtext("process_name") or "").strip(),
                "type": proc_type,
            }
        )
    return minor, processes


def resolve_gpu_devices(
    profile: str | Path | Mapping[str, object] | None,
    gpu_indices: int | str | Iterable[int | str],
    *,
    allow_protected: bool = False,
    host_cmd_fn=host_cmd,
) -> list[dict]:
    """Validate requested GPUs against profile, protection rules, and active compute procs."""
    loaded_profile = load_profile(profile)
    indices = parse_gpu_indices(gpu_indices)
    device_map = _devices_by_index(loaded_profile)

    resolved: list[dict] = []
    for idx in indices:
        if idx not in device_map:
            raise ValueError(f"Unknown GPU index {idx} for site {loaded_profile.get('site_ref')}")
        cfg = device_map[idx]
        if cfg.get("protected", False) and not allow_protected:
            service = cfg.get("protected_service", "protected service")
            raise StrictEnvError(
                f"GPU {idx} is protected ({service}); pass allow_protected=True to override"
            )
        expected_uuid = str(cfg["uuid"])
        minor, processes = _query_gpu_xml(idx, expected_uuid, host_cmd_fn)
        if any("C" in proc["type"] for proc in processes):
            raise RuntimeError(f"GPU {idx} ({expected_uuid}) has active compute process(es)")
        resolved.append(
            {
                "index": idx,
                "uuid": expected_uuid,
                "minor_number": minor,
                "device_path": Path(f"/dev/nvidia{minor}"),
            }
        )
    return resolved


def check_site_health(
    profile: str | Path | Mapping[str, object] | None,
    gpu_indices: int | str | Iterable[int | str] | None = None,
    *,
    release_root: str | Path | None = None,
    cleanup_stale_releases: bool = False,
    host_cmd_fn=host_cmd,
    disk_usage_fn=shutil.disk_usage,
) -> dict:
    """Check disk space thresholds, stale .a0-release.* directories, and optional GPU status."""
    loaded_profile = load_profile(profile)
    errors: list[str] = []

    disks: dict[str, dict] = {}
    disk_min_gb = loaded_profile.get("disk_min_gb", {"/": 100, "/data/lch": 100})
    for mount_path, min_gb in disk_min_gb.items():
        min_gib = float(min_gb)
        try:
            usage = disk_usage_fn(mount_path)
            free_bytes = usage.free if hasattr(usage, "free") else usage[2]
            free_gib = free_bytes / (1024**3)
            ok = free_gib >= min_gib
            disks[str(mount_path)] = {
                "free_gib": round(free_gib, 2),
                "min_gib": min_gb,
                "ok": ok,
            }
            if not ok:
                errors.append(
                    f"Low disk free space on {mount_path}: {free_gib:.2f} GiB < {min_gib} GiB"
                )
        except OSError as exc:
            disks[str(mount_path)] = {
                "free_gib": None,
                "min_gib": min_gb,
                "ok": False,
                "error": str(exc),
            }
            errors.append(f"Disk check failed for {mount_path}: {exc}")

    stale_releases: list[str] = []
    removed_releases: list[str] = []
    if release_root is not None:
        release_path = Path(release_root)
        if release_path.is_dir():
            for entry in sorted(release_path.iterdir()):
                if entry.name.startswith(".a0-release.") and entry.is_dir() and not entry.is_symlink():
                    stale_releases.append(str(entry))
                    if cleanup_stale_releases:
                        shutil.rmtree(entry)
                        removed_releases.append(str(entry))

    requested_gpus: list[dict] = []
    protected_gpus: list[dict] = []
    if gpu_indices is not None:
        try:
            requested_gpus = resolve_gpu_devices(
                loaded_profile,
                gpu_indices,
                allow_protected=False,
                host_cmd_fn=host_cmd_fn,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append(str(exc))

        for cfg in _devices_by_index(loaded_profile).values():
            if not cfg.get("protected", False):
                continue
            idx = int(cfg["index"])
            expected_uuid = str(cfg["uuid"])
            try:
                minor, processes = _query_gpu_xml(idx, expected_uuid, host_cmd_fn)
                compute_procs = [p for p in processes if "C" in p["type"]]
                protected_gpus.append(
                    {
                        "index": idx,
                        "uuid": expected_uuid,
                        "minor_number": minor,
                        "protected_service": cfg.get("protected_service"),
                        "processes": processes,
                        "active": bool(compute_procs),
                    }
                )
            except (ValueError, RuntimeError, OSError, XML.ParseError) as exc:
                errors.append(f"Protected GPU {idx} check failed: {exc}")

    return {
        "site_ref": loaded_profile.get("site_ref"),
        "healthy": len(errors) == 0,
        "disks": disks,
        "stale_releases": stale_releases,
        "removed_releases": removed_releases,
        "requested_gpus": requested_gpus,
        "protected_gpus": protected_gpus,
        "errors": errors,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MyInfra task workspace and site health CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init-task", help="Initialize an isolated task workspace")
    p_init.add_argument("task_name")
    p_init.add_argument("--profile", default=None)
    p_init.add_argument("--work-root", default=None)
    p_init.add_argument("--local-tmp-root", default=None)
    p_init.add_argument("--no-clone", action="store_true")
    p_init.add_argument("--max-jobs", type=int, default=None)

    p_home = sub.add_parser("setup-home", help="Configure isolated sandbox HOME and skills")
    p_home.add_argument("task_root")
    p_home.add_argument("engine", choices=VALID_ENGINES)
    p_home.add_argument("--env-file", default=None)
    p_home.add_argument("--skills-src", default=None)
    p_home.add_argument("--skill", action="append", dest="skills", default=None)

    p_gpus = sub.add_parser("resolve-gpus", help="Resolve granted GPU device nodes")
    p_gpus.add_argument("--profile", default=None)
    p_gpus.add_argument("--gpus", required=True)
    p_gpus.add_argument("--allow-protected", action="store_true")

    p_health = sub.add_parser("check-health", help="Run site disk, stale release, and GPU checks")
    p_health.add_argument("--profile", default=None)
    p_health.add_argument("--gpus", default=None)
    p_health.add_argument("--release-root", default=None)
    p_health.add_argument("--cleanup-stale-releases", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "init-task":
        profile = load_profile(args.profile)
        work_root = args.work_root or profile.get("work_root_default", "/data/lch/worktrees")
        result = init_task(
            work_root,
            args.task_name,
            profile,
            local_tmp_root=args.local_tmp_root,
            clone_repos=not args.no_clone,
            max_jobs=args.max_jobs,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0

    if args.subcommand == "setup-home":
        result = setup_home(
            args.task_root,
            args.engine,
            env_file=args.env_file,
            skills_src=args.skills_src,
            skill_names=args.skills,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0

    if args.subcommand == "resolve-gpus":
        devices = resolve_gpu_devices(
            args.profile,
            args.gpus,
            allow_protected=args.allow_protected,
        )
        print(json.dumps(devices, indent=2, default=str))
        return 0

    if args.subcommand == "check-health":
        report = check_site_health(
            args.profile,
            gpu_indices=args.gpus,
            release_root=args.release_root,
            cleanup_stale_releases=args.cleanup_stale_releases,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0 if report["healthy"] else 1

    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
