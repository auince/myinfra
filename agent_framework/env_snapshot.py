"""Collect private, best-effort host and workload metadata for a trajectory."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from .redaction import PRIVATE_KEY as _PRIVATE_KEY, PRIVATE_VALUE as _PRIVATE_VALUE

_ROOT = Path(__file__).resolve().parents[1]


def _safe(value):
    """Copy JSON data without serializing arbitrary objects, configs or credentials."""
    if isinstance(value, dict):
        return {
            k: _safe(v) for k, v in value.items()
            if isinstance(k, str) and not _PRIVATE_KEY.search(k) and not _PRIVATE_VALUE.search(k)
            # Whole environment/config mappings have never been snapshot inputs.
            and not (isinstance(v, dict) and k.lower() in ("env", "environment", "config"))
        }
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return None if _PRIVATE_VALUE.search(value) else value
    if isinstance(value, (bool, int)) or isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _probe(*args: str, timeout: int = 5, rustup: bool = False) -> str | None:
    # Do not inherit API credentials or propagate diagnostics into the snapshot.
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH") if key in os.environ}
    if rustup:
        env.update(HOME=str(Path.home()), RUSTUP_AUTO_INSTALL="0", RUSTUP_NO_UPDATE_CHECK="1")
    try:
        result = subprocess.run(
            args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=True,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


DEFAULT_CUDA_HOME = Path("/usr/local/cuda")


@lru_cache(maxsize=8)
def _rust_sysroot(proxy: str) -> Path | None:
    # Do not resolve the rustup symlink before invoking it. argv[0] selects rustc.
    output = _probe(proxy, "--print", "sysroot", timeout=5, rustup=True)
    if not output or "\n" in output or not Path(output).is_absolute():
        return None
    try:
        root = Path(output).resolve(strict=True)
        binary = root / "bin/rustc"
        if (root.name not in (".cargo", ".rustup", "toolchains")
                and binary.is_file() and binary.resolve() == binary and os.access(binary, os.X_OK)):
            return root
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def rust_toolchain(proxy: str | None = None) -> Path | None:
    proxy = proxy or os.environ.get("MYINFRA_RUSTC_BIN") or shutil.which("rustc")
    if not proxy:
        fallback = Path.home() / ".cargo/bin/rustc"
        if not fallback.is_file():
            return None
        proxy = str(fallback)
    return _rust_sysroot(proxy) if Path(proxy).is_absolute() else None


def discover_native_toolchains(*, probe_external: bool = True) -> dict:
    """Return public capabilities only. No toolchain or user directory paths."""
    inventory = {}
    for tool in ("gcc", "g++", "nvcc", "ninja", "rustc"):
        path = shutil.which(tool)
        if tool == "nvcc" and not path:
            for home in (os.environ.get("CUDA_HOME"), DEFAULT_CUDA_HOME):
                if home and (Path(home) / "bin/nvcc").is_file():
                    path = str(Path(home) / "bin/nvcc")
                    break
        if tool == "rustc" and probe_external:
            root = rust_toolchain()
            path = str(root / "bin/rustc") if root else None
        elif tool == "rustc":
            path = os.environ.get("MYINFRA_RUSTC_BIN") or path or (Path.home() / ".cargo/bin/rustc").is_file()
        output = _probe(path, "--version") if path and probe_external else None
        version = None
        if output:
            match = re.search(r"\brelease\s+(\d+(?:\.\d+)+)", output) if tool == "nvcc" else None
            version = match[1] if match else output.splitlines()[0][:160]
        inventory[tool] = dict(available=bool(path), version=version)
    return inventory


def _proc_field(file: str, field: str) -> str | None:
    try:
        with Path(file).open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                name, _, value = line.partition(":")
                if name.strip() == field:
                    return value.strip()
    except OSError:
        pass
    return None


def _host(probe_external: bool) -> dict:
    system = platform.system()
    cpu_model = _proc_field("/proc/cpuinfo", "model name")
    if not cpu_model:
        # platform.processor() may shell out to uname on non-Linux hosts.
        cpu_model = platform.processor() if probe_external else platform.machine()
    ram = _proc_field("/proc/meminfo", "MemTotal") if system == "Linux" else None
    match = re.fullmatch(r"(\d+)\s+kB", ram or "")
    return dict(
        hostname=platform.node(), platform=system, kernel=platform.release(),
        arch=platform.machine(), cpu_count=os.cpu_count(), cpu_model=cpu_model,
        ram_total_mib=int(match[1]) // 1024 if match else None,
    )


def _gpus(devices, probe_external: bool) -> dict:
    result = dict(devices=[], selected_devices=[str(d) for d in devices or ()])
    if not probe_external:
        return result
    selected = set(result["selected_devices"])
    output = _probe(
        "nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits", *(["-i", ",".join(result["selected_devices"])] if selected else []),
    )
    for line in (output or "").splitlines():
        try:
            row = next(csv.reader([line], skipinitialspace=True))
            if len(row) != 6 or not row[0].strip().isdigit():
                continue
            index, name, uuid, memory, driver, capability = map(str.strip, row)
            if selected and index not in selected:
                continue
            result["devices"].append(dict(
                index=index, name=name, uuid=uuid,
                memory_total_mib=int(memory) if memory.isdecimal() else None,
                driver_version=driver, compute_cap=capability,
            ))
        except (ValueError, csv.Error):
            continue
    if not result["devices"]:
        result["nvidia_smi_error"] = "nvidia-smi unavailable, failed or returned no GPU records"
    return result


_VERSION_FIELDS = (
    "torch.__version__", "torch.version.cuda", "triton.__version__", "vllm.__version__",
    "transformers.__version__", "trl.__version__", "accelerate.__version__",
)
_VERSION_PROBE = """
import importlib, json, platform, sys
versions = {"python_version": platform.python_version()}
# Match the driver import root, excluding the launcher's working directory.
if sys.path and sys.path[0] == "":
    sys.path.pop(0)
if sys.argv[1]:
    sys.path.insert(0, sys.argv[1])
for field in sys.argv[2:]:
    module, *attrs = field.split(".")
    try:
        value = importlib.import_module(module)
        for attr in attrs:
            value = getattr(value, attr)
        versions[field] = value if isinstance(value, str) else None
    except Exception:
        versions[field] = None
print(json.dumps(versions))
"""


def _target_python(python_bin: str, source_root=None) -> dict:
    root = str(Path(source_root).resolve()) if source_root else ""
    output = _probe(python_bin, "-B", "-c", _VERSION_PROBE, root, *_VERSION_FIELDS, timeout=20)
    try:
        # Imports can print banners. Only consume the requested version fields.
        versions = json.loads(output.splitlines()[-1]) if output else {}
    except ValueError:
        versions = {}
    target = {"executable": python_bin}
    for field in ("python_version", *_VERSION_FIELDS):
        version = versions.get(field) if isinstance(versions, dict) else None
        target[field] = (
            version if isinstance(version, str) and re.fullmatch(r"v?\d[\w.+-]{0,99}", version)
            else None
        )
    return target


def _git(path: str | Path, probe_external: bool) -> dict:
    root = Path(path).resolve()
    info = dict(path=str(root), commit=None, branch=None, dirty=False)
    if not probe_external or not (root / ".git").exists():
        return info
    # One read for branch, commit and tracked/untracked changes. Never retain filenames.
    status = _probe("git", "--no-optional-locks", "-C", str(root), "-c", "core.fsmonitor=false",
                    "status", "--porcelain=v2", "--branch")
    for line in (status or "").splitlines():
        if line.startswith("# branch.oid "):
            oid = line.removeprefix("# branch.oid ")
            if re.fullmatch(r"[a-f0-9]{40,64}", oid):
                info["commit"] = oid
        elif line.startswith("# branch.head "):
            branch = line.removeprefix("# branch.head ")
            info["branch"] = None if branch == "(detached)" else branch
        elif not line.startswith("# "):
            info["dirty"] = True
    return info


def _sandbox(probe_external: bool) -> dict:
    path = shutil.which("bwrap")
    version = _probe(path, "--version") if path and probe_external else None
    match = re.search(r"\b\d+(?:\.\d+)+", version or "")
    usable = None
    if path and probe_external and platform.system() == "Linux":
        usable = _probe(path, "--ro-bind", "/", "/", "true", timeout=5) is not None
    return dict(bwrap_path=path, bwrap_version=match[0] if match else None, bwrap_usable=usable)


def collect_env_snapshot(
    *, track: str, run_id: str, python_bin: str | None = None,
    devices: tuple[str, ...] | list[str] | None = None,
    repo_dirs: dict[str, str | Path] | None = None, sandbox: dict | None = None,
    workload: dict | None = None, probe_external: bool = True, source_root: Path | None = None,
) -> dict:
    """Collect explicit metadata only. Callers should supply safe workload fields."""
    captured = datetime.now(timezone.utc).isoformat()
    repos = {**(repo_dirs or {}), "myinfra": _ROOT}
    if source_root is None and track == "grpo":
        source_root = repos.get("trl")
    toolchains = discover_native_toolchains(probe_external=probe_external)
    return _safe({
        "schema": "myinfra-env-snapshot/v1", "captured_at_utc": captured,
        "track": track, "run_id": run_id,
        "host": _host(probe_external),
        "gpus": _gpus(devices, probe_external),
        "cuda": {"nvcc_version": toolchains["nvcc"]["version"]},
        "native_toolchains": toolchains,
        "runtime": {
            "controller_python": {"executable": sys.executable, "version": platform.python_version()},
            "target_python": (
                _target_python(python_bin, source_root)
                if python_bin and probe_external else None
            ),
        },
        "git": {name: _git(path, probe_external) for name, path in repos.items()},
        "sandbox": {**(sandbox or {}), **_sandbox(probe_external)},
        "workload": workload or {},
    })


def read_diagnostic(path: Path) -> dict:
    """Never follow worker links or read an unbounded receipt into the controller."""
    try:
        if path.resolve() == path and path.is_file() and path.stat().st_nlink == 1:
            with path.open("rb") as stream:
                data = stream.read(512 * 1024 + 1)
            if len(data) <= 512 * 1024:
                result = json.loads(data)
                if isinstance(result, dict):
                    return result
    except (OSError, ValueError, RecursionError, RuntimeError):
        pass
    return {}


def write_env_snapshot(path: Path, snapshot: dict) -> Path:
    """Publish a complete private JSON file, preserving any prior file on failure."""
    data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            os.fchmod(tmp.fileno(), 0o600)
            tmp.write(data + "\n")
            tmp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    return path


def record_run_snapshot(run_dir: Path, **kwargs) -> dict | None:
    """Optional telemetry must never interrupt a run or log exception contents."""
    try:
        snapshot = collect_env_snapshot(run_id=run_dir.name, **kwargs)
        write_env_snapshot(run_dir / "env_snapshot.json", snapshot)
        return snapshot
    except Exception:
        logging.getLogger(__name__).warning("Could not record environment snapshot")


def update_run_workload(run_dir: Path, **fields) -> None:
    """Finalize workload counters without re-probing or changing capture time."""
    path = run_dir / "env_snapshot.json"
    try:
        if not path.is_file() or path.is_symlink():
            return
        snapshot = json.loads(path.read_bytes())
        snapshot["workload"].update(_safe(fields))
        write_env_snapshot(path, snapshot)
    except Exception:
        logging.getLogger(__name__).warning("Could not update environment snapshot")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--track", choices=("vllm", "grpo", "host"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--python")
    parser.add_argument("--devices", nargs="+", default=[])
    parser.add_argument("--repo", action="extend", nargs="+", default=[], metavar="NAME=PATH")
    args = parser.parse_args(argv)
    repos = {}
    for item in args.repo:
        name, _, path = item.partition("=")
        if not name or not path or name in repos or name == "myinfra":
            parser.error("expected a unique --repo NAME=PATH (myinfra is automatic)")
        repos[name] = path
    snapshot = collect_env_snapshot(
        track=args.track, run_id=args.run_id, python_bin=args.python, repo_dirs=repos,
        devices=[d.strip() for item in args.devices for d in item.split(",") if d.strip()],
    )
    write_env_snapshot(args.out, snapshot)


if __name__ == "__main__":
    main()
