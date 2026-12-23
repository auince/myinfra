#!/usr/bin/env python3
"""Capture a private replay bundle without running the supplied launch command."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_framework.env_snapshot import _host, _probe, write_env_snapshot
from agent_framework.redaction import PRIVATE_KEY, PRIVATE_VALUE

_DIFF_LIMIT = 256 * 1024
_DATA_LIMIT = 2 * 1024**3
_KEY_FILES = (
    "pyproject.toml", "requirements.txt", "setup.py", "uv.lock",
    "trl/trainer/grpo_trainer.py", "trl/trainer/fused_grpo_ops.py", "trl/kernels/fused_grpo_ops.py",
    "vllm/__init__.py", "agent_framework/pilots/unified_loop.py",
    "agent_framework/pilots/worker_launch.py", "agent_framework/pilots/adapters/base.py",
    "agent_framework/pilots/grpo_loop/bench_driver.py", "agent_framework/pilots/grpo_loop/evaluator.py",
)
_REDACTED = "[REDACTED]"
_CREDENTIAL = (
    r"secret|credential|pass(?:word|wd|phrase)|authorization|bearer|cookie|(?:api|private)[_-]?key|"
    r"(?:access|refresh|auth|api|hf)[_-]?token|(?:hf_|glpat-)[\w-]{12,}"
)
_SENSITIVE = re.compile(_CREDENTIAL + r"|(?:^|[\W_])(?:auth|key|pwd|token|vault)(?!\w)", re.I)
_ENV_SECRET = re.compile(r"AUTH|KEY|PASS|TOKEN|VAULT|CREDENTIAL|COOKIE|SECRET|SSH|PROVIDER", re.I)
_DIFF_SECRET = re.compile(
    _CREDENTIAL + r"|(?:^|[\W_])(?:token|pwd)[\"']?\s*[:=]|/(?:\.env|\.netrc)\b|\.pem\b", re.I,
)


def _private(text):
    return PRIVATE_KEY.search(text) or PRIVATE_VALUE.search(text) or _SENSITIVE.search(text)


def _sanitize(value):
    if isinstance(value, dict):
        if any(isinstance(value.get(k), str) and _private(value[k]) for k in ("name", "key", "header")):
            return _REDACTED
        return {k: _sanitize(v) for k, v in value.items() if not _private(k)}
    if isinstance(value, list):
        # A separate argv element can carry the value of a credential flag.
        if any(isinstance(v, str) and _private(v) for v in value):
            return _REDACTED
        return [_sanitize(v) for v in value]
    if isinstance(value, str) and _private(value):
        return _REDACTED
    return value


def _launch(command):
    if not _private(command):
        return command
    try:
        args = shlex.split(command)
    except ValueError:
        return _REDACTED
    # Preserve flags around simple assignments. Stop on ambiguous multi-word values.
    safe = []
    for arg in args:
        if not _private(arg):
            safe.append(arg)
            continue
        name, _, value = arg.partition("=")
        if not _private(name) or value.lower() in ("", "bearer", "basic"):
            return shlex.join([*safe, _REDACTED])
        safe.append(_REDACTED)
    return shlex.join(safe) if _REDACTED in safe else _REDACTED


# Run in the target interpreter. Only torch needs importing to query linked libraries.
_PYTHON_PROBE = """
import importlib.metadata as metadata, json, platform
packages = sorted((d.name, d.version) for d in metadata.distributions() if d.name)
installed = {k.lower(): v for k, v in packages}
names = ("torch", "triton", "vllm", "trl", "transformers", "peft", "accelerate", "cuda", "cudnn", "nccl")
versions = {name: installed.get(name) for name in names}
try:
    import torch
    versions["torch"] = str(torch.__version__)
    versions["cuda"] = torch.version.cuda
    versions["cudnn"] = torch.backends.cudnn.version()
    versions["nccl"] = torch.cuda.nccl.version()
except Exception:
    pass
print(json.dumps(dict(version=platform.python_version(), packages=packages, versions=versions)))
"""


def _python(executable):
    text = _probe(executable, "-I", "-B", "-c", _PYTHON_PROBE, timeout=60)
    if not text:
        raise ValueError("target Python unavailable")
    info = json.loads(text.splitlines()[-1])
    # A distribution name such as google-auth is not a credential field.
    packages = info.pop("packages")
    info = _sanitize(dict(executable=executable, **info))
    info["packages"] = [[name, version] for name, version in packages
                        if not PRIVATE_VALUE.search(f"{name} {version}")]
    return info


def _git_diff(git):
    # Bound the read itself, even for a modified dataset checked into the repository.
    with subprocess.Popen(
        [*git, "diff", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={"PATH": os.environ.get("PATH", os.defpath)},
    ) as proc:
        raw = proc.stdout.read(_DIFF_LIMIT + 1)
        if len(raw) > _DIFF_LIMIT:
            proc.kill()
        elif proc.wait():
            return None, False
    text = raw[:_DIFF_LIMIT].decode("utf-8", errors="ignore")
    # A credential may span multiple lines. Omit that file's entire patch.
    patches = re.split(r"(?=^diff --git )", text, flags=re.M)
    safe = "".join(_REDACTED + "\n" if PRIVATE_VALUE.search(p) or _DIFF_SECRET.search(p) else p
                   for p in patches)
    return safe, len(raw) > _DIFF_LIMIT


def _repo(root):
    root = root.resolve()
    git = ["git", "--no-optional-locks", "-C", str(root), "-c", "core.fsmonitor=false"]
    head = _probe(*git, "rev-parse", "--verify", "HEAD")
    if not head:
        raise ValueError("repository has no readable HEAD")
    # The branch header protects the leading space of the first porcelain entry from strip().
    status = _probe(*git, "status", "--porcelain", "--branch", timeout=30)
    diff, truncated = _git_diff(git)
    hashes = {}
    for name in _KEY_FILES:
        path = root / name
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(path=_sanitize(str(root)), head=head, branch=_sanitize(_probe(*git, "branch", "--show-current")),
                status=_sanitize(status.partition("\n")[2]) if status else None, diff=diff,
                diff_truncated=truncated, key_files=hashes)


def _model(root):
    config = root / "config.json"
    return dict(path=str(root.resolve(strict=True)), config=json.loads(config.read_bytes()) if config.is_file() else None,
                shards=[dict(name=p.name, size_bytes=p.stat().st_size)
                        for p in sorted(root.glob("*.safetensors")) if p.is_file()])


def _data(root):
    root = root.resolve(strict=True)
    paths = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if not p.is_symlink() and p.is_file()
    )
    files = [dict(path=str(p), size_bytes=p.stat().st_size) for p in paths]
    total = sum(f["size_bytes"] for f in files)
    result = dict(path=str(root), size_bytes=total, files=files)
    if root.is_dir() and total > _DATA_LIMIT:
        result["skipped"] = "directory exceeds 2 GiB"
        return result
    for path, record in zip(paths, files):
        digest = hashlib.sha256()
        count_lines = path.suffix.lower() in (".jsonl", ".txt", ".csv")
        lines, last = 0, b""
        with path.open("rb") as stream:
            while block := stream.read(1024**2):
                digest.update(block)
                if count_lines:
                    lines += block.count(b"\n")
                    last = block[-1:]
        if count_lines:
            record["lines"] = lines + int(last not in (b"", b"\n"))
        record["sha256"] = digest.hexdigest()
    return result


def _gpu_query(*args):
    # Keep ordinary telemetry labels such as "Key Rotation" intact.
    text = _probe("nvidia-smi", *args)
    return PRIVATE_VALUE.sub(_REDACTED, text) if text else None


def _host_info():
    host = _host(True)
    release = Path("/etc/os-release")
    host["os_release"] = release.read_text() if release.is_file() else None
    host["df"] = _probe("df", "-Pk")
    if host["platform"] == "Darwin":
        host["cpu_model"] = _probe("sysctl", "-n", "machdep.cpu.brand_string") or host["cpu_model"]
        ram = _probe("sysctl", "-n", "hw.memsize")
        if ram and ram.isdecimal():
            host["ram_total_mib"] = int(ram) // 1024**2
    return host


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--devices", nargs="+", default=[])
    parser.add_argument("--repo", action="extend", nargs="+", default=[], metavar="NAME=PATH")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--launch-cmd", default="")
    args = parser.parse_args(argv)
    repos = {}
    for item in args.repo:
        name, _, path = item.partition("=")
        if not name or not path or name in repos or _private(name):
            parser.error("expected unique --repo NAME=PATH")
        repos[name] = Path(path)
    devices = [d.strip() for item in args.devices for d in item.split(",") if d.strip()]
    bundle = dict(
        schema="myinfra-replay-bundle/v1", captured_at_utc=datetime.now(timezone.utc).isoformat(),
        run_dir=str(args.run_dir.resolve()) if args.run_dir else None,
        manifest=json.loads(args.manifest.read_bytes()) if args.manifest else None,
        launch_cmd=_launch(args.launch_cmd),
        env={k: v for k, v in os.environ.items() if k.startswith("MYINFRA_") and not _ENV_SECRET.search(k)},
        host=_host_info(), devices=devices,
        bwrap=_probe("bwrap", "--version"),
        model=_model(args.model) if args.model else None,
        data=_data(args.data) if args.data else None,
    )
    bundle = _sanitize(bundle)
    bundle["nvidia_smi"] = _gpu_query("-q", *(["-i", ",".join(devices)] if devices else []))
    bundle["nvidia_topo"] = _gpu_query("topo", "-m")
    bundle["python"] = _python(args.python)
    bundle["repos"] = {name: _repo(root) for name, root in repos.items()}
    write_env_snapshot(args.out, bundle)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Replay capture failed ({type(exc).__name__})")
