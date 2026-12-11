"""Multi-GPU bubblewrap task sandbox builder and execution entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from .workspace import (
    load_profile,
    parse_gpu_indices,
    read_strict_env_file,
    resolve_gpu_devices,
)


SCRUBBED_ENV_PREFIXES = (
    "SSH_AUTH_SOCK",
    "OPENAI_",
    "ANTHROPIC_",
    "CODEX_",
    "CLAUDE",
    "GEMINI_",
    "GOOGLE_",
    "AGY_",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)

VALID_IPC_MODES = ("isolated", "shared")
VALID_NET_MODES = ("none", "host")
_SANDBOX_PINNED_ENV_KEYS = frozenset(
    {"HOME", "TMPDIR", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"}
)


def _validate_char_devices(devices: Sequence[Mapping[str, object]]) -> None:
    paths = [Path(dev["device_path"]) for dev in devices]
    paths.extend((Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm")))
    for dev_path in paths:
        try:
            mode = dev_path.stat().st_mode
        except OSError as exc:
            raise ValueError(f"Missing NVIDIA character device: {dev_path}") from exc
        if not stat.S_ISCHR(mode):
            raise ValueError(f"Not an NVIDIA character device: {dev_path}")


def _validate_extra_env(extra_env: Mapping[str, object] | None) -> dict[str, str]:
    if extra_env is None:
        return {}
    if not isinstance(extra_env, Mapping):
        raise TypeError("extra_env must be a mapping")

    validated: dict[str, str] = {}
    for raw_key, raw_val in extra_env.items():
        if not isinstance(raw_key, str) or not raw_key or "=" in raw_key or "\x00" in raw_key:
            raise ValueError(f"Invalid extra_env key: {raw_key!r}")
        if raw_key.upper().startswith(SCRUBBED_ENV_PREFIXES):
            raise ValueError(
                f"Disallowed credential or proxy key in extra_env: {raw_key!r}; "
                "use a 0600 env_file instead"
            )
        if raw_key.upper() in ("CUDA_VISIBLE_DEVICES", "HOME"):
            raise ValueError(f"Cannot override sandbox-enforced variable in extra_env: {raw_key!r}")
        val = str(raw_val)
        if "\x00" in val:
            raise ValueError(f"NUL byte in extra_env value for {raw_key!r}")
        validated[raw_key] = val
    return validated


def build_task_sandbox_command(
    task_root: str | Path,
    profile: str | Path | Mapping[str, object] | None,
    devices: Sequence[Mapping[str, object]],
    command: Sequence[str],
    *,
    ipc_mode: str = "isolated",
    net_mode: str = "none",
    prep: bool = False,
    local_tmp: str | Path | None = None,
    env_file: str | Path | None = None,
    extra_env: Mapping[str, object] | None = None,
    check_char_device: bool = True,
) -> dict:
    """Build a fail-closed bwrap argv list and empty host env dict for a task sandbox."""
    if ipc_mode not in VALID_IPC_MODES:
        raise ValueError(f"Invalid ipc_mode {ipc_mode!r}; expected one of {VALID_IPC_MODES}")
    if net_mode not in VALID_NET_MODES:
        raise ValueError(f"Invalid net_mode {net_mode!r}; expected one of {VALID_NET_MODES}")
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("command must be a non-empty sequence of strings")
    cmd_list = [str(part) for part in command]
    if not devices:
        raise ValueError("devices must be non-empty")

    loaded_profile = load_profile(profile)
    if loaded_profile.get("sandbox_mode", "bwrap") != "bwrap":
        raise ValueError(f"Unsupported sandbox_mode: {loaded_profile.get('sandbox_mode')!r}")

    if check_char_device:
        _validate_char_devices(devices)

    safe_extra_env = _validate_extra_env(extra_env)
    secret_env: dict[str, str] = {}
    if env_file is not None:
        secret_env = read_strict_env_file(env_file)
        if any(k.upper() == "SSH_AUTH_SOCK" for k in secret_env):
            raise ValueError("SSH_AUTH_SOCK must never be injected into the sandbox")

    root = Path(task_root)
    ws = root / "ws"
    build = root / "build"
    home = root / "home"
    tmp_dir = (
        Path(local_tmp)
        if local_tmp is not None
        else Path(loaded_profile.get("local_tmp_default", "/data/lch/tmp")) / root.name / "tmp"
    )

    argv: list[str] = [
        "/usr/bin/bwrap",
        "--unshare-user",
        "--die-with-parent",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        "/sys",
        "/sys",
        "--tmpfs",
        "/var/tmp",
    ]

    if ipc_mode == "isolated":
        argv.extend(("--unshare-ipc", "--tmpfs", "/dev/shm"))
    else:
        argv.extend(("--bind", "/dev/shm", "/dev/shm"))

    if net_mode == "none":
        argv.append("--unshare-net")

    for sys_path in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/etc/ld.so.cache",
        "/etc/localtime",
        "/etc/resolv.conf",
        "/etc/ssl",
        "/etc/nsswitch.conf",
        "/etc/hosts",
    ):
        argv.extend(("--ro-bind-try", sys_path, sys_path))

    conda_env = str(loaded_profile["conda_env"])
    cuda_home = str(loaded_profile["cuda_home"])
    repos_cfg = loaded_profile.get("repos", {})
    ro_paths = [
        conda_env,
        cuda_home,
        *(str(p) for p in loaded_profile.get("readonly_paths", [])),
        *(str(repo["path"]) for repo in repos_cfg.values()),
    ]
    for path in ro_paths:
        argv.extend(("--ro-bind", path, path))

    # Writable task mounts.
    argv.extend(("--bind", str(home), "/home/myinfra"))
    argv.extend(("--bind", str(tmp_dir), "/tmp"))
    argv.extend(("--bind", str(ws), str(ws)))
    argv.extend(("--bind", str(build), str(build)))

    ccache_dir = loaded_profile.get("ccache_dir")
    if ccache_dir and Path(ccache_dir).exists():
        argv.extend(("--bind", str(ccache_dir), str(ccache_dir)))

    # Overlay read-only mounts AFTER writable ws so they cannot be shadowed.
    # <task>_formulation is intentionally NEVER mounted inside the sandbox.
    argv.extend(
        (
            "--ro-bind",
            str(ws / "targets" / "reference"),
            str(ws / "targets" / "reference"),
        )
    )
    if not prep:
        for ro_overlay in (
            ws / "bench",
            ws / "numerics",
            ws / "task",
            root / "harness",
            root / "sandbox.env",
        ):
            argv.extend(("--ro-bind", str(ro_overlay), str(ro_overlay)))

    for dev in devices:
        dev_path = str(dev["device_path"])
        argv.extend(("--dev-bind", dev_path, dev_path))
    argv.extend(("--dev-bind", "/dev/nvidiactl", "/dev/nvidiactl"))
    argv.extend(("--dev-bind", "/dev/nvidia-uvm", "/dev/nvidia-uvm"))
    argv.extend(("--dev-bind-try", "/dev/nvidia-uvm-tools", "/dev/nvidia-uvm-tools"))

    pythonpath_entries = [str(ws / name) for name in repos_cfg] or [
        str(ws / "vllm"),
        str(ws / "trl"),
    ]
    env_map: dict[str, str] = {
        "HOME": "/home/myinfra",
        "PATH": f"{conda_env}/bin:{cuda_home}/bin:/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "PYTHONPATH": os.pathsep.join(pythonpath_entries),
        "CUDA_HOME": cuda_home,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(str(dev["uuid"]) for dev in devices),
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "NCCL_CUMEM_HOST_ENABLE": "0",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_IB_DISABLE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
        "MYINFRA_JOB_BUILD": str(build),
        "TORCH_EXTENSIONS_DIR": str(build / "torch_extensions"),
        "TRITON_CACHE_DIR": str(build / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(build / "inductor"),
        "CCACHE_DIR": str(ccache_dir or (build / "ccache")),
        "MAX_JOBS": str(loaded_profile.get("max_jobs_default", 8)),
        "HF_HOME": "/tmp/hf",
        "VLLM_CACHE_ROOT": "/tmp/vllm",
        "LC_ALL": "C",
    }
    if net_mode == "none":
        env_map.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
        )

    for source_env in (secret_env, safe_extra_env):
        for key, value in source_env.items():
            if key not in _SANDBOX_PINNED_ENV_KEYS:
                env_map[key] = value

    argv.append("--clearenv")
    for key, value in env_map.items():
        argv.extend(("--setenv", key, value))

    argv.extend(["--chdir", str(ws), "--", *cmd_list])
    return {"argv": argv, "env": {}}


def _parse_extra_env_flags(items: Sequence[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got {item!r}")
        key, val = item.split("=", 1)
        parsed[key] = val
    return parsed


def _mock_devices_for_dry_run(profile: Mapping[str, object], gpu_indices: str) -> list[dict]:
    indices = parse_gpu_indices(gpu_indices)
    device_map = {int(d["index"]): d for d in profile.get("devices", [])}
    devices: list[dict] = []
    for idx in indices:
        if idx not in device_map:
            raise ValueError(f"Unknown GPU index {idx}")
        cfg = device_map[idx]
        if cfg.get("protected", False):
            raise PermissionError(f"GPU {idx} is protected ({cfg.get('protected_service')})")
        devices.append(
            {
                "index": idx,
                "uuid": cfg["uuid"],
                "minor_number": idx,
                "device_path": Path(f"/dev/nvidia{idx}"),
            }
        )
    return devices


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a command inside the L40 bwrap task sandbox")
    parser.add_argument("task_root", help="Path to $WORK/<task>")
    parser.add_argument("--profile", default=None, help="Path to site profile JSON")
    parser.add_argument("--gpus", default="0", help="Comma or space-separated GPU indices")
    parser.add_argument("--allow-protected", action="store_true")
    parser.add_argument("--ipc", choices=VALID_IPC_MODES, default="isolated")
    parser.add_argument("--net", choices=VALID_NET_MODES, default="none")
    parser.add_argument("--prep", action="store_true", help="Formulation writable mode")
    parser.add_argument("--local-tmp", default=None)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--env", action="append", dest="extra_env_items", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print JSON command without executing")
    parser.add_argument("--no-check-char-device", action="store_true")
    parser.add_argument("--no-query-gpu", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("A command to execute inside the sandbox is required")

    if (args.no_check_char_device or args.no_query_gpu) and not args.dry_run:
        parser.error("--no-check-char-device and --no-query-gpu are only valid with --dry-run")

    profile = load_profile(args.profile)
    if args.dry_run and args.no_query_gpu:
        devices = _mock_devices_for_dry_run(profile, args.gpus)
    else:
        devices = resolve_gpu_devices(
            profile,
            args.gpus,
            allow_protected=args.allow_protected,
        )

    spec = build_task_sandbox_command(
        args.task_root,
        profile,
        devices,
        command,
        ipc_mode=args.ipc,
        net_mode=args.net,
        prep=args.prep,
        local_tmp=args.local_tmp,
        env_file=args.env_file,
        extra_env=_parse_extra_env_flags(args.extra_env_items),
        check_char_device=not args.no_check_char_device,
    )

    if args.dry_run:
        print(json.dumps(spec, indent=2, default=str))
        return 0

    completed = subprocess.run(spec["argv"], env=spec["env"], check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
