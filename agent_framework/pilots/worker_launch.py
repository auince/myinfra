"""One process boundary for built-in workers, with an explicit trust policy."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil

from agent_framework.env_snapshot import write_env_snapshot

_RUNTIME = (
    "ACCELERATE_USE_FSDP", "FSDP_VERSION", "FSDP_RESHARD_AFTER_FORWARD",
    "FSDP_AUTO_WRAP_POLICY", "FSDP_TRANSFORMER_CLS_TO_WRAP", "FSDP_STATE_DICT_TYPE",
    "FSDP_USE_ORIG_PARAMS", "FSDP_SYNC_MODULE_STATES", "FSDP_SHARDING_STRATEGY",
    "FSDP_CPU_RAM_EFFICIENT_LOADING", "NCCL_IB_DISABLE", "NCCL_CUMEM_ENABLE",
    "NCCL_CUMEM_HOST_ENABLE", "NCCL_P2P_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_DEBUG",
    "TORCH_CUDA_ARCH_LIST", "OMP_NUM_THREADS", "VLLM_USE_FLASHINFER_SAMPLER",
)
_PASSTHROUGH = (*_RUNTIME, "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_DEVICE_ORDER",
                "LANG", "LC_ALL", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "USE_LIBUV")


def worker_environment():
    return {k: os.environ[k] for k in _PASSTHROUGH if k in os.environ}


def isolated():
    """A scheduler never silently downgrades an untrusted job when bwrap is absent."""
    mode = os.environ.get("MYINFRA_EXECUTION_MODE", "isolated")
    if mode not in ("isolated", "trusted"):
        raise ValueError("expected isolated or trusted execution mode")
    return mode == "isolated"


def _runtime_dirs(executable):
    python = Path(shutil.which(executable) or executable).absolute()
    home = python.parent.parent
    roots = [home, python.resolve().parent.parent]
    cfg = home / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == "home" and Path(v.strip()).is_absolute():
                roots.append(Path(v.strip()).parent)
    for root in dict.fromkeys(roots):
        if root != Path("/") and not root.is_relative_to("/usr"):
            for name in ("bin", "lib", "lib64", "include", "share", "pyvenv.cfg"):
                path = root / name
                if path.exists():
                    yield path


def _frozen_digest():
    source = Path(__file__).resolve().parent
    result = hashlib.sha256()
    for p in sorted(source.rglob("*.py")):
        result.update(str(p.relative_to(source)).encode() + b"\0")
        result.update(hashlib.sha256(p.read_bytes()).digest())
    return result.hexdigest()


def launch_command(command, work, env, *, devices, readonly=(), restricted, world=1, scratch=None):
    """Build the argv on the host. Never give a child the entire parent environment."""
    work = Path(work).resolve()
    scratch = Path(scratch or work).resolve()
    env.update(HOME=str(work), HF_HOME=str(work / "hf"), HF_HUB_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(scratch))
    runtime = {k: env[k] for k in _RUNTIME if k in env}
    runtime["WORLD_SIZE"] = str(world)
    launch = dict(mode="isolated" if restricted else "trusted", devices=list(devices),
                  runtime_config=runtime, framework_sha256=_frozen_digest())
    write_env_snapshot(work / "launch.json", launch)
    if not restricted:
        return command, launch["framework_sha256"]
    args = ["bwrap", "--die-with-parent", "--new-session", "--unshare-net", "--unshare-pid",
            "--unshare-ipc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--proc", "/proc",
            "--tmpfs", "/tmp", "--tmpfs", "/var/tmp"]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/sys", "/etc/ld.so.cache", "/etc/localtime",
                 "/etc/alternatives", "/etc/nvidia", "/etc/hosts", "/etc/nsswitch.conf"):
        args.extend(("--ro-bind-try", path, path))
    framework = Path(__file__).resolve().parents[1]
    sources = [framework, *_runtime_dirs(command[0])]
    if env.get("CUDA_HOME"):
        sources.append(Path(env["CUDA_HOME"]))
    sources.extend(Path(p).absolute() for p in readonly if p)
    for path in dict.fromkeys(sources):
        if path == Path("/") or not path.is_absolute():
            raise ValueError("unsafe or relative worker mount")
        if path.exists():
            args.extend(("--ro-bind", str(path.resolve()), str(path)))
    for device in devices:
        if not str(device).isdecimal():
            raise ValueError("expected numeric GPU device")
        path = f"/dev/nvidia{device}"
        args.extend(("--dev-bind", path, path))
    if devices:
        for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"):
            path = f"/dev/{name}"
            args.extend(("--dev-bind-try", path, path))
    for path in dict.fromkeys((work, scratch)):
        args.extend(("--bind", str(path), str(path)))
    return [*args, "--", *command], launch["framework_sha256"]


def verify_worker(expected):
    """Check the controller's frozen code before accepting an arm."""
    if expected != _frozen_digest():
        raise ValueError("framework changed during execution")
