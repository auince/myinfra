"""One process boundary for built-in workers, with an explicit trust policy."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import re
import subprocess
from xml.etree import ElementTree

from agent_framework.env_snapshot import write_env_snapshot

_RUNTIME = (
    "ACCELERATE_USE_FSDP", "FSDP_VERSION", "FSDP_RESHARD_AFTER_FORWARD",
    "FSDP_AUTO_WRAP_POLICY", "FSDP_TRANSFORMER_CLS_TO_WRAP", "FSDP_STATE_DICT_TYPE",
    "FSDP_USE_ORIG_PARAMS", "FSDP_SYNC_MODULE_STATES", "FSDP_SHARDING_STRATEGY",
    "FSDP_CPU_RAM_EFFICIENT_LOADING", "NCCL_IB_DISABLE", "NCCL_CUMEM_ENABLE",
    "NCCL_CUMEM_HOST_ENABLE", "NCCL_P2P_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_DEBUG",
    "TORCH_CUDA_ARCH_LIST", "OMP_NUM_THREADS", "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_BATCH_INVARIANT",
)
_PASSTHROUGH = (*_RUNTIME, "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_DEVICE_ORDER",
                "LANG", "LC_ALL", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "USE_LIBUV")


def worker_environment():
    return {k: os.environ[k] for k in _PASSTHROUGH if k in os.environ}


def seed_compile_cache(src_work, dst_work):
    """Best-effort copy of missing compile-cache files into a private arm directory."""
    try:
        src_root = Path(src_work)
        dst_root = Path(dst_work)
        if dst_root.is_symlink():
            return
    except OSError:
        return

    def copy_tree(src, dst):
        try:
            if src.is_symlink() or not src.is_dir():
                return
            if dst.exists() or dst.is_symlink():
                if dst.is_symlink() or not dst.is_dir():
                    return
            else:
                dst.mkdir(parents=True, exist_ok=True)
            with os.scandir(src) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    source = Path(entry.path)
                    target = dst / entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            copy_tree(source, target)
                        elif entry.is_file(follow_symlinks=False):
                            if target.exists() or target.is_symlink():
                                continue
                            shutil.copy2(source, target)
                    except OSError:
                        continue
        except OSError:
            return

    for name in ("cache", "vllm-cache", "triton"):
        try:
            source = src_root / name
            if source.is_symlink() or not source.is_dir():
                continue
            dst_root.mkdir(parents=True, mode=0o700, exist_ok=True)
            copy_tree(source, dst_root / name)
        except OSError:
            continue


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


def _gpu_inventory():
    # NVML indices and device-file minors need not match. CUDA can also renumber
    # GPUs after the other device files have been hidden by the namespace.
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], stdin=subprocess.DEVNULL,
                                  timeout=10, env=worker_environment())
    return [(gpu.findtext("uuid"), gpu.findtext("minor_number"))
            for gpu in ElementTree.fromstring(xml).findall("gpu")]


def _leased_gpus(devices):
    if not devices:
        return []
    inventory = _gpu_inventory()
    selected = []
    for device in devices:
        if not str(device).isdecimal() or int(device) >= len(inventory):
            raise ValueError("unknown GPU index")
        uuid, minor = inventory[int(device)]
        if (not re.fullmatch(r"GPU-[a-fA-F0-9-]+", uuid or "")
                or not (minor or "").isdecimal()
                or any(uuid == u or minor == m for u, m in selected)):
            raise ValueError("invalid GPU inventory or duplicate lease")
        selected.append((uuid, minor))
    return selected


def _mount_source(path, work, scratch):
    # Check both sides of symlinks, including broad writable/credential roots.
    path = Path(path)
    resolved = path.resolve()
    home = Path.home().resolve()
    for candidate in (path, resolved):
        if (not candidate.is_absolute() or ".." in candidate.parts
                or candidate == Path("/") or home.is_relative_to(candidate)
                or work.is_relative_to(candidate) or scratch.is_relative_to(candidate)
                or any(part in {".ssh", ".aws", ".gnupg", ".config", ".kube"} for part in candidate.parts)
                or candidate in (Path("/etc"), Path("/var"), Path("/tmp"), Path("/root"))
                or any(candidate.is_relative_to(root) for root in ("/dev", "/proc", "/sys"))):
            raise ValueError("unsafe or relative worker mount")
    return resolved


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
    for path in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/sys", "/etc/ld.so.cache", "/etc/localtime",
                 "/etc/alternatives", "/etc/nvidia", "/etc/hosts", "/etc/nsswitch.conf"):
        args.extend(("--ro-bind-try", path, path))
    framework = Path(__file__).resolve().parents[1]
    sources = [framework, *_runtime_dirs(command[0])]
    if env.get("CUDA_HOME"):
        sources.append(Path(env["CUDA_HOME"]))
    sources.extend(Path(p).absolute() for p in readonly if p)
    for path in dict.fromkeys(sources):
        resolved = _mount_source(path, work, scratch)
        if path.exists():
            args.extend(("--ro-bind", str(resolved), str(path)))
    assigned = _leased_gpus(devices)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(uuid for uuid, _ in assigned)
    for _, minor in assigned:
        path = f"/dev/nvidia{minor}"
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
