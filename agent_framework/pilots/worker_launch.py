"""One process boundary for built-in workers, with an explicit trust policy."""
from __future__ import annotations

import ast
from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
import subprocess
from subprocess import run as run_probe
from threading import Lock
from xml.etree import ElementTree

from agent_framework.env_snapshot import DEFAULT_CUDA_HOME, rust_toolchain, write_env_snapshot

from .environment_probe import editable_package, normalize_system_aliases

_FRAMEWORK = Path(__file__).resolve().parents[1]
_NATIVE = _FRAMEWORK.parent / "myinfra_native"

_RUNTIME = (
    "ACCELERATE_USE_FSDP", "FSDP_VERSION", "FSDP_RESHARD_AFTER_FORWARD",
    "FSDP_AUTO_WRAP_POLICY", "FSDP_TRANSFORMER_CLS_TO_WRAP", "FSDP_STATE_DICT_TYPE",
    "FSDP_USE_ORIG_PARAMS", "FSDP_SYNC_MODULE_STATES", "FSDP_SHARDING_STRATEGY",
    "FSDP_CPU_RAM_EFFICIENT_LOADING", "NCCL_IB_DISABLE", "NCCL_CUMEM_ENABLE",
    "NCCL_CUMEM_HOST_ENABLE", "NCCL_P2P_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_DEBUG",
    "TORCH_CUDA_ARCH_LIST", "OMP_NUM_THREADS", "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_BATCH_INVARIANT",
)
_PASSTHROUGH = (*_RUNTIME, "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_DEVICE_ORDER", "MYINFRA_RUSTC_BIN",
                "LANG", "LC_ALL", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF", "USE_LIBUV")

SAFE_CANDIDATE_ENV_ALLOWLIST = frozenset({
    "PYTORCH_CUDA_ALLOC_CONF", "TORCHINDUCTOR_MAX_AUTOTUNE", "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING",
    "TORCHINDUCTOR_EPILOGUE_FUSION", "TORCHINDUCTOR_AGGRESSIVE_FUSION", "TORCHINDUCTOR_SHAPE_PADDING",
    "TORCHINDUCTOR_CUDAGRAPHS", "TRITON_PRINT_AUTOTUNING", "NCCL_ALGO", "NCCL_PROTO",
    "NCCL_BUFFSIZE", "NCCL_NTHREADS", "OMP_NUM_THREADS", "VLLM_ATTENTION_BACKEND",
    "VLLM_USE_TRITON_FLASH_ATTN", "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
})


def extract_pipeline_env_overrides(pipeline_path: Path) -> dict[str, str]:
    """Read declarations as data. Candidate modules are only loaded by the worker."""
    try:
        tree = ast.parse(pipeline_path.read_text(encoding="utf-8"))
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid pipeline source") from exc
    overrides = {}
    declarations = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "env_overrides":
            args = node.args
            body = node.body[1:] if ast.get_docstring(node) is not None else node.body
            if (node.decorator_list or isinstance(node, ast.AsyncFunctionDef)
                    or args.posonlyargs or args.args or args.kwonlyargs or args.vararg or args.kwarg
                    or len(body) != 1 or not isinstance(body[0], ast.Return)):
                raise ValueError("expected def env_overrides(): return {...}")
            name, expression = node.name, body[0].value
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(n, ast.Name) and n.id in {"ENV_OVERRIDES", "env_overrides"}
                       for target in targets for n in ast.walk(target)):
                continue
            if (not isinstance(node, ast.Assign) or len(targets) != 1
                    or not isinstance(targets[0], ast.Name) or targets[0].id != "ENV_OVERRIDES"):
                raise ValueError("expected ENV_OVERRIDES = {...}")
            name, expression = "ENV_OVERRIDES", node.value
        else:
            continue
        if name in declarations or not isinstance(expression, ast.Dict):
            raise ValueError("expected a single literal environment dictionary")
        declarations.add(name)
        try:
            values = ast.literal_eval(expression)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ValueError("non-literal environment override") from exc
        if not isinstance(values, dict) or len(values) != len(expression.keys):
            raise ValueError("invalid or duplicate environment keys")
        for key, val in values.items():
            if (not isinstance(key, str) or key not in SAFE_CANDIDATE_ENV_ALLOWLIST
                    or not isinstance(val, str) or len(val) > 256
                    or any(ord(c) < 32 or ord(c) == 127 for c in val) or key in overrides):
                raise ValueError("invalid candidate environment override")
            overrides[key] = val
    return overrides


def worker_environment():
    return {k: os.environ[k] for k in _PASSTHROUGH if k in os.environ}


def discover_installed_package(python_bin: str, package_name: str, work_dir: Path | None = None, *,
                               search_roots: Iterable[str] | None = None) -> Path | None:
    """Find a top-level package without executing it or searching cwd/PYTHONPATH."""
    if not isinstance(package_name, str) or not package_name.isidentifier():
        return None
    # With explicit roots, keep site startup disabled even for the fallback.
    flags = ["-I", "-B"] if search_roots is None else ["-I", "-B", "-S"]
    probe = ("import importlib.util, sys; sys.path.extend(sys.argv[2:]); "
             "s = importlib.util.find_spec(sys.argv[1]); "
             "print(s.origin if s and s.origin else '')")
    try:
        origin = subprocess.check_output(
            [python_bin, *flags, "-c", probe, package_name, *(search_roots or ())], cwd=work_dir,
            env=worker_environment(), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            text=True, timeout=30,
        ).rstrip("\r\n")
        init = normalize_system_aliases(Path(origin))
        if (not init.is_absolute() or init.name != "__init__.py" or init.parent.name != package_name
                or "\n" in origin or "\r" in origin or init.resolve(strict=True) != init or not init.is_file()):
            return None
        return init.parent
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None


_ENVIRONMENT_PACKAGES: dict[tuple[str, tuple[str, ...]], dict[str, Path]] = {}
_DISCOVERY_LOCK = Lock()


def discover_environment_packages(python_bin: str, *, exclude: Iterable[str] = (),
                                  work_dir: Path | None = None) -> dict[str, Path]:
    """Inventory the target interpreter once, without importing installed code."""
    key = python_bin, tuple(sorted(exclude))
    with _DISCOVERY_LOCK:
        if key in _ENVIRONMENT_PACKAGES:
            return _ENVIRONMENT_PACKAGES[key].copy()
        executable = shutil.which(python_bin) if python_bin else None
        if not executable:
            return {}
        executable = str(Path(executable).absolute())
        # -I alone still runs executable site .pth lines. -S leaves their
        # inspection to our filesystem-only probe, including for older venvs.
        probe = Path(__file__).with_name("environment_probe.py").read_text(encoding="utf-8")
        try:
            result = run_probe(
                [executable, "-I", "-B", "-S", "-c", probe], cwd=work_dir,
                env=worker_environment(), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdout=subprocess.PIPE, check=True, text=True, timeout=30,
            )
            inventory = json.loads(result.stdout)
            if isinstance(inventory, list):
                inventory = {"packages": inventory}  # Original paths-only probe format.
            packages = {}
            for origin in inventory["packages"]:
                package = Path(origin)
                if package.is_absolute() and package.name.isidentifier() and package.name not in key[1]:
                    packages.setdefault(package.name, package)
            for name, roots in inventory.get("candidates", {}).items():
                if name in packages or name in key[1]:
                    continue
                path = discover_installed_package(executable, name, work_dir=work_dir, search_roots=roots)
                if path is not None:
                    package = editable_package(name, path, Path(inventory["stdlib"]))
                    if package:
                        packages[name] = package
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
            return {}
        _ENVIRONMENT_PACKAGES[key] = packages
        return packages.copy()


def discover_companions(python_bin: str, source: Path, primary: str, *,
                        work_dir: Path | None = None) -> dict[str, Path]:
    """Keep editable authority disjoint from the checkout and reserved imports."""
    from .source_overlay import is_valid_extra_package_name

    source = source.resolve()
    packages = {}
    names = {primary.casefold()}
    roots = {source}
    parents = set(source.parents)
    for name, path in discover_environment_packages(python_bin, exclude=(primary,), work_dir=work_dir).items():
        if (not is_valid_extra_package_name(name) or name.casefold() in names
                or path in parents or path in roots or roots.intersection(path.parents)
                or (source / name).exists() or (source / name).is_symlink()):
            continue
        packages[name] = path
        names.add(name.casefold())
        roots.add(path)
        parents.update(path.parents)
    return packages


def worker_overlay(directory: Path, pipeline_file: str | None) -> tuple[Path, Path | None]:
    """A legacy overlay may lack a hook, but never follow links to substitute code."""
    root = normalize_system_aliases(Path(directory).absolute())
    if root.resolve() != root or not root.is_dir():
        raise ValueError("invalid worker overlay")
    if not pipeline_file:
        return root, None
    hook = root / "_pipeline" / pipeline_file
    if (hook.parent != root / "_pipeline" or hook.resolve() != hook
            or hook.exists() and not hook.is_file()):
        raise ValueError("invalid worker pipeline")
    return root, hook if hook.is_file() else None


def companion_mounts(work: Path, overlay: Path | None, *installed: Path | None,
                     python_bin: str | None = None) -> tuple[Path, ...]:
    """Expose only installed package trees that the private overlay doesn't supply."""
    mounts = []
    runtime = []
    if python_bin and installed:
        runtime.append(Path("/usr"))
        runtime.extend(normalize_system_aliases(p) for p in _runtime_dirs(python_bin))
    for package in installed:
        if package is None:
            continue
        if package.is_relative_to(work) or work.is_relative_to(package):
            raise ValueError(f"{package.name} package overlaps writable worker directory")
        if overlay is not None:
            if overlay.is_relative_to(package) or package.is_relative_to(overlay):
                raise ValueError(f"{package.name} package overlaps worker overlay")
            local = overlay / package.name
            if local.is_symlink() or local.exists() and not local.is_dir():
                raise ValueError("invalid companion overlay")
            if local.is_dir():
                continue
        # Normal site-packages are already visible read-only. Only external
        # editables need an additional bind and a PYTHONPATH entry.
        if any(package.is_relative_to(directory) for directory in runtime):
            continue
        # Discovery is cached. Never follow a replacement link into a new
        # host tree when binding a previously discovered editable.
        init = package / "__init__.py"
        if package.resolve() != package or init.is_symlink() or not init.is_file():
            raise ValueError("invalid installed companion package")
        mounts.append(package)
    return tuple(mounts)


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

    for name in ("cache", "vllm-cache", "triton", "xdg", ".cache"):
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
    result = hashlib.sha256()
    for source in (_FRAMEWORK / "pilots", _NATIVE):
        for p in sorted(source.rglob("*.py")):
            result.update(str(p.relative_to(_FRAMEWORK.parent)).encode() + b"\0")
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
                or candidate.is_relative_to(work) or candidate.is_relative_to(scratch)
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
               USE_HUB_KERNELS="NO", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(scratch))
    # Standalone drivers may not already have the framework's parent on sys.path.
    roots = env.get("PYTHONPATH", "").split(os.pathsep) if env.get("PYTHONPATH") else []
    if str(_NATIVE.parent) not in roots:
        env["PYTHONPATH"] = os.pathsep.join([*roots, str(_NATIVE.parent)])
    runtime = {k: v for k, v in env.items() if k in _RUNTIME or k in SAFE_CANDIDATE_ENV_ALLOWLIST}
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
    sources = [_FRAMEWORK, _NATIVE, *_runtime_dirs(command[0])]
    # Mount the single resolved toolchain, never the proxy's cargo or rustup home.
    sysroot = rust_toolchain(env.get("MYINFRA_RUSTC_BIN"))
    if sysroot:
        sources.append(sysroot)
        env["MYINFRA_RUSTC_BIN"] = str(sysroot / "bin/rustc")
    else:
        env.pop("MYINFRA_RUSTC_BIN", None)
    cuda_home = env.get("CUDA_HOME")
    if cuda_home or (DEFAULT_CUDA_HOME / "bin/nvcc").is_file():
        # bwrap cannot bind over the CUDA symlink in the read-only /usr tree.
        cuda_root = _mount_source(cuda_home or DEFAULT_CUDA_HOME, work, scratch)
        env["CUDA_HOME"] = str(cuda_root)
        sources.append(cuda_root)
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
