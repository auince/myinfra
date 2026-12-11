import os
from pathlib import Path
import stat


def sandbox_command(profile, package, scratch, workspace, device):
    """Construct the sole A0 sandbox command from trusted site configuration."""
    if not stat.S_ISCHR(device.stat().st_mode):
        raise ValueError(f"Not an NVIDIA character device: {device}")
    env = profile["conda_env"]
    cuda = profile["cuda_home"]
    args = [
        "/usr/bin/bwrap", "--unshare-user", "--unshare-ipc", "--unshare-net",
        "--die-with-parent", "--dev", "/dev", "--tmpfs", "/dev/shm",
        "--proc", "/proc", "--ro-bind", "/sys", "/sys",
        "--tmpfs", "/home/a0", "--tmpfs", "/var/tmp",
        "--bind", str(scratch), "/tmp",
    ]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime"):
        args.extend(("--ro-bind-try", path, path))
    for path in (env, cuda, *profile["readonly_paths"],
                 *(repo["path"] for repo in profile["repos"].values())):
        args.extend(("--ro-bind", path, path))
    for name in profile["repos"]:
        args.extend(("--ro-bind", str(workspace / name), f"/worktrees/{name}"))
    args.extend(("--ro-bind", str(package / "bench"), "/frozen/bench"))
    args.extend(("--ro-bind", str(package / "sites"), "/frozen/sites"))
    args.extend(("--ro-bind", str(package / "harness" / "judge.sha256"), "/frozen/judge.sha256"))
    for node in (device, Path("/dev/nvidiactl"), Path("/dev/nvidia-uvm")):
        args.extend(("--dev-bind", str(node), str(node)))
    for name, value in {
        "HOME": "/home/a0",
        "PATH": f"{env}/bin:{cuda}/bin:/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "PYTHONPATH": os.pathsep.join(f"/worktrees/{name}" for name in profile["repos"]),
        "CUDA_HOME": cuda,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": profile["gpu_uuid"],
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "NCCL_CUMEM_HOST_ENABLE": "0",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_IB_DISABLE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_CACHE_ROOT": "/tmp/vllm",
        "TOKENIZERS_PARALLELISM": "false",
        "LC_ALL": "C",
    }.items():
        args.extend(("--setenv", name, value))
    return [*args, "--chdir", "/tmp", "--", f"{env}/bin/python", "-Bs",
            "/frozen/bench/a0_probe.py", "--profile", "/frozen/sites/l40-frp.json",
            "--device-node", device.name]
