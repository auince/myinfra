"""Frozen entry point, executed only by the A0 site runner."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re


def visible_gpu_nodes():
    return sorted(p.name for p in Path("/dev").glob("nvidia*")
                  if re.fullmatch(r"nvidia[0-9]+", p.name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device-node", required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    readonly = [*profile["readonly_paths"], profile["conda_env"],
                profile["cuda_home"], "/frozen/bench", "/frozen/sites",
                "/frozen/judge.sha256",
                *(repo["path"] for repo in profile["repos"].values()),
                *(f"/worktrees/{name}" for name in profile["repos"])]
    writable = [path for path in readonly if not os.statvfs(path).f_flag & os.ST_RDONLY]
    if writable:
        raise RuntimeError(f"Expected read-only mounts: {writable}")
    credential_prefixes = ("SSH_AUTH_SOCK", "OPENAI_", "ANTHROPIC_", "CODEX_",
                           "CLAUDE", "GOOGLE_", "GEMINI_", "HTTP_PROXY", "HTTPS_PROXY")
    if any(key.upper().startswith(credential_prefixes) for key in os.environ):
        raise RuntimeError("Unexpected credential or proxy environment variable")
    if visible_gpu_nodes() != [args.device_node]:
        raise RuntimeError(f"Unexpected GPU device nodes: {visible_gpu_nodes()}")
    if os.listdir(os.environ["HOME"]):
        raise RuntimeError("Sandbox HOME is not empty")

    import torch
    import trl
    import vllm
    import vllm._C_stable_libtorch as extension
    import vllm._custom_ops  # noqa: F401
    from trl import GRPOConfig, GRPOTrainer  # noqa: F401

    imports = {"vllm": str(Path(vllm.__file__).resolve()),
               "trl": str(Path(trl.__file__).resolve())}
    for name, path in imports.items():
        expected = Path("/worktrees") / name / name / "__init__.py"
        if Path(path) != expected:
            raise RuntimeError(f"{name} imported from {path}, expected {expected}")
    extension_link = Path(extension.__file__)
    extension_path = extension_link.resolve()
    expected_extension = Path(profile["repos"]["vllm"]["path"]) / "vllm" / extension_link.name
    if (extension_link.parent != Path(imports["vllm"]).parent
            or not extension_link.is_symlink() or extension_path != expected_extension):
        raise RuntimeError(f"Unexpected native extension: {extension_link} -> {extension_path}")
    if torch.__version__ != profile["torch_version"] or torch.version.cuda != "12.9":
        raise RuntimeError(f"Unexpected Torch/CUDA: {torch.__version__}/{torch.version.cuda}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Expected one CUDA device with compute capability 8.9")
    props = torch.cuda.get_device_properties(0)
    actual_uuid = "GPU-" + str(props.uuid).lower().removeprefix("gpu-")
    if actual_uuid != profile["gpu_uuid"]:
        raise RuntimeError(f"CUDA opened {actual_uuid}, expected {profile['gpu_uuid']}")

    generator = torch.Generator().manual_seed(profile["seed"])
    left = torch.randint(-2, 3, (16, 16), generator=generator).float()
    right = torch.randint(-2, 3, (16, 16), generator=generator).float()
    weight = left.to(device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    operand = right.to(device="cuda", dtype=torch.bfloat16)
    output = weight @ operand
    output.sum().backward()
    with torch.no_grad():
        weight -= weight.grad * 0.125
    expected = {
        "output": (left @ right).to(torch.bfloat16),
        "grad": right.sum(dim=1).expand_as(left).to(torch.bfloat16),
    }
    expected["weight"] = (left - expected["grad"].float() * 0.125).to(torch.bfloat16)
    observed = {"output": output, "grad": weight.grad, "weight": weight}
    fingerprints = {}
    for name, tensor in observed.items():
        if tensor.dtype != torch.bfloat16 or not tensor.is_cuda:
            raise RuntimeError(f"{name} is not a CUDA BF16 tensor")
        cpu = tensor.detach().cpu()
        if not torch.equal(cpu, expected[name]):
            raise RuntimeError(f"{name} failed exact BF16 comparison")
        fingerprints[name] = hashlib.sha256(cpu.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
    torch.cuda.synchronize()
    with extension_path.open("rb") as stream:
        extension_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

    print("A0_PROBE " + json.dumps({
        "gpu_uuid": actual_uuid,
        "gpu_name": props.name,
        "cuda_device_count": 1,
        "cuda_arch": "sm_89",
        "device_nodes": visible_gpu_nodes(),
        "readonly_mounts": readonly,
        "writable_mounts": ["/tmp", "/home/a0", "/dev/shm", "/var/tmp"],
        "credentials_stripped": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "vllm_version": vllm.__version__,
        "trl_version": trl.__version__,
        "import_paths_actual": imports,
        "loaded_extensions_sha256": {str(extension_path): extension_sha256},
        "extension_worktree_link": str(extension_link),
        "bf16_sha256": fingerprints,
        "seed": profile["seed"],
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
