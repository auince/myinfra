"""Preflight dense float32 kernels. Only the worker imports Torch or Triton."""

import argparse
import json
from dataclasses import asdict

from .kernel_preflight import KernelCase, PreflightSpec, run_preflight

_SILU_REF = """
import torch

def silu_mul(x, y):
    return torch.sigmoid(x) * x * y
"""

_SILU_TORCH = """
import torch.nn.functional as F

def silu_mul(x, y):
    return F.silu(x) * y
"""

_SILU_TRITON = """
import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul(X, Y, Out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(X + offsets, mask=mask, other=0.0)
    y = tl.load(Y + offsets, mask=mask, other=0.0)
    tl.store(Out + offsets, tl.sigmoid(x) * x * y, mask=mask)

def silu_mul(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    block = 256
    _silu_mul[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
    return out
"""

_RMS_REF = """
import torch

def rmsnorm(x, weight):
    values = x.float()
    rms = torch.sqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (values / rms * weight).to(x.dtype)
"""

_RMS_TORCH = """
import torch

def rmsnorm(x, weight):
    values = x.float()
    inv = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (values * inv * weight).to(x.dtype)
"""

_RMS_TRITON = """
import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm(X, W, Out, width, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    offsets = tl.program_id(0) * width + cols
    mask = cols < width
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / width + 1e-6)
    tl.store(Out + offsets, x * inv * w, mask=mask)

def rmsnorm(x, weight):
    rows, width = x.shape
    out = torch.empty_like(x)
    _rmsnorm[(rows,)](x, weight, out, width, BLOCK=triton.next_power_of_2(width))
    return out
"""


def silu_mul_spec(*, device="auto", use_triton=False) -> PreflightSpec:
    """Exercise both a partial block and an aligned batch."""
    return PreflightSpec(
        candidate_code=_SILU_TRITON if use_triton else _SILU_TORCH,
        reference_code=_SILU_REF,
        fn_name="silu_mul",
        cases=[
            KernelCase(
                f"{rows}x{width}",
                f"(torch.randn({rows}, {width}, device=device), "
                f"torch.randn({rows}, {width}, device=device))",
            )
            for rows, width in ((1, 1025), (128, 4096))
        ],
        device=device,
    )


def rmsnorm_spec(*, device="auto", use_triton=False) -> PreflightSpec:
    """Exercise padded and power-of-two reductions with per-column weights."""
    return PreflightSpec(
        candidate_code=_RMS_TRITON if use_triton else _RMS_TORCH,
        reference_code=_RMS_REF,
        fn_name="rmsnorm",
        cases=[
            KernelCase(
                f"{rows}x{width}",
                f"(torch.randn({rows}, {width}, device=device), "
                f"torch.randn({width}, device=device))",
            )
            for rows, width in ((4, 2560), (128, 4096))
        ],
        device=device,
    )


_BUILDERS = {"silu_mul": silu_mul_spec, "rmsnorm": rmsnorm_spec}


def list_specs() -> tuple[str, ...]:
    return tuple(_BUILDERS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=list_specs(), required=True)
    parser.add_argument("--triton", action="store_true", help="Run a Triton kernel on GPU")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    spec = _BUILDERS[args.name](device=args.device, use_triton=args.triton)
    print(json.dumps(asdict(run_preflight(spec)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
