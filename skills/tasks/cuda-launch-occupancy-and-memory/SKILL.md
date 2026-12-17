---
name: cuda-launch-occupancy-and-memory
description: Hardware-aware GPU kernel launch, SM occupancy, memory coalescing, shared-memory tuning, and heterogeneous NVIDIA architecture guidance (sm_61 Pascal, sm_80/86 Ampere, sm_89 Ada, sm_90 Hopper) adapted from tensormux/kernel-skills and NVIDIA/TensorRT-LLM.
roles:
  - director
  - optimizer
tags:
  - cuda
  - hardware
  - occupancy
  - memory-bandwidth
  - L6
---

# CUDA Launch, Occupancy & Memory-Hierarchy Tuning (`L6`)

Adapt kernel schedules, launch geometries, and precision paths dynamically to the **measured `hardware` context** rather than assuming a fixed GPU architecture.

## 1. Architecture-Aware Profiling (`hardware` Context)
- **Pascal (`sm_61`, e.g., TITAN Xp, GTX 1080 Ti)**:
  - Check `hardware.triton_supported` and `hardware.bf16_tensor_cores` first: when `triton_supported == false` (`sm_61` lacks hardware BF16/Tensor Cores and modern Triton SM support), do **not** emit `@triton.jit` kernels or `bfloat16` matmuls (software fallbacks regress throughput dramatically); use coalesced FP32 PyTorch / `torch.utils.cpp_extension.load_inline` CUDA C++ kernels instead. Favor compute/memory fusion (`Residual+BN/ReLU`, `Conv+Bias+Act`), eliminating CPU/DataLoader stalls (`_pipeline/*.py`), and reducing kernel-launch gaps (`channels_last` benchmarked — revert if slower in depthwise/small spatial regimes).
  - Smaller L2 cache & 48 KiB default shared memory/SM: keep Triton `num_stages` at `1–2` and moderate tile sizes so registers do not spill to local memory.
- **Ampere (`sm_80`/`sm_86`, e.g., A100/A10/RTX 3090) & Ada Lovelace (`sm_89`, e.g., RTX 4070 Ti SUPER / RTX 4090 / L40)**:
  - Large L2 (`48–96 MiB` on Ada) and fast BF16/FP16 Tensor Cores (`sm_89` also has FP8); use BF16/FP16 autocast & TF32 where allowed, vectorize global memory accesses (128-bit `float4`/4×bf16 loads via aligned `BLOCK_SIZE`), and fuse memory-bound epilogues between GEMMs so hot activations stay resident in SRAM/L2 rather than spilling to GDDR6/GDDR6X.
  - Watch Ada `16–24 GiB` VRAM capacity: avoid full-sequence FP32 temporary tensors (`[B, T, V]`); chunk vocabulary/sequence reductions and use `num_warps=4` or `8` depending on row width.

## 2. Memory Coalescing, Occupancy & Launch Latency Checklist
- **Coalesced 128-byte transactions**: Ensure contiguous threads/lanes (`tl.arange(0, BLOCK_SIZE)`) index the fastest-varying (`stride == 1`) dimension. Transpose layout once if strided inner loads dominate runtime.
- **Shared memory & register pressure**: Excessive `BLOCK_M * BLOCK_N * num_stages` drops SM active warps (low occupancy) or triggers register spilling (`nvcc`/`ptxas` spill stores). Benchmark compact `num_warps` (`2, 4, 8`) and `num_stages` (`1, 2, 3`).
- **Kernel-launch-bound regions**: Small batch/decode steps launch dozens of `<10 us` kernels where CPU launch latency exceeds GPU compute. Eliminate per-op Python wrappers, capture static sequences via CUDA Graphs, or fuse adjacent elementwise/norm/activation kernels into one launch.
- **Inline CUDA C++ (`torch.utils.cpp_extension.load_inline`)**:
  - When using `load_inline`, always follow the exact MyInfra-safe pattern below (static string literals only, `name` unique per module, no host syncs inside kernels, cache compiled extension in a module-level `_EXT` initialized inside a helper):
    ```python
    from torch.utils.cpp_extension import load_inline

    _CUDA_SRC = r"""
    #include <torch/extension.h>
    #include <cuda_runtime.h>
    __global__ void _vec_scale_kernel(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] = x[i] * alpha;
    }
    torch::Tensor _vec_scale(torch::Tensor x, double alpha) {
        auto y = torch::empty_like(x);
        int n = x.numel();
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        _vec_scale_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), static_cast<float>(alpha), n);
        return y;
    }
    """
    _CPP_SRC = r"torch::Tensor _vec_scale(torch::Tensor x, double alpha);"
    _EXT = None

    def _get_ext():
        global _EXT
        if _EXT is None:
            _EXT = load_inline(
                name="myinfra_vec_scale_ext",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=["_vec_scale"],
                with_cuda=True,
                verbose=False,
            )
        return _EXT
    ```
  - Only pass string literals (`cpp_sources=[_CPP_SRC]`, `cuda_sources=[_CUDA_SRC]`); keep `#include` limited to `torch/extension.h`, `ATen/cuda/CUDAContext.h`, `c10/cuda/CUDAGuard.h`, `cuda_runtime.h`, `cuda_bf16.h`, `cuda_fp16.h`; and never call `cudaDeviceSynchronize()` or file/env APIs.
