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
- **Compiled extensions** require explicit support in the execution policy. Match input dtype, device, layout and current stream. Validate empty and noncontiguous inputs, multi-device execution and backward behavior when applicable. Use the portable implementation on unsupported inputs and count both paths.
