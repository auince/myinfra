---
name: cuda-launch-occupancy-and-memory
description: Hardware-aware GPU kernel launch, SM occupancy, memory coalescing, shared-memory tuning, and heterogeneous NVIDIA architecture guidance adapted from tensormux/kernel-skills and NVIDIA/TensorRT-LLM.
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

Base scheduling and precision choices on the measurements and permissions for this run.

## 1. Per-device capabilities
- Read each assigned device separately. Notice that `triton_supported: null` only means the controller did not pre-probe the worker GPU — it does **not** mean Triton is unsupported! When `target_triton_version` is present and `compute_cap >= 7.0`, treat Triton (`L5`/`L6`) as testable directly on the leased worker using a clean `try: import triton; import triton.language as tl except ImportError: triton = None; tl = None` guard and a portable PyTorch fallback rather than abstaining (`skip`). On `compute_cap < 7.0` (e.g. `sm_61`), skip Triton and push deeper into `L1`–`L4` PyTorch/pipeline/graph/layout optimizations or authorized C++ extensions.
- Treat Triton support, native precision and available memory as independent facts. Verify required features on the leased worker and keep a portable fallback when deployment hardware can vary.
- For repeated launch overhead, profile a fused implementation against the original, including synchronization and layout conversions. For memory pressure, size tiles from measured live allocations, shared memory and register use.
- Preserve the requested dtype and numerical checks. A faster precision mode needs explicit permission and a comparison on the same inputs.

## 2. Memory Coalescing, Occupancy & Launch Latency Checklist
- **Coalesced 128-byte transactions**: Ensure contiguous threads/lanes (`tl.arange(0, BLOCK_SIZE)`) index the fastest-varying (`stride == 1`) dimension. Transpose layout once if strided inner loads dominate runtime.
- **Shared memory & register pressure**: Excessive `BLOCK_M * BLOCK_N * num_stages` drops SM active warps (low occupancy) or triggers register spilling (`nvcc`/`ptxas` spill stores). Benchmark compact `num_warps` (`2, 4, 8`) and `num_stages` (`1, 2, 3`).
- **Kernel-launch-bound regions**: Small batch/decode steps launch dozens of `<10 us` kernels where CPU launch latency exceeds GPU compute. Eliminate per-op Python wrappers, capture static sequences via CUDA Graphs, or fuse adjacent elementwise/norm/activation kernels into one launch.
- **Compiled extensions** require explicit support in the execution policy. Match input dtype, device, layout and current stream. Validate empty and noncontiguous inputs, multi-device execution and backward behavior when applicable. Use the portable implementation on unsupported inputs and count both paths.
