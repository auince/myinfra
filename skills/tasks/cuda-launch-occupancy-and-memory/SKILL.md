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
- Read each assigned device separately. A null capability is unverified. A package version describes the target interpreter and does not establish that a kernel can run on a particular GPU.
- Treat Triton support, native precision and available memory as independent facts. Verify required features on the leased worker. Preserve a compatible fallback when the deployment can vary.
- For repeated launch overhead, profile a fused implementation against the original, including synchronization and layout conversions. For memory pressure, size tiles from measured live allocations, shared memory and register use.
- Preserve the requested dtype and numerical checks. A faster precision mode needs explicit permission and a comparison on the same inputs.

## 2. Memory Coalescing, Occupancy & Launch Latency Checklist
- **Coalesced 128-byte transactions**: Ensure contiguous threads/lanes (`tl.arange(0, BLOCK_SIZE)`) index the fastest-varying (`stride == 1`) dimension. Transpose layout once if strided inner loads dominate runtime.
- **Shared memory & register pressure**: Excessive `BLOCK_M * BLOCK_N * num_stages` drops SM active warps (low occupancy) or triggers register spilling (`nvcc`/`ptxas` spill stores). Benchmark compact `num_warps` (`2, 4, 8`) and `num_stages` (`1, 2, 3`).
- **Kernel-launch-bound regions**: Small batch/decode steps launch dozens of `<10 us` kernels where CPU launch latency exceeds GPU compute. Eliminate per-op Python wrappers, capture static sequences via CUDA Graphs, or fuse adjacent elementwise/norm/activation kernels into one launch.
- **Compiled extensions** require explicit support in the execution policy. Match input dtype, device, layout and current stream. Validate empty and noncontiguous inputs, multi-device execution and backward behavior when applicable. Use the portable implementation on unsupported inputs and count both paths.
