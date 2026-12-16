---
name: pytorch-training-pipeline-and-dataloader
description: Training pipeline and DataLoader optimization patterns for _pipeline/*.py: multi-worker prefetching, pin_memory, non_blocking H2D overlap, fused optimizers, channels_last, gradient accumulation, and length-sorted micro-batching.
roles:
  - director
  - optimizer
tags:
  - pytorch
  - dataloader
  - training
  - pipeline
  - gpu-utilization
---

# PyTorch Training Pipeline & DataLoader Optimization (`L1`–`L4`)

When `_pipeline/*.py` is present in `targets` and GPU utilization or `power_wall_ratio` is low, optimize the **host-to-device data & execution pipeline** end-to-end while keeping dataset samples, batch updates, and frozen judge outputs identical.

## 1. Eliminating Host / I/O / JPEG Decode Starvation
- Replace single-process serial disk decode + per-image Python transforms inside training loops with a `torch.utils.data.DataLoader`:
  - `num_workers=4` (or capped to safe CPU count without exhausting shared memory `/dev/shm` — fall back cleanly when small dataset or nested spawn unsafe),
  - `pin_memory=True` paired with `.to(device, non_blocking=True)`,
  - `persistent_workers=True` and `prefetch_factor=2` when `num_workers > 0`.
- **Stream/async H2D prefetching**: Overlap CPU-to-GPU copy of batch `i+1` on a dedicated `torch.cuda.Stream` (`with torch.cuda.stream(...)`) with GPU forward/backward compute of batch `i`, calling `current_stream.wait_stream(...)` and `tensor.record_stream(...)` properly!
- **Batch GPU transforms safely**: When moving H2D `uint8` images or batched tensors to GPU first, ensure random augmentations (`RandomResizedCrop`, `RandomHorizontalFlip`, `Normalize`) or deterministic validation transforms (`Resize` + `CenterCrop`) preserve exact target numerical behavior, Top-1 parity, and `loss` trajectory tolerances! Always preserve exact sample ordering (`train` order & exact batch sizes including tail batch) and deterministic RNG seeding (`torch.manual_seed` semantics).

## 2. Training Loop & Optimizer Efficiency (`_pipeline/*.py`)
- **`torch.backends.cudnn.benchmark = True`**: Enable only when spatial input shapes are uniform (e.g., fixed `224x224` CNN training); keep `matmul` / precision strictly compliant with task tolerances.
- **`zero_grad(set_to_none=True)`** and **`optimizer.step()`** fast paths: use `fused=True` or `foreach=True` on `torch.optim.SGD` / `torch.optim.AdamW` when running on CUDA and supported by the PyTorch version, removing Python per-parameter update loops.
- **Minimize host-device syncs**: Accumulate loss on GPU (`total = total + loss.detach()`) and transfer scalars `.item()` at step/epoch boundaries rather than per micro-step, avoiding premature GPU pipeline flushes.
- **`channels_last` layout**: If using `to(memory_format=torch.channels_last)`, apply it consistently to **both** `model` and input `x` on hardware where cuDNN tensor layout actually speeds up conv2d (verify via ablation — on some older `sm_61` drivers NCHW can be faster than NHWC!).
- **LoRA / Variable-Length SFT Packing & Micro-Batching**:
  - Group conversations into micro-batches of similar sequence length (`lengths` bucketed/padded inside a fixed global step only if padding=0 or mask exactness holds!) — OR preserve exact gradient normalization (`loss * (tok / denom)` accumulated across exact same step partition) while fusing gradient norm clipping & reducing Python dispatch overhead.

## 3. Sandbox & Static-Guard Safety Inside `_pipeline/*.py`
- Never use forbidden modules (`os`, `sys`, `subprocess`, `pathlib`, `shutil`, `tempfile`), bare builtin `open()`, or `getattr`/`hasattr`/`setattr`. Use `PIL.Image.open(...)` explicitly (from `PIL import Image`) and standard `torch.utils.data.DataLoader`.
- Top-level `Dataset` classes required by `DataLoader` multiprocessing must stay pickleable (prefer module-level private `_ImageDataset` class).
