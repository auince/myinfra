---
name: vision-cnn-training
description: Native PyTorch CNN (e.g. ResNet-18) end-to-end image training optimization covering JPEG decode, augmentation/DataLoader pipeline, H2D overlap, channels_last, DDP comm, and Top-1 parity.
roles:
  - director
  - optimizer
tags:
  - vision
  - training
  - pytorch
  - resnet
  - dataloader
---

# Native PyTorch CNN Training Skill

Optimize **end-to-end images/s** (disk decode -> transforms -> H2D -> forward/backward/optimizer -> validation) while preserving dataset sample ordering, exact global batch semantics (including tail batch), and Top-1 / loss trajectory parity:

1. **Image Decode & Data-Pipeline Bottlenecks**
   - When GPU utilization or power ratio is low during training, profile time waiting on JPEG decoding / CPU augmentations: tune prefetching, persistent workers, pinned-memory non-blocking H2D transfers, batch transforms on-device where exactness holds, and zero-copy tensor conversions.
2. **Memory Layout & Operator Overhead (`channels_last`)**
   - Convert 4D convolutions and activations cleanly inside model forward passes using `torch.channels_last` (when beneficial and layout-safe) without modifying weights or output shapes, fusing batchnorm/ReLU or eliminating redundant view reshapes.
3. **Optimizer & Mixed Precision Scaling**
   - Use fused/foreach optimizer steps (`fused=True` / `foreach=True` when supported on target GPU) and zero-grad `set_to_none=True` without changing weight decay, momentum, LR schedules, or precision semantics.
4. **Single vs Multi-GPU DDP & Full L1–L6 Escalation**
   - Keep gradient bucket overlap and distributed synchronization balanced so 2-GPU DDP scaling efficiency remains high without stale batchnorm statistics divergence.
   - Do NOT restrict edits solely to `torchvision/models/resnet.py`! When `_pipeline/resnet_food101_pipeline.py` is in `targets` and GPU utilization/power is below saturation, prioritize fixing host JPEG decode / `DataLoader` / `pin_memory` / `non_blocking` H2D stream overlap / `cudnn.benchmark` / `SGD(foreach=True)` / `torch.compile` directly inside `_pipeline/resnet_food101_pipeline.py`, and escalate to `L5`–`L6` private `@triton.jit` kernels (e.g. fused Residual+BatchNorm+ReLU epilogue or `<package>/_myinfra_kernels/`) once GPU compute becomes the bottleneck.
