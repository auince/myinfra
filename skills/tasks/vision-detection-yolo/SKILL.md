---
name: vision-detection-yolo
description: End-to-end Ultralytics YOLO inference optimization covering preprocessing, Conv+SiLU/C2f/C3k2/SPPF blocks, Detect head vectorization, NMS tail latency, and full-dataset IoU parity.
roles:
  - director
  - optimizer
tags:
  - vision
  - detection
  - yolo
  - ultralytics
  - inference
---

# YOLO Object Detection Optimization Skill

Optimize **true aggregate end-to-end FPS** (raw image bytes / batch through final CPU detection boxes) and control **P95 tail latency**, strictly satisfying `IoU >= 0.98` and zero missed/hallucinated boxes across **100% of declared unique validation images**:

1. **Backbone & Neck Blocks (`block.py`, `conv.py`)**
   - Eliminate repeated `cat` / `chunk` / `permute` / `.contiguous()` copies inside `C2f`, `C3k2`, `SPPF`, and attention blocks; fuse normalization/activation paths and keep static `channels_last`/contiguous tensor layouts where safe.
2. **Detect Head & Box Decoding (`head.py`)**
   - Vectorize anchor/stride DFL decoding (`dfl`) and multi-scale feature concatenation without redundant CPU-GPU synchronization or dynamic Python loops per grid level.
3. **NMS & Post-Processing Tail Latency (`ops.py`)**
   - `non_max_suppression` often dominates P95 tail latency on dense multi-object images; pre-filter low-confidence candidates cleanly on-device before expensive coordinate transforms/NMS, never altering confidence thresholds or dropping valid detections.
4. **Architecture Portability**
   - Avoid SM 8.0+ only ops when targeting older GPUs (e.g. Pascal SM 6.1 FP16); keep pure CUDA/PyTorch or portable Triton paths verified on target device.
