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

Use the declared timing boundary, unique coverage, box matching and tail latency requirements. Identify which input representation enters the timed region.

1. **Pipeline Scheduling & Preprocessing (`_pipeline/yolo_pipeline.py`)**
   - For pre-decoded input, profile resize, transfers, batching and inference. Keep the supplied buffers immutable. Optimize file decoding only when the task exposes and measures it.
2. **Backbone & Neck Blocks (`block.py`, `conv.py`, `ultralytics/*.py`)**
   - If the declared scope includes these modules, inspect their layout and copies (`nn/modules/*`, `nn/tasks.py`, `models/yolo/detect/predict.py`, `utils/ops.py`). Eliminate repeated `cat` / `chunk` / `permute` / `.contiguous()` copies inside `C2f`, `C3k2`, `SPPF`, and attention blocks; fuse normalization/activation paths and keep static `channels_last`/contiguous tensor layouts where safe.
   - **Deserialized Checkpoint Safety**: Ultralytics checkpoints unpickled via `torch.load` bypass module `__init__` on existing submodules. Any new cached buffers or flags attached to modules MUST be initialized lazily via `try ... except AttributeError` in `forward` (never assume new `__init__` attributes already exist on unpickled instances).
3. **Detect Head & Box Decoding (`head.py`)**
   - Vectorize anchor/stride DFL decoding (`dfl`) and multi-scale feature concatenation without redundant CPU-GPU synchronization or dynamic Python loops per grid level.
4. **NMS & Post-Processing Tail Latency (`utils/ops.py`)**
   - `non_max_suppression` often dominates P95 tail latency on dense multi-object images; pre-filter low-confidence candidates cleanly on-device before expensive coordinate transforms/NMS, never altering confidence thresholds or dropping valid detections.
5. **Architecture Portability**
   - Check worker evidence for each required capability independently. Null means unverified. Keep a portable path and measure on the assigned device.
