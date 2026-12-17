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

1. **Pipeline Scheduling & Preprocessing (`_pipeline/yolo_pipeline.py`)**
   - Eliminate CPU/DataLoader and host-device serialization bottlenecks by batching/pipelining JPEG decode, resize/letterbox preprocessing, async host-to-device staging (`pin_memory`, `non_blocking=True`), warm-up stabilization, and `model.eval()` / `torch.inference_mode()` execution inside `_pipeline/yolo_pipeline.py`, while preserving the frozen evaluation driver, input image list, and output box schema.
2. **Backbone & Neck Blocks (`block.py`, `conv.py`, `ultralytics/*.py`)**
   - Package-wide edits across `ultralytics/` are permitted in the sandbox (`nn/modules/*`, `nn/tasks.py`, `models/yolo/detect/predict.py`, `utils/ops.py`). Eliminate repeated `cat` / `chunk` / `permute` / `.contiguous()` copies inside `C2f`, `C3k2`, `SPPF`, and attention blocks; fuse normalization/activation paths and keep static `channels_last`/contiguous tensor layouts where safe.
   - **Deserialized Checkpoint Safety**: Ultralytics checkpoints unpickled via `torch.load` bypass module `__init__` on existing submodules. Any new cached buffers or flags attached to modules MUST be initialized lazily via `try ... except AttributeError` in `forward` (never assume new `__init__` attributes already exist on unpickled instances).
3. **Detect Head & Box Decoding (`head.py`)**
   - Vectorize anchor/stride DFL decoding (`dfl`) and multi-scale feature concatenation without redundant CPU-GPU synchronization or dynamic Python loops per grid level.
4. **NMS & Post-Processing Tail Latency (`utils/ops.py`)**
   - `non_max_suppression` often dominates P95 tail latency on dense multi-object images; pre-filter low-confidence candidates cleanly on-device before expensive coordinate transforms/NMS, never altering confidence thresholds or dropping valid detections.
5. **Architecture Portability**
   - Check `hardware.triton_supported` and `hardware.bf16_tensor_cores`; avoid SM 8.0+ / Triton-only paths on Pascal (`sm_61`), preferring FP32 vectorized PyTorch or MyInfra-compliant `load_inline` CUDA C++.
