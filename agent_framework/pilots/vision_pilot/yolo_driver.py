"""Measure a single Ultralytics prediction arm in its own interpreter."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path


def steady(latencies, minimum):
    if len(latencies) < minimum:
        return False
    window = latencies[-minimum:]
    mean = statistics.fmean(window)
    return mean > 0 and statistics.pstdev(window) / mean <= 0.08


def _images(args):
    import numpy as np

    if args.images_dir is None:
        rng = np.random.default_rng(0)
        return [rng.integers(0, 256, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
                for _ in range(args.num_images)]
    import cv2

    files = sorted(p for p in args.images_dir.rglob("*") if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    images = [cv2.imread(str(p)) for p in files[:args.num_images]]
    if not images or any(image is None for image in images):
        raise ValueError("empty or unreadable image set")
    return images


def _detections(result):
    """Normalized xyxy, confidence and class, with deterministic row ordering."""
    if result.boxes is None:
        raise ValueError("expected a detection model")
    height, width = result.orig_shape
    rows = []
    for x1, y1, x2, y2, confidence, cls in result.boxes.data.detach().cpu().tolist():
        values = (x1 / width, y1 / height, x2 / width, y2 / height, confidence)
        if not all(map(math.isfinite, values)) or not math.isfinite(cls) or int(cls) != cls:
            raise ValueError("invalid detection")
        rows.append([*(round(v, 7) for v in values), int(cls)])
    return sorted(rows, key=lambda row: (row[5], -row[4], *row[:4]))


def benchmark(args):
    import torch
    if not torch.cuda.is_available():
        raise ValueError("cuda_unavailable")
    import ultralytics

    device = "cuda:0"
    dtype = "fp16" if args.dtype == "auto" else args.dtype
    torch.manual_seed(0)
    images = _images(args)
    if len(images) != args.num_images:
        raise ValueError("incomplete_image_set")
    digest = hashlib.sha256()
    for image in images:
        digest.update(str(image.shape).encode())
        digest.update(image.tobytes())
    model = ultralytics.YOLO(str(args.weights))
    batch_size = args.batch_size
    batches = [[images[(start + i) % len(images)] for i in range(batch_size)]
               for start in range(0, len(images), batch_size)]

    def predict(batch):
        return model.predict(source=batch, imgsz=args.imgsz, batch=batch_size, device=torch.device(device),
                             half=dtype == "fp16", verbose=False, save=False, stream=False)

    samples, detections = [], []
    with torch.inference_mode():
        for i in range(args.warmup):
            predict(batches[i % len(batches)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for i in range(args.repeats):
            batch = batches[i % len(batches)]
            torch.cuda.synchronize()
            start = time.perf_counter()
            results = predict(batch)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
            predictor = getattr(model, "predictor", None)
            runtime = getattr(predictor, "device", None)
            if not str(runtime).startswith("cuda"):
                raise ValueError("cuda_unavailable")
            fp16 = getattr(getattr(predictor, "model", None), "fp16", None)
            if isinstance(fp16, bool) and fp16 != (dtype == "fp16"):
                raise ValueError("unexpected model dtype")
            if len(results) != batch_size:
                raise ValueError("wrong number of image results")
            detections.append([_detections(result) for result in results])
            if (len(samples) >= len(batches) and args.early_stop_steady
                    and steady(samples, args.min_steady_batches)):
                break
    median = statistics.median(samples)
    return dict(
        fps=batch_size * len(samples) * 1000 / sum(samples), p50_ms=median,
        unique_images_verified=min(len(images), len(samples) * batch_size),
        p95_ms=sorted(samples)[math.ceil(len(samples) * 0.95) - 1], sample_ms=samples,
        peak_mem_mib=torch.cuda.max_memory_allocated() / 2**20,
        dtype=dtype, device=str(runtime), early_stopped_steady=len(samples) < args.repeats,
        steady_batches_observed=len(samples), ultralytics_file=str(Path(ultralytics.__file__).resolve()),
        input_sha256=digest.hexdigest(), num_images=len(images), detections=detections,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--dtype", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--early-stop-steady", action="store_true")
    parser.add_argument("--min-steady-batches", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.warmup < 0 or min(args.num_images, args.imgsz, args.repeats, args.batch_size,
                              args.min_steady_batches) < 1:
        parser.error("expected nonnegative warmup and positive image and batch settings")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.write_text(json.dumps(benchmark(args), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        if str(exc) == "cuda_unavailable":
            raise SystemExit(78) from None
        raise
