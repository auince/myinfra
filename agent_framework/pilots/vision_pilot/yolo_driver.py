"""Measure a single Ultralytics prediction arm in its own interpreter."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import time
from copy import deepcopy
from dataclasses import replace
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


def _load_pipeline(path: Path | None = None):
    # The standalone driver runs without the framework on PYTHONPATH.
    if path is None:
        path = Path(__file__).resolve().parents[1] / "eval_pipelines/yolo_pipeline.py"
    elif (path.name != "yolo_pipeline.py" or path.parent.name != "_pipeline"
          or path.resolve(strict=True) != path.absolute() or not path.is_file()):
        raise ValueError("invalid YOLO pipeline")
    spec = importlib.util.spec_from_file_location("_pipeline.yolo_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    pipeline = _load_pipeline(getattr(args, "pipeline", None))
    model = pipeline.load_model(str(args.weights))
    batch_size = args.batch_size
    batch_count = math.ceil(len(images) / batch_size)

    def fresh_batch(index):
        # Input materialization precedes timing, exactly like JPEG decoding.
        # A pipeline may transform its own copy in-place with no cross-replay state.
        start = (index % batch_count) * batch_size
        return [deepcopy(images[(start + i) % len(images)]) for i in range(batch_size)]

    def predict(batch):
        return pipeline.predict_batch(model, batch, imgsz=args.imgsz, device=torch.device(device),
                                      half=dtype == "fp16")

    samples, detections = [], []
    with torch.inference_mode():
        for i in range(args.warmup):
            predict(fresh_batch(i))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for i in range(args.repeats):
            batch = fresh_batch(i)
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
            if (len(samples) >= batch_count and args.early_stop_steady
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


def _settings(spec):
    return dict(repeats=spec.repeats, batch_size=spec.batch_size, timeout_s=spec.timeout_s,
                early_stop_steady=spec.early_stop_steady, min_steady_batches=spec.min_steady_batches)


def _validate_arm(spec, receipt, root):
    from ..unified_loop import InvalidReceipt as _InvalidReceipt

    if Path(receipt["ultralytics_file"]).resolve() != root / "ultralytics/__init__.py":
        raise _InvalidReceipt("source_mismatch")
    if spec.devices and receipt.get("device") != "cuda:0":
        raise _InvalidReceipt("cuda_unavailable")
    expected = "fp16" if spec.dtype == "auto" else spec.dtype
    if (receipt["dtype"] != expected or len(receipt["input_sha256"]) != 64
            or receipt["num_images"] != spec.num_images):
        raise _InvalidReceipt("execution_identity")
    samples = receipt["sample_ms"]
    n = len(samples)
    if (not 0 < n <= spec.repeats or receipt["steady_batches_observed"] != n
            or receipt["early_stopped_steady"] is not (n < spec.repeats)
            or not all(math.isfinite(v) and v > 0 for v in samples)
            or n < spec.repeats and not (spec.early_stop_steady and steady(samples, spec.min_steady_batches))):
        raise _InvalidReceipt("invalid_sampling")
    verified = min(spec.num_images, n * spec.batch_size)
    if (type(receipt.get("unique_images_verified")) is not int or receipt["unique_images_verified"] != verified
            or (not spec.confirm_repeats or n < spec.repeats) and verified < spec.num_images):
        raise _InvalidReceipt("incomplete_image_coverage")
    median = statistics.median(samples)
    if (not math.isclose(receipt["p50_ms"], median)
            or not math.isclose(receipt["p95_ms"], sorted(samples)[math.ceil(n * 0.95) - 1])
            or not math.isclose(receipt["fps"], spec.batch_size * n * 1000 / sum(samples))
            or not 0 <= receipt["peak_mem_mib"] < math.inf):
        raise _InvalidReceipt("invalid_measurement")
    batches = receipt["detections"]
    if len(batches) != n or any(len(batch) != spec.batch_size for batch in batches):
        raise _InvalidReceipt("incomplete_detections")
    for batch in batches:
        for rows in batch:
            for row in rows:
                if (len(row) != 6 or not all(math.isfinite(v) for v in row)
                        or not 0 <= row[4] <= 1 or int(row[5]) != row[5] or row[5] < 0):
                    raise _InvalidReceipt("invalid_detection")


def _pair_detections(ref, cand, threshold, numeric):
    """Match same-class boxes once, including the numeric constraint on each edge."""
    from .pilot import _numeric_check, box_iou

    if not ref and not cand:
        return True, 0.0, 1.0
    edges = []
    for a in ref:
        choices = []
        for j, b in enumerate(cand):
            if a[5] != b[5]:
                continue
            overlap = box_iou(a, b)
            if overlap >= threshold:
                valid, error = _numeric_check(a, b, numeric)
                choices.append((valid, overlap, -error, j))
        edges.append(sorted(choices, reverse=True))

    # A tied score or overlapping boxes may require reassigning an earlier match.
    matches = {}

    def assign(i, visited, require_numeric):
        for valid, _, error, j in edges[i]:
            if j in visited or (require_numeric and not valid):
                continue
            visited.add(j)
            if j not in matches or assign(matches[j][0], visited, require_numeric):
                matches[j] = (i, -error, valid)
                return True
        return False

    for require_numeric in (True, False):
        matches.clear()
        for i in range(len(ref)):
            assign(i, set(), require_numeric)
        ratio = len(matches) / max(len(ref), len(cand))
        if ratio == 1.0 or not require_numeric:
            # Missing or unmatched boxes fail the geometry gate. Only report
            # numerical errors where a geometrically valid pair exists.
            return (all(valid for _, _, valid in matches.values()),
                    max((error for _, error, _ in matches.values()), default=0.0), ratio)


def _compare(spec, reference, candidate):
    from .pilot import VisionWorkloadSpec

    numeric = VisionWorkloadSpec("YOLO", min_iou_match=spec.min_iou_match, min_speedup=spec.min_speedup)
    reasons = []
    worst, match = 0.0, 1.0
    left, right = reference["detections"], candidate["detections"]
    numeric_ok = True
    for a, b in zip(left, right, strict=True):
        for ref, cand in zip(a, b, strict=True):
            ok, error, overlap = _pair_detections(ref, cand, spec.min_iou_match, numeric)
            numeric_ok &= ok
            worst = max(worst, error)
            match = min(match, overlap)
    if not numeric_ok:
        reasons.append("numeric_mismatch")
    if match < 1.0:
        reasons.append("detection_iou_mismatch")
    return reasons, match, worst


def evaluate_yolo_bcb(spec, trial, overlay):
    """Judge paired receipts in the controller, outside the candidate interpreter."""
    from ..paired import inconclusive, paired_floor
    from ..unified_loop import InvalidReceipt as _InvalidReceipt, _safe_json

    b1 = trial(None)
    _validate_arm(spec, b1, spec.source_root)
    fixed = (replace(spec, repeats=len(b1["sample_ms"]), early_stop_steady=False)
             if spec.early_stop_steady else spec)

    def replay(path):
        return trial(path, fixed) if fixed is not spec else trial(path)

    try:
        candidate = replay(overlay)
    finally:
        b2 = replay(None)
    _validate_arm(fixed, candidate, overlay)
    _validate_arm(fixed, b2, spec.source_root)
    for field in ("dtype", "device", "input_sha256", "num_images"):
        if not b1[field] == candidate[field] == b2[field]:
            raise _InvalidReceipt(f"{field}_mismatch")
    drift = abs(b1["fps"] - b2["fps"]) / b1["fps"]
    speedup = candidate["fps"] / ((b1["fps"] + b2["fps"]) / 2)
    reasons, match, worst = _compare(spec, b1, candidate)
    observed = sum(len(rows) for batch in candidate["detections"] for rows in batch)
    if not observed and not spec.allow_empty_detections:
        reasons.append("empty_detections")
    correct = not reasons
    p95 = (b1["p95_ms"] + b2["p95_ms"]) / 2
    if candidate["p95_ms"] > p95 * (1 + spec.max_p95_regression):
        reasons.append("p95_regression")
    unstable = bool(_compare(spec, b1, b2)[0])
    if unstable:
        reasons.append("unstable_baseline")
    if drift > 0.15:
        reasons.append("baseline_drift")
    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")
    floor = paired_floor(b1["fps"], candidate["fps"], b2["fps"])
    uncertain = not reasons and inconclusive(speedup, floor, spec.min_speedup)
    if uncertain:
        reasons.append("inconclusive_speedup")
    status = "INVALID" if unstable or drift > 0.15 or uncertain else "REJECT" if reasons else "PASS"
    metrics = {k: candidate[k] for k in ("fps", "p50_ms", "p95_ms", "peak_mem_mib", "device", "dtype",
                                         "steady_batches_observed")}
    metrics["early_stopped_steady"] = b1["early_stopped_steady"]
    metrics.update(detections_observed=observed, baseline_p95_ms=p95,
                   primary_metric="fps", metric_unit="fps", candidate_metric=candidate["fps"],
                   baseline_metric=b1["fps"], rollback_metric=b2["fps"],
                   unique_images_verified=candidate["unique_images_verified"])
    return _safe_json(dict(**_settings(spec), **metrics, status=status, reasons=reasons, speedup=speedup,
                           baseline_drift=drift, paired_speedup_floor=floor, baseline_fps=b1["fps"], rollback_fps=b2["fps"],
                           correctness_ok=correct and not unstable, iou_match=match, max_abs_err=worst))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path)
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
