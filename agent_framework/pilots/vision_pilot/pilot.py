"""Benchmark single-input inference callables with a baseline/candidate/baseline run."""

import argparse
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass


@dataclass
class VisionWorkloadSpec:
    model_name: str
    input_shape: tuple[int, int, int, int] = (1, 3, 640, 640)
    dtype: str = "fp16"
    warmup: int = 3
    repeats: int = 10
    min_speedup: float = 1.05
    max_abs_err: float = 1e-2
    max_rel_err: float = 1e-2
    min_iou_match: float = 0.95


@dataclass
class VisionMeasurement:
    fps: float
    p50_ms: float
    p95_ms: float
    sample_ms: list[float]
    output_digest: str
    device: str


@dataclass
class VisionVerdict:
    status: str
    speedup: float
    correctness_ok: bool
    max_abs_err: float
    iou_match: float | None
    baseline: VisionMeasurement
    candidate: VisionMeasurement
    rollback: VisionMeasurement
    reasons: list[str]


def _snapshot(value):
    """Copy numeric outputs outside the timed region, including reused buffers."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (tuple, list)):
        return [_snapshot(item) for item in value]
    return value


def benchmark_callable(fn, inputs, *, warmup=3, repeats=10, sync_fn=None) -> tuple[VisionMeasurement, object]:
    """Time fn(inputs) with a batch-first input and nearest-rank p95."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    device = str(getattr(inputs, "device", "cpu"))
    shape = getattr(inputs, "shape", None)
    if shape is not None:
        batch = int(shape[0]) if len(shape) else 1
    else:
        batch = len(inputs) if isinstance(inputs, (list, tuple)) else 1

    if sync_fn is None and device.startswith("cuda"):
        import torch

        def sync_fn():
            torch.cuda.synchronize(inputs.device)

    for _ in range(warmup):
        fn(inputs)
    samples = []
    for _ in range(repeats):
        if sync_fn is not None:
            sync_fn()
        start = time.perf_counter()
        output = fn(inputs)
        if sync_fn is not None:
            sync_fn()
        samples.append((time.perf_counter() - start) * 1000)

    median = statistics.median(samples)
    p95 = sorted(samples)[math.ceil(0.95 * repeats) - 1]
    payload = json.dumps(_snapshot(output), separators=(",", ":"), sort_keys=True)
    measurement = VisionMeasurement(
        fps=batch * 1000 / max(median, 1e-9),
        p50_ms=median,
        p95_ms=p95,
        sample_ms=samples,
        output_digest=hashlib.sha256(payload.encode()).hexdigest(),
        device=device,
    )
    return measurement, output


def box_iou(box_a, box_b) -> float:
    """Continuous XYXY intersection over union. Degenerate boxes score zero."""
    ax, ay, ar, ab = map(float, box_a[:4])
    bx, by, br, bb = map(float, box_b[:4])
    if not all(map(math.isfinite, (ax, ay, ar, ab, bx, by, br, bb))):
        return 0.0
    width = max(0.0, min(ar, br) - max(ax, bx))
    height = max(0.0, min(ab, bb) - max(ay, by))
    intersection = width * height
    area_a = max(0.0, ar - ax) * max(0.0, ab - ay)
    area_b = max(0.0, br - bx) * max(0.0, bb - by)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def compare_detections(ref_boxes, cand_boxes, *, iou_threshold=0.5) -> float:
    """Greedy one-to-one, same-class matches, penalizing extra and missing boxes."""
    total = max(len(ref_boxes), len(cand_boxes))
    if not total:
        return 1.0
    pairs = []
    for i, ref in enumerate(ref_boxes):
        for j, cand in enumerate(cand_boxes):
            if ref[5] == cand[5]:
                overlap = box_iou(ref, cand)
                if overlap >= iou_threshold:
                    pairs.append((overlap, i, j))
    matched_ref, matched_cand = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in matched_ref and j not in matched_cand:
            matched_ref.add(i)
            matched_cand.add(j)
    return len(matched_ref) / total


def _numeric_check(ref, cand, spec):
    """Check shape, finiteness and per-element absolute + relative tolerance."""
    if isinstance(ref, list) or isinstance(cand, list):
        if not isinstance(ref, list) or not isinstance(cand, list) or len(ref) != len(cand):
            return False, math.inf
        ok, worst = True, 0.0
        for left, right in zip(ref, cand):
            valid, error = _numeric_check(left, right, spec)
            ok = ok and valid
            worst = max(worst, error)
        return ok, worst

    if not (math.isfinite(ref) and math.isfinite(cand)):
        return False, math.inf
    error = abs(ref - cand)
    return error <= spec.max_abs_err + spec.max_rel_err * abs(ref), error


def evaluate_bcb(
    spec: VisionWorkloadSpec, baseline_fn, candidate_fn, inputs, *, sync_fn=None, detection_mode=False
) -> VisionVerdict:
    """Compare ordered numeric outputs. Detection mode also checks flat Nx6 rows."""
    def measure(fn):
        return benchmark_callable(
            fn, inputs, warmup=spec.warmup, repeats=spec.repeats, sync_fn=sync_fn
        )

    baseline, output = measure(baseline_fn)
    ref = _snapshot(output)
    candidate, output = measure(candidate_fn)
    cand = _snapshot(output)
    rollback, _ = measure(baseline_fn)

    reasons = []
    drift = abs(baseline.p50_ms - rollback.p50_ms) / max(baseline.p50_ms, 1e-9)
    if drift > 0.15:
        reasons.append("baseline_drift")

    numeric_ok, max_error = _numeric_check(ref, cand, spec)
    if not numeric_ok:
        reasons.append("numeric_mismatch")
    iou_match = None
    if detection_mode:
        iou_match = compare_detections(ref, cand)
        if iou_match < spec.min_iou_match:
            reasons.append("detection_iou_mismatch")

    paired_ms = (baseline.p50_ms + rollback.p50_ms) / 2
    speedup = paired_ms / max(candidate.p50_ms, 1e-9)
    if speedup < spec.min_speedup:
        reasons.append("insufficient_speedup")
    from ..paired import inconclusive, paired_floor
    floor = paired_floor(baseline.p50_ms, candidate.p50_ms, rollback.p50_ms, lower_is_better=True)
    uncertain = not reasons and inconclusive(speedup, floor, spec.min_speedup)
    if uncertain:
        reasons.append("inconclusive_speedup")
    status = "INVALID" if drift > 0.15 or uncertain else ("REJECT" if reasons else "PASS")
    return VisionVerdict(
        status=status,
        speedup=speedup,
        correctness_ok=numeric_ok and (iou_match is None or iou_match >= spec.min_iou_match),
        max_abs_err=max_error,
        iou_match=iou_match,
        baseline=baseline,
        candidate=candidate,
        rollback=rollback,
        reasons=reasons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run a synthetic CPU benchmark")
    args = parser.parse_args()
    if not args.demo:
        parser.print_help()
        return

    def baseline(inputs):
        time.sleep(0.005)
        return inputs

    def candidate(inputs):
        time.sleep(0.002)
        return inputs

    spec = VisionWorkloadSpec("synthetic", warmup=1, repeats=5)
    verdict = evaluate_bcb(spec, baseline, candidate, [[0, 0, 10, 10, 0.9, 1]], detection_mode=True)
    print(json.dumps(asdict(verdict), indent=2))


if __name__ == "__main__":
    main()
