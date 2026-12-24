"""Fixed two-stage work counts and control/candidate parity checks."""

import math
from dataclasses import dataclass
from pathlib import Path

from agent_framework.env_snapshot import read_diagnostic

from .base import DriverAdapter, Workload, mean, number
from ..worker_launch import discover_companions
from ..eval_drivers.profiler import write_stage_trace
from ..eval_drivers.workloads import (
    FOOD_BATCH, FOOD_CLASSES, FOOD_HELD_PER_CLASS, RETRIEVAL_CORPORA, SERVING_EXECUTION,
    SFT_BATCH, images_per_class, retrieval_size, serving_size, sft_size,
)


class Evaluation(DriverAdapter):
    elapsed = "elapsed_s"
    vectors = ()
    relative = ()
    absolute = ()
    latency = ()
    exact = ()
    close = {}
    score_margin = 0.001
    loss_margin = 0.01

    def extra_packages(self, spec):
        return discover_companions(getattr(spec, "python_bin", ""), spec.source_root, self.package(spec))

    def coverage(self, spec):
        return self.expected(spec.stage)

    def quality_limits(self, spec):
        return dict(exact=["inputs", *self.exact], higher_is_better=list(self.absolute),
                    absolute_margin=self.score_margin, lower_is_better=[
                        k for k in self.relative if k not in self.close],
                    relative_margin=self.loss_margin, close_relative=self.close,
                    tail_latency=list(self.latency), max_p95_ratio=spec.max_p95_ratio)

    def metrics(self, spec, row):
        measured = number(self.units(row), True) / number(row[self.elapsed], True)
        if not math.isclose(number(row[self.rate], True), measured):
            raise ValueError("throughput inconsistent with work and time")
        for key in (*self.relative, *self.absolute, *self.latency):
            values = row[key] if key in self.vectors else [row[key]]
            for value in values:
                if number(value, key in self.latency) > 1 and key in self.absolute:
                    raise ValueError("invalid bounded score")
        if not row["inputs"]:
            raise ValueError("missing input fingerprint")
        for key, value in self.expected(spec.stage).items():
            if row[key] != value:
                raise ValueError("incomplete workload: " + key)
        return row

    def _rule(self, spec, key):
        # Each bound is fixed before collecting measurements. Disagreement
        # between controls never increases the allowable quality regression.
        if key in self.absolute:
            return "higher_is_better", self.score_margin, 0.0
        if key in self.latency:
            return "lower_is_better", 0.0, spec.max_p95_ratio - 1
        if key in self.close:
            return "close_to_baseline", 0.0, self.close[key]
        return "lower_is_better", 0.0, self.loss_margin

    def compare(self, spec, a, c, b):
        reasons, unstable, comparisons = [], [], {}
        for key in ("inputs", *self.exact):
            numeric = all(type(r[key]) in (float, int) for r in (a, b, c))
            ref = mean(a[key], b[key]) if numeric else None
            delta = c[key] - ref if numeric else None
            comparisons[key] = dict(baseline_a=a[key], baseline_b=b[key], candidate=c[key],
                                    delta=delta, relative_delta=delta / ref if ref else None,
                                    direction="close_to_baseline", passed=a[key] == b[key] == c[key])
            if a[key] != b[key]:
                unstable.append(key)
            elif c[key] != a[key]:
                reasons.append(key + "_mismatch")
        for key in (*self.relative, *self.absolute, *self.latency):
            series = [r[key] if isinstance(r[key], list) else [r[key]] for r in (a, c, b)]
            deltas, ratios = [], []
            passed = True
            direction, absolute, relative = self._rule(spec, key)
            stable = True
            for x, y, z in zip(*series, strict=True):
                baseline = mean(number(x), number(z))
                bound = absolute + relative * baseline
                # The midpoint must itself be consistent with both controls.
                stable &= abs(x - z) <= 2 * bound
                if key in self.absolute:
                    ok = type(y) in (int, float) and max(0., baseline - bound) <= y <= 1
                elif direction == "close_to_baseline":
                    ok = number(y) > 0 and baseline - bound <= y <= baseline + bound
                else:
                    ok = number(y) <= baseline + bound
                passed &= ok
                delta = y - baseline if type(y) in (int, float) and math.isfinite(y) else None
                deltas.append(delta)
                ratios.append(delta / baseline if baseline and delta is not None else None)
            if not stable:
                unstable.append(key)
            if not passed:
                reasons.append(key + "_regression")
            vector = isinstance(a[key], list)
            comparisons[key] = dict(baseline_a=a[key], baseline_b=b[key], candidate=c[key],
                                    delta=deltas if vector else deltas[0],
                                    relative_delta=ratios if vector else ratios[0],
                                    direction=direction, passed=passed, controls_stable=stable,
                                    absolute_margin=absolute, relative_margin=relative)
        if unstable:
            reasons.insert(0, "unstable_baseline")
        return dict(c, speedup=c[self.rate] / mean(a[self.rate], b[self.rate]),
                    unstable_fields=unstable, metric_comparisons=comparisons), reasons


class SFT(Evaluation):
    name = "sft_lora"
    driver = "sft_lora_driver"
    pipeline_file = "sft_lora_pipeline.py"
    default_targets = ("peft/tuners/lora/layer.py",)
    rate = "supervised_tokens_per_s"
    unit = "supervised tokens/s"
    close = {"grad_norm": 0.05}
    execution = dict(global_batch=SFT_BATCH, supervision="active assistant labels per optimizer update",
                     split="disjoint encoded sequences", padding="masked only")

    def units(self, row):
        return row["supervised_tokens"]

    vectors = ("loss", "grad_norm")
    relative = (*vectors, "held_out_nll")
    exact = ("input_tokens", "supervised_tokens")

    def expected(self, stage):
        n = sft_size(stage)
        return {
            "conversations": n,
            "steps": n // SFT_BATCH,
            "held_out": n // 4,
            "reload_ok": True,
            "verified_updates": n // SFT_BATCH,
            "verified_sequences": n,
        }

    def metrics(self, spec, row):
        super().metrics(spec, row)
        if (
            any(len(row[k]) != row["steps"] for k in ("loss", "grad_norm"))
            or not 0 < row["supervised_tokens"] <= row["input_tokens"]
            or row["reload_ok"] is not True
        ):
            raise ValueError("invalid training receipt")
        return row


class Food(Evaluation):
    name = "resnet_food101"
    driver = "resnet_food101_driver"
    pipeline_file = "resnet_food101_pipeline.py"
    default_targets = ("torchvision/models/resnet.py",)
    rate = "images_per_s"
    unit = "images/s"
    score_margin = 0.015
    execution = dict(timing="training through validation", global_batch=FOOD_BATCH,
                     tail="keep partial final batch", order="frozen")

    def units(self, row):
        return sum(row["batches"])

    relative = ("loss", "train_loss")
    absolute = ("top1",)

    def expected(self, stage):
        full, tail = divmod(images_per_class(stage) * FOOD_CLASSES, FOOD_BATCH)
        return {"batches": [FOOD_BATCH] * full + ([tail] if tail else []),
                "validation": FOOD_CLASSES * FOOD_HELD_PER_CLASS}

    def coverage(self, spec):
        counts = self.expected(spec.stage)
        return dict(images=sum(counts["batches"]), updates=len(counts["batches"]),
                    validation=counts["validation"])


class Retrieval(Evaluation):
    name = "embed_retrieval"
    driver = "embed_retrieval_driver"
    pipeline_file = "embed_retrieval_pipeline.py"
    default_targets = ("transformers/models/qwen3/modeling_qwen3.py",)
    elapsed = "index_s"
    rate = "docs_per_s"
    unit = "docs/s"
    execution = dict(timing="corpus encoding only", queries="serial, assessed by latency",
                     order="preserve document ID and query order")

    def units(self, row):
        return sum(row[f"{corpus}_docs"] for corpus in RETRIEVAL_CORPORA)

    absolute = tuple(
        name + "_" + metric for name in RETRIEVAL_CORPORA for metric in ("ndcg_at_10", "recall_at_100")
    )
    latency = ("query_p95_ms",)

    def expected(self, stage):
        n, q = retrieval_size(stage)
        return {f"{name}_{key}": value for name in RETRIEVAL_CORPORA for key, value in (("docs", n), ("queries", q))}

    def metrics(self, spec, row):
        for name in RETRIEVAL_CORPORA:
            row.update({name + "_" + k: v for k, v in row[name].items()})
        return super().metrics(spec, row)


@dataclass(frozen=True)
class ServingWorkload(Workload):
    max_tokens: int = SERVING_EXECUTION["max_tokens"]
    min_mean_output_tokens: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if type(self.max_tokens) is not int or self.max_tokens < 2:
            raise ValueError("TPOT requires output space for at least two tokens")
        if self.min_mean_output_tokens is not None and not 1 <= self.min_mean_output_tokens <= self.max_tokens:
            raise ValueError("mean output length must fit the generation budget")


class _ServingReceipt(dict):
    """Carry the controller's arm directory out of band, never from worker JSON."""

    def __init__(self, metrics, work_dir):
        if not isinstance(metrics, dict):
            raise ValueError("invalid metrics receipt")
        super().__init__(metrics)
        self.arm_dir = Path(work_dir).resolve()


def _sidecar(arm, name):
    if isinstance(arm, _ServingReceipt):
        return read_diagnostic(arm.arm_dir / name)
    return {}


def first_output_mismatch(expected, actual):
    """Find the earliest request in submission order, not completion order."""
    for key in sorted(expected.keys() & actual.keys(), key=int):
        left, right = expected[key], actual[key]
        if left["digest"] == right["digest"]:
            continue
        lengths = left["length"], right["length"]
        if not all(type(n) is int and n >= 0 for n in lengths):
            continue
        a, b = left.get("prefix", []), right.get("prefix", [])
        pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        # Equal truncated prefixes cannot locate a later token difference.
        if pos is None and lengths[0] != lengths[1] and min(len(a), len(b)) >= min(lengths):
            pos = min(lengths)
        return dict(first_mismatch_request_id=key, first_mismatch_token_pos=pos,
                    expected_len=lengths[0], actual_len=lengths[1])
    return None


def _mismatch_diagnostic(arms, limits):
    outputs = {name: _sidecar(arm, "output_digests.json") for name, arm in arms.items()}
    for limit in limits:
        # Break ties in favor of control disagreement on unstable baselines.
        mismatches = []
        for ref, other in (("b1", "b2"), ("b1", "c"), ("b2", "c")):
            key = f"{limit}_exact"
            if arms[ref][key] == arms[other][key]:
                continue
            try:
                info = first_output_mismatch(outputs[ref][str(limit)], outputs[other][str(limit)])
            except (AttributeError, KeyError, ValueError, TypeError):
                continue  # Optional sidecars may be absent or malformed.
            if info:
                mismatches.append(dict(info, concurrency=limit, expected_arm=ref, actual_arm=other))
        if mismatches:
            return min(mismatches, key=lambda row: int(row["first_mismatch_request_id"]))
    return None


class Serving(Evaluation):
    name = "vllm_serve"
    driver = "vllm_serve_driver"
    pipeline_file = "vllm_serve_pipeline.py"
    default_targets = ("vllm/model_executor/models/qwen3.py",)
    rate = "output_tokens_per_s"
    unit = "tokens/s"
    execution = SERVING_EXECUTION
    spec_type = ServingWorkload

    def run_arm(self, spec, work_dir, overlay, *, bwrap=False):
        metrics = super().run_arm(spec, work_dir, overlay, bwrap=bwrap)
        return _ServingReceipt(metrics, work_dir)

    def compare(self, spec, a, c, b):
        verdict, reasons = super().compare(spec, a, c, b)
        failed = [n for n in self.execution["concurrency"]
                  if not verdict["metric_comparisons"][f"{n}_exact"]["passed"]]
        arms = dict(b1=a, c=c, b2=b)
        if failed and (info := _mismatch_diagnostic(arms, failed)):
            verdict["diagnostic"] = info
            for arm in arms.values():
                if trace := _sidecar(arm, "stage_trace.json"):
                    write_stage_trace(arm.arm_dir, dict(trace, diagnostic=info))
        return verdict, reasons

    def snapshot_inputs(self, spec):
        from ..vllm_schema import vllm_schema
        return dict(super().snapshot_inputs(spec), vllm_schema=vllm_schema(spec.python_bin, spec.source_root))

    def extra_args(self, spec):
        return ["--max-tokens", str(getattr(spec, "max_tokens", self.execution["max_tokens"]))]

    def assessment_contract(self, spec):
        contract = super().assessment_contract(spec)
        contract["execution"] = dict(self.execution,
            max_tokens=getattr(spec, "max_tokens", self.execution["max_tokens"]),
            min_mean_output_tokens=getattr(spec, "min_mean_output_tokens", None),
            eos="natural, report measured lengths separately for each concurrency")
        return contract

    def units(self, row):
        return row["output_tokens"]

    exact = tuple(f"{limit}_exact" for limit in SERVING_EXECUTION["concurrency"]) + ("output_tokens",)
    latency = tuple(f"{limit}_{metric}_p95_ms" for limit in SERVING_EXECUTION["concurrency"]
                    for metric in ("ttft", "tpot"))

    def expected(self, stage):
        n = serving_size(stage)
        return {"requests": n, "prefix_caching": self.execution["prefix_caching"],
                **{f"{limit}_completed": n for limit in self.execution["concurrency"]}}

    def metrics(self, spec, row):
        total = elapsed = 0
        max_tokens = getattr(spec, "max_tokens", self.execution["max_tokens"])
        minimum = getattr(spec, "min_mean_output_tokens", None)
        for limit in self.execution["concurrency"]:
            result = row[str(limit)]
            row.update({f"{limit}_{k}": v for k, v in result.items()})
            if not result["exact"]:
                raise ValueError("missing responses")
            if result["tpot_samples"] == 0:
                raise ValueError("no multi-token generations for required TPOT measurement")
            if (row["max_tokens"] != max_tokens
                    or not 0 < result["tpot_samples"] <= result["completed"]
                    or result["single_token_requests"] + result["tpot_samples"] != result["completed"]
                    or not result["completed"] + result["tpot_samples"] <= result["output_tokens"]
                    <= result["completed"] * max_tokens):
                raise ValueError("inconsistent generated work")
            if minimum is not None and result["output_tokens"] < minimum * result["completed"]:
                raise ValueError("insufficient generated tokens for requested workload")
            total += result["output_tokens"]
            elapsed += number(result["elapsed_s"], True)
        if row["output_tokens"] != total or not math.isclose(row["elapsed_s"], elapsed):
            raise ValueError("replay totals mismatch")
        return super().metrics(spec, row)
