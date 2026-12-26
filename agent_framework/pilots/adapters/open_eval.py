"""Fixed two-stage work counts and control/candidate parity checks."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from agent_framework.env_snapshot import read_diagnostic

from .base import DriverAdapter, Workload, mean, number
from ..worker_launch import discover_companions
from ..eval_drivers.profiler import write_stage_trace
from ..eval_drivers.workloads import (
    FOOD_BATCH, FOOD_CLASSES, FOOD_HELD_PER_CLASS, RETRIEVAL_CORPORA, SERVING_EXECUTION,
    SERVING_OUTPUT_TOKENS_REL_TOL, SERVING_TF_MAX_MEAN_ABS_DIFF, SERVING_TF_MAX_MEAN_KL,
    SERVING_TF_MAX_P99_ABS_DIFF, SERVING_TF_MIN_BIDIR_TOPK, SERVING_TF_NUM_SEQS, SERVING_TF_TOPK,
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
    max_ttft_p95_ratio: float = 1.08

    def __post_init__(self):
        super().__post_init__()
        if type(self.max_tokens) is not int or self.max_tokens < 2:
            raise ValueError("TPOT requires output space for at least two tokens")
        if self.min_mean_output_tokens is not None and not 1 <= self.min_mean_output_tokens <= self.max_tokens:
            raise ValueError("mean output length must fit the generation budget")
        if (type(self.max_ttft_p95_ratio) not in (int, float)
                or not math.isfinite(self.max_ttft_p95_ratio)
                or self.max_ttft_p95_ratio < 1.0):
            raise ValueError("max_ttft_p95_ratio must be finite and >= 1.0")
        if self.screen_min_speedup is None and self.min_speedup > 1.005:
            aligned = round(min(self.min_speedup, 1.0 + max(0.005, (self.min_speedup - 1.0) * 0.6)), 6)
            object.__setattr__(self, "screen_min_speedup", aligned)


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


def _read_tf_sidecar(arm, name="teacher_forcing_logprobs.json", max_bytes=16 * 1024 * 1024):
    """Read teacher-forcing logprobs sidecar safely without following links or unbounded reads."""
    if not isinstance(arm, _ServingReceipt):
        return {}
    path = arm.arm_dir / name
    try:
        if path.resolve() == path and path.is_file() and path.stat().st_nlink == 1:
            with path.open("rb") as stream:
                data = stream.read(max_bytes + 1)
            if len(data) <= max_bytes:
                result = json.loads(data)
                if isinstance(result, dict):
                    return result
    except (OSError, ValueError, RecursionError, RuntimeError):
        pass
    return {}


def _logsumexp(values):
    hi = max(values)
    return hi + math.log(sum(math.exp(v - hi) for v in values))


def _tf_percentile(values, p=99):
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * p / 100) - 1))
    return ordered[idx]


def compare_teacher_forcing(
    ref_tf,
    other_tf,
    *,
    max_mean_kl=SERVING_TF_MAX_MEAN_KL,
    max_mean_abs_diff=SERVING_TF_MAX_MEAN_ABS_DIFF,
    max_p99_abs_diff=SERVING_TF_MAX_P99_ABS_DIFF,
    min_bidir_topk=SERVING_TF_MIN_BIDIR_TOPK,
):
    """Compare two teacher-forcing prompt_logprobs receipts on identical prefixes."""
    if not isinstance(ref_tf, dict) or not isinstance(other_tf, dict):
        raise ValueError("teacher_forcing payload must be a dict")
    if ref_tf.get("version") != 1 or other_tf.get("version") != 1:
        raise ValueError("unsupported teacher_forcing version")
    ref_digest = ref_tf.get("reference_digest")
    oth_digest = other_tf.get("reference_digest")
    if not ref_digest or ref_digest != oth_digest:
        raise ValueError("teacher_forcing reference_digest mismatch")
    ref_seqs = ref_tf.get("sequences") or []
    oth_seqs = other_tf.get("sequences") or []
    if not ref_seqs or len(ref_seqs) != len(oth_seqs):
        raise ValueError("teacher_forcing sequence count mismatch")

    abs_diffs = []
    kls = []
    bidir_hits = 0
    total_tokens = 0
    worst_token = None
    worst_key = (-1.0, -1.0)

    for rseq, oseq in zip(ref_seqs, oth_seqs, strict=True):
        if rseq.get("request_id") != oseq.get("request_id"):
            raise ValueError("teacher_forcing request_id order mismatch")
        rtoks = rseq.get("tokens") or []
        otoks = oseq.get("tokens") or []
        if not rtoks or len(rtoks) != len(otoks):
            raise ValueError(f"teacher_forcing token count mismatch for {rseq.get('request_id')}")
        for rtok, otok in zip(rtoks, otoks, strict=True):
            if rtok[0] != otok[0] or rtok[1] != otok[1]:
                raise ValueError(f"teacher_forcing token alignment mismatch for {rseq.get('request_id')}")
            pos, token_id = rtok[0], rtok[1]
            r_lp, o_lp = float(rtok[2]), float(otok[2])
            if not (math.isfinite(r_lp) and math.isfinite(o_lp)):
                raise ValueError("non-finite target logprob")
            r_ids, r_lps = rtok[3], [float(v) for v in rtok[4]]
            o_ids, o_lps = otok[3], [float(v) for v in otok[4]]
            if (not r_ids or not o_ids or len(r_ids) != len(r_lps) or len(o_ids) != len(o_lps)
                    or not all(math.isfinite(v) for v in (*r_lps, *o_lps))):
                raise ValueError("invalid top-k logprobs")

            abs_diff = abs(r_lp - o_lp)
            abs_diffs.append(abs_diff)

            z_p = _logsumexp(r_lps)
            z_q = _logsumexp(o_lps)
            o_map = dict(zip(o_ids, o_lps))
            o_floor = min(o_lps)
            kl_tok = 0.0
            for tid, lp_r in zip(r_ids, r_lps):
                log_p = lp_r - z_p
                log_q = o_map.get(tid, o_floor) - z_q
                kl_tok += math.exp(log_p) * (log_p - log_q)
            kl_tok = max(0.0, kl_tok)
            kls.append(kl_tok)

            if r_ids[0] in o_map and o_ids[0] in r_ids:
                bidir_hits += 1
            total_tokens += 1
            score_key = (kl_tok, abs_diff)
            if score_key > worst_key:
                worst_key = score_key
                worst_token = {
                    "request_id": rseq["request_id"],
                    "pos": pos,
                    "token_id": token_id,
                    "ref_logprob": r_lp,
                    "other_logprob": o_lp,
                    "abs_diff": round(abs_diff, 6),
                    "kl": round(kl_tok, 6),
                }

    if total_tokens == 0:
        raise ValueError("empty teacher_forcing comparison")
    mean_kl = sum(kls) / total_tokens
    mean_abs_diff = sum(abs_diffs) / total_tokens
    p99_abs_diff = _tf_percentile(abs_diffs, 99)
    bidir_topk = bidir_hits / total_tokens
    passed = (
        mean_kl <= max_mean_kl
        and mean_abs_diff <= max_mean_abs_diff
        and p99_abs_diff <= max_p99_abs_diff
        and bidir_topk >= min_bidir_topk
    )
    return {
        "reference_digest": ref_digest,
        "num_sequences": len(ref_seqs),
        "num_tokens": total_tokens,
        "mean_kl": round(mean_kl, 6),
        "mean_abs_diff": round(mean_abs_diff, 6),
        "p99_abs_diff": round(p99_abs_diff, 6),
        "bidir_topk": round(bidir_topk, 6),
        "worst_token": worst_token,
        "thresholds": {
            "max_mean_kl": max_mean_kl,
            "max_mean_abs_diff": max_mean_abs_diff,
            "max_p99_abs_diff": max_p99_abs_diff,
            "min_bidir_topk": min_bidir_topk,
        },
        "passed": passed,
    }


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
            if key not in arms[ref] or key not in arms[other] or arms[ref][key] == arms[other][key]:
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
        extra_readonly, extra_cli = (), ()
        arm_dir = Path(work_dir).resolve()
        if arm_dir.name in ("c", "b2"):
            ref_file = arm_dir.parent / "b1" / "reference_sequences.json"
            if ref_file.is_file() and not ref_file.is_symlink() and ref_file.resolve() == ref_file:
                extra_readonly = (ref_file,)
                extra_cli = ("--reference-outputs", str(ref_file))
        metrics = super().run_arm(
            spec, work_dir, overlay, bwrap=bwrap,
            extra_readonly=extra_readonly, extra_cli=extra_cli,
        )
        return _ServingReceipt(metrics, work_dir)

    def _record_diagnostic(self, arms, info, verdict):
        verdict["diagnostic"] = info
        for arm in arms.values():
            if trace := _sidecar(arm, "stage_trace.json"):
                write_stage_trace(arm.arm_dir, dict(trace, diagnostic=info))

    def compare(self, spec, a, c, b):
        verdict, reasons = super().compare(spec, a, c, b)
        arms = dict(b1=a, c=c, b2=b)
        unstable = verdict.setdefault("unstable_fields", [])

        # Teacher-forcing prompt_logprobs parity check (active whenever any arm produces it).
        tf_data = {name: _read_tf_sidecar(arm) for name, arm in arms.items()}
        tf_expected = any(arm.get("tf_reference_digest") for arm in arms.values()) or bool(tf_data["b1"])
        if tf_expected:
            missing = [name for name in ("b1", "c", "b2") if not tf_data[name]]
            if missing:
                if "b1" in missing or "b2" in missing:
                    if "teacher_forcing" not in unstable:
                        unstable.append("teacher_forcing")
                    if "unstable_baseline" not in reasons:
                        reasons.insert(0, "unstable_baseline")
                else:
                    reasons.append("teacher_forcing_missing")
                self._record_diagnostic(arms, dict(kind="teacher_forcing_missing", missing_arms=missing), verdict)
            else:
                digests = {
                    name: arm.get("tf_reference_digest") or tf_data[name].get("reference_digest")
                    for name, arm in arms.items()
                }
                sidecar_digests = {name: tf_data[name].get("reference_digest") for name in ("b1", "c", "b2")}
                if (len(set(digests.values())) != 1
                        or any(digests[n] != sidecar_digests[n] for n in ("b1", "c", "b2"))):
                    if digests["b1"] != digests["b2"] or sidecar_digests["b1"] != sidecar_digests["b2"]:
                        if "teacher_forcing" not in unstable:
                            unstable.append("teacher_forcing")
                        if "unstable_baseline" not in reasons:
                            reasons.insert(0, "unstable_baseline")
                    else:
                        reasons.append("teacher_forcing_digest_mismatch")
                    self._record_diagnostic(
                        arms,
                        dict(kind="teacher_forcing_digest_mismatch", digests=digests, sidecar_digests=sidecar_digests),
                        verdict,
                    )
                else:
                    try:
                        ctrl_cmp = compare_teacher_forcing(tf_data["b1"], tf_data["b2"])
                        cand_cmp = compare_teacher_forcing(tf_data["b1"], tf_data["c"])
                    except ValueError as exc:
                        if "teacher_forcing" not in unstable:
                            unstable.append("teacher_forcing")
                        if "unstable_baseline" not in reasons:
                            reasons.insert(0, "unstable_baseline")
                        self._record_diagnostic(
                            arms, dict(kind="teacher_forcing_invalid", error=str(exc)), verdict)
                    else:
                        verdict["teacher_forcing"] = {"control": ctrl_cmp, "candidate": cand_cmp}
                        verdict["metric_comparisons"]["teacher_forcing"] = {
                            "direction": "close_to_baseline",
                            "baseline_a": 0.0,
                            "baseline_b": ctrl_cmp["mean_kl"],
                            "candidate": cand_cmp["mean_kl"],
                            "controls_stable": ctrl_cmp["passed"],
                            "passed": ctrl_cmp["passed"] and cand_cmp["passed"],
                            "control_summary": ctrl_cmp,
                            "candidate_summary": cand_cmp,
                        }
                        if not ctrl_cmp["passed"]:
                            if "teacher_forcing" not in unstable:
                                unstable.append("teacher_forcing")
                            if "unstable_baseline" not in reasons:
                                reasons.insert(0, "unstable_baseline")
                            self._record_diagnostic(
                                arms,
                                dict(kind="teacher_forcing", expected_arm="b1", actual_arm="b2", **ctrl_cmp),
                                verdict,
                            )
                        if not cand_cmp["passed"]:
                            reasons.append("teacher_forcing_logprobs_regression")
                            if "diagnostic" not in verdict:
                                self._record_diagnostic(
                                    arms,
                                    dict(kind="teacher_forcing", expected_arm="b1", actual_arm="c", **cand_cmp),
                                    verdict,
                                )

        # Optional downstream GSM8K accuracy guard when ground-truth answers are present.
        if all(arm.get("gsm8k_accuracy") is not None for arm in arms.values()):
            margin = 0.01
            b1_acc, c_acc, b2_acc = (number(arm["gsm8k_accuracy"]) for arm in (a, c, b))
            baseline = mean(b1_acc, b2_acc)
            stable = abs(b1_acc - b2_acc) <= 2 * margin
            passed = max(0.0, baseline - margin) <= c_acc <= 1.0
            verdict["metric_comparisons"]["gsm8k_accuracy"] = dict(
                baseline_a=b1_acc, baseline_b=b2_acc, candidate=c_acc,
                delta=c_acc - baseline, relative_delta=(c_acc - baseline) / baseline if baseline else None,
                direction="higher_is_better", passed=passed, controls_stable=stable,
                absolute_margin=margin, relative_margin=0.0,
            )
            if not stable:
                unstable.append("gsm8k_accuracy")
                if "unstable_baseline" not in reasons:
                    reasons.insert(0, "unstable_baseline")
            if not passed:
                reasons.append("gsm8k_accuracy_regression")

        # Keep first_output_mismatch as a fallback diagnostic when output_tokens regresses.
        token_keys = [k for k in self.relative if k in verdict["metric_comparisons"]]
        if "diagnostic" not in verdict and any(not verdict["metric_comparisons"][k]["passed"] for k in token_keys):
            if info := _mismatch_diagnostic(arms, self.execution["concurrency"]):
                self._record_diagnostic(arms, info, verdict)

        return verdict, reasons

    def _rule(self, spec, key):
        if key in self.latency and key.endswith("_ttft_p95_ms"):
            ratio = getattr(spec, "max_ttft_p95_ratio", spec.max_p95_ratio)
            return "lower_is_better", 0.0, max(spec.max_p95_ratio, ratio) - 1
        return super()._rule(spec, key)

    def quality_limits(self, spec):
        limits = super().quality_limits(spec)
        limits["max_ttft_p95_ratio"] = getattr(spec, "max_ttft_p95_ratio", spec.max_p95_ratio)
        return limits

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
        contract["verification_mode"] = "decoupled_speed_and_teacher_forcing_logprobs"
        contract["teacher_forcing"] = dict(
            num_sequences=SERVING_TF_NUM_SEQS,
            top_k=SERVING_TF_TOPK,
            max_mean_kl=SERVING_TF_MAX_MEAN_KL,
            max_mean_abs_diff=SERVING_TF_MAX_MEAN_ABS_DIFF,
            max_p99_abs_diff=SERVING_TF_MAX_P99_ABS_DIFF,
            min_bidir_topk=SERVING_TF_MIN_BIDIR_TOPK,
            output_tokens_rel_tol=SERVING_OUTPUT_TOKENS_REL_TOL,
            note="Speed is measured via unthrottled free generation (no VLLM_BATCH_INVARIANT). "
                 "Exact free-gen token equality is NOT required; small floating-point rounding "
                 "from fused kernels is accepted as long as teacher-forcing prompt_logprobs stay "
                 "within tolerance and generated token counts stay within +-3% of baseline.",
        )
        return contract

    def units(self, row):
        return row["output_tokens"]

    exact = ()
    relative = tuple(f"{limit}_output_tokens" for limit in SERVING_EXECUTION["concurrency"]) + ("output_tokens",)
    close = {k: SERVING_OUTPUT_TOKENS_REL_TOL for k in relative}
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
