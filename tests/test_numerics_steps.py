"""CPU-only single-step evidence and negative injection tests."""
from copy import deepcopy
import json
import unittest

from agent_framework.numerics import calibrate, compare, loo, record, selftest
from numerics_examples import plan, sample


class StepTest(unittest.TestCase):
    def setUp(self):
        self.args = dict(reference=sample("ref"), repeat=sample("repeat"),
                         variants=[sample("v1", 0.125), sample("v2", -0.125)],
                         controls=[sample("control", 10, 1.02)], plan=plan())

    def test_double_record_and_finite_gate(self):
        self.args["reference"] = record(self.args["reference"], sketch_dim=4)
        frozen = calibrate(**self.args)
        self.assertEqual(frozen["status"], "PASS")
        self.assertEqual(loo(**self.args)["status"], "PASS")
        self.assertEqual(compare(frozen, sample("probe"))["match"], "bitwise")
        self.assertEqual(compare(frozen, sample("probe", 0.25))["match"], "envelope")
        self.assertEqual(compare(frozen, sample("probe", 0.5))["verdict"], "inconclusive")
        json.dumps(frozen, allow_nan=False)

    def test_baseline_mismatch_is_measured(self):
        self.args["repeat"] = sample("other", 1.0)
        for fn in (calibrate, loo):
            self.assertEqual(fn(**self.args)["status"], "INCORRECT")

    def test_bad_controls_are_not_valid_negatives(self):
        for role in ("controls", "variants"):
            for invalid in ([], [sample("ref")], [sample("repeat")]):
                with self.subTest(role=role, invalid=invalid), self.assertRaises(ValueError):
                    calibrate(**{**self.args, role: invalid})
        for mutation in ("grad", "dtype", "case_id", "seed", "step", "workload", "nan", "lr"):
            args = deepcopy(self.args)
            row = args["controls"][0]["samples"][0]
            if mutation == "grad":
                del row["tensors"]["grad"]
            elif mutation == "dtype":
                row["tensors"]["grad"]["dtype"] = "bfloat16"
            elif mutation == "workload":
                row["metadata"]["workload"]["tokens"] = 1
            elif mutation == "nan":
                row["tensors"]["loss"]["values"][0] = float("nan")
            elif mutation == "lr":
                row["metadata"]["config"]["lr"] = 1.0
            else:
                row[mutation] = "b" if mutation == "case_id" else 100
            for fn in (calibrate, loo):
                with self.subTest(mutation=mutation, fn=fn), self.assertRaises(ValueError):
                    fn(**args)

    def test_weak_control_and_leaked_variant(self):
        self.args["variants"][0] = sample("outlier", 1.0)
        self.assertEqual(calibrate(**self.args)["status"], "PASS")
        self.assertEqual(loo(**self.args)["status"], "INCORRECT")
        self.args["controls"] = [sample("weak", 0, 1.02)]
        self.assertEqual(calibrate(**self.args)["status"], "INCORRECT")

    def test_exact_metadata_and_negative_injections(self):
        frozen = calibrate(**self.args)
        for field, value in [("rng", "other"), ("order", ["y", "x"]), ("math_mode", "deterministic"),
                             ("cache", "warm"), ("workload", {"tokens": 3, "per_rank_batch": 2}),
                             ("config", {"lr": 0.5}), ("input_id", "other")]:
            candidate = sample("candidate")
            candidate["samples"][0]["metadata"][field] = value
            with self.subTest(field=field):
                self.assertEqual(compare(frozen, candidate)["verdict"], "different")
        self.assertEqual(selftest(frozen)["status"], "PASS")
        frozen["plan"]["floors"]["loss"] = 1e4
        with self.assertRaises(ValueError):
            compare(frozen, sample("probe"))

    def test_no_missing_gradient_or_precision_downgrade(self):
        for field in ("grad", "reduction", "quantized", "shape"):
            raw = sample("test")
            row = raw["samples"][0]
            if field == "grad":
                del row["tensors"][field]
            elif field == "reduction":
                row["metadata"]["dtype_trace"][field] = "bfloat16"
            elif field == "quantized":
                row["metadata"][field] = True
            else:
                row["tensors"]["grad"]["shape"] = [1]
            with self.subTest(field=field), self.assertRaises(ValueError):
                record(raw)

    def test_stand_in(self):
        self.args["plan"]["stand_in"] = True
        frozen = calibrate(**self.args)
        candidate = sample("probe", 0.125)
        self.assertEqual(compare(frozen, candidate)["verdict"], "inconclusive")
        self.assertEqual(compare(frozen, candidate, stand_in=sample("stand"))["verdict"], "equivalent")
        result = compare(frozen, candidate, stand_in=sample("stand", 0.125))
        self.assertEqual(result["verdict"], "different")

    def test_backward_multiplier_and_registered_floor(self):
        self.args["plan"]["floors"]["loss"] = 0.5
        for i, variant in enumerate(self.args["variants"]):
            variant["samples"][0]["tensors"]["grad"]["values"][0] += (1 if i else -1) * 0.25
        frozen = calibrate(**self.args)
        self.assertEqual(frozen["bounds"][0]["loss"]["gate"], 0.5)
        self.assertEqual(frozen["bounds"][0]["grad"]["gate"], 0.75)
        arm = sample("candidate", 0.5)
        arm["samples"][0]["tensors"]["grad"]["values"][0] += 0.75
        self.assertEqual(compare(frozen, arm)["verdict"], "equivalent")
        arm["samples"][0]["tensors"]["grad"]["values"][0] += 0.125
        self.assertEqual(compare(frozen, arm)["reason"], "fp64_required")
        del self.args["plan"]["floors"]["grad"]
        with self.assertRaises(ValueError):
            calibrate(**self.args)

    def test_fp64_cannot_decide_without_policy(self):
        frozen = calibrate(**self.args)
        candidate = sample("probe", 0.5)
        golden = sample("gold")
        for row in golden["samples"]:
            for tensor in row["tensors"].values():
                tensor["dtype"] = "float64"
            trace = row["metadata"]["dtype_trace"]
            row["metadata"]["dtype_trace"] = dict.fromkeys(trace, "float64")
        result = compare(frozen, candidate, fp64=golden)
        self.assertEqual(result["fp64"]["max_abs_to_fp64"][0]["loss"], {"ref": 0, "cand": 0.5})
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["reason"], "fp64_policy_required")
        golden["samples"][0]["metadata"]["rng"] = "other"
        with self.assertRaises(ValueError):
            compare(frozen, candidate, fp64=golden)

    def test_independent_observations(self):
        frozen = calibrate(**self.args)
        for name in ("ref", "repeat", "control", "v1", "v2"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                compare(frozen, sample(name))
        for role in ("reference", "repeat"):
            for index in (1, 2):
                damaged = deepcopy(self.args)
                damaged[role]["samples"].pop(index)
                with self.subTest(role=role, index=index), self.assertRaises(ValueError):
                    loo(**damaged)
        with self.assertRaises(ValueError):
            loo(**{**self.args, "variants": self.args["variants"][:1]})

    def test_negative_injections_would_fail_if_checks_were_disabled(self):
        from unittest.mock import patch
        from agent_framework.numerics.steps import _measure
        frozen = calibrate(**self.args)

        def skip_injected_checks(reference, arm, *args, **kwargs):
            if reference["run_id"] == arm["run_id"]:
                return {"exact_errors": []}
            return _measure(reference, arm, *args, **kwargs)

        with patch("agent_framework.numerics.steps._measure", side_effect=skip_injected_checks):
            self.assertEqual(selftest(frozen)["status"], "INCORRECT")

    def test_signed_zero_and_tampered_record(self):
        first = sample("ref")
        first["samples"][0]["tensors"]["loss"]["values"] = [0.0]
        self.args["reference"] = record(first, sketch_dim=16)
        first["samples"][0]["tensors"]["loss"]["values"] = [-0.0]
        first["run_id"] = "repeat"
        self.args["repeat"] = record(first, sketch_dim=16)
        self.assertEqual(calibrate(**self.args)["status"], "INCORRECT")
        self.args["reference"]["fingerprints"][0]["loss"]["sha256"] = "ignored"
        with self.assertRaises(ValueError):
            calibrate(**self.args)

    def test_typed_large_vector_sha_and_sketch(self):
        import hashlib
        import struct
        raw = sample("x")
        vector = [1.0, -2.0] * 2048
        raw["samples"][0]["tensors"]["grad"] = {
            "dtype": "bfloat16", "shape": [2048, 2], "values": vector}
        result = record(raw, sketch_dim=16)["fingerprints"][0]["grad"]
        self.assertEqual(result["sha256"], hashlib.sha256(struct.pack("<HH", 0x3F80, 0xC000) * 2048).hexdigest())
        self.assertEqual(len(result["sketch"]), 16)
        vector[-1] = 1.001
        with self.assertRaises(ValueError):
            record(raw)

    def test_inference_tokens_cosine_and_zero_norm(self):
        def inference(name, logprob):
            arm = sample(name)
            arm["kind"] = "inference"
            for row in arm["samples"]:
                trace = row["metadata"]["dtype_trace"]
                del trace["optimizer"]
                trace["kv"] = "bfloat16"
                row["metadata"]["workload"] = {"requests": 1, "tokens": 2}
                row["tensors"] = {"greedy": {"dtype": "int64", "shape": [2], "values": [1, 2]},
                                  "logprob": {"dtype": "float32", "shape": [2], "values": logprob}}
            return arm

        config = plan()
        config.pop("control_lr_factor")
        config.update(target="logprob", floors={"logprob": 0})
        frozen = calibrate(inference("ref", [-1, -1]), inference("repeat", [-1, -1]),
                           [inference("variant", [-1.125, -1.125])],
                           [inference("control", [-3, -3])], config)
        self.assertEqual(compare(frozen, inference("x", [-1.25, -1.25]))["verdict"], "equivalent")
        self.assertEqual(compare(frozen, inference("x", [-1.25, -1]))["verdict"], "different")
        self.assertEqual(compare(frozen, inference("x", [0, 0]))["verdict"], "inconclusive")
        candidate = inference("x", [-1, -1])
        candidate["samples"][0]["tensors"]["greedy"]["values"] = [1, 3]
        self.assertEqual(compare(frozen, candidate)["reason"], "exact_mismatch")

    def test_rehashed_inconsistent_calibration_is_rejected(self):
        from agent_framework.numerics.validation import digest
        for change in ("bounds", "controls", "repeat"):
            frozen = calibrate(**self.args)
            if change == "bounds":
                frozen["bounds"][0]["loss"].update(envelope=10, gate=20)
            elif change == "controls":
                frozen["observations"]["controls"] = [sample("control", 0, 1.02)]
            else:
                frozen["observations"]["repeat"] = sample("repeat", 0.125)
            del frozen["sha256"]
            frozen["sha256"] = digest(frozen)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(frozen, sample("probe", 5))

    def test_observed_impact_never_accepts_a_self_report(self):
        frozen = calibrate(**self.args)
        self.assertIsNone(compare(frozen, sample("probe"))["observed_impact"]["grade"])
        arm = sample("probe", lr=0.5)
        arm["samples"][0]["metadata"]["grade"] = "N0"
        self.assertEqual(compare(frozen, arm)["observed_impact"]["grade"], "N4")
        arm["samples"][0]["metadata"]["workload"]["tokens"] = 3
        self.assertEqual(compare(frozen, arm)["observed_impact"]["grade"], "N5")

    def test_observed_precision_is_mandatory(self):
        raw = sample("ref")
        trace = raw["samples"][0]["metadata"]["dtype_trace"]
        for mode in ("tf32", "FP16", "fp8", "INT8"):
            raw["samples"][1]["metadata"]["math_mode"] = mode
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                record(raw, dtype_trace=trace)
        raw["samples"][1]["metadata"]["math_mode"] = "strict"
        del raw["samples"][1]["metadata"]["dtype_trace"]
        with self.assertRaises(ValueError):
            record(raw, dtype_trace=trace, math_mode="strict")
