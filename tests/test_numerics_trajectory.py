"""CPU regressions for the review examples and trajectory evidence."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from numerics_examples import generate, metadata, spec

from agent_framework.numerics import (
    paired_noninferiority_ci95, paired_ttest, t_cdf, t_ppf, tost,
    traj_compare, traj_freeze, traj_loo,
)


class StatisticsTest(unittest.TestCase):
    def test_constant_bias_has_finite_json(self):
        for bias in (0, 0.1, 2.5, -2.5):
            with self.subTest(bias=bias):
                result = paired_ttest([bias] * 3)
                json.dumps(result, allow_nan=False)
                self.assertIsNone(result["t"])
                self.assertEqual(result["t_reason"], "zero_variance")
                self.assertEqual(result["p_value"], int(bias == 0))

    def test_paired_boundaries(self):
        self.assertAlmostEqual(t_cdf(1, 1), 0.75)
        self.assertAlmostEqual(t_ppf(0.75, 1), 1)
        self.assertTrue(paired_noninferiority_ci95([-1, -1], 1)["passed"])
        self.assertFalse(paired_noninferiority_ci95([2, 2], 1, False)["passed"])
        self.assertEqual(tost([1, 1], 1)["verdict"], "different")
        self.assertEqual(tost([1, 1], 1, higher_is_better=True)["verdict"], "suspicious")
        self.assertEqual(tost([0, 0], 1)["verdict"], "equivalent")
        self.assertEqual(tost([4, -4, 0], 2)["verdict"], "inconclusive")

    def test_reject_bad_numbers(self):
        for bad in (math.nan, math.inf, -math.inf, "0", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                paired_ttest([bad, 1])


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ref = self.arm("ref")
        self.variant = self.arm("variant")
        self.control = self.arm("control", (11, 12, 13))
        self.spec = {"endpoints": ["step_0_loss"]}
        self.frozen = self.root / "frozen.json"

    def arm(self, name, values=(1, 2, 3), steps=(0,), case="a"):
        path = self.root / name
        path.mkdir(exist_ok=True)
        for seed, value in enumerate(values, 1):
            doc = {"schema": "numerics-trajectory@1", "case_id": case, "seed": seed,
                   "steps": [{"step": i, "loss": value} for i in steps]}
            (path / f"{case}{seed}.json").write_text(json.dumps(doc))
        return path

    def test_empty_arms_are_invalid(self):
        for variants, controls in (([], []), ([], [self.control]), ([self.variant], [])):
            with self.subTest(arms=(variants, controls)), self.assertRaises(ValueError):
                traj_loo(self.ref, variants, controls, self.spec)

    def test_corrupt_controls_are_invalid(self):
        for bad in ("NaN", math.nan, math.inf, -math.inf, True, "12"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                traj_loo(self.ref, [self.variant], [self.arm("bad", [bad] * 3)], self.spec)

    def test_empty_frozen(self):
        frozen = traj_freeze(self.ref, self.spec, self.frozen)
        self.frozen.write_text(json.dumps({**frozen, "endpoints": {}}))
        with self.assertRaises(ValueError):
            traj_compare(self.variant, self.frozen, final=True)

    def test_wrong_or_duplicate_step(self):
        traj_freeze(self.ref, self.spec, self.frozen)
        for steps in ((9,), (0, 0), (1, 0)):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                traj_compare(self.arm("wrong", steps=steps), self.frozen)

    def test_final_does_not_resolve_uncertainty(self):
        traj_freeze(self.ref, self.spec, self.frozen)
        for final in (False, True):
            result = traj_compare(self.arm("unknown", [5, -2, 3]), self.frozen, final=final)
            self.assertEqual(result["verdict"], "inconclusive")

    def test_offset_preserves_distinct_tost_diagnostics(self):
        for k, expected in ((2, "different"), (3, "equivalent")):
            traj_freeze(self.ref, self.spec, self.frozen, k=k)
            result = traj_compare(self.arm("offset", [3.5, 4.5, 5.5]), self.frozen)
            self.assertEqual(result["endpoints"]["step_0_loss"]["tost_verdict"], expected)
            json.dumps(result, allow_nan=False)


class RegisteredTrajectoryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        generate(self.root)
        self.frozen = self.root / "frozen.json"
        self.spec = spec()

    def change(self, name, file_id, **fields):
        path = self.root / name / f"{file_id}.json"
        doc = json.loads(path.read_text())
        doc.update(fields)
        path.write_text(json.dumps(doc))

    def freeze(self):
        return traj_freeze(self.root / "ref", self.spec, self.frozen, repeat_dir=self.root / "repeat")

    def loo(self):
        return traj_loo(self.root / "ref", [self.root / "v1"], [self.root / "control"],
                        self.spec, repeat_dir=self.root / "repeat")

    def test_three_sigma_is_inclusive_and_separate_from_tost(self):
        self.freeze()
        for seed in (1, 2, 3):
            self.change("good", seed, steps=[{"step": 0, "loss": seed + 3}])
        result = traj_compare(self.root / "good", self.frozen)
        self.assertEqual(result["verdict"], "equivalent")
        self.assertEqual(result["endpoints"]["step_0_loss"]["tost_verdict"], "different")
        self.change("good", 3, steps=[{"step": 0, "loss": math.nextafter(6.0, 7.0)}])
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["verdict"], "different")

    def test_zero_sigma_does_not_inherit_tost_floor(self):
        for name in ("ref", "repeat", "good"):
            for seed in (1, 2, 3):
                self.change(name, seed, steps=[{"step": 0, "loss": 1.0}])
        frozen = self.freeze()
        self.assertEqual(frozen["endpoints"]["step_0_loss"]["gate"], 0)
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["verdict"], "equivalent")
        self.change("good", 1, steps=[{"step": 0, "loss": 1.0 + 1e-13}])
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["verdict"], "different")

    def test_registered_six_seed_delta(self):
        self.spec.update(rule="paired_delta", seeds=[1, 2, 3, 4, 5, 6],
                         initial_seeds=[1, 2, 3], deltas={"step_0_loss": 0.25})
        with self.assertRaises(ValueError):
            self.freeze()
        for name in ("ref", "repeat", "good"):
            for seed in (4, 5, 6):
                doc = json.loads((self.root / name / "1.json").read_text())
                doc["seed"] = seed
                doc["steps"][0]["loss"] += seed - 1
                (self.root / name / f"{seed}.json").write_text(json.dumps(doc))
        self.freeze()
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["verdict"], "equivalent")
        self.change("good", 6, steps=[{"step": 0, "loss": 6.251}])
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["verdict"], "different")
        self.spec["initial_seeds"] = [1, 2, 7]
        with self.assertRaises(ValueError):
            self.freeze()

    def test_control_must_change_registered_target(self):
        self.spec["endpoints"].append("other")
        self.spec["target"] = "other"
        for name in ("ref", "repeat", "v1", "control"):
            for seed in (1, 2, 3):
                self.change(name, seed, endpoints={"other": seed})
        self.assertEqual(self.loo()["status"], "INCORRECT")
        self.spec["target"] = "step_0_loss"
        self.assertEqual(self.loo()["status"], "PASS")
        self.change("control", 3, endpoints={"wrong": 3})
        with self.assertRaises(ValueError):
            self.loo()

    def test_multi_case_coverage(self):
        self.spec.update(cases=["a", "b"], target="a:step_0_loss")
        for name in ("ref", "repeat", "v1", "control"):
            for seed in (1, 2, 3):
                doc = json.loads((self.root / name / f"{seed}.json").read_text())
                doc["case_id"] = "b"
                (self.root / name / f"b{seed}.json").write_text(json.dumps(doc))
        self.assertEqual(self.loo()["status"], "PASS")
        (self.root / "control" / "b1.json").unlink()
        with self.assertRaises(ValueError):
            self.loo()

    def test_every_subset_and_held_seed_are_checked(self):
        self.change("v1", 3, steps=[{"step": 0, "loss": 103}])
        result = self.loo()
        self.assertEqual(result["status"], "INCORRECT")
        self.assertEqual([row["passed"] for row in result["folds"]], [False, False, True])
        self.change("v1", 3, run_id="control")
        with self.assertRaises(ValueError):
            self.loo()

    def test_reference_replay_drift_and_reuse(self):
        self.change("repeat", 2, steps=[{"step": 0, "loss": 5}])
        self.assertEqual(self.freeze()["status"], "INCORRECT")
        self.assertFalse(self.frozen.exists())
        self.assertEqual(self.loo()["status"], "INCORRECT")
        self.change("repeat", 2, run_id="ref")
        with self.assertRaises(ValueError):
            self.freeze()

    def test_invalid_layout_and_identity(self):
        self.freeze()
        for fields in ({"seed": True}, {"seed": 2}, {"case_id": "unknown"}, {"metadata": {}},
                       {"steps": [{"step": 0, "loss": 1}, {"loss": 1}]},
                       {"steps": [{"step": False, "loss": 1}]}, {"run_id": "ref"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.change("good", 1, **fields)
                traj_compare(self.root / "good", self.frozen)
            generate(self.root)

    def test_replayed_traces_and_exact_metadata(self):
        self.freeze()
        meta = metadata(1)
        meta["rng"] = "unpaired"
        self.change("good", 1, metadata=meta)
        self.assertEqual(traj_compare(self.root / "good", self.frozen)["reason"], "exact_metadata_mismatch")
        self.change("control", 1, metadata=meta)
        with self.assertRaises(ValueError):
            self.loo()

    def test_missing_registration_and_tampering(self):
        with self.assertRaises(ValueError):
            traj_freeze(self.root / "ref", self.spec)
        for key, value in [("endpoints", []), ("endpoints", ["final_loss", "final_loss"]),
                           ("seeds", [1, 1, 3]), ("cases", ["a", "absent"])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                traj_freeze(self.root / "ref", {**self.spec, key: value}, repeat_dir=self.root / "repeat")
        for field in ("seeds", "sigma", "config", "gate", "ref_by_seed", "case_id"):
            frozen = self.freeze()
            frozen["endpoints"]["step_0_loss"][field] = 10
            self.frozen.write_text(json.dumps(frozen))
            with self.subTest(field=field), self.assertRaises(ValueError):
                traj_compare(self.root / "good", self.frozen)
