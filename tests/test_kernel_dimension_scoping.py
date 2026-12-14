"""Disjoint measurement gaps must not replace any other axis's valid roles."""

from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import test_kernel_dimension_binding as fixture
from test_kernel_dimension_metrics import make_window
from test_kernel_loop_verifier import DEVICE, put

from agent_framework.pilots.kernel_loop import dimension_queue as queue
from agent_framework.pilots.kernel_loop import retest
from agent_framework.pilots.kernel_loop import verifier as v


class MixedSupplements(TestCase):
    def setUp(self):
        f = self.f = fixture.DimensionBinding()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.folder = f.root.parent / "review"
        self.folder.mkdir()
        self.args = self.folder, f.root, fixture.LABEL, fixture.TASKS, DEVICE
        checkout = f.root / ("checkout-" + fixture.LABEL) / fixture.FILE
        checkout.parent.mkdir(parents=True)
        checkout.write_bytes((f.build / "edited.py").read_bytes())
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(retest, "_site"))
        self.b2_task = "UDL" + fixture.LABEL.upper()

    def prepare(self, *, original_slow=False, supplement_slow=False):
        f = self.f
        if original_slow:
            # The original candidate has a TTFT regression and the original
            # rollback has baseline noise. Neither quantity needs a retest.
            with patch.object(
                fixture, "make_window", side_effect=lambda t, _: make_window(t, 9500, ttft=200)
            ):
                f.trial(1, "c", fixture.TASKS[1])
            with patch.object(
                fixture, "make_window", side_effect=lambda t, _: make_window(t, 10500)
            ):
                f.trial(2, "b2", fixture.TASKS[2])
        candidate, rollback = f.c / "measure0.json", f.b2 / "measure0.json"
        one, two = v._load(candidate), v._load(rollback)
        del one["metrics"]["output_tok_s"]
        del two["raw"]["requests"][0]["events"]
        put(candidate, one)
        put(rollback, two)
        self.original = f.assess()
        self.requested = queue.enqueue(self.folder, self.original)
        self.assertEqual(self.requested, {"c": ["throughput"], "b2": ["latency"]})
        calls = []

        def fake_trial(root, task, *checkout):
            calls.append(task)
            role = "c" if task == fixture.REPLAY else "b2"
            self.assertEqual(bool(checkout), role == "c")

            def generate(start, duration):
                if not supplement_slow:
                    return make_window(start, duration)
                # Alter only quantities not requested from this role.
                if role == "c":
                    return make_window(start, duration, ttft=200)
                return make_window(start, 9500)

            with patch.object(fixture, "make_window", side_effect=generate):
                f.trial(3 if role == "c" else 4, role, task)

        merged = retest.consume(*self.args, "F1", run=fake_trial)
        self.assertEqual(calls, [fixture.REPLAY, self.b2_task])
        self.assertEqual(merged, retest.replay(*self.args))
        self.assertFalse(merged["formal"] or merged["acceptance_eligible"])
        self.extra = v._load(self.folder / "supplemental.json")
        return merged

    def test_faster_unrequested_roles_cannot_turn_original_regressions_into_passes(self):
        merged = self.prepare(original_slow=True)
        self.assertFalse(merged["ready_for_judge"])
        for name in ("throughput", "latency"):
            self.assertEqual(merged["dimensions"][name]["status"], "REJECT")
        self.assertIn("insufficient_speedup", merged["dimensions"]["throughput"]["reasons"])
        self.assertIn("ttft_budget_exceeded", merged["dimensions"]["latency"]["reasons"])

    def test_unrequested_changes_cannot_erase_valid_original_controls(self):
        merged = self.prepare(supplement_slow=True)
        self.assertTrue(merged["ready_for_judge"])
        self.assertEqual(
            merged["dimensions"]["correctness"], self.original["dimensions"]["correctness"]
        )
        self.assertEqual(merged["dimensions"]["throughput"]["metrics"]["baseline_tps"], 153.6)
        self.assertEqual(merged["dimensions"]["latency"]["metrics"]["ttft"]["candidate_ms"], 20)
        original, extra = self.original["task_sha256"], self.extra["task_sha256"]
        self.assertNotEqual(original["c"], extra["c"])
        self.assertNotEqual(original["b2"], extra["b2"])
        bindings = merged["supplemental_dimension_task_sha256"]
        self.assertEqual(bindings["throughput"], {**original, "c": extra["c"]})
        self.assertEqual(bindings["latency"], {**original, "b2": extra["b2"]})

    def test_rehashing_a_wrong_role_binding_is_rejected(self):
        self.prepare()
        extra = self.extra
        extra["dimension_task_sha256"]["throughput"]["b2"] = extra["task_sha256"]["b2"]
        extra["evidence_sha256"] = v._digest(
            [
                extra[k]
                for k in ("binding_sha256", "task_sha256", "dimensions", "dimension_task_sha256")
            ]
        )
        with self.assertRaises(ValueError):
            queue.merge(self.original, extra, self.requested)
        put(self.folder / "supplemental.json", extra)
        with self.assertRaises(ValueError):
            retest.replay(*self.args)

    def test_legacy_receipt_requires_identical_recomputed_scores(self):
        self.prepare()
        legacy = self.extra
        del legacy["dimension_task_sha256"]

        def reseal():
            legacy["evidence_sha256"] = v._digest(
                [legacy[k] for k in ("binding_sha256", "task_sha256", "dimensions")]
            )
            put(self.folder / "supplemental.json", legacy)
            merged = queue.merge(self.original, legacy, self.requested)
            put(self.folder / "dimensions-final.json", merged)
            return merged

        old = reseal()
        self.assertNotIn("supplemental_dimension_task_sha256", old)
        self.assertEqual(old, retest.replay(*self.args))
        legacy["dimensions"]["throughput"]["metrics"]["threshold"] = 1.5
        reseal()
        with self.assertRaises(ValueError):
            retest.replay(*self.args)
        legacy["dimensions"]["throughput"]["metrics"]["runs"]["b2"]["tps"] = 1.0
        with self.assertRaises(ValueError):
            queue.merge(self.original, legacy, self.requested)
