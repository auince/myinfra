import unittest
from unittest.mock import patch

from agent_framework.pilots.vision_pilot import VisionWorkloadSpec, evaluate_bcb


class VisionPilotTest(unittest.TestCase):
    def setUp(self):
        self.spec = VisionWorkloadSpec("synthetic", warmup=1, repeats=4)
        self.now = 0.0
        clock = patch(
            "agent_framework.pilots.vision_pilot.pilot.time.perf_counter",
            side_effect=lambda: self.now,
        )
        clock.start()
        self.addCleanup(clock.stop)

    def model(self, ms, output):
        def infer(inputs):
            self.now += ms / 1000
            return output

        return infer

    def test_bcb_pass_for_faster_equivalent_candidate(self):
        output = [[1.0], [2.0]]
        verdict = evaluate_bcb(
            self.spec, self.model(4, output), self.model(2, output), [0, 1]
        )
        self.assertEqual(verdict.status, "PASS")
        self.assertTrue(verdict.correctness_ok)
        self.assertGreaterEqual(verdict.speedup, self.spec.min_speedup)
        self.assertAlmostEqual(verdict.candidate.fps, 1000)
        self.assertAlmostEqual(verdict.baseline.p95_ms, 4)
        self.assertEqual(len(verdict.rollback.sample_ms), self.spec.repeats)
        self.assertEqual(verdict.baseline.output_digest, verdict.candidate.output_digest)

    def test_bcb_rejects_numeric_or_detection_mismatch(self):
        for value in (1.5, float("nan"), float("inf")):
            with self.subTest(value=value):
                verdict = evaluate_bcb(
                    self.spec, self.model(4, [[1.0]]), self.model(2, [[value]]), [0]
                )
                self.assertEqual(verdict.status, "REJECT")
                self.assertFalse(verdict.correctness_ok)
                self.assertIn("numeric_mismatch", verdict.reasons)

        # Isolate the IoU gate even when coordinates satisfy numeric tolerance.
        self.spec.max_abs_err = 30
        verdict = evaluate_bcb(
            self.spec,
            self.model(4, [[0, 0, 10, 10, 0.9, 1]]),
            self.model(2, [[20, 20, 30, 30, 0.9, 1]]),
            [0],
            detection_mode=True,
        )
        self.assertEqual(verdict.status, "REJECT")
        self.assertFalse(verdict.correctness_ok)
        self.assertEqual(verdict.iou_match, 0)
        self.assertEqual(verdict.reasons, ["detection_iou_mismatch"])

    def test_bcb_marks_invalid_on_baseline_drift(self):
        calls = 0

        def baseline(inputs):
            nonlocal calls
            calls += 1
            self.now += 0.004 if calls <= self.spec.warmup + self.spec.repeats else 0.008
            return [1]

        verdict = evaluate_bcb(self.spec, baseline, self.model(2, [1]), [0])
        self.assertEqual(verdict.status, "INVALID")
        self.assertIn("baseline_drift", verdict.reasons)
        self.assertAlmostEqual(verdict.rollback.p50_ms, 2 * verdict.baseline.p50_ms)
        self.assertAlmostEqual(verdict.speedup, 3)

    def test_bcb_rejects_correct_but_insufficient_speedup(self):
        self.spec.min_speedup = 1.2
        model = self.model(4, [1])
        verdict = evaluate_bcb(self.spec, model, model, [0])
        self.assertEqual(verdict.status, "REJECT")
        self.assertTrue(verdict.correctness_ok)
        self.assertEqual(verdict.reasons, ["insufficient_speedup"])
