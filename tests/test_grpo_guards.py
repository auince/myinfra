import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from agent_framework.pilots.grpo_loop import (
    GrpoMeasurement, GrpoWorkloadSpec, bench_driver, evaluate_grpo_bcb,
)


class GrpoGuardTests(unittest.TestCase):
    def evaluate(self, **changes):
        spec = GrpoWorkloadSpec("model", "train", "trl", sys.executable)
        baseline = GrpoMeasurement(100, 10, 100, 1.0, [1.0], 4, grad_norm=2.0)
        candidate = replace(baseline, tokens_per_s=110, **changes)
        trials = iter([baseline, candidate, baseline])
        return evaluate_grpo_bcb(spec, lambda _: next(trials))

    def test_matching_gradient_and_memory(self):
        verdict = self.evaluate()
        self.assertEqual(verdict.status, "PASS")
        self.assertEqual(verdict.grad_rel_diff, 0.0)
        self.assertEqual(verdict.mem_ratio, 1.0)

    def test_gradient_mismatch(self):
        verdict = self.evaluate(grad_norm=2.2)
        self.assertEqual(verdict.status, "REJECT")
        self.assertIn("grad_mismatch", verdict.reasons)
        self.assertFalse(verdict.correctness_ok)
        self.assertAlmostEqual(verdict.grad_rel_diff, 0.1)

    def test_nonfinite_or_missing_gradient(self):
        for value in (math.nan, math.inf, None):
            with self.subTest(grad_norm=value):
                verdict = self.evaluate(grad_norm=value)
                self.assertEqual(verdict.status, "REJECT")
                self.assertIn("grad_mismatch", verdict.reasons)
                self.assertEqual(verdict.grad_rel_diff, math.inf)

    def test_memory_regression(self):
        verdict = self.evaluate(peak_mem_mib=126)
        self.assertEqual(verdict.status, "REJECT")
        self.assertIn("memory_regression", verdict.reasons)
        self.assertTrue(verdict.correctness_ok)
        self.assertEqual(verdict.mem_ratio, 1.26)

    def test_synthetic_gradient(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            out = Path(directory) / "metrics.json"
            subprocess.run([sys.executable, bench_driver.__file__, "--mode", "synthetic",
                            "--out", str(out)], check=True)
            grad_norm = json.loads(out.read_text(encoding="utf-8"))["grad_norm"]
        self.assertTrue(math.isfinite(grad_norm))
        self.assertEqual(grad_norm, 1.0)
