"""CPU-only preflight checks using plain Python kernels."""

import unittest

from agent_framework.pilots.kernel_loop.kernel_preflight import (
    KernelCase,
    PreflightSpec,
    run_preflight,
)


FAST = "def kernel(x): return [v * 2 for v in x]"
SLOW = """
import time
def kernel(x):
    time.sleep(0.003)
    return [v * 2 for v in x]
"""


class KernelPreflightTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            KernelCase("mixed", "([1.5, -2, 0],)"),
            KernelCase("single", [[3]]),
        ]

    def check_kernel(self, candidate, reference=FAST, **kwargs):
        return run_preflight(PreflightSpec(
            candidate, reference, "kernel", self.cases,
            warmup=1, repeats=3, device="cpu", **kwargs,
        ))

    def test_valid_fast_kernel_passes_and_promotes(self):
        result = self.check_kernel(FAST, SLOW)
        self.assertEqual(result.status, "PASS", result.error)
        self.assertEqual(result.decision, "PROMOTE_TO_E2E")
        self.assertGreaterEqual(result.speedup, 1.0)
        self.assertLessEqual(result.max_abs_err, self.cases[0].atol)
        self.assertEqual([row["name"] for row in result.case_results], ["mixed", "single"])

    def test_numeric_mismatch_rejected(self):
        result = self.check_kernel("def kernel(x): return [v * 2 + 0.5 for v in x]")
        self.assertEqual(result.status, "NUMERIC_FAIL", result.error)
        self.assertEqual(result.decision, "REJECT_PREFLIGHT")
        self.assertGreaterEqual(result.max_abs_err, 0.49)
        self.assertIsNone(result.speedup)

    def test_nan_or_inf_rejected(self):
        result = self.check_kernel('def kernel(x): return float("nan")', "def kernel(x): return 0.")
        self.assertEqual(result.status, "NUMERIC_FAIL", result.error)
        self.assertEqual(result.decision, "REJECT_PREFLIGHT")

    def test_syntax_or_compile_error_isolated(self):
        result = self.check_kernel("def kernel(x) return x")
        self.assertEqual(result.status, "COMPILE_FAIL")
        self.assertEqual(result.decision, "REJECT_PREFLIGHT")
        self.assertIn("SyntaxError", result.error)

    def test_subprocess_crash_and_timeout_isolated(self):
        crash = self.check_kernel("import os\ndef kernel(x): os._exit(2)")
        self.assertEqual(crash.status, "CRASH")
        self.assertEqual(crash.decision, "REJECT_PREFLIGHT")
        timeout = self.check_kernel("import time\ndef kernel(x): time.sleep(5)", timeout_s=0.3)
        self.assertEqual(timeout.status, "TIMEOUT")
        self.assertEqual(timeout.decision, "REJECT_PREFLIGHT")

    def test_correct_but_slow_kernel_rejected(self):
        result = self.check_kernel(SLOW, min_speedup=1.5)
        self.assertEqual(result.status, "SLOW", result.error)
        self.assertEqual(result.decision, "REJECT_PREFLIGHT")
        self.assertLess(result.speedup, 1.5)
