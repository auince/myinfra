"""CPU-only candidate screening, without importing Triton or CUDA."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop.kernel_preflight import (
    KernelCase,
    PreflightSpec,
    auto_preflight_candidate,
)


class KernelAutogateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.repo = Path(directory.name)

    def edit(self, filename, source):
        (self.repo / filename).write_text(source, encoding="utf-8")
        return {"file": filename}

    def test_non_kernel_python_edit_is_skipped_and_promoted(self):
        meta = self.edit("plain.py", "def twice(x): return x * 2")
        with patch("subprocess.run") as run:
            result = auto_preflight_candidate(self.repo, meta)
            run.assert_not_called()
        self.assertEqual(result.status, "SKIPPED")
        self.assertEqual(result.decision, "PROMOTE_TO_E2E")
        self.assertEqual(result.compile_ms, 0.0)

    def test_valid_triton_kernel_file_passes_autogate(self):
        meta = {"files": [
            self.edit("plain.py", "x = 1"),
            self.edit("ops.py", """import triton
import triton.language as tl

@triton.jit
def twice(x, out):
    i = tl.program_id(0)
    tl.store(out + i, tl.load(x + i) * 2)
"""),
            self.edit("cuda.py", "extension = load_inline(**options)"),
            self.edit("helpers.py", "import triton.language as tl"),
        ]}
        result = auto_preflight_candidate(self.repo, meta)
        self.assertEqual(result.status, "PASS", result.error)
        self.assertEqual(result.decision, "PROMOTE_TO_E2E")
        self.assertEqual(result.case_results, [
            {"file": "ops.py", "kernels": ["twice"], "status": "PASS"},
            {"file": "cuda.py", "kernels": [], "status": "PASS"},
            {"file": "helpers.py", "kernels": [], "status": "PASS"},
        ])

    def test_broken_triton_syntax_or_async_kernel_rejected(self):
        for source, detail in [
            ("@triton.jit\ndef bad(x) return x", "SyntaxError"),
            ("@triton.jit\ndef bad(x, x): return x", "duplicate argument"),
            ("@triton.jit\nasync def bad(x): return x", "async def"),
            ("@triton.jit(debug=True)\ndef bad(x): yield x", "yield"),
        ]:
            with self.subTest(source=source):
                result = auto_preflight_candidate(self.repo, self.edit("bad.py", source))
                self.assertEqual(result.status, "COMPILE_FAIL", result.error)
                self.assertEqual(result.decision, "REJECT_PREFLIGHT")
                self.assertIn("bad.py", result.error)
                self.assertIn(detail, result.error)

    def test_explicit_spec_delegates_to_run_preflight(self):
        spec = PreflightSpec(
            candidate_code="def twice(x): return x * 2",
            reference_code="def twice(x): return x + x",
            fn_name="twice", cases=[KernelCase("scalar", [4])],
            device="cpu", warmup=1, repeats=3, min_speedup=0.0,
        )
        result = auto_preflight_candidate(self.repo, {}, spec=spec)
        self.assertEqual(result.status, "PASS", result.error)
        self.assertEqual(result.decision, "PROMOTE_TO_E2E")
        self.assertEqual(result.max_abs_err, 0.0)
        self.assertIsNotNone(result.speedup)
