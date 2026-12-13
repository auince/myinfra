"""Black-box tests of the CPU-only verifier using SIMULATED subprocesses."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.optimizer_acceptance.five_state import ContractError, parse_init

HERE = Path(__file__).resolve().parent


class FiveStateTests(unittest.TestCase):
    def invoke(self, fault="", *, passed):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            script = base / "simulated host.py"
            shutil.copyfile(HERE / "simulated_five.py", script)
            (base / "simulated-fault.txt").write_text(fault)
            output = base / "report.json"
            result = subprocess.run(
                [sys.executable, "-B", str(HERE / "verify_optimizer.py"),
                 "--stdio-five-script", str(script), "--stdio-five-python", sys.executable,
                 "--version-label", "simulated-test", "--json-out", str(output)],
                cwd=base, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0 if passed else 1, result.stderr + result.stdout)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(output.read_text()))
            self.assertIs(report["passed"], passed)
            self.assertIs(report["accepted"], False)
            self.assertIs(report["formal_measurement"], False)
            self.assertEqual(report["harness_label"], "SIMULATED")
            self.assertNotIn(str(base), result.stdout)
            return report

    def test_both_init_formats_and_dual_session_lifecycle(self):
        for shape in ("", "aliases"):
            with self.subTest(shape=shape):
                report = self.invoke(shape, passed=True)
                states = report["states"]
                self.assertEqual([s["output"] for s in states],
                                 [[2, 3], [5, 3], [5, 7], [5, 3], [2, 3]])
                self.assertEqual(report["tools_per_session"], 21)
                for key in ("pid", "grant_id", "revision_id", "proof_id", "build_id", "request_id"):
                    self.assertEqual(len({s[key] for s in states}), 5)
                self.assertEqual(report["reject_events"], 15)
                denied = report["rejections"]
                self.assertEqual(denied["cross-attempt"], "invalid_arguments")
                self.assertEqual(denied["unreviewed"], "unavailable")
                for i in range(5):
                    self.assertEqual(denied[f"bench-{i}"], "unavailable")
                    if i:
                        self.assertEqual(denied[f"old-{i}"], "unverified_build")
                        self.assertEqual(denied[f"stale-{i}"], "stale_revision")

    def test_corrupt_evidence_or_permissions_must_fail(self):
        for fault, error in (
            ("wrong-output", "state 3: wrong child output"),
            ("reuse-pid", "reused PID"),
            ("missing-revoke", "grant/run/revoke"),
            ("allow-stale", "old-1: unexpectedly accepted"),
            ("allow-bench", "bench-0: unexpectedly accepted"),
            ("foreign", "cross-attempt: unexpectedly accepted"),
            ("unreviewed", "unreviewed: unexpectedly accepted"),
            ("binding", "run request_id mismatch"),
            ("source-load", "isolated load"),
            ("digest", "SHA-256 mismatch"),
            ("escape", "path escapes"),
            ("symlink", "symlink"),
            ("schema", "unreviewed: expected unavailable"),
            ("lost-build", "denied edit changed"),
            ("no-reject", "missing patch reject"),
            ("receipt", "receipt mismatch"),
            ("grant", "grant mismatch"),
            ("init", "execution failure"),
            ("catalog", "21-tool catalogs"),
            ("text", "invalid MCP envelope"),
            ("structured", "invalid MCP envelope"),
            ("bool", "inconsistent MCP channels"),
            ("accepted", "formal acceptance"),
            ("bad-close", "unclean stdio shutdown"),
        ):
            with self.subTest(fault=fault):
                self.assertIn(error, self.invoke(fault, passed=False)["error"])

    def test_ambiguous_init_and_external_root_are_rejected(self):
        with TemporaryDirectory() as tmp:
            sandbox = Path(tmp).resolve()
            root = sandbox / "attempt"
            root.mkdir()
            valid = dict(root=str(root), patches=["one", "two"])
            for override in (dict(ROOT=str(sandbox)), dict(root=str(sandbox.parent)),
                             dict(patch1="other", patch2="two"), dict(patches=["one", "one"])):
                with self.subTest(override=override), self.assertRaises(ContractError):
                    parse_init({**valid, **override}, sandbox)
