"""Exercise the public CLI from an unrelated working directory with explicit PYTHONPATH."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from numerics_examples import generate


class CommandTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        generate(self.root)

    def cli(self, code, *args):
        env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1]),
               "HOME": str(self.root), "TMPDIR": str(self.root)}
        result = subprocess.run([sys.executable, "-B", "-S", "-P", "-m", "agent_framework.numerics", *args],
                                env=env, cwd=self.root, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, code, (args, result.stderr, result.stdout[:500]))
        self.assertFalse(result.stderr)
        document = json.loads(result.stdout)
        json.dumps(document, allow_nan=False)
        if code == 3:
            self.assertIn(document.get("status", document.get("verdict")), ("ERROR", "inconclusive"))
        return document

    def test_nine_commands(self):
        step = ["--reference", "record.json", "--repeat", "repeat.json", "--plan", "plan.json",
                "--variant", "v1.json", "--variant", "v2.json", "--control"]
        traj = ["--ref-dir", "ref", "--repeat-dir", "repeat", "--spec", "spec.json"]
        tloo = [*traj, "--variant-dir", "v1", "--control-dir"]
        record = self.cli(0, "record", "--input", "ref.json", "--sketch-dim", "8", "--out", "record.json")
        self.assertEqual(record["sketch_dim"], 8)
        self.cli(3, "record", "--input", "broken.json")
        cal = self.cli(0, "calibrate", *step, "control.json", "--out", "cal.json")
        self.assertEqual(cal["status"], "PASS")
        self.assertEqual(self.cli(2, "calibrate", *step, "weak.json")["status"], "INCORRECT")
        self.assertEqual(len(self.cli(0, "loo", *step, "control.json")["folds"]), 2)
        self.assertEqual(self.cli(2, "loo", *step, "weak.json")["status"], "INCORRECT")
        self.cli(3, "loo", *step, "broken.json")
        compare = ["compare", "--calibration", "cal.json", "--candidate"]
        self.assertEqual(self.cli(0, *compare, "good.json")["match"], "envelope")
        self.assertEqual(self.cli(2, *compare, "wrong.json")["reason"], "exact_mismatch")
        self.assertEqual(self.cli(3, *compare, "bad.json")["reason"], "fp64_required")
        self.assertEqual(self.cli(0, "selftest", "--calibration", "cal.json")["status"], "PASS")
        self.cli(3, "selftest", "--calibration", "plan.json")
        frozen = self.cli(0, "traj-freeze", *traj, "--out", "frozen.json")
        self.assertEqual(frozen["endpoints"]["step_0_loss"]["gate"], 3)
        self.cli(3, "traj-freeze", "--ref-dir", "wrong", "--spec", "spec.json", "--repeat-dir", "repeat")
        tc = ["traj-compare", "--frozen", "frozen.json", "--cand-dir"]
        self.assertEqual(self.cli(0, *tc, "good")["verdict"], "equivalent")
        self.assertEqual(self.cli(2, *tc, "bad")["verdict"], "different")
        self.cli(3, *tc, "wrong")
        self.assertEqual(self.cli(0, "traj-loo", *tloo, "control")["status"], "PASS")
        self.assertEqual(self.cli(2, "traj-loo", *tloo, "weak")["status"], "INCORRECT")
        self.cli(3, "traj-loo", *tloo, "broken")
        tost = ["tost", "--delta", "2", "--diffs"]
        self.assertEqual(self.cli(0, *tost, "zero.json")["verdict"], "equivalent")
        self.assertEqual(self.cli(2, *tost, "bias.json")["verdict"], "different")
        self.assertEqual(self.cli(3, *tost, "unclear.json")["verdict"], "inconclusive")

    def test_malformed_json_and_usage(self):
        for value in ("[NaN,0]", "[1e500,0]", "[Infinity,0]", "[true,0]", "[0", '{"x":1,"x":2}'):
            (self.root / "invalid.json").write_text(value)
            with self.subTest(value=value):
                self.cli(3, "tost", "--diffs", "invalid.json", "--delta", "1")
        for args in ([], ["bogus"], ["record"], ["tost", "--diffs", "bias.json", "--delta", "nan"],
                     ["record", "--input", "missing.json"], ["record", "--input", "ref.json", "--sketch-dim", "0"]):
            with self.subTest(args=args):
                self.cli(3, *args)

    def test_duplicate_key_in_otherwise_valid_input(self):
        source = (self.root / "ref.json").read_text()
        (self.root / "dupe.json").write_text('{"run_id":"other",' + source[1:])
        report = self.cli(3, "record", "--input", "dupe.json")
        self.assertEqual(report["reason"], "Duplicate JSON key")

    def test_reference_mismatch_is_not_malformed_input(self):
        opts = ["--ref-dir", "ref", "--repeat-dir", "good", "--spec", "spec.json"]
        self.assertEqual(self.cli(2, "traj-freeze", *opts)["reason"], "reference_replay_mismatch")
        failed = self.cli(2, "traj-loo", *opts, "--variant-dir", "v1", "--control-dir", "control")
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["reason"], "reference_replay_mismatch")

    def test_precision_expectations_cannot_replace_observations(self):
        args = ["record", "--input", "ref.json", "--dtype-trace", "trace.json", "--math-mode"]
        result = self.cli(0, *args, "strict")
        self.assertEqual(result["data"]["samples"][0]["metadata"]["math_mode"], "strict")
        self.cli(3, *args, "tf32")
        self.cli(3, "record", "--input", "ref.json", "--dtype-trace", "plan.json")
