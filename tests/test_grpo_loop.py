import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_framework.pilots.grpo_loop import (
    GRPO_TARGET_FILES, GrpoLoopConfig, GrpoMeasurement, GrpoProposal,
    GrpoWorkloadSpec, apply_overlay, evaluate_grpo_bcb, run_grpo_loop,
)


def measure(rate=100, loss=1.0, steps=4):
    return GrpoMeasurement(rate, 10, 100, loss, [1.0, loss], steps)


def propose(idx, history, files):
    return GrpoProposal(f"round-{idx}", files[0], [{"old": "x = 1", "new": f"x = {idx + 1}"}])


class GrpoLoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.work = Path(tmp.name) / "work"
        self.source = self.repo / GRPO_TARGET_FILES[0]
        self.source.parent.mkdir(parents=True)
        self.source.write_text("x = 1\n")
        (self.repo / "trl/__init__.py").touch()
        self.spec = GrpoWorkloadSpec("model", "train", str(self.repo), sys.executable)

    def evaluate(self, candidate, rollback=100):
        measurements = iter([measure(), candidate, measure(rollback)])
        calls = []

        def trial(overlay):
            calls.append(overlay)
            return next(measurements)

        result = evaluate_grpo_bcb(self.spec, trial, self.work)
        self.assertEqual(calls, [None, self.work, None])
        return result

    def test_evaluate_grpo_bcb_pass_and_reject_speedup(self):
        verdict = self.evaluate(measure(112), 110)
        self.assertEqual(verdict.status, "PASS")
        self.assertAlmostEqual(verdict.speedup, 112 / 105)
        slow = self.evaluate(measure(102))
        self.assertEqual(slow.status, "REJECT")
        self.assertTrue(slow.correctness_ok)

    def test_evaluate_grpo_bcb_rejects_loss_drift_and_marks_baseline_drift_invalid(self):
        mismatch = self.evaluate(measure(150, 1.06))
        self.assertEqual(mismatch.status, "REJECT")
        self.assertIn("loss_mismatch", mismatch.reasons)
        drift = self.evaluate(measure(150), 116)
        self.assertEqual(drift.status, "INVALID")
        self.assertIn("baseline_drift", drift.reasons)
        self.assertIn("incomplete_steps", self.evaluate(measure(150, steps=3)).reasons)
        bad = measure(150)
        bad.loss_curve[0] = float("inf")
        self.assertEqual(self.evaluate(bad).status, "REJECT")
        self.assertFalse(self.evaluate(measure(150, float("nan"))).correctness_ok)

    def test_apply_overlay_validates_target_and_never_mutates_trl_repo(self):
        proposal = propose(1, [], GRPO_TARGET_FILES)
        output = apply_overlay(self.repo, proposal, self.work)
        self.assertEqual(output, self.work / proposal.target_file)
        self.assertEqual(output.read_text(), "x = 2\n")
        compile(output.read_text(), str(output), "exec")
        self.assertTrue((self.work / "trl/__init__.py").exists())
        proposal.edits[0]["new"] = "x = ("
        with self.assertRaises(SyntaxError):
            apply_overlay(self.repo, proposal, self.work)
        proposal.target_file = "../outside.py"
        with self.assertRaises(ValueError):
            apply_overlay(self.repo, proposal, self.work)
        self.assertEqual(self.source.read_text(), "x = 1\n")

    def test_run_grpo_loop_saves_trajectories_and_early_stops(self):
        candidates = iter([measure(110), measure(200, 2), measure(105)])

        def trial(overlay):
            return next(candidates) if overlay else measure()

        result = run_grpo_loop(self.spec, self.work, propose, run_trial_fn=trial,
                               config=GrpoLoopConfig(max_stagnant_rounds=2))
        self.assertEqual((result.rounds_run, result.passes, result.rejects), (3, 2, 1))
        self.assertEqual(result.termination, "max_stagnant_rounds")
        self.assertEqual(result.best_name, "round-1")
        self.assertAlmostEqual(result.best_speedup, 1.1)
        journal = (self.work / "journal.jsonl").read_text().splitlines()
        self.assertEqual(list(map(json.loads, journal)), result.history)
        trajectory = json.loads((self.work / "trajectories/round_01.json").read_text())
        self.assertEqual(trajectory["verdict"]["candidate"]["tokens_per_s"], 110)
        self.assertTrue(Path(trajectory["overlay_path"]).is_file())
        self.assertEqual(json.loads((self.work / "summary.json").read_text())["history"],
                         result.history)

    def test_run_grpo_loop_isolates_trial_crash_and_demo_cli(self):
        def trial(overlay):
            if overlay and "round_01" in overlay.parts:
                raise RuntimeError("trial crashed")
            return measure(120 if overlay else 100)

        result = run_grpo_loop(self.spec, self.work, propose, run_trial_fn=trial,
                               config=GrpoLoopConfig(max_rounds=2))
        self.assertEqual([r["status"] for r in result.history], ["INVALID", "PASS"])
        self.assertEqual(result.invalids, 1)
        self.assertEqual(result.best_name, "round-2")
        self.assertTrue(result.history[0]["error"])
        output = subprocess.check_output(
            [sys.executable, "-B", "-m", "agent_framework.pilots.grpo_loop.loop", "--demo"],
            env=dict(os.environ, TMPDIR=str(self.work)), text=True,
        )
        demo = json.loads(output)
        self.assertEqual((demo["rounds_run"], demo["passes"], demo["invalids"]), (3, 2, 0))
