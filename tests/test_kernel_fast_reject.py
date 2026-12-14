"""CPU-only checks for optional early rejection in run_one."""

import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from agent_framework.pilots.kernel_loop import dimension_review, runner


class FastRejectTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("site")
        self.work = self.root / "C1"
        self.repo = self.work / "repo"
        self.first = "baseline"
        self.candidate = "UCC1R1"
        self.rollback = "URC1R1"
        self.run_trial = Mock()
        self.judge = Mock(return_value={"status": "verified"})
        self.inspect = Mock(side_effect=[{"tps": 199.0}, {"tps": 197.0}])
        self.event = self.enterContext(patch.object(runner, "event"))
        self.attach = self.enterContext(patch.object(dimension_review, "attach"))
        self.enterContext(patch.object(runner, "artifacts", return_value=["log"]))

    def run_one(self, **options):
        prepared = ("label", self.repo, {"source_sha256": "abc"})
        return runner.run_one(
            self.root, self.work, 1, self.first, prepared, "cpu",
            run=self.run_trial, judge=self.judge, inspect=self.inspect, **options,
        )

    def assert_full_verification(self, result, control):
        self.assertEqual(self.run_trial.call_args_list, [
            call(self.root, self.candidate, self.repo), call(self.root, self.rollback),
        ])
        self.judge.assert_called_once_with(
            self.root, "label", self.first, self.candidate, self.rollback, "cpu",
        )
        self.attach.assert_called_once()
        self.assertEqual(result["status"], "verified")
        self.assertEqual(control, self.rollback)

    def test_fast_reject_skips_rollback_for_slower_candidate(self):
        result, control = self.run_one(fast_reject_margin=0.005)
        self.run_trial.assert_called_once_with(self.root, self.candidate, self.repo)
        self.judge.assert_not_called()
        self.attach.assert_not_called()
        self.assertEqual(control, self.first)
        self.assertEqual(self.inspect.call_args_list, [
            call(self.root, self.first), call(self.root, self.candidate),
        ])
        self.assertEqual(result["status"], "REJECT")
        self.assertIs(result["passed"], False)
        self.assertIs(result["fast_rejected"], True)
        self.assertEqual(result["artifacts"], ["log"])
        self.assertEqual(result["reasons"], ["fast_reject_insufficient_speedup"])
        metrics = dict(baseline_tps=199.0, candidate_tps=197.0, speedup=197.0 / 199.0)
        for key, value in metrics.items():
            self.assertEqual(result[key], value)
        self.event.assert_any_call(
            self.work, "candidate.fast_reject", turn=1, task=self.candidate,
            margin=0.005, **metrics,
        )

    def test_fast_reject_runs_full_rollback_and_judge_for_promising_candidate(self):
        self.inspect.side_effect = [{"tps": 199.0}, {"tps": 205.0}]
        self.assert_full_verification(*self.run_one(fast_reject_margin=0.005))

    def test_default_none_always_runs_full_rollback(self):
        self.assert_full_verification(*self.run_one())
        self.inspect.assert_not_called()

    def test_fast_reject_falls_back_to_full_judge_on_inspect_error(self):
        self.inspect.side_effect = ValueError("missing measurement")
        self.assert_full_verification(*self.run_one(fast_reject_margin=0.005))
        self.inspect.assert_called_once_with(self.root, self.first)
