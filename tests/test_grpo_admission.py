"""Bounded admission and device-aware prompts for GRPO."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots.grpo_loop import loop
from agent_framework.pilots.qwen3_loop import transport


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.root / "work"
        self.target = loop.GRPO_TARGET_FILES[1]
        path = self.root / self.target
        path.parent.mkdir(parents=True)
        path.write_text("x = 1\n")
        self.spec = loop.GrpoWorkloadSpec("", "", str(self.root), sys.executable, ("1",))
        devices = [
            dict(index="0", name="NVIDIA L40"),
            dict(index="1", name="TITAN Xp", compute_cap="6.1", uuid="PRIVATE"),
        ]
        self.enterContext(patch.object(loop, "record_run_snapshot", return_value={"gpus": {"devices": devices}}))
        self.run_driver = self.enterContext(patch.object(loop, "run_trl_subprocess"))
        self.now = 0
        self.config = loop.GrpoLoopConfig(max_rounds=1, duration_s=100)
        self.edit = dict(name="test", target_file=self.target, edits=[dict(old="1", new="2")])

    def run_loop(self, propose):
        return loop.run_grpo_loop(self.spec, self.work, propose, config=self.config, clock=lambda: self.now)

    def test_kernel_context_and_time_refresh_on_read(self):
        prompts = []

        def answer(cfg, prompt, path):
            prompts.append(prompt)
            self.now += 12
            if len(prompts) == 1:
                return json.dumps(dict(action="read", requests=[dict(file=self.target)]))
            return json.dumps(dict(action="stop", reason="finished"))

        with patch.object(transport, "complete", side_effect=answer):
            result = self.run_loop(loop.astra_proposer(self.root, self.root, inline_source_limit_bytes=0))
        self.assertEqual(result.termination, "director")
        self.assertEqual(len(prompts), 2)
        for remaining, prompt in zip((100, 88), prompts):
            self.assertNotIn("L40", prompt)
            self.assertNotIn("PRIVATE", prompt)
            body = json.loads(prompt.splitlines()[-1])
            self.assertEqual(body["mode"], "kernel-bench")
            self.assertEqual(body["hardware"][0]["name"], "TITAN Xp")
            self.assertEqual(body["time_budget"]["remaining_s"], remaining)
            self.assertNotIn("fast_path_skill", body)

    def test_late_answer_retained_without_trial_or_retry(self):
        def answer(*args):
            self.now = 101
            return json.dumps(self.edit)

        with patch.object(transport, "complete", side_effect=answer) as calls:
            result = self.run_loop(loop.astra_proposer(self.root, self.root, trace_dir=self.work / "traces"))
        self.assertEqual((result.termination, result.rounds_run, calls.call_count), ("time_budget", 0, 1))
        self.assertTrue((self.work / "round_01/not_started.json").exists())
        self.assertTrue((self.work / "traces/api_round_01_attempt_01.json").exists())
        self.run_driver.assert_not_called()

    def test_memory_rechecked_after_proposal(self):
        self.spec.min_free_mem_mib = 1000
        with patch.object(loop, "check_gpus_free", side_effect=[None, "GPU is busy"]):
            result = self.run_loop(lambda *_: self.edit)
        self.assertIn("gpu_busy_external", result.termination)
        self.run_driver.assert_not_called()
        evidence = json.loads((self.work / "round_01/not_started.json").read_text())
        self.assertEqual(evidence["proposal"]["target_file"], self.target)
