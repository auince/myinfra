import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots import unified_loop
from agent_framework.pilots.adapters.base import DriverAdapter, Workload
from agent_framework.pilots.grpo_loop.bench_driver import format_reward, resolve_reward


class OpenEvalFixes(unittest.TestCase):
    def test_final_patch_after_four_reads(self):
        turns = []
        proposal = {"name": "patch", "file_edits": {"a.py": [{"old": "x", "new": "y"}]}}

        def complete(config, traces, label, prompt, context, controller, retries, *, allow_reads):
            turns.append((context["read_turns_remaining"], allow_reads))
            if len(turns) == 5:
                return proposal
            return {"action": "read", "requests": [dict(file="a.py", start_line=1, end_line=1)]}

        with TemporaryDirectory() as tmp, patch.object(unified_loop, "_complete", complete):
            source = Path(tmp)
            (source / "a.py").write_text("x")
            result = unified_loop._optimize(None, None, source, ["a.py"], {"node_id": 1}, None, 0)
        self.assertEqual(turns, [(4, True), (3, True), (2, True), (1, True), (0, False)])
        self.assertEqual(result, proposal)

    def test_arm_environment_without_ninja(self):
        adapter = DriverAdapter()
        adapter.driver, adapter.default_targets = "test", ("pkg/a.py",)

        def run(cmd, *, cwd, env, **kwargs):
            self.assertEqual(env["HOME"], str(work))
            self.assertEqual(env["XDG_CACHE_HOME"], str(work / "xdg"))
            self.assertEqual(env["TRITON_CACHE_DIR"], str(work / "triton"))
            self.assertEqual(env["VLLM_USE_FLASHINFER_SAMPLER"], "0")
            (cwd / "metrics.json").write_text("{}")

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": "/parent"}, clear=True), \
                patch("shutil.which", return_value=None), patch("subprocess.run", run):
            work = Path(tmp).resolve() / "arm"
            adapter.run_arm(Workload(Path(tmp), tmp, tmp), work, None)

    def test_shaped_reward_requires_ground_truth(self):
        reward = resolve_reward("ground_truth_shaped", ["answer"])
        completions = [r"\boxed{42}", "wrong"]
        a, b = format_reward(completions)
        self.assertEqual(reward(completions, answer=["42", "42"]), [1 + 0.05 * a, 0.05 * b])
        with self.assertRaisesRegex(ValueError, "missing ground truth"):
            reward(completions)
