import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.grpo_loop import bench_driver


class TestGrpoBenchDriver(unittest.TestCase):
    def test_load_deterministic_prompts_handles_mixed_keys_and_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text('{"prompt":"A"}\n{"question":"B"}\n{"problem":"C"}\n',
                            encoding="utf-8")
            self.assertEqual(bench_driver.load_deterministic_prompts(path, 8),
                             ["A", "B", "C", "A", "B", "C", "A", "B"])

    def test_synthetic_mode_writes_valid_schema_json(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "result.json"
            subprocess.run([sys.executable, bench_driver.__file__, "--mode", "synthetic",
                            "--out", str(out), "--max-steps", "4"], check=True)
            data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "grpo-bench/v1")
        self.assertEqual(data["mode"], "synthetic")
        self.assertEqual(data["steps_completed"], 4)
        self.assertEqual(data["world_size"], 1)
        self.assertEqual(data["device"], "cpu")
        self.assertEqual(data["trl_file"], "")
        self.assertIsInstance(data["loss_curve"], list)
        self.assertEqual(len(data["loss_curve"]), 4)
        self.assertEqual(data["final_loss"], data["loss_curve"][-1])
        for value in [data["tokens_per_s"], data["step_time_ms"], data["peak_mem_mib"],
                      data["final_loss"], *data["loss_curve"]]:
            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))
            self.assertGreater(value, 0)

    def test_invalid_train_file_raises_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            with self.assertRaises(FileNotFoundError):
                bench_driver.load_deterministic_prompts(path, 1)
            path.touch()
            with self.assertRaises(ValueError):
                bench_driver.load_deterministic_prompts(path, 1)
