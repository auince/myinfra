import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent_framework.pilots.kernel_loop import warm_weights


class WarmWeightsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_warm_model_weights_reads_safetensors_and_respects_budget(self):
        model = self.root / "model"
        model.mkdir()
        (model / "a.safetensors").write_bytes(b"A" * 17)
        (model / "b.safetensors").write_bytes(b"B" * 23)
        (model / "config.json").write_bytes(b"{}")
        (model / "notes.txt").write_bytes(b"ignored")
        outside = self.root / "outside.bin"
        outside.write_bytes(b"external")
        (model / "external.bin").symlink_to(outside)
        (model / "directory.bin").mkdir()

        report = warm_weights.warm_model_weights(model, chunk_bytes=4)
        self.assertEqual(report["files"], 3)
        self.assertEqual(report["bytes_warmed"], 42)
        self.assertGreater(report["throughput_mb_s"], 0)

        limited = warm_weights.warm_model_weights(
            model, max_bytes=39, use_fadvise=False
        )
        self.assertEqual(limited["files"], 1)
        self.assertEqual(limited["bytes_warmed"], 17)
        self.assertFalse(limited["used_fadvise"])

    def test_warm_model_weights_handles_missing_dir(self):
        with self.assertRaises(FileNotFoundError):
            warm_weights.warm_model_weights(self.root / "missing")

    def test_parse_trial_phases_extracts_vllm_load_and_graph_timings(self):
        log = self.root / "trial.log"
        log.write_bytes(
            b"Loading safetensors checkpoint shards\n"
            b"INFO 12-14 10:00:01 [loader.py:9] Model loading took 7.62 GiB and 3.45 seconds\n"
            b"Capturing CUDA graphs\n"
            b"[10:00:06] Graph capturing finished in 4.12 secs\n"
            b"2026-12-14T10:00:07Z service_ready\n"
            b"window=5.0s elapsed=12.25 seconds\n"
            b"\xffModel loading took 7.62 GiB and"
        )
        report = warm_weights.parse_trial_phases(log)
        self.assertEqual(report["model_load_s"], 3.45)
        self.assertEqual(report["graph_capture_s"], 4.12)
        self.assertTrue(report["service_ready"])
        self.assertEqual(report["total_lines"], 7)
        self.assertIn("graph_capture", report["markers_found"])
        self.assertEqual(report["window_s"], 5.0)
        self.assertEqual(report["elapsed_s"], 12.25)

    def test_cli_warm_and_parse_log_json(self):
        def run_cli(*args):
            return json.loads(subprocess.check_output(
                [sys.executable, warm_weights.__file__, *args], text=True
            ))

        (self.root / "weights.bin").write_bytes(b"weights")
        report = run_cli("--warm", self.root, "--max-gb", "1")
        self.assertEqual(report["bytes_warmed"], 7)
        log = self.root / "trial.log"
        log.touch()
        phases = run_cli("--parse-log", log)
        self.assertEqual(phases["total_lines"], 0)
        self.assertFalse(phases["service_ready"])
        self.assertIsNone(phases["model_load_s"])
