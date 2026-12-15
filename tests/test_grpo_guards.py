import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import (
    GrpoMeasurement, GrpoWorkloadSpec, bench_driver, evaluate_grpo_bcb, evaluator,
)


class GrpoGpuGuardTests(unittest.TestCase):
    @patch.object(subprocess, "check_output", return_value="0, 24000, [N/A]\n1, 1000, [N/A]\n")
    def test_free_memory_is_independent_of_used_memory(self, query):
        self.assertIsNone(evaluator.check_gpus_free(("0",), 24000))
        diagnostic = evaluator.check_gpus_free(("0", "1"), 24000)
        self.assertIn("GPU 1", diagnostic)
        self.assertIn("1000MiB", diagnostic)

    @patch.object(subprocess, "check_output")
    def test_requires_finite_readings_for_each_requested_gpu(self, query):
        for row in ("", "1, [N/A], 0", "1, nan, 0", "1, inf, 0", "?, 30000, 0"):
            with self.subTest(row=row):
                query.return_value = "0, 30000, 0\n" + row
                self.assertIn("GPU 1", evaluator.check_gpus_free(("0", "1"), 24000))

    @patch.object(subprocess, "check_output")
    def test_query_failure_blocks_only_when_enabled(self, query):
        self.assertIsNone(evaluator.check_gpus_free(("0",), 0))
        query.assert_not_called()
        for error in (FileNotFoundError(), subprocess.CalledProcessError(1, "nvidia-smi"),
                      subprocess.TimeoutExpired("nvidia-smi", 5)):
            with self.subTest(error=error):
                query.side_effect = error
                self.assertIn("nvidia-smi", evaluator.check_gpus_free(("0",), 24000))


class GrpoMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.overlay = self.root / "overlay"
        self.overlay.mkdir()
        repo = self.root / "repo"
        repo.mkdir()
        self.spec = GrpoWorkloadSpec("model", "train", str(repo), sys.executable, mode="grpo-trainer")
        self.control = GrpoMeasurement(
            100, 10, 100, 1, [1] * 4, 4, mode=self.spec.mode, world_size=2,
            trl_file=str(repo / "trl/__init__.py"),
        )
        self.candidate = replace(
            self.control, tokens_per_s=120, trl_file=str(self.overlay / "trl/__init__.py"),
        )

    def evaluate(self, arm=None, **changes):
        samples = [self.control, self.candidate, self.control]
        if arm is not None:
            samples[arm] = replace(samples[arm], **changes)
        return evaluate_grpo_bcb(self.spec, Mock(side_effect=samples), self.overlay)

    def test_driver_metrics_preserve_source_mode_and_world_size(self):
        def driver(command, *args):
            out = Path(command[command.index("--out") + 1])
            out.write_text(json.dumps({**vars(self.control), "schema": "grpo-bench/v1"}))

        with patch.object(evaluator, "_run_local_ranks", side_effect=driver):
            sample = evaluator.run_trl_subprocess(self.spec, self.root)
        self.assertEqual(sample, self.control)

    def test_resolved_sources_must_separate_candidate_and_controls(self):
        self.assertEqual(self.evaluate().status, "PASS")
        link = self.overlay / "linked"
        link.symlink_to(self.spec.trl_repo, target_is_directory=True)
        for source in (self.control.trl_file, str(link / "trl/__init__.py")):
            with self.subTest(source=source):
                verdict = self.evaluate(1, trl_file=source)
                self.assertEqual(verdict.status, "INVALID")
                self.assertIn("candidate_source_mismatch", verdict.reasons)
        for arm in (0, 2):
            with self.subTest(arm=arm):
                verdict = self.evaluate(arm, trl_file=self.candidate.trl_file)
                self.assertEqual(verdict.status, "INVALID")
                self.assertIn("control_source_mismatch", verdict.reasons)

    def test_workload_metadata_checked_on_all_arms(self):
        for arm in range(3):
            for field, value in (("mode", "synthetic"), ("world_size", 1)):
                with self.subTest(arm=arm, field=field):
                    verdict = self.evaluate(arm, **{field: value})
                    self.assertEqual(verdict.status, "INVALID")
                    self.assertIn(f"{field}_mismatch", verdict.reasons)

    def test_synthetic_run_does_not_require_a_loaded_package(self):
        self.spec.mode = "synthetic"
        self.control = replace(self.control, mode="synthetic", trl_file="", world_size=1)
        self.candidate = replace(self.control, tokens_per_s=120)
        self.assertEqual(self.evaluate().status, "PASS")

    def test_incomplete_controls_invalidate_an_otherwise_passing_candidate(self):
        for arm in (0, 2):
            with self.subTest(arm=arm):
                verdict = self.evaluate(arm, steps_completed=3)
                self.assertEqual(verdict.status, "INVALID")
                self.assertIn("incomplete_control_steps", verdict.reasons)
                self.assertFalse(verdict.correctness_ok)
        candidate = self.evaluate(1, steps_completed=3)
        self.assertEqual(candidate.status, "REJECT")
        self.assertEqual(candidate.reasons, ["incomplete_steps"])


class GrpoWorkerTests(unittest.TestCase):
    def setUp(self):
        self.spec = GrpoWorkloadSpec("model", "train", "trl", sys.executable,
                                     mode="grpo-trainer", devices=("2", "5"))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path.cwd())))
        socket_factory = self.enterContext(patch.object(evaluator.socket, "socket"))
        self.sock = socket_factory.return_value.__enter__.return_value
        self.sock.getsockname.return_value = ("127.0.0.1", 48123)
        self.popen = self.enterContext(patch.object(subprocess, "Popen"))

    def test_direct_workers_share_rendezvous(self):
        def launch(command, **kwargs):
            if kwargs["env"]["RANK"] == "0":
                (self.work / "metrics.json").write_text(json.dumps(vars(
                    GrpoMeasurement(100, 10, 100, 1.0, [1.0], 4)
                )), encoding="utf-8")
            return Mock(**{"poll.return_value": 0})

        self.popen.side_effect = launch
        measurement = evaluator.run_trl_subprocess(self.spec, self.work)
        self.assertEqual(measurement.steps_completed, 4)
        self.assertEqual(self.popen.call_count, 2)
        self.sock.bind.assert_called_once_with(("127.0.0.1", 0))
        for rank, call in enumerate(self.popen.call_args_list):
            self.assertEqual(call.args[0][:4], [sys.executable, "-B", "-m", evaluator._DRIVER])
            env = call.kwargs["env"]
            self.assertEqual(env["RANK"], str(rank))
            self.assertEqual(env["LOCAL_RANK"], str(rank))
            self.assertEqual(env["WORLD_SIZE"], "2")
            self.assertEqual(env["LOCAL_WORLD_SIZE"], "2")
            self.assertEqual(env["MASTER_ADDR"], "127.0.0.1")
            self.assertEqual(env["MASTER_PORT"], "48123")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,5")
            self.assertEqual(env["USE_LIBUV"], "0")
            self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
            self.assertEqual(Path(call.kwargs["stdout"].name), self.work / f"driver_rank{rank}.log")

    def test_failed_peer_stops_blocked_rank(self):
        blocked = Mock(**{"poll.return_value": None})
        blocked.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), -9]
        self.popen.side_effect = [blocked, Mock(**{"poll.return_value": 7})]
        with self.assertRaises(subprocess.CalledProcessError) as error:
            evaluator.run_trl_subprocess(self.spec, self.work)
        self.assertEqual(error.exception.returncode, 7)
        blocked.terminate.assert_called_once()
        blocked.kill.assert_called_once()
        self.assertEqual(blocked.wait.call_count, 2)

    def test_timeout_reaps_both_workers(self):
        workers = [Mock(**{"poll.return_value": None}) for _ in range(2)]
        self.popen.side_effect = workers
        with self.assertRaises(subprocess.TimeoutExpired):
            evaluator.run_trl_subprocess(replace(self.spec, timeout_s=0), self.work)
        for worker in workers:
            worker.terminate.assert_called_once()
            worker.wait.assert_called_once()


class GrpoGuardTests(unittest.TestCase):
    def evaluate(self, **changes):
        spec = GrpoWorkloadSpec("model", "train", "trl", sys.executable)
        baseline = GrpoMeasurement(100, 10, 100, 1.0, [1.0], 4, grad_norm=2.0)
        candidate = replace(baseline, tokens_per_s=110, **changes)
        trials = iter([baseline, candidate, baseline])
        return evaluate_grpo_bcb(spec, lambda _: next(trials))

    def test_matching_gradient_and_memory(self):
        verdict = self.evaluate()
        self.assertEqual(verdict.status, "PASS")
        self.assertEqual(verdict.grad_rel_diff, 0.0)
        self.assertEqual(verdict.mem_ratio, 1.0)

    def test_gradient_mismatch(self):
        verdict = self.evaluate(grad_norm=2.2)
        self.assertEqual(verdict.status, "REJECT")
        self.assertIn("grad_mismatch", verdict.reasons)
        self.assertFalse(verdict.correctness_ok)
        self.assertAlmostEqual(verdict.grad_rel_diff, 0.1)

    def test_nonfinite_or_missing_gradient(self):
        for value in (math.nan, math.inf, None):
            with self.subTest(grad_norm=value):
                verdict = self.evaluate(grad_norm=value)
                self.assertEqual(verdict.status, "REJECT")
                self.assertIn("grad_mismatch", verdict.reasons)
                self.assertEqual(verdict.grad_rel_diff, math.inf)

    def test_memory_regression(self):
        verdict = self.evaluate(peak_mem_mib=126)
        self.assertEqual(verdict.status, "REJECT")
        self.assertIn("memory_regression", verdict.reasons)
        self.assertTrue(verdict.correctness_ok)
        self.assertEqual(verdict.mem_ratio, 1.26)

    def test_synthetic_gradient(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            out = Path(directory) / "metrics.json"
            subprocess.run([sys.executable, bench_driver.__file__, "--mode", "synthetic",
                            "--out", str(out)], check=True)
            grad_norm = json.loads(out.read_text(encoding="utf-8"))["grad_norm"]
        self.assertTrue(math.isfinite(grad_norm))
        self.assertEqual(grad_norm, 1.0)
