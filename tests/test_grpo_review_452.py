"""Offline regression tests for GRPO promotion, measurement integrity and run evidence."""

import json
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from agent_framework.pilots.grpo_loop import bench_driver, evaluator, loop
from agent_framework.pilots.qwen3_loop import transport


class GrpoReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path.cwd())))
        self.repo, self.work = self.root / "repo", self.root / "run"
        self.target = loop.GRPO_TARGET_FILES[0]
        source = self.repo / self.target
        source.parent.mkdir(parents=True)
        source.write_text("x = 1\n")
        (self.repo / "trl/__init__.py").touch()
        self.spec = evaluator.GrpoWorkloadSpec(
            "model", "train", str(self.repo), sys.executable, mode="grpo-trainer"
        )
        self.base = evaluator.GrpoMeasurement(100, 10, 500, 1, [1] * 4, 4)
        self.candidate = replace(self.base, tokens_per_s=120)

    def evaluate(self, first, candidate, last, overlay=None):
        samples = iter((first, candidate, last))
        return evaluator.evaluate_grpo_bcb(self.spec, lambda _: next(samples), overlay)

    def chain(self, *rates):
        candidates = iter(rates)

        def trial(overlay):
            total, steady = next(candidates) if overlay else (100, 100)
            return replace(self.base, tokens_per_s=total, steady_tokens_per_s=steady)

        def propose(idx, history, files):
            edit = {"old": "x = ", "new": f"x = {idx} + "}
            return loop.GrpoProposal(f"p{idx}", self.target, [edit])

        return loop.run_grpo_loop(
            self.spec, self.work, propose, run_trial_fn=trial,
            config=loop.GrpoLoopConfig(max_rounds=len(rates), chain_best=True),
        )

    def test_missing_steady_metric_preserves_parent_and_evidence(self):
        self.work.mkdir()  # An existing empty directory is a valid new run.
        summary = self.chain((140, 120), (125, None))
        self.assertEqual((summary.best_name, summary.best_speedup), ("p1", 1.2))
        parent, child = summary.history
        self.assertEqual(parent["metric_basis"], "steady")
        self.assertEqual((parent["overall_speedup"], parent["steady_speedup"]), (1.4, 1.2))
        self.assertEqual(child["metric_basis"], "overall")
        self.assertEqual(child["overall_speedup"], 1.25)
        self.assertIsNone(child["steady_speedup"])
        self.assertFalse(child["promoted"])
        self.assertEqual(child["promotion_blocked_reason"], "missing_steady_metric")
        self.assertNotIn("speedup_vs_parent", child)
        record = json.loads((self.work / "trajectories/round_02.json").read_text())
        self.assertEqual(record["promotion_blocked_reason"], "missing_steady_metric")
        for key in ("metric_basis", "overall_speedup", "steady_speedup"):
            self.assertEqual(record["verdict"][key], child[key])
        self.assertEqual(loop.inspect_grpo_run(self.work)["promoted_speedup"], 1.2)

    def test_steady_promotion_uses_unrounded_inclusive_threshold(self):
        summary = self.chain((120, 120), (200, 123.599), (105, 123.6))
        self.assertEqual([r["promoted"] for r in summary.history], [True, False, True])
        self.assertEqual(summary.history[-1]["speedup_vs_parent"], 1.03)
        self.assertEqual((summary.best_name, summary.best_speedup), ("p3", 1.236))

    def test_overall_parent_compares_overall_even_when_child_has_steady(self):
        summary = self.chain((120, None), (114, 180), (132, 110), (160, None))
        self.assertEqual([r["promoted"] for r in summary.history], [True, False, True, False])
        self.assertEqual(summary.history[1]["speedup_vs_parent"], 0.95)
        self.assertEqual(summary.history[2]["speedup_vs_parent"], 1.1)
        self.assertEqual(summary.history[3]["parent_metric_basis"], "steady")
        self.assertEqual(summary.best_name, "p3")

    def test_driver_receipt_preserves_metrics_and_cannot_opt_out_of_identity_checks(self):
        self.spec.devices = ("0",)

        def driver(command, **kwargs):
            out = Path(command[command.index("--out") + 1])
            receipt = dict(vars(self.candidate), kernel_used="grpo-trainer", device="cuda:0",
                           grad_norms=[0.0, 2.0], nonzero_grad_steps=1, from_driver=False)
            out.write_text(json.dumps(receipt))

        with patch.object(evaluator.subprocess, "run", side_effect=driver):
            sample = evaluator.run_trl_subprocess(self.spec, self.work)
        self.assertTrue(sample.from_driver)
        self.assertEqual((sample.kernel_used, sample.device), ("grpo-trainer", "cuda:0"))
        self.assertEqual((sample.grad_norms, sample.nonzero_grad_steps), ([0.0, 2.0], 1))
        verdict = self.evaluate(self.base, sample, self.base)
        self.assertEqual(verdict.status, "INVALID")
        self.assertIn("missing_driver_identity", verdict.reasons)

    def test_each_driver_arm_requires_source_mode_and_expected_world(self):
        for mode, world, wrong_world in (("grpo-trainer", 2, 1), ("kernel-bench", 1, 2)):
            self.spec.mode = mode
            control = replace(self.base, mode=mode, world_size=world, from_driver=True,
                              trl_file=str(self.repo / "trl/__init__.py"))
            candidate = replace(control, tokens_per_s=120, trl_file=str(self.work / "trl/__init__.py"))
            arms = [control, candidate, control]
            self.assertEqual(self.evaluate(*arms, self.work).status, "PASS")
            for index in range(3):
                for key, value in (("trl_file", None), ("trl_file", " "), ("mode", None),
                                   ("mode", "synthetic"), ("world_size", None), ("world_size", wrong_world)):
                    with self.subTest(mode=mode, arm=index, key=key, value=value):
                        changed = arms.copy()
                        changed[index] = replace(arms[index], **{key: value})
                        verdict = self.evaluate(*changed, self.work)
                        self.assertEqual(verdict.status, "INVALID")
                        self.assertIn("missing_driver_identity", verdict.reasons)

    def test_mock_and_synthetic_measurements_can_omit_identity(self):
        self.assertEqual(self.evaluate(self.base, self.candidate, self.base).status, "PASS")
        self.spec.mode = "synthetic"
        base = replace(self.base, from_driver=True, trl_file="")
        self.assertEqual(self.evaluate(base, replace(base, tokens_per_s=120), base).status, "PASS")

    def test_control_source_checked_without_overlay_and_through_symlinks(self):
        other = self.root / "repo-other"
        other.mkdir()
        link = self.repo / "linked"
        link.symlink_to(other, target_is_directory=True)
        for source in (other, link):
            wrong = replace(self.base, trl_file=str(source / "trl/__init__.py"))
            for first, last in ((wrong, self.base), (self.base, wrong)):
                verdict = self.evaluate(first, self.candidate, last)
                self.assertEqual(verdict.status, "INVALID")
                self.assertIn("control_trl_source_mismatch", verdict.reasons)

    def _assert_cuda_kernel_dtype(self, capability, bf16_ok, expected):
        args = bench_driver.parse_args([
            "--out", "unused", "--kernel", "torch", "--max-steps", "1",
            "--max-completion-length", "1",
        ])
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                torch, trl = MagicMock(), MagicMock()
                trl.__file__ = str(self.repo / "trl/__init__.py")
                torch.cuda.is_available.return_value = True
                probe = torch.cuda.is_bf16_supported
                probe.return_value = bf16_ok
                if legacy:
                    probe.side_effect = TypeError
                    torch.cuda.get_device_capability.return_value = capability
                with patch.dict(sys.modules, torch=torch, trl=trl):
                    bench_driver.kernel_bench(args)
                probe.assert_called_once_with(including_emulation=False)
                if not legacy:
                    torch.cuda.get_device_capability.assert_not_called()
                for allocate in (torch.nn.Linear, torch.randn):
                    self.assertIs(allocate.call_args.kwargs["dtype"], getattr(torch, expected))

    def test_kernel_bench_uses_bfloat16_with_native_support(self):
        self._assert_cuda_kernel_dtype((8, 0), True, "bfloat16")

    def test_kernel_bench_uses_float16_without_native_support(self):
        self._assert_cuda_kernel_dtype((6, 1), False, "float16")

    def test_only_explicitly_requested_torch_fallback_is_valid(self):
        self.spec.mode = "kernel-bench"
        candidate = replace(self.candidate, kernel_used="torch_fallback")
        verdict = self.evaluate(self.base, candidate, self.base)
        self.assertEqual(verdict.status, "INVALID")
        self.assertIn("kernel_fallback", verdict.reasons)
        self.spec.kernel = "torch_fallback"
        command = evaluator._driver_command(self.spec, self.work / "metrics.json")
        args = bench_driver.parse_args(command[command.index("--mode"):])
        self.assertEqual(bench_driver.select_kernels(args.kernel, True)[2], "torch_fallback")
        self.assertEqual(self.evaluate(self.base, candidate, self.base).status, "PASS")

    @patch.object(loop, "record_run_snapshot")
    @patch.object(loop, "run_trl_subprocess")
    def test_populated_run_refused_before_snapshot_baseline_or_proposal(self, driver, snapshot):
        propose = Mock()
        for name in ("env_snapshot.json", "journal.jsonl", "summary.json", "monitor.json", "traces"):
            with self.subTest(name=name):
                work = self.root / f"run-with-{name}"
                work.mkdir()
                path = work / name
                if name == "traces":
                    path.mkdir()
                else:
                    path.write_text("original")
                with self.assertRaises(FileExistsError) as error:
                    loop.run_grpo_loop(self.spec, work, propose)
                self.assertEqual(str(error.exception), f"run directory already populated: {work}")
                self.assertEqual(list(work.iterdir()), [path])
                if name != "traces":
                    self.assertEqual(path.read_text(), "original")
        snapshot.assert_not_called()
        driver.assert_not_called()
        propose.assert_not_called()

    def test_proposer_defers_trace_creation_and_preserves_first_attempt(self):
        traces = self.work / "traces"
        answer = dict(name="p", target_file=self.target, edits=[dict(old="1", new="2")])
        with patch.object(transport, "complete", return_value=json.dumps(answer)) as complete:
            propose = loop.astra_proposer(self.root, self.repo, trace_dir=traces)
            self.assertFalse(self.work.exists())
            propose(1, [], (self.target,))
            trace = traces / "api_round_01_attempt_01.json"
            original = trace.read_bytes()
            retry = loop.astra_proposer(self.root, self.repo, trace_dir=traces)
            with self.assertRaises(FileExistsError):
                retry(1, [], (self.target,))
            complete.assert_called_once()
            self.assertEqual(trace.read_bytes(), original)

    def test_trainer_retains_only_finite_gradient_samples(self):
        train = self.root / "train.jsonl"
        train.write_text('{"prompt":"Hello"}\n')
        args = bench_driver.parse_args([
            "--mode", "grpo-trainer", "--train-file", str(train),
            "--model-dir", "model", "--out", str(self.work / "metrics.json"),
        ])
        torch, trl = MagicMock(), MagicMock()
        trl.__file__ = str(self.repo / "trl/__init__.py")
        trl.GRPOTrainer.return_value.is_world_process_zero.return_value = True
        state = trl.GRPOTrainer.return_value.state
        state.global_step = 4
        state.log_history = [
            {"loss": 1, "num_tokens": 100, "grad_norm": value}
            for value in (math.nan, 2, math.inf, 0)
        ]
        with patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()):
            data = bench_driver.grpo_trainer(args)
        self.assertEqual(data["grad_norms"], [2.0, 0.0])
        self.assertEqual(data["grad_norm"], 0.0)
        self.assertEqual(data["nonzero_grad_steps"], 1)

    def test_zero_grad_collapse_requires_two_positive_controls_and_multiple_steps(self):
        self.spec.max_steps = 2
        first = replace(self.base, grad_norm=2)
        last = replace(self.base, grad_norm=0, nonzero_grad_steps=1)
        for evidence in (dict(nonzero_grad_steps=0), dict(grad_norms=[0, 0])):
            candidate = replace(self.candidate, steps_completed=2, grad_norm=0, **evidence)
            verdict = self.evaluate(first, candidate, last)
            self.assertEqual(verdict.status, "INVALID")
            self.assertFalse(verdict.correctness_ok)
            self.assertIn("zero_grad_collapse", verdict.reasons)
            inactive = replace(last, nonzero_grad_steps=0)
            self.assertEqual(self.evaluate(first, candidate, inactive).status, "PASS")
            self.assertEqual(self.evaluate(inactive, candidate, last).status, "PASS")
        self.spec.max_steps = 1
        single = replace(self.candidate, steps_completed=1, grad_norm=0, nonzero_grad_steps=0)
        self.assertEqual(self.evaluate(first, single, last).status, "PASS")

    def test_final_zero_alone_does_not_prove_collapse(self):
        control = replace(self.base, grad_norm=2)
        for norms, count in ((None, None), ([], None), ([1.0, 0.0], None), ([1.0, 0.0], 1)):
            candidate = replace(self.candidate, grad_norm=0, grad_norms=norms, nonzero_grad_steps=count)
            self.assertEqual(self.evaluate(control, candidate, control).status, "PASS")
