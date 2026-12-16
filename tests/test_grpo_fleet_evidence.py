"""Regression tests for GRPO trial evidence on heterogeneous sites."""

import hashlib
import json
import math
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

from agent_framework.pilots.grpo_loop import bench_driver, evaluator as e, loop


class FleetEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path.cwd()))).resolve()
        self.repo = self.root / "repo"
        self.target = "trl/kernels/logprob_entropy.py"
        self.other = "trl/kernels/chunked_logprob.py"
        (self.repo / self.target).parent.mkdir(parents=True)
        (self.repo / "trl/__init__.py").touch()
        for path in (self.target, self.other):
            (self.repo / path).write_text("tile = 1\n")
        self.spec = e.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, devices=("0",))
        self.base = e.GrpoMeasurement(100, 10, 1000, 1, [1] * 4, 4, grad_norm=3)

    def test_bind_kernel_to_the_actual_edit(self):
        self.assertEqual(e.bind_kernel_spec(self.spec, [self.target]).kernel, "logprob_entropy")
        self.assertEqual(e.bind_kernel_spec(self.spec, [self.other]).kernel, "chunked_logprob")
        self.assertEqual(e.bind_kernel_spec(self.spec, [self.target, self.other]).kernel, "both")
        self.assertEqual(self.spec.kernel, "auto")
        for kernel in ("chunked_logprob", "torch", "torch_fallback"):
            with self.assertRaises(ValueError):
                e.bind_kernel_spec(replace(self.spec, kernel=kernel), [self.target])
        for edits in ([], ["trl/kernels/not_measured.py"]):
            with self.assertRaises(ValueError):
                e.bind_kernel_spec(self.spec, edits)

    def test_auto_entropy_from_proposal_through_all_three_receipts(self):
        kernels = []
        def driver(command, *, cwd, env, **kwargs):
            kernels.append(command[command.index("--kernel") + 1])
            root = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            path = root / self.target
            proof = dict(calls=16, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            m = replace(self.base, tokens_per_s=120 if root != self.repo else 100,
                        device="cuda", dtype="torch.float16", shape=[8, 128, 2560, 151936],
                        trl_file=str(root / "trl/__init__.py"), world_size=1, mode="kernel-bench",
                        kernel_used="selective_log_softmax_and_entropy",
                        kernel_calls={"logprob_entropy": proof})
            (cwd / "metrics.json").write_text(json.dumps(vars(m)))

        with patch.object(loop, "record_run_snapshot", return_value={}), patch.object(
            e.subprocess, "run", side_effect=driver,
        ):
            result = loop.run_grpo_loop(
                self.spec, self.root / "trial", lambda *_: loop.GrpoProposal(
                    "entropy", self.target, [dict(old="1", new="2")],
                ), config=loop.GrpoLoopConfig(max_rounds=1),
            )
        self.assertEqual(kernels, ["logprob_entropy"] * 3)
        self.assertEqual(result.passes, 1, result.history)

    def test_unexecuted_or_wrong_module_is_invalid(self):
        path = self.repo / self.target
        proof = dict(calls=16, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        m = replace(self.base, device="cuda", dtype="torch.float16", shape=[8, 128, 2560, 151936],
                    kernel_used="selective_log_softmax_and_entropy", kernel_calls={"logprob_entropy": proof})
        self.assertEqual(e._receipt_errors(self.spec, m, self.repo), [])
        for change in (dict(calls=0), dict(path=str(self.repo / self.other)), dict(sha256="bad")):
            wrong = replace(m, kernel_calls={"logprob_entropy": {**proof, **change}})
            self.assertIn("kernel_execution_mismatch", e._receipt_errors(self.spec, wrong, self.repo))
        self.assertIn("missing_kernel_evidence", e._receipt_errors(self.spec, replace(m, kernel_calls={}), self.repo))

    def test_kernel_execution_signature_matches_across_arms(self):
        m = replace(self.base, device="cuda", dtype="torch.float16", shape=[8, 128, 2560, 151936],
                    kernel_used="selective_log_softmax_and_entropy")
        for key, value in (("kernel_used", "ChunkedLogProbFunction"), ("device", "cpu"),
                           ("dtype", "torch.float32"), ("shape", [8, 128, 64, 512])):
            for arm in range(3):
                arms = [m, replace(m, tokens_per_s=120), m]
                arms[arm] = replace(arms[arm], **{key: value})
                verdict = e.evaluate_grpo_bcb(self.spec, Mock(side_effect=arms))
                self.assertEqual(verdict.status, "INVALID")
                self.assertIn(key + "_mismatch", verdict.reasons)
        torch = replace(m, kernel_used="torch_fallback")
        for alias in ("torch", "torch_fallback"):
            verdict = e.evaluate_grpo_bcb(replace(self.spec, kernel=alias),
                Mock(side_effect=[torch, replace(torch, tokens_per_s=120), torch]))
            self.assertEqual(verdict.status, "PASS")

    def test_overall_score_invalid_despite_stable_steady_state(self):
        m = replace(self.base, steady_tokens_per_s=100)
        verdict = e.evaluate_grpo_bcb(replace(self.spec, mode="grpo-trainer"),
            Mock(side_effect=[m, replace(m, tokens_per_s=120, steady_tokens_per_s=110),
                              replace(m, tokens_per_s=50)]))
        self.assertEqual(verdict.status, "PASS")
        self.assertEqual((verdict.overall_drift, verdict.steady_drift), (0.5, 0))
        self.assertFalse(verdict.overall_valid)
        self.assertTrue(verdict.steady_valid)

    def test_trainer_token_and_gradient_evidence(self):
        train = self.root / "train.jsonl"
        train.write_text('{"prompt":"Hello"}\n')
        args = bench_driver.parse_args(["--mode", "grpo-trainer", "--model-dir", "model",
                                        "--train-file", str(train), "--out", str(self.root / "out")])
        torch, trl = MagicMock(), MagicMock()
        trl.__file__ = str(self.repo / "trl/__init__.py")
        trainer = trl.GRPOTrainer.return_value
        trainer.is_world_process_zero.return_value = True
        trainer.state.global_step = 4
        trainer.state.log_history = [
            dict(loss=0, grad_norm=g, num_tokens=(i + 1) * 400) for i, g in enumerate((3, math.nan, math.inf, 3))
        ]
        with patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()):
            data = bench_driver.grpo_trainer(args)
        self.assertEqual(data["nonfinite_grad_steps"], [2, 3])
        self.assertEqual(data["grad_norms"], [3, 3])
        self.assertEqual(data["token_accounting"]["source"], "num_tokens")
        spec = replace(self.spec, mode="grpo-trainer")
        m = replace(self.base, token_accounting=data["token_accounting"])
        for updates, reason in (
            (dict(nonfinite_grad_steps=data["nonfinite_grad_steps"]), "nonfinite_gradient"),
            (dict(missing_grad_steps=[1]), "missing_gradient"),
            (dict(token_accounting={"source": "completion_length_estimate"}), "token_accounting_mismatch"),
        ):
            verdict = e.evaluate_grpo_bcb(spec, Mock(side_effect=[m, replace(m, tokens_per_s=120, **updates), m]))
            self.assertEqual(verdict.status, "INVALID")
            self.assertIn(reason, verdict.reasons)

    def test_isolated_cwd_keeps_driver_importable_and_relative_paths_anchored(self):
        spec = replace(self.spec, mode="synthetic", trl_repo=os.path.relpath(self.repo))
        run = (self.root / "run").relative_to(Path.cwd().resolve())
        with patch.dict(os.environ, PYTHONPATH="."):
            measurement = e.run_trl_subprocess(spec, run)
        self.assertEqual(measurement.mode, "synthetic")
        self.assertEqual(measurement.receipt_errors, [])
        self.assertTrue((run / "metrics.json").is_file())
