"""Regression fixtures for production driver receipts. No GPU or external calls."""

from dataclasses import fields, replace
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from agent_framework.pilots.grpo_loop import bench_driver, evaluator as grpo
from agent_framework.pilots.transformers_loop import evaluator as decode


class DriverReceipts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.repo = self.root / "source"
        self.overlay = self.root / "overlay"
        self.spec = grpo.GrpoWorkloadSpec("model", "data", str(self.repo), "python",
                                         devices=("0", "1"), mode="grpo-trainer")

    def sample(self, candidate=False, *, seconds=1.):
        source = self.overlay if candidate else self.repo
        rows = [dict(rank=i, device=f"cuda:{i}", param_dtype="torch.float32", steps=4,
                     peak_mem_mib=80, elapsed_s=4 * seconds, step_wall_times_s=[seconds] * 4)
                for i in range(2)]
        counts = dict(source="num_tokens", tokens=400, cumulative_tokens=[100, 200, 300, 400],
                      steady_source="num_tokens_delta", steady_tokens=300, steady_steps=3)
        return grpo.GrpoMeasurement(
            100 / seconds, seconds * 1000, 80, 1., [1.] * 4, 4,
            grad_norm=1., grad_norms=[1.] * 4, reward_curve=[.5] * 4,
            trl_file=str(source / "trl/__init__.py"), world_size=2, mode="grpo-trainer",
            kernel_used="grpo-trainer", device="cuda:0", dtype="torch.bfloat16",
            param_dtype="torch.float32", from_driver=True, input_sha256="a" * 64,
            logged_steps=[1, 2, 3, 4], rank_evidence=rows, token_accounting=counts,
            steady_tokens_per_s=100 / seconds, steady_step_times_s=[seconds] * 3,
            step_wall_times_s=[seconds] * 4, wall_time_s=seconds * 4,
        )

    def judge(self, base, candidate):
        arms = Mock(side_effect=[base, candidate, base])
        return grpo.evaluate_grpo_bcb(self.spec, arms, self.overlay)

    def test_single_gpu_trainer_resolves_unindexed_cuda_device(self):
        train = self.root / "train.jsonl"
        train.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(8)))
        args = bench_driver.parse_args(["--mode", self.spec.mode, "--model-dir", "model",
                                        "--train-file", str(train), "--out", str(self.root / "out")])
        torch, trl = MagicMock(), MagicMock()
        torch.cuda.current_device.return_value = 0
        torch.cuda.max_memory_allocated.return_value = 80 * 2**20
        trl.__file__ = str(self.repo / "trl/__init__.py")
        trainer = trl.GRPOTrainer.return_value
        device = MagicMock(type="cuda", index=None)
        device.__str__.return_value = "cuda"
        trainer.accelerator.device = device
        trainer.model.module.dtype = "torch.float32"
        trainer.state.global_step = 4
        trainer.state.log_history = [
            dict(step=i, loss=1., grad_norm=1., reward=.5, num_tokens=100 * i) for i in range(1, 5)
        ]
        callback = Mock(step_wall_times_s=[1.] * 4, early_stopped_steady=False)
        with (patch.dict(os.environ, WORLD_SIZE="1", RANK="0"),
              patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()),
              patch.object(bench_driver, "_steady_callback", return_value=callback),
              patch.object(bench_driver.time, "perf_counter", side_effect=[0., 4.])):
            payload = bench_driver.grpo_trainer(args)
        self.assertEqual(payload["device"], "cuda:0")
        self.assertEqual(payload["rank_evidence"][0]["device"], "cuda:0")
        measurement = grpo.GrpoMeasurement(**{
            f.name: payload[f.name] for f in fields(grpo.GrpoMeasurement) if f.name in payload
        })
        self.assertEqual(list(grpo._training_receipt_errors(replace(self.spec, devices=("0",)), measurement)), [])

    def test_redistributing_work_after_warmup_cannot_create_speedup(self):
        base, other = self.sample(), self.sample(True)
        for counts in ([70, 180, 290, 400], [100, 180, 300, 400]):
            candidate = replace(other, steady_tokens_per_s=(400-counts[0]) / 3,
                                token_accounting=dict(other.token_accounting, cumulative_tokens=counts,
                                                      steady_tokens=400-counts[0]))
            verdict = self.judge(base, candidate)
            self.assertIn("token_trajectory_mismatch", verdict.reasons)
            self.assertNotEqual(verdict.status, "PASS")
            self.assertEqual(verdict.overall_speedup, 1.)

    def test_no_legacy_fallback_for_partial_driver_receipts(self):
        b, c = self.sample(), self.sample(True, seconds=.8)
        self.assertEqual(self.judge(b, c).status, "PASS")
        for field in ("input_sha256", "param_dtype", "reward_curve", "rank_evidence", "wall_time_s",
                      "logged_steps", "step_wall_times_s", "steady_step_times_s"):
            with self.subTest(field=field):
                result = self.judge(replace(b, **{field: None}), replace(c, **{field: None}))
                self.assertEqual(result.status, "INVALID", result.reasons)
        partial = replace(c, rank_evidence=[c.rank_evidence[0], dict(c.rank_evidence[1], step_wall_times_s=[])])
        self.assertIn("invalid_rank_evidence", self.judge(b, partial).reasons)
        bad = replace(c, rank_evidence=[c.rank_evidence[0], dict(c.rank_evidence[1], step_wall_times_s=[1.] * 4)])
        self.assertIn("invalid_rank_evidence", self.judge(b, bad).reasons)

    def test_counter_and_step_claims_must_match(self):
        b, c = self.sample(), self.sample(True)
        variants = [
            dict(logged_steps=[1, 2, 2, 4]),
            dict(token_accounting=dict(c.token_accounting, cumulative_tokens=[100, 300, 500, 700])),
            dict(token_accounting=dict(c.token_accounting, cumulative_tokens=[100, 300, 200, 400])),
            dict(token_accounting=dict(c.token_accounting, steady_tokens=600)),
            dict(token_accounting=dict(c.token_accounting, tokens=800)),
            dict(steady_tokens_per_s=200),
        ]
        for change in variants:
            with self.subTest(change=change):
                m = replace(c, **change)
                self.assertTrue(grpo._receipt_errors(self.spec, m, self.overlay))
                self.assertEqual(self.judge(b, m).status, "INVALID")

    def test_no_signal_fails_before_proposals(self):
        sample = self.sample()
        grpo.validate_baseline(self.spec, sample)
        # A zero mean reward alone says little about within-group variance.
        zeros = replace(sample, reward_curve=[0.] * 4)
        grpo.validate_baseline(self.spec, zeros)
        with self.assertRaisesRegex(ValueError, "no_training_signal"):
            grpo.validate_baseline(self.spec, replace(zeros, grad_norm=0., grad_norms=[0.] * 4))

    def test_worker_cannot_disable_receipt_validation(self):
        work = self.root / "worker"

        def driver(*args, **kwargs):
            payload = dict(vars(self.sample()), from_driver=False, receipt_errors=[])
            for key in ("input_sha256", "rank_evidence", "reward_curve", "param_dtype", "wall_time_s"):
                payload.pop(key)
            (work / "metrics.json").write_text(json.dumps(payload))

        with (patch.object(grpo, "isolated", return_value=True),
              patch.object(grpo, "discover_installed_package", return_value=None),
              patch("agent_framework.pilots.worker_launch._gpu_inventory",
                    return_value=[("GPU-a", "0"), ("GPU-b", "1")]),
              patch.object(grpo.subprocess, "run", side_effect=driver)):
            result = grpo.run_trl_subprocess(self.spec, work)
        self.assertTrue(result.from_driver)
        self.assertTrue({"missing_execution_identity", "invalid_rank_evidence",
                         "incomplete_reward_evidence", "invalid_wall_rate"} <= set(result.receipt_errors))
        with self.assertRaisesRegex(ValueError, "invalid_rank_evidence"):
            grpo.validate_baseline(self.spec, result)

    def test_decode_device_proof_is_required_even_when_absent_everywhere(self):
        spec = decode.TransformersWorkloadSpec("model", "data", str(self.repo),
                                                devices=("0", "1"), device_map="auto")

        def trial(path):
            return decode.TransformersMeasurement(
                120 if path else 100, [[1, 2]] * 4, 1., 1., 80, "torch.bfloat16", "d" * 64,
                str((path or self.repo) / "transformers/__init__.py"), from_driver=True, device="cuda:0")

        result = decode.evaluate_transformers_bcb(spec, trial, self.overlay)
        self.assertEqual(result.status, "INVALID")
        self.assertIn("invalid_device_evidence", result.reasons)


if __name__ == "__main__":
    unittest.main()
