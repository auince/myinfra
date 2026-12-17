"""Offline checks for timing, trajectory alignment, rank proof and full confirmation."""

import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import bench_driver as driver, evaluator as grpo
from agent_framework.pilots.transformers_loop import evaluator as decode


class TrainingEvidence(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.spec = grpo.GrpoWorkloadSpec("model", "data", str(self.root), "python",
                                         devices=("0",), mode="grpo-trainer",
                                         gradient_accumulation_steps=2)

    def arm(self, durations=(1., 1.), rewards=(.75,) * 4):
        """Two microsteps and one rollout per update. Elapsed time is deterministic."""
        tick = NS(now=0.)
        clock = lambda: tick.now

        class Trainer:
            def __init__(self, model, args, **kwargs):
                self.args = args
                self.model = NS(dtype="torch.float32")
                self.state = NS(global_step=0, max_steps=4, log_history=[])
                self.accelerator = NS(device="cuda:0", mixed_precision="fp16", wait_for_everyone=lambda: None)
                self.optimizer = self.create_optimizer()

            def is_world_process_zero(self):
                return True

            def add_callback(self, callback):
                self.callback = callback

            def create_optimizer(self):
                def step():
                    tick.now += .1
                return NS(step=step)

            def _generate_and_score_completions(self):
                tick.now += .1

            def training_step(self, index):
                if not index:
                    self._generate_and_score_completions()
                tick.now += durations[index] - (0 if index else .1)

            def train(self):
                control = NS(should_training_stop=False)
                for index in range(4):
                    self.callback.on_step_begin(self.args, self.state, control)
                    for microstep in range(self.args.gradient_accumulation_steps):
                        self.training_step(microstep)
                    self.optimizer.step()
                    self.state.global_step += 1
                    sample = dict(step=index + 1, loss=1., grad_norm=.5, reward=rewards[index], num_tokens=100 * (index+1))
                    self.state.log_history.append(sample)
                    self.callback.on_log(self.args, self.state, control, sample)
                return NS(training_loss=1.)

        trl = NS(__file__=str(self.root / "trl/__init__.py"), GRPOConfig=NS, GRPOTrainer=Trainer)
        cuda = NS(is_available=lambda: True, is_bf16_supported=lambda **kw: False, synchronize=lambda *a: None,
                  reset_peak_memory_stats=lambda *a: None, max_memory_allocated=lambda *a: 2**30)
        torch = NS(cuda=cuda, float16="torch.float16")
        args = driver.parse_args(grpo._driver_command(self.spec, self.root/"out")[4:])
        with (patch.dict(sys.modules, torch=torch, trl=trl, datasets=NS(Dataset=NS(from_dict=dict))),
              patch.dict(os.environ, RANK="0", WORLD_SIZE="1"),
              patch.object(driver, "load_training_columns", return_value={"prompt": ["x"]}),
              patch.object(driver, "time", NS(perf_counter=clock)),
              patch.object(driver, "_steady_callback", return_value=driver.SteadyStateEarlyStopCallback(
                  min_steady_steps=1, clock=clock))):
            result = grpo.GrpoMeasurement(mode=self.spec.mode, from_driver=True,
                                           **driver._train_grpo(args, self.root))
        self.assertEqual(grpo._receipt_errors(self.spec, result, self.root), [])
        return result

    def judge(self, base, candidate, rollback=None, spec=None):
        return grpo.evaluate_grpo_bcb(spec or self.spec, Mock(side_effect=[base, candidate, rollback or base]))

    def test_microstep_distribution_cannot_change_throughput(self):
        base = self.arm()
        shifted = self.arm((1.8, .2))
        self.assertAlmostEqual(base.wall_time_s, shifted.wall_time_s)
        self.assertEqual(shifted.profile["phase_calls"]["train_step"], 8)
        self.assertEqual(shifted.profile["phase_basis"], "update")
        self.assertAlmostEqual(shifted.profile["steady_step_s"], 2.1)
        self.assertAlmostEqual(shifted.steady_step_time_ms, 2100)
        result = self.judge(base, shifted)
        self.assertEqual(result.status, "REJECT")
        self.assertAlmostEqual(result.speedup, 1.)
        self.assertEqual(self.judge(base, self.arm((.8, .8))).status, "PASS")

    def test_reward_and_intermediate_updates(self):
        base, fast = self.arm(), self.arm((.8, .8))
        for change, reason in (
                (dict(reward_curve=[.75, .25, .75, .75]), "reward_regression"),
                (dict(loss_curve=[1., 1., 3., 1.]), "loss_mismatch"),
                (dict(grad_norms=[.5, 20., .5, .5]), "grad_mismatch")):
            bad = replace(fast, **change)
            result = self.judge(base, bad)
            self.assertEqual(result.status, "REJECT", result.reasons)
            self.assertIn(reason, result.reasons)
            self.assertFalse(result.correctness_ok)
            unstable = self.judge(base, fast, replace(base, **change))
            self.assertEqual(unstable.status, "INVALID")
            self.assertTrue(any(r.startswith("unstable_control_") for r in unstable.reasons))
        tolerated = replace(fast, reward_curve=[.70] * 4)
        self.assertEqual(self.judge(base, tolerated, spec=replace(self.spec, max_reward_drop=.06)).status, "PASS")

    def test_zero_signal_or_changed_input_not_valid_training(self):
        base, fast = self.arm(), self.arm((.8, .8))
        missing = dict(grad_norm=0., grad_norms=[0.] * 4, nonzero_grad_steps=0, reward_curve=[0.] * 4)
        verdict = self.judge(replace(base, **missing), replace(fast, **missing))
        self.assertEqual(verdict.status, "INVALID")
        self.assertIn("no_training_signal", verdict.reasons)
        for field, value in (("param_dtype", "torch.float16"), ("input_sha256", "b" * 64)):
            changed = replace(fast, **{field: value})
            self.assertIn(field + "_mismatch", self.judge(base, changed).reasons)

    def test_early_stop_aligns_time_and_quality(self):
        base, fast = self.arm(), self.arm((.8, .8))
        baseline = replace(base, early_stopped_steady=True)
        times = fast.step_wall_times_s + [20.]
        elapsed = sum(times)
        extra = dict(fast.rank_evidence[0], steps=5, elapsed_s=elapsed, step_wall_times_s=times)
        five = replace(fast, steps_completed=5, logged_steps=[1, 2, 3, 4, 5],
                       loss_curve=[1.] * 4 + [.3], final_loss=.3,
                       grad_norms=[.5] * 4 + [.1], grad_norm=.1, reward_curve=[.75] * 4 + [.2],
                       tokens_per_s=500 / elapsed, wall_time_s=elapsed, step_time_ms=elapsed * 200,
                       step_wall_times_s=times, rank_evidence=[extra], steady_step_times_s=times[1:],
                       steady_tokens_per_s=400 / sum(times[1:]), steady_steps_observed=4,
                       token_accounting=dict(fast.token_accounting, cumulative_tokens=[100, 200, 300, 400, 500],
                                             tokens=500, steady_tokens=400, steady_steps=4))
        spec = replace(self.spec, max_steps=5, early_stop_steady=True, min_steady_steps=3)
        result = self.judge(baseline, five, spec=spec)
        self.assertEqual(result.status, "PASS", result.reasons)
        self.assertEqual(result.compared_steps, 4)
        self.assertAlmostEqual(result.speedup, 2.1 / 1.7)
        incomplete = replace(five, token_accounting=dict(five.token_accounting, cumulative_tokens=[]))
        self.assertIn("incomplete_steady_evidence", self.judge(baseline, incomplete, spec=spec).reasons)

    def test_all_rank_memory_and_effective_dtype(self):
        base = self.arm()
        self.assertEqual((base.dtype, base.param_dtype), ("torch.float16", "torch.float32"))
        spec = replace(self.spec, devices=("3", "7"))
        row, = base.rank_evidence
        larger = dict(row, rank=1, device="cuda:1", peak_mem_mib=2048.)
        sample = replace(base, rank_evidence=[row, larger], world_size=2)
        self.assertIn("invalid_rank_evidence", grpo._receipt_errors(spec, sample, self.root))
        self.assertEqual(grpo._receipt_errors(spec, replace(sample, peak_mem_mib=2048.), self.root), [])
        self.assertIn("invalid_rank_evidence", grpo._receipt_errors(spec, base, self.root))

    def test_critical_worker_and_complete_steps_define_rate(self):
        base, fast = self.arm(), self.arm((.8, .8))
        spec = replace(self.spec, devices=("2", "3"))
        second = dict(base.rank_evidence[0], device="cuda:1", rank=1)
        pair = replace(base, world_size=2, rank_evidence=[base.rank_evidence[0], second])
        uneven = replace(fast, world_size=2, rank_evidence=[fast.rank_evidence[0], second],
                         wall_time_s=base.wall_time_s, tokens_per_s=base.tokens_per_s,
                         step_time_ms=base.step_time_ms)
        verdict = self.judge(pair, uneven, spec=spec)
        self.assertEqual(verdict.status, "REJECT")
        self.assertAlmostEqual(verdict.speedup, 1.)
        self.assertAlmostEqual(verdict.overall_speedup, 1.)

    def test_configured_geometry_is_authoritative(self):
        spec = replace(self.spec, mode="kernel-bench", kernel="torch", hidden_size=96, vocab_size=384)
        args = driver.parse_args(grpo._driver_command(spec, self.root / "out")[4:])
        self.assertEqual((args.hidden_size, args.vocab_size), (96, 384))
        sample = replace(self.arm(), kernel_used="torch_fallback", shape=[8, 128, 96, 384])
        self.assertEqual(grpo._receipt_errors(spec, sample, self.root), [])

    def test_full_decode_coverage_and_device_proof(self):
        first = decode.TransformersWorkloadSpec("model", "data", str(self.root), confirm_num_prompts=128)
        spec = first.confirmation()
        for contract in [first.assessment_contract(), self.spec.assessment_contract()]:
            self.assertNotIn(str(self.root), json.dumps(contract))
            self.assertIn("primary_metric", contract)
        self.assertEqual(first.assessment_contract()["coverage"]["full_confirmation_prompts"], 128)
        self.assertFalse(spec.early_stop_steady)
        short = replace(first, confirm_max_new_tokens=48, confirm_min_new_tokens=8).confirmation()
        self.assertEqual((short.min_new_tokens, short.max_new_tokens), (8, 48))
        row = decode.TransformersMeasurement(
            100, [[1] * 512] * 4, 1., 1., 256, "torch.float16", "a" * 64,
            str(self.root / "transformers/__init__.py"), from_driver=True, device="cuda:0",
            placement={"a": "cuda:0", "b": "cuda:1"}, peak_by_device_mib={"cuda:0": 256})
        self.assertIn("invalid_token_ids", list(decode._errors(spec, row, self.root)))
        self.assertIn("invalid_device_evidence", list(decode._errors(spec, row, self.root)))
        complete = replace(row, token_ids=[[1] * 512] * 128, peak_by_device_mib={"cuda:0": 256, "cuda:1": 192})
        self.assertEqual(list(decode._errors(replace(spec, devices=("2", "3")), complete, self.root)), [])

    def test_effective_generation_inputs_are_scoped_and_optional(self):
        class Model:
            config = NS(use_cache=False)

            def prepare_inputs_for_generation(self, values):
                return values

        model = Model()
        trainer = NS(model=model, state=NS(global_step=3))
        records = []
        with self.assertRaisesRegex(RuntimeError, "generation"):
            with driver._observe_generation_inputs(trainer, records):
                values = dict(use_cache=True, past_key_values=object())
                self.assertIs(model.prepare_inputs_for_generation(values), values)
                model.prepare_inputs_for_generation({})
                model.prepare_inputs_for_generation(dict(use_cache=False))
                raise RuntimeError("generation")
        self.assertNotIn("prepare_inputs_for_generation", vars(model))
        self.assertEqual(records[0], dict(update=4, status="observed", calls=3, cache_enabled=1,
                                         cache_disabled=1, cache_unspecified=1, past_supplied=1,
                                         config_before=False, config_after=False))
        with driver._observe_generation_inputs(trainer, records):
            pass
        with driver._observe_generation_inputs(NS(), records):
            pass
        self.assertEqual([r["status"] for r in records], ["observed", "unobserved", "unavailable"])
        json.dumps(records, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
