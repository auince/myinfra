"""Unit tests for decoupled vllm_serve speed + teacher-forcing prompt_logprobs verification."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from agent_framework.pilots.adapters.base import DriverAdapter
from agent_framework.pilots.adapters.open_eval import Serving, ServingWorkload, compare_teacher_forcing
from agent_framework.pilots.eval_drivers import vllm_serve_driver as driver
from agent_framework.pilots.eval_drivers.workloads import SERVING_TF_NUM_SEQS


class _FakeLogprob:
    def __init__(self, logprob):
        self.logprob = logprob


class _FlatLike:
    """Minimal stand-in for vllm.logprobs.FlatLogprobs supporting integer indexing."""

    def __init__(self, rows):
        self._rows = rows

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]


class _FakeEngine:
    def __init__(self, arm, *, jitter=0.0, diverge_on=None, use_flat=False, drop_tf=False):
        self.arm = arm
        self.jitter = jitter
        self.diverge_on = diverge_on
        self.use_flat = use_flat
        self.drop_tf = drop_tf
        self._queue = []

    def add_request(self, key, prompt, params):
        self._queue.append((key, list(prompt["prompt_token_ids"])))

    def step(self):
        results = []
        for key, full in self._queue:
            rows = [None]
            for pos in range(1, len(full)):
                tid = full[pos]
                if self.arm == self.diverge_on and pos == len(full) - 1:
                    d = {tid: _FakeLogprob(-4.2), 901: _FakeLogprob(-0.05), 902: _FakeLogprob(-3.5),
                         903: _FakeLogprob(-4.0), 904: _FakeLogprob(-4.1)}
                else:
                    delta = self.jitter if self.arm == "c" else 0.0
                    d = {tid: _FakeLogprob(-0.08 - delta), 901: _FakeLogprob(-2.8 + delta * 0.5),
                         902: _FakeLogprob(-3.9), 903: _FakeLogprob(-4.4), 904: _FakeLogprob(-4.9)}
                rows.append(d)
            lps = _FlatLike(rows) if self.use_flat else rows
            results.append(NS(request_id=key, finished=True, prompt_logprobs=lps))
        self._queue.clear()
        return results


def _make_tf(ref_digest="abc123", *, lp_delta=0.0, flip_top1=False):
    toks = []
    for pos in range(4, 12):
        if flip_top1 and pos == 7:
            toks.append([pos, 10 + pos, -4.5, [901, 902, 903, 904, 905], [-0.03, -3.5, -4.0, -4.2, -4.4]])
        else:
            toks.append([
                pos,
                10 + pos,
                round(-0.1 + lp_delta, 6),
                [10 + pos, 901, 902, 903, 904],
                [round(-0.1 + lp_delta, 6), -2.5, -3.5, -4.2, -4.8],
            ])
    return {
        "version": 1,
        "reference_digest": ref_digest,
        "top_k": 5,
        "num_sequences": 1,
        "num_tokens": len(toks),
        "sequences": [{"request_id": "0", "prompt_len": 4, "gen_len": len(toks), "tokens": toks}],
    }


class TeacherForcingVerificationTests(unittest.TestCase):
    def test_select_and_verify_reference_sequences(self):
        inputs = [[i, i + 1] for i in range(40)]
        outputs = {str(i): [10, 20, 30] for i in range(40)}
        payload = driver.select_reference_sequences(inputs, outputs, max_model_len=16)
        self.assertEqual(len(payload["sequences"]), SERVING_TF_NUM_SEQS)
        self.assertEqual(payload["sequences"][0]["request_id"], "0")
        self.assertEqual(payload["sequences"][-1]["request_id"], "39")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference_sequences.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = driver.load_and_verify_reference_sequences(path, inputs, max_model_len=16)
            self.assertEqual(loaded["reference_digest"], payload["reference_digest"])

            tampered = dict(payload, reference_digest="deadbeef")
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                driver.load_and_verify_reference_sequences(path, inputs, max_model_len=16)

            wrong_inputs = [[99, 99]] + inputs[1:]
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                driver.load_and_verify_reference_sequences(path, wrong_inputs, max_model_len=16)

    def test_compare_teacher_forcing_thresholds(self):
        ref = _make_tf()
        identical = compare_teacher_forcing(ref, _make_tf())
        self.assertTrue(identical["passed"])
        self.assertEqual(identical["mean_kl"], 0.0)
        self.assertEqual(identical["bidir_topk"], 1.0)

        tiny_jitter = compare_teacher_forcing(ref, _make_tf(lp_delta=-0.002))
        self.assertTrue(tiny_jitter["passed"])
        self.assertLess(tiny_jitter["mean_kl"], 1e-4)

        bad_shift = compare_teacher_forcing(ref, _make_tf(flip_top1=True))
        self.assertFalse(bad_shift["passed"])
        self.assertGreater(bad_shift["mean_kl"], 0.01)
        self.assertEqual(bad_shift["worst_token"]["pos"], 7)

        with self.assertRaisesRegex(ValueError, "reference_digest mismatch"):
            compare_teacher_forcing(ref, _make_tf(ref_digest="other"))

    def test_serving_assessment_contract_describes_teacher_forcing(self):
        spec = ServingWorkload(".", ".", ".")
        contract = Serving().assessment_contract(spec)
        self.assertEqual(contract["verification_mode"], "decoupled_speed_and_teacher_forcing_logprobs")
        self.assertEqual(contract["teacher_forcing"]["top_k"], 5)
        self.assertEqual(contract["quality"]["exact"], ["inputs"])
        self.assertIn("output_tokens", contract["quality"]["close_relative"])

    def _run_bcb_scenario(
        self,
        *,
        candidate_flip_conc4=False,
        candidate_tokens=None,
        candidate_speedup_s=1.0,
        tf_jitter=0.0,
        diverge_on=None,
        use_flat=False,
        drop_c_tf=False,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            serving = Serving()
            spec = ServingWorkload(root, root, root, devices=("0",))
            seen_extra = {}

            def fake_replay(engine, params, prompts, limit):
                gen_len = 10
                if engine.arm == "c" and candidate_tokens is not None:
                    gen_len = candidate_tokens
                outputs = {str(i): [10 + (k % 5) for k in range(gen_len)] for i in range(len(prompts))}
                if engine.arm == "c" and candidate_flip_conc4 and limit == 4:
                    # Flip a token in free generation on conc=4 without changing token count.
                    outputs["0"][3] = 77
                secs = candidate_speedup_s if engine.arm == "c" else 1.2
                return outputs, secs, [5.0] * len(prompts), [2.0] * len(prompts)

            def fake_run_arm(self_adapter, sp, work_dir, overlay, **kwargs):
                arm = Path(work_dir).name
                seen_extra[arm] = kwargs.get("extra_readonly", ())
                extra_cli = kwargs.get("extra_cli", ())
                ref = (
                    Path(extra_cli[extra_cli.index("--reference-outputs") + 1])
                    if "--reference-outputs" in extra_cli
                    else None
                )
                args = NS(device="cuda:0", stage=1, data=sp.data, model=sp.model,
                          out=Path(work_dir) / "metrics.json", reference_outputs=ref)
                row = driver.run(args)
                if drop_c_tf and arm == "c":
                    (Path(work_dir) / "teacher_forcing_logprobs.json").unlink()
                return dict(row, device=args.device)

            fake_vllm = NS(SamplingParams=NS)
            fake_tr = NS(AutoTokenizer=NS(from_pretrained=lambda _: None))
            arms = iter(("b1", "c", "b2"))
            with (
                patch.dict(sys.modules, vllm=fake_vllm, transformers=fake_tr),
                patch("agent_framework.pilots.eval_drivers.common.capture_memory_breakdown", return_value={}),
                patch.object(driver, "prompts", return_value=[[i, i + 1] for i in range(128)]),
                patch.object(
                    driver, "build_engine",
                    side_effect=lambda pipeline, args: _FakeEngine(
                        args.out.parent.name, jitter=tf_jitter, diverge_on=diverge_on, use_flat=use_flat),
                ),
                patch.object(driver, "replay", side_effect=fake_replay),
                patch.object(DriverAdapter, "run_arm", fake_run_arm),
            ):
                verdict = serving.judge_bcb(
                    spec, lambda overlay: serving.run_arm(spec, root / next(arms), overlay), "overlay"
                )
            return verdict, seen_extra

    def test_conc4_flip_with_close_tf_logprobs_passes(self):
        verdict, seen_extra = self._run_bcb_scenario(
            candidate_flip_conc4=True, candidate_speedup_s=1.0, tf_jitter=0.002, use_flat=True
        )
        self.assertEqual(verdict["status"], "PASS")
        self.assertTrue(verdict["correctness_ok"])
        self.assertGreater(verdict["speedup"], 1.15)
        self.assertTrue(verdict["teacher_forcing"]["candidate"]["passed"])
        self.assertTrue(seen_extra["c"])
        self.assertTrue(seen_extra["b2"])
        self.assertFalse(seen_extra["b1"])

    def test_early_eos_rejected_by_output_token_band(self):
        verdict, _ = self._run_bcb_scenario(candidate_tokens=9, candidate_speedup_s=0.9)
        self.assertEqual(verdict["status"], "REJECT")
        self.assertIn("output_tokens_regression", verdict["reasons"])

    def test_tf_divergence_on_candidate_rejects(self):
        verdict, _ = self._run_bcb_scenario(diverge_on="c", candidate_speedup_s=1.0)
        self.assertEqual(verdict["status"], "REJECT")
        self.assertIn("teacher_forcing_logprobs_regression", verdict["reasons"])
        self.assertEqual(verdict["diagnostic"]["actual_arm"], "c")

    def test_tf_divergence_on_b2_marks_invalid(self):
        verdict, _ = self._run_bcb_scenario(diverge_on="b2", candidate_speedup_s=1.0)
        self.assertEqual(verdict["status"], "INVALID")
        self.assertIn("unstable_baseline", verdict["reasons"])
        self.assertEqual(verdict["diagnostic"]["actual_arm"], "b2")

    def test_missing_tf_sidecar_on_candidate_rejects(self):
        verdict, _ = self._run_bcb_scenario(drop_c_tf=True, candidate_speedup_s=1.0)
        self.assertEqual(verdict["status"], "REJECT")
        self.assertIn("teacher_forcing_missing", verdict["reasons"])

    def test_engine_death_watchdog_unblocks_dead_engine(self):
        import queue
        import threading

        q = queue.Queue()
        resources = NS(engine_dead=False)
        engine = NS(engine_core=NS(resources=resources, outputs_queue=q))

        def _kill_soon():
            resources.engine_dead = True

        timer = threading.Timer(0.05, _kill_soon)
        timer.start()
        try:
            with driver._engine_death_watchdog(engine, poll_s=0.02):
                item = q.get(timeout=2.0)
        finally:
            timer.cancel()
        self.assertIsInstance(item, RuntimeError)
        self.assertIn("EngineCore exited unexpectedly", str(item))

    def test_engine_death_watchdog_noop_when_alive_or_inproc(self):
        import queue

        # Engine without engine_core / resources / outputs_queue.
        with driver._engine_death_watchdog(NS(), poll_s=0.01):
            pass

        # Engine whose EngineCore remains alive.
        q = queue.Queue()
        engine = NS(engine_core=NS(resources=NS(engine_dead=False), outputs_queue=q))
        with driver._engine_death_watchdog(engine, poll_s=0.01):
            pass
        self.assertTrue(q.empty())

    def test_serving_workload_defaults_and_ttft_p95_tolerance(self):
        spec = ServingWorkload(".", ".", ".", min_speedup=1.02)
        self.assertEqual(spec.screen_min_speedup, 1.012)
        self.assertEqual(spec.max_ttft_p95_ratio, 1.08)

        serving = Serving()
        contract = serving.assessment_contract(spec)
        self.assertEqual(contract["quality"]["max_ttft_p95_ratio"], 1.08)

        def _row(ttft4, tpot4, rate=102.5):
            return {
                "inputs": "fp",
                "output_tokens": 1000,
                "1_output_tokens": 500,
                "4_output_tokens": 500,
                "1_ttft_p95_ms": 100.0,
                "4_ttft_p95_ms": ttft4,
                "1_tpot_p95_ms": 10.0,
                "4_tpot_p95_ms": tpot4,
                "output_tokens_per_s": rate,
            }

        b = _row(100.0, 10.0, rate=100.0)
        # +5.2% TTFT P95 is accepted (within 8%), TPOT unchanged.
        _, reasons_ok = serving.compare(spec, b, _row(105.2, 10.0), b)
        self.assertEqual(reasons_ok, [])
        # +10% TTFT P95 is still rejected.
        _, reasons_ttft = serving.compare(spec, b, _row(110.0, 10.0), b)
        self.assertIn("4_ttft_p95_ms_regression", reasons_ttft)
        # +6% TPOT P95 is still rejected (stays at 5%).
        _, reasons_tpot = serving.compare(spec, b, _row(100.0, 10.6), b)
        self.assertIn("4_tpot_p95_ms_regression", reasons_tpot)


if __name__ == "__main__":
    unittest.main()
