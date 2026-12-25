"""Evidence invariants. No network, accelerator or model downloads."""
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

from agent_framework.pilots.adapters.base import Workload
from agent_framework.pilots.adapters.open_eval import Evaluation, Food, Retrieval, SFT, Serving
from agent_framework.pilots.adapters.whisper_asr import WhisperAdapter, WhisperWorkloadSpec
from agent_framework.pilots.eval_drivers import sft_lora_driver as sft, vllm_serve_driver as serve
from agent_framework.pilots.eval_drivers.common import digest
from agent_framework.pilots.eval_drivers.evidence import observe_updates
from agent_framework.pilots.vision_pilot import yolo_driver as yolo
from agent_framework.pilots.vision_pilot.pilot import VisionWorkloadSpec


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.spec = Workload(self.root, self.root, self.root, devices=())

    def test_all_contracts_have_both_stage_counts_and_units(self):
        for adapter in Food(), Retrieval(), SFT(), Serving():
            contract = adapter.assessment_contract(self.spec)
            self.assertTrue(contract["unit"])
            self.assertEqual(contract["primary_metric"], adapter.rate)
            self.assertNotEqual(contract["stages"]["stage1_screen"], contract["stages"]["stage2_realistic"])
            json.dumps(contract, allow_nan=False)

    def test_unseen_task_has_the_same_drift_and_quality_rules(self):
        class Task(Evaluation):
            rate = "runs"
            unit = "runs/s"
            absolute = ("fidelity",)
            relative = ("distance",)
            expected = lambda self, stage: {}
            units = lambda self, row: 100

        def judge(rates, fidelity=(.8, .8, .8)):
            receipts = iter(dict(device="cpu", inputs="sample", runs=r, elapsed_s=100 / r,
                                 distance=1., fidelity=f) for r, f in zip(rates, fidelity))
            return Task().judge_bcb(self.spec, lambda _: next(receipts), "overlay")

        valid = judge([100, 110, 101], [.8, .9, .8])
        self.assertEqual((valid["status"], valid["candidate_metric"], valid["metric_unit"]),
                         ("PASS", 110, "runs/s"))
        for rates in ([100, 109, 109], [109, 109, 100], [100, 110, 109]):
            inconclusive = judge(rates)
            self.assertEqual(inconclusive["status"], "INVALID")
            self.assertIn("inconclusive_speedup", inconclusive["reasons"])
        self.assertEqual(judge([100, 130, 140])["unstable_fields"], ["runs"])
        self.assertEqual(judge([100, 130, 140])["status"], "INVALID")
        self.assertEqual(judge([100, 130, 100], [.8, .7, .8])["status"], "REJECT")

    def test_no_inflation_of_quality_margin(self):
        food = Food()
        counts = food.expected(1)
        images = sum(counts["batches"])
        rows = iter(dict(counts, inputs="same", device="cpu", images_per_s=rate,
                         elapsed_s=images / rate, loss=1., train_loss=1., top1=correct / 202)
                    for rate, correct in [(90, 90), (100, 60), (90, 70)])
        result = food.judge_bcb(self.spec, lambda _: next(rows), "overlay")
        self.assertEqual(result["status"], "INVALID")
        self.assertIn("top1", result["unstable_fields"])
        self.assertFalse(result["metric_comparisons"]["top1"]["passed"])

    def test_order_is_part_of_the_work(self):
        self.assertNotEqual(digest({"a": "b", "c": "d"}), digest({"c": "d", "a": "b"}))

    def test_audio_confirmation_default_and_long_clip(self):
        manifest = self.root / "clips"
        with manifest.open("w") as stream:
            for i in range(20):
                (self.root / str(i)).write_text(str(i))
                print(json.dumps(dict(id=str(i), text="word", path=str(i))), file=stream)
        spec = WhisperWorkloadSpec(self.root, manifest, self.root / "0", devices=()).confirmation()
        self.assertEqual(spec.num_clips, 20)

        def arm(path):
            times = [.5] * 19 + [6] if path else [1.] * 19 + [2]
            return dict(inputs="audio", device="cpu",
                        clips=[dict(id=str(i), text="word", processing_time_s=t,
                                    audio_duration_s=30 if i == 19 else 1) for i, t in enumerate(times)])

        verdict = WhisperAdapter().judge_bcb(spec, arm, "overlay")
        self.assertEqual(verdict["status"], "REJECT")
        self.assertEqual(verdict["p95_s"], .5)
        self.assertEqual(verdict["long_p95_s"], 6)
        self.assertEqual(verdict["reasons"], ["p95_regression"])
        verdict = WhisperAdapter().judge_bcb(
            spec, lambda path: dict(arm(None), inputs="changed" if path else "audio"), "overlay")
        self.assertIn("inputs_mismatch", verdict["reasons"])


class TrainingEvidenceTests(unittest.TestCase):
    class Tensor:
        def __init__(self, data):
            self.data = data

        def tolist(self):
            return self.data

        def detach(self):
            return self

        def clone(self):
            return type(self)([x.copy() for x in self.data])

    def test_metadata_is_not_a_unique_training_example(self):
        rows = [dict(messages=[dict(role="assistant", content="x" * size, message_id=i)])
                for i in range(8) for size in (300, 1200, 2100)]
        tok = NS(encode=lambda text, **kw: list(text.encode()))
        with patch.object(sft, "records", return_value=rows):
            with self.assertRaisesRegex(ValueError, "insufficient unique"):
                sft.sample(NS(data=None), tok, 8)

    def test_masked_batching_keeps_actual_counts(self):
        plan = sft.update_fingerprints([([1, 2], [-100, 2], 1), ([3], [3], 1)], 2)
        observed = [[(self.Tensor([[3, 0], [1, 2]]), self.Tensor([[3, -100], [-100, 2]]),
                      self.Tensor([[1, 0], [1, 1]]))]]
        self.assertEqual(sft.verify_updates(plan, observed), dict(
            verified_sequences=2, verified_updates=1, supervised_tokens=2, input_tokens=3, padding_tokens=1))
        observed[0][0][1].data[0][1] = 3
        with self.assertRaisesRegex(ValueError, "padding"):
            sft.verify_updates(plan, observed)

    def test_frozen_observer_catches_truncation_relabeling_and_replay(self):
        parameter = NS(requires_grad=True)
        hooks = {}

        def register(name):
            def install(hook, **unused):
                hooks[name] = hook
                return NS(remove=lambda: hooks.pop(name))
            return install

        torch_optim = NS(register_optimizer_step_post_hook=register("commit"))
        model = NS(parameters=lambda: [parameter], register_forward_pre_hook=register("model"))
        optimizer = NS(param_groups=[dict(params=[parameter])])
        planned = sft.update_fingerprints([([1, 2], [-100, 2], 1), ([3, 4], [-100, 4], 1)], 1)
        cases = [([1], [-100]), ([1, 2], [-100, 4]), ([3, 4], [-100, 4]), ([1, 2], [-100, 2])]
        for index, (ids, labels) in enumerate(cases):
            with self.subTest(index=index), patch.dict(sys.modules, {"torch.optim.optimizer": torch_optim}):
                with observe_updates(model, sft.capture_batch) as updates:
                    for x, y in [(ids, labels), ([3, 4], [-100, 4])]:
                        hooks["model"](model, (), dict(input_ids=self.Tensor([x]), labels=self.Tensor([y])))
                        hooks["commit"](optimizer, (), {})
                self.assertFalse(hooks)
                if index < 3:
                    with self.assertRaisesRegex(ValueError, "frozen update"):
                        sft.verify_updates(planned, updates)
                else:
                    self.assertEqual(sft.verify_updates(planned, updates)["supervised_tokens"], 2)
                    with self.assertRaisesRegex(ValueError, "update count"):
                        sft.verify_updates(planned, updates[:1])


class ServingAndDetectionTests(unittest.TestCase):
    def test_frozen_engine_contract(self):
        args = NS(device="cuda:0", model="m")
        vllm = NS(EngineArgs=NS, LLMEngine=NS(from_engine_args=lambda options: options))
        with patch.dict(sys.modules, vllm=vllm):
            options = serve.build_engine(NS(engine_options=lambda *a: {"max_num_seqs": 8}), args)
            self.assertFalse(options.enable_prefix_caching)
            self.assertEqual(options.max_num_seqs, 8)
            with self.assertRaisesRegex(ValueError, "frozen"):
                serve.build_engine(NS(engine_options=lambda *a: {"enable_prefix_caching": True}), args)
            vllm.LLMEngine.from_engine_args = lambda cfg: NS(
                vllm_config=NS(cache_config=NS(enable_prefix_caching=True)))
            with self.assertRaisesRegex(ValueError, "cache"):
                serve.build_engine(NS(engine_options=lambda *a: {}), args)

    def test_single_token_outputs_have_no_tpot(self):
        vllm = NS(SamplingParams=NS)
        transformers = NS(AutoTokenizer=NS(from_pretrained=lambda *a: None))
        n = 128
        replay = ({str(i): [7] for i in range(n)}, 10., [1.] * n, [])
        with (patch.dict(sys.modules, vllm=vllm, transformers=transformers),
              patch.object(serve, "prompts", return_value=[[7]] * n),
              patch.object(serve, "replay", return_value=replay),
              patch.object(serve, "build_engine", return_value=object())):
            result = serve.run(NS(stage=1, device="cuda:0", data=None, model=None))
        self.assertEqual(result["4"]["tpot_samples"], 0)
        self.assertIsNone(result["1"]["tpot_p95_ms"])
        with self.assertRaisesRegex(ValueError, "TPOT"):
            Serving().metrics(NS(stage=1), result)

    def test_generation_budget_and_actual_output_length_are_separate(self):
        adapter = Serving()
        spec = adapter.spec_type(".", ".", ".", max_tokens=512, min_mean_output_tokens=64)
        contract = adapter.assessment_contract(spec)
        self.assertEqual(contract["execution"]["max_tokens"], 512)
        self.assertEqual(adapter.extra_args(spec), ["--max-tokens", "512"])
        replay = dict(exact="digest", completed=128, output_tokens=256, single_token_requests=0,
                      tpot_samples=128, elapsed_s=1., ttft_p95_ms=1., tpot_p95_ms=1.)
        row = {"1": replay, "4": replay, "max_tokens": 512}
        with self.assertRaisesRegex(ValueError, "insufficient generated"):
            adapter.metrics(spec, row)

    def test_order_crossing_preserves_matching_and_true_errors_fail(self):
        spec = VisionWorkloadSpec("fixture")
        boxes = [[.1, .1, .4, .4, .90000, 0], [.5, .5, .8, .8, .90001, 0]]
        changed = [boxes[1].copy(), boxes[0].copy()]
        changed[1][4] = .90002
        ok, error, geometry = yolo._pair_detections(boxes, changed, .98, spec)
        self.assertTrue(ok)
        self.assertLess(error, 1e-3)
        self.assertEqual(geometry, 1.)
        changed[1][4] = .5
        self.assertFalse(yolo._pair_detections(boxes, changed, .98, spec)[0])
        changed[1][0] = .2
        self.assertLess(yolo._pair_detections(boxes, changed, .98, spec)[2], 1.)

    def test_mutating_batch_cannot_change_later_replays(self):
        image = NS(shape=(1, 1), tobytes=lambda: b"1", value=42)
        seen = []

        def predict(model, images, **options):
            seen.append(images[0].value)
            images[0].value += 1
            images.clear()
            return [NS()]

        torch = NS(cuda=NS(is_available=lambda: True, synchronize=lambda: None,
                           reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1),
                   manual_seed=lambda n: None, device=str, inference_mode=nullcontext)
        pipeline = NS(load_model=lambda w: NS(predictor=NS(device="cuda:0")), predict_batch=predict)
        args = NS(dtype="fp32", num_images=1, weights="x", imgsz=1, batch_size=1, warmup=1,
                  repeats=2, early_stop_steady=False)
        with (patch.dict(sys.modules, torch=torch, ultralytics=NS(__file__=__file__)),
              patch.object(yolo, "_load_pipeline", return_value=pipeline),
              patch.object(yolo, "_images", return_value=[image]), patch.object(yolo, "_detections", return_value=[])):
            yolo.benchmark(args)
        self.assertEqual(seen, [42, 42, 42])
        self.assertEqual(image.value, 42)
