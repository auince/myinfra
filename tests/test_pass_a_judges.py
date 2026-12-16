"""CPU-only replay of adversarial measurements, including the real driver logic."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from agent_framework.pilots import unified_loop
from agent_framework.pilots.grpo_loop import bench_driver as train, evaluator as grpo
from agent_framework.pilots.stage_gate import failure_reason
from agent_framework.pilots.transformers_loop import bench_driver as decode, evaluator as tf
from agent_framework.pilots.vision_pilot import yolo_driver as driver, yolo_loop as yolo


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.overlay = self.root / "overlay"
        self.spec = grpo.GrpoWorkloadSpec("model", str(self.root / "data"), str(self.root), sys.executable,
                                          devices=("0",), mode="grpo-trainer", max_loss_rel_diff=.01,
                                          max_grad_rel_diff=.01)

    def test_train_objective_and_user_reward(self):
        spec = replace(self.spec, optim="adamw_torch", dtype="fp16", beta=.12, gradient_accumulation_steps=2)
        rows = [dict(prompt="2+2?", answer=str(n), messages=[dict(role="user", content="2+2?")],
                     weight=n) for n in range(16)]
        rows[2]["extra"] = "kept"
        Path(spec.train_file).write_text("".join(json.dumps(r) + "\n" for r in rows))
        args = train.parse_args(grpo._driver_command(spec, self.root / "out")[4:])
        trainer = Mock(side_effect=StopIteration)
        modules = dict(torch=NS(float16="half", cuda=NS(is_available=lambda: True)),
                       trl=NS(GRPOConfig=dict, GRPOTrainer=trainer), datasets=NS(Dataset=NS(from_dict=dict)))
        with patch.dict(sys.modules, modules), patch.dict(os.environ, WORLD_SIZE="1"):
            with self.assertRaises(StopIteration):
                train._train_grpo(args, self.root)
        opts = trainer.call_args.kwargs
        data, config = opts["train_dataset"], opts["args"]
        self.assertEqual(data["messages"][2], rows[2]["messages"])
        self.assertEqual(data["extra"][2], "kept")
        self.assertEqual(data["weight"], list(range(16)))
        self.assertEqual(data["answer"][4], "4")
        self.assertEqual(config["model_init_kwargs"]["dtype"], "half")
        self.assertTrue(config["fp16"])
        self.assertFalse(config["bf16"])
        self.assertEqual((config["optim"], config["beta"], config["gradient_accumulation_steps"]),
                         ("adamw_torch", .12, 2))
        for key in ("answer", "solution", "ground_truth"):
            scores = opts["reward_funcs"](["4", r"\boxed{5}", [{"content": "4"}]], **{key: ["4", "4", "5"]})
            self.assertEqual(scores, [1, 0, 0])
        self.assertIs(train.resolve_reward("auto", {"prompt": []}), train.format_reward)
        with patch.dict(sys.modules, local_reward=NS(score=sum)):
            self.assertIs(train.resolve_reward("local_reward:score", data), sum)

    def test_training_tolerances_and_device_identity(self):
        base = grpo.GrpoMeasurement(100, 10, 500, .001, [.001] * 4, 4, grad_norm=1,
                                     device="cuda:0", dtype="torch.bfloat16")
        for loss, grad, expected in ((.001, 1, []), (.1, 45, ["loss_mismatch", "grad_mismatch"]),
                                     (.00102, 1, ["loss_mismatch"]), (.001, 1.02, ["grad_mismatch"])):
            candidate = replace(base, tokens_per_s=110, final_loss=loss, grad_norm=grad)
            result = grpo.evaluate_grpo_bcb(self.spec, Mock(side_effect=[base, candidate, base]))
            self.assertEqual(result.reasons, expected)
            self.assertEqual(result.correctness_ok, not expected)
            self.assertEqual(result.status, "REJECT" if expected else "PASS")
        for device in (None, "cpu"):
            result = grpo.evaluate_grpo_bcb(self.spec, lambda _: replace(base, device=device))
            self.assertEqual(result.status, "INVALID")
            self.assertIn("cuda_unavailable", result.reasons)

    def test_offline_gpu_guards(self):
        stub = NS(cuda=NS(is_available=lambda: False))
        with patch.dict(sys.modules, torch=stub):
            for run in (driver.benchmark, decode.benchmark, train.kernel_bench, train.grpo_trainer):
                with self.subTest(driver=run), self.assertRaisesRegex(ValueError, "cuda_unavailable"):
                    run(NS())
        self.assertEqual(failure_reason(subprocess.CalledProcessError(78, [])), "cuda_unavailable")
        spec = tf.TransformersWorkloadSpec("", "", str(self.root), num_prompts=1)

        def arm(path):
            return tf.TransformersMeasurement(120 if path else 100, [[1, 2]], 1, 1, 1, "torch.float16",
                                              "0" * 64, str((path or self.root) / "transformers/__init__.py"),
                                              from_driver=True, device="cpu")

        verdict = tf.evaluate_transformers_bcb(spec, arm, self.overlay)
        self.assertEqual(verdict.status, "INVALID")
        self.assertIn("cuda_unavailable", verdict.reasons)

    def vision(self, *, candidate_ms=(8,), empty=False, omitted=None, **options):
        spec = yolo.YoloWorkloadSpec(str(self.root), "model", **options).confirmation()
        seen = []

        def trial(path, settings=spec):
            observed = set()
            seen.append(observed)
            latencies = candidate_ms if path else (10,)
            ticks = iter(t for i in range(settings.repeats) for t in (0., latencies[i % len(latencies)] / 1000))

            def predict(source, **kwargs):
                observed.update(img.index for img in source)
                return [NS(index=img.index) for img in source]

            def detections(result):
                if empty or (path and result.index == omitted):
                    return []
                return [[.1, .1, .7, .7, .9, 1]]

            torch = NS(device=str, inference_mode=nullcontext, manual_seed=lambda _: None,
                       cuda=NS(is_available=lambda: True, synchronize=lambda: None,
                               reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1024))
            model = NS(predict=predict, predictor=NS(device="cuda:0"))
            package = NS(YOLO=lambda _: model, __file__=str((path or self.root) / "ultralytics/__init__.py"))
            images = [NS(index=i, shape=(64, 64), tobytes=lambda i=i: bytes([i]))
                      for i in range(1, spec.num_images + 1)]
            with (patch.dict(sys.modules, torch=torch, ultralytics=package),
                  patch.object(driver, "time", NS(perf_counter=ticks.__next__)),
                  patch.object(driver, "_images", return_value=images),
                  patch.object(driver, "_detections", detections)):
                return driver.benchmark(settings)
        result = yolo.evaluate_yolo_bcb(spec, trial, self.overlay)
        self.assertEqual([len(ids) for ids in seen], [spec.num_images] * 3)
        return result

    def test_aggregate_throughput_and_independent_p95(self):
        # Hold the baseline open for the whole periodic tail.
        result = self.vision(candidate_ms=(8, 8, 8, 40), confirm_min_steady_batches=60)
        self.assertEqual(result["fps"], 250)
        self.assertEqual(result["speedup"], .625)
        self.assertIn("insufficient_speedup", result["reasons"])
        fast = self.vision(candidate_ms=(5,) * 9 + (20,), confirm_min_steady_batches=60)
        self.assertGreater(fast["speedup"], 1.5)
        self.assertEqual(fast["reasons"], ["p95_regression"])
        self.assertEqual(fast["status"], "REJECT")
        self.assertEqual(self.vision()["status"], "PASS")

    def test_empty_and_full_coverage(self):
        self.assertIn("empty_detections", self.vision(empty=True)["reasons"])
        self.assertEqual(self.vision(empty=True, allow_empty_detections=True)["status"], "PASS")
        for repeats in (2, 60):
            result = self.vision(omitted=25, num_images=128, confirm_repeats=repeats)
            self.assertEqual(result["unique_images_verified"], 128)
            self.assertEqual(result["steady_batches_observed"], 32)
            self.assertEqual(result["status"], "REJECT")
            self.assertIn("detection_iou_mismatch", result["reasons"])

    def test_unified_rechecks_confirmation(self):
        spec = yolo.YoloWorkloadSpec(str(self.root), "model", num_images=128)
        result = dict(status="PASS", speedup=1.2, correctness_ok=True, device="cuda:0")
        for count in (None, 24, 127, True):
            with self.assertRaisesRegex(ValueError, "incomplete_image_coverage"):
                unified_loop._checked(dict(result, unique_images_verified=count), spec, True)
        with self.assertRaisesRegex(ValueError, "cuda_unavailable"):
            unified_loop._checked(dict(result, device="cpu", unique_images_verified=128), spec, True)
