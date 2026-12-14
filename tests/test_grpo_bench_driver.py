import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_framework.pilots.grpo_loop import bench_driver, evaluator


class TestGrpoBenchDriver(unittest.TestCase):
    def test_load_deterministic_prompts_handles_mixed_keys_and_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text('{"prompt":"A"}\n{"question":"B"}\n{"problem":"C"}\n',
                            encoding="utf-8")
            self.assertEqual(bench_driver.load_deterministic_prompts(path, 8),
                             ["A", "B", "C", "A", "B", "C", "A", "B"])

    def test_chat_prompts_join_usable_messages_in_order(self):
        rows = [
            {"prompt": [{"role": "system", "content": "Be brief"},
                        {"role": "user", "content": "  "},
                        {"role": "assistant", "content": None},
                        {"role": "user", "content": "Why?"}]},
            {"prompt": [{"role": "user", "content": ""}], "question": "Fallback"},
            {"prompt": " Plain "},
        ]
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            path = Path(directory) / "train_mixed.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(bench_driver.load_deterministic_prompts(path, 3),
                             ["Be brief\nWhy?", "Fallback", " Plain "])

    def test_trainer_memory_config_and_output_cleanup(self):
        torch, trl = MagicMock(), MagicMock()
        trl.GRPOTrainer.return_value.is_world_process_zero.return_value = False
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text('{"prompt":"Hello"}', encoding="utf-8")
            args = bench_driver.parse_args([
                "--mode", "grpo-trainer", "--train-file", str(path),
                "--model-dir", "model", "--out", str(path.parent / "metrics.json"),
            ])
            with patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()):
                bench_driver.grpo_trainer(args)
            config = trl.GRPOConfig.call_args.kwargs
            self.assertEqual(config["model_init_kwargs"], {"dtype": torch.bfloat16})
            self.assertTrue(config["gradient_checkpointing"])
            self.assertEqual(config["optim"], "adafactor")
            self.assertEqual(config["beta"], 0.0)
            self.assertFalse(Path(config["output_dir"]).exists())
            self.assertTrue(path.exists())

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
        self.assertEqual(data["kernel_used"], "synthetic")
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

    def test_driver_command_round_trip(self):
        for mode in ("kernel-bench", "synthetic", "grpo-trainer"):
            with self.subTest(mode=mode):
                spec = evaluator.GrpoWorkloadSpec(
                    "model", "train.jsonl", "trl", sys.executable, mode=mode,
                    kernel="both", per_device_batch_size=3, max_steps=7,
                    num_generations=5, max_completion_length=63,
                )
                cmd = evaluator._driver_command(spec, Path("metrics.json"))
                args = bench_driver.parse_args(cmd[cmd.index(evaluator._DRIVER) + 1:])
                self.assertEqual((args.mode, args.kernel, args.batch_size), (mode, "both", 3))
                self.assertEqual((args.max_steps, args.num_generations, args.max_completion_length),
                                 (7, 5, 63))
                self.assertEqual((args.model_dir, args.train_file, args.out),
                                 ("model", "train.jsonl", Path("metrics.json")))

    def run_mock_bench(self, kernel, *, cuda=False, chunked=True, selective=True):
        torch = MagicMock()
        torch.cuda.is_available.return_value = cuda
        apply = MagicMock(return_value=(MagicMock(), None))
        entropy = MagicMock(return_value=(MagicMock(), MagicMock()))
        modules = {
            "torch": torch,
            "trl": SimpleNamespace(__file__="trl/__init__.py"),
            "trl.kernels.chunked_logprob": SimpleNamespace(
                ChunkedLogProbFunction=SimpleNamespace(apply=apply)
            ) if chunked else None,
            "trl.kernels.logprob_entropy": SimpleNamespace(
                selective_log_softmax_and_entropy=entropy
            ) if selective else None,
        }
        args = bench_driver.parse_args([
            "--out", "unused", "--kernel", kernel, "--max-steps", "1",
            "--batch-size", "1", "--num-generations", "1", "--max-completion-length", "33",
        ])
        with patch.dict(sys.modules, modules):
            result = bench_driver.kernel_bench(args)
        return result["kernel_used"], torch, apply, entropy

    def test_kernel_calls_including_warmup(self):
        for kernel, used, chunks, slices in (
            ("auto", "ChunkedLogProbFunction", 2, 0),
            ("chunked_logprob", "ChunkedLogProbFunction", 2, 0),
            ("logprob_entropy", "selective_log_softmax_and_entropy", 0, 4),
            ("both", "both", 2, 4),
            ("torch", "torch_fallback", 0, 0),
        ):
            with self.subTest(kernel=kernel):
                actual, torch, apply, entropy = self.run_mock_bench(kernel)
                self.assertEqual(actual, used)
                self.assertEqual(apply.call_count, chunks)
                self.assertEqual(entropy.call_count, slices)
                head = torch.nn.Linear.return_value
                labels = torch.randint.return_value
                if chunks:
                    x = torch.randn.return_value
                    x.reshape.assert_called_with(-1, 64)
                    labels.reshape.assert_called_with(-1)
                    apply.assert_called_with(x.reshape.return_value, head.weight, None,
                                             labels.reshape.return_value, 1.0, 128)
                if slices:
                    ids = labels.__getitem__.return_value.contiguous.return_value
                    entropy.assert_called_with(head.return_value, ids, 1.0)

    def test_kernel_availability(self):
        used, _, _, entropy = self.run_mock_bench("auto", cuda=True, chunked=False)
        self.assertEqual(used, "selective_log_softmax_and_entropy")
        self.assertEqual(entropy.call_count, 4)
        used, _, _, entropy = self.run_mock_bench("auto", chunked=False)
        self.assertEqual(used, "torch_fallback")
        entropy.assert_not_called()
        used, torch, apply, _ = self.run_mock_bench("both", selective=False)
        self.assertEqual(used, "ChunkedLogProbFunction+torch_fallback")
        self.assertEqual(apply.call_count, 2)
        self.assertEqual(torch.nn.Linear.return_value.call_count, 4)
        with self.assertRaises(ImportError):
            self.run_mock_bench("chunked_logprob", chunked=False)
        with self.assertRaises(ImportError):
            self.run_mock_bench("logprob_entropy", selective=False)
        with self.assertRaises(ImportError):
            self.run_mock_bench("both", cuda=True, selective=False)
