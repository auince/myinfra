"""GRPO admission, measurement and promotion using local TRL and driver fixtures."""

import json
import math
import os
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from agent_framework.pilots.adapters.base import DriverAdapter, Workload
from agent_framework.pilots.grpo_loop import bench_driver, evaluator, loop
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.worker_launch import seed_compile_cache

CHUNKED = "trl/kernels/chunked_logprob.py"
ENTROPY = "trl/kernels/logprob_entropy.py"


def training_receipt(rate, n=4):
    """A single-device receipt with a fixed 100 tokens per optimizer update."""
    dt = 100 / rate
    times = [dt] * n
    return dict(tokens_per_s=rate, step_time_ms=dt * 1000, wall_time_s=dt * n,
                step_wall_times_s=times, input_sha256="a" * 64, param_dtype="torch.float32",
                logged_steps=list(range(1, n + 1)), reward_curve=[.5] * n,
                rank_evidence=[dict(rank=0, device="cuda:0", steps=n, step_wall_times_s=times,
                                    elapsed_s=dt * n, peak_mem_mib=500, param_dtype="torch.float32")],
                steady_tokens_per_s=rate, steady_steps_observed=n - 1, steady_step_times_s=times[1:],
                token_accounting=dict(source="num_tokens", tokens=n * 100,
                                      cumulative_tokens=list(range(100, 100 * n + 1, 100)),
                                      steady_source="num_tokens_delta",
                                      steady_tokens=(n - 1) * 100, steady_steps=n - 1))


class GrpoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo, self.work = self.root / "repo", self.root / "run"
        (self.repo / "trl/kernels").mkdir(parents=True)
        (self.repo / "trl/__init__.py").touch()
        for file in (CHUNKED, ENTROPY):
            (self.repo / file).write_text("tile = 1\n")
        self.edit = dict(name="tile", target_file=ENTROPY, edits=[dict(old="1", new="2")])
        self.spec = evaluator.GrpoWorkloadSpec("model", "train", str(self.repo), sys.executable,
                                               devices=("0",), mode="grpo-trainer")
        self.base = evaluator.GrpoMeasurement(100, 10, 500, 1, [1] * 4, 4, grad_norm=3,
                                              device="cuda:0", dtype="torch.bfloat16")
        self.snapshot = self.enterContext(patch.object(loop, "record_run_snapshot", return_value={}))

    def verdict(self, spec, control, candidate, rollback=None):
        arms = (control, candidate, control if rollback is None else rollback)
        return evaluator.evaluate_grpo_bcb(spec, Mock(side_effect=arms))

    def assert_invalid(self, verdict, reason):
        self.assertEqual(verdict.status, "INVALID", verdict.reasons)
        self.assertIn(reason, verdict.reasons)

    def test_vllm_spec_validation_and_contract(self):
        spec = self.spec
        self.assertEqual((spec.use_vllm, spec.vllm_mode, spec.vllm_gpu_memory_utilization),
                         (False, "colocate", 0.3))
        for field, value in (("use_vllm", 1), ("vllm_mode", "invalid"),
                             ("vllm_gpu_memory_utilization", True),
                             ("vllm_gpu_memory_utilization", 0.049),
                             ("vllm_gpu_memory_utilization", 0.901),
                             ("vllm_gpu_memory_utilization", math.nan),
                             ("vllm_gpu_memory_utilization", math.inf)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(spec, **{field: value})
        keys = {"use_vllm", "vllm_mode", "vllm_gpu_memory_utilization"}
        for mode, enabled in (("grpo-trainer", False), ("kernel-bench", True),
                              ("grpo-trainer", True)):
            coverage = replace(spec, mode=mode, use_vllm=enabled, vllm_mode="server",
                               vllm_gpu_memory_utilization=0.5).assessment_contract()["coverage"]
            self.assertEqual(keys & coverage.keys(), keys if mode == "grpo-trainer" and enabled else set())
            if mode == "grpo-trainer" and enabled:
                self.assertEqual([coverage[k] for k in ("use_vllm", "vllm_mode", "vllm_gpu_memory_utilization")],
                                 [True, "server", 0.5])

    def test_vllm_max_model_length_validation_and_coverage(self):
        spec = replace(self.spec, use_vllm=True)
        self.assertIsNone(spec.vllm_max_model_length)
        for value in (True, False, "2048", 2048.0, 127):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(spec, vllm_max_model_length=value)
        bounded = replace(spec, vllm_max_model_length=128)
        self.assertEqual(bounded.assessment_contract()["coverage"]["vllm_max_model_length"], 128)
        for inactive in (spec, replace(bounded, use_vllm=False), replace(bounded, mode="kernel-bench")):
            self.assertNotIn("vllm_max_model_length", inactive.assessment_contract()["coverage"])

    def test_vllm_rollout_profile_has_factual_hot_path_hint(self):
        profile = {"rollout_pct": 82.2, "distributed_config": {"use_vllm": True}}
        bench_driver._add_hot_path_hint(profile)
        self.assertEqual(profile["hot_path_hint"], {
            "dominant_phase": "rollout",
            "dominant_pct": 82.2,
            "suggested_files": ["trl/generation/vllm_generation.py"],
        })
        quiet = {"rollout_pct": 50.0, "distributed_config": {"use_vllm": True}}
        bench_driver._add_hot_path_hint(quiet)
        self.assertNotIn("hot_path_hint", quiet)

    def test_vllm_generate_seeds_each_request_and_restores(self):
        class SamplingParams:
            def __init__(self, seed=None):
                self.seed = seed

        def collect(seed, rank):
            engine = SimpleNamespace(generate=Mock(return_value="ok"))
            original = engine.generate
            trainer = SimpleNamespace(vllm_generation=SimpleNamespace(llm=engine))
            restore = bench_driver._wrap_vllm_generate(trainer, seed)
            self.assertIsNotNone(restore)
            with patch.dict(os.environ, {"RANK": str(rank)}):
                engine.generate(prompts=["a", "b"], sampling_params=SamplingParams())
            params = original.call_args.kwargs["sampling_params"]
            values = [item.seed for item in params]
            restore()
            self.assertIs(engine.generate, original)
            return values

        first = collect(17, 2)
        second = collect(17, 2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertNotEqual(first[0], first[1])

    def test_vllm_generate_preserves_explicit_seeds(self):
        class SamplingParams:
            def __init__(self, seed=None):
                self.seed = seed

        original = Mock(return_value="ok")
        engine = SimpleNamespace(generate=original)
        trainer = SimpleNamespace(llm=engine)
        restore = bench_driver._wrap_vllm_generate(trainer, 9)
        explicit = SamplingParams(123)
        missing = SamplingParams()
        engine.generate(["a", "b"], [explicit, missing])
        params = original.call_args.args[1]
        self.assertIs(params[0], explicit)
        self.assertEqual(params[0].seed, 123)
        self.assertIsNot(params[1], missing)
        self.assertIsNotNone(params[1].seed)
        restore()

    def test_vllm_false_does_not_wrap_generate(self):
        train = self.root / "train.jsonl"
        train.write_text('{"prompt":"hello"}\n' * 8)
        args = bench_driver.parse_args([
            "--mode", "grpo-trainer", "--model-dir", "model", "--train-file", str(train),
            "--out", str(self.root / "out"), "--dtype", "fp32",
        ])
        original = Mock(return_value="ok")
        trainer = SimpleNamespace(
            accelerator=SimpleNamespace(device="cpu"),
            llm=SimpleNamespace(generate=original),
        )
        trl = MagicMock()
        trl.GRPOConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        trl.GRPOTrainer = Mock(return_value=trainer)
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()), \
             patch.object(bench_driver, "_wrap_vllm_generate") as wrapper, \
             self.assertRaisesRegex(ValueError, "cuda_unavailable"):
            bench_driver._train_grpo(args, self.root)
        wrapper.assert_not_called()
        self.assertIs(trainer.llm.generate, original)

    def test_train_grpo_configures_deterministic_execution(self):
        args = bench_driver.parse_args(["--mode", "grpo-trainer", "--model-dir", "model",
                                        "--train-file", "train", "--out", str(self.root / "out"),
                                        "--dtype", "fp32", "--use-vllm"])

        class Config(SimpleNamespace):
            def __init__(self, use_vllm=False, **kwargs):
                super().__init__(use_vllm=use_vllm, **kwargs)

        torch = MagicMock()
        torch.cuda.is_available.return_value = True
        trainer = MagicMock()
        trainer.accelerator.device = "cuda:0"
        trainer.state = SimpleNamespace(global_step=1, log_history=[dict(loss=1, num_tokens=4)])
        trl = SimpleNamespace(GRPOTrainer=Mock(return_value=trainer), GRPOConfig=Config, __file__="trl.py")
        with patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock(), transformers=MagicMock()), \
             patch.dict(os.environ, WORLD_SIZE="1", CUBLAS_WORKSPACE_CONFIG=":16:8"), \
             patch.object(bench_driver, "load_training_columns", return_value={"prompt": ["test"]}):
            settings = bench_driver._train_grpo(args, self.root)["profile"]["distributed_config"]
        torch.use_deterministic_algorithms.assert_called_once_with(True)
        self.assertIs(torch.backends.cudnn.deterministic, True)
        self.assertIs(torch.backends.cudnn.benchmark, False)
        self.assertIs(torch.backends.cuda.matmul.allow_tf32, False)
        self.assertIs(torch.backends.cudnn.allow_tf32, False)
        self.assertIs(settings["pipeline_applied"], False)
        self.assertEqual(settings["runtime_options"], {})
        self.assertIs(settings["deterministic_algorithms"], True)
        self.assertEqual(settings["cublas_workspace_config"], ":16:8")

    def test_candidate_pipeline_applies_only_supported_options_and_freezes_workload(self):
        path = self.root / "_pipeline/grpo_pipeline.py"
        args = bench_driver.parse_args(evaluator._driver_command(self.spec, self.root / "out", path)[4:])
        pipeline = Mock()
        pipeline.runtime_options.return_value = {"deterministic": False, "allow_tf32": True}
        pipeline.grpo_config_overrides.side_effect = lambda args: dict(
            use_vllm=True, gradient_checkpointing=False, optim="adamw_torch", torch_compile=True,
            generation_kwargs={"use_cache": True})

        class Config(SimpleNamespace):
            def __init__(self, use_vllm=False, generation_kwargs=None, **kwargs):
                super().__init__(use_vllm=use_vllm, generation_kwargs=generation_kwargs, **kwargs)

        torch = MagicMock()
        torch.float16 = torch.bfloat16 = "dtype"
        trainer = MagicMock(optimizer=None, optimizer_cls_and_kwargs=None)
        trainer.accelerator.device = "cuda:0"
        trainer.state = SimpleNamespace(global_step=1, log_history=[dict(loss=1, num_tokens=4)])

        def construct(**kwargs):
            trainer.args = kwargs["args"]
            trainer.max_completion_length = trainer.args.max_completion_length
            trainer.generation_config = SimpleNamespace(max_new_tokens=trainer.max_completion_length)
            trainer.train_dataset = kwargs["train_dataset"]
            return trainer

        trl = SimpleNamespace(GRPOTrainer=Mock(side_effect=construct), GRPOConfig=Config, __file__="trl.py")
        with (patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock(), transformers=MagicMock()),
              patch.dict(os.environ, WORLD_SIZE="1"),
              patch.object(bench_driver, "_load_pipeline", return_value=pipeline) as load,
              patch.object(bench_driver, "_wrap_vllm_generate", return_value=None) as wrap,
              patch.object(bench_driver, "load_training_columns", return_value={"prompt": ["test"]})):
            settings = bench_driver._train_grpo(args, self.root)["profile"]["distributed_config"]
            load.assert_called_once_with(path)
            pipeline.prepare_trainer.assert_called_once_with(trainer, args)
            trainer.train.assert_called_once()
            trainer.get_optimizer_cls_and_kwargs.assert_not_called()
            wrap.assert_called_once_with(trainer, args.seed)
            torch.use_deterministic_algorithms.assert_called_once_with(False)
            self.assertEqual(trainer.args.generation_kwargs, {"use_cache": True})
            self.assertNotIn("torch_compile", vars(trainer.args))
            self.assertTrue(settings["pipeline_applied"])
            self.assertTrue(settings["effective_use_vllm"])
            self.assertFalse(settings["effective_gradient_checkpointing"])
            self.assertEqual(settings["effective_optim"], "adamw_torch")
            self.assertEqual(settings["runtime_options"], pipeline.runtime_options.return_value)
            for key, mutation in (
                ("max_steps", lambda t, a: setattr(t.args, "max_steps", 1)),
                ("temperature", lambda t, a: setattr(t.args, "temperature", 0.5)),
                ("dtype", lambda t, a: t.args.model_init_kwargs.update(dtype="other")),
                ("sampling", lambda t, a: t.args.generation_kwargs.update(top_k=5)),
                ("length", lambda t, a: setattr(t, "max_completion_length", 1)),
                ("tokens", lambda t, a: setattr(t.generation_config, "max_new_tokens", 1)),
                ("dataset", lambda t, a: setattr(t, "train_dataset", [])),
            ):
                pipeline.prepare_trainer.side_effect = mutation
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "frozen GRPO workload"):
                    bench_driver._train_grpo(args, self.root)
            trainer.train.assert_called_once()

    def test_candidate_vllm_options_respect_workload_limits(self):
        spec = replace(self.spec, vllm_max_model_length=2048, vllm_gpu_memory_utilization=0.5)
        command = evaluator._driver_command(spec, self.root / "out", self.root / "_pipeline/grpo_pipeline.py")
        args = bench_driver.parse_args(command[4:])
        self.assertFalse(args.use_vllm)
        self.assertEqual((args.vllm_max_model_length, args.vllm_gpu_memory_utilization), (2048, 0.5))
        for overrides in ({"vllm_mode": "unsupported"}, {"vllm_gpu_memory_utilization": 1.0},
                          {"vllm_max_model_length": 32}, {"vllm_enable_sleep_mode": 1}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                bench_driver._validate_grpo_config_overrides(overrides)

    def test_legacy_overlay_reuse_rejects_symlink_ancestor_before_cleanup(self):
        original = self.root / "private/overlay" / ENTROPY
        original.parent.mkdir(parents=True)
        original.write_text("preserve")
        alias = self.root / "alias"
        alias.symlink_to(self.root / "private", target_is_directory=True)
        with self.assertRaises(ValueError):
            loop.apply_overlay(self.repo, loop.GrpoProposal(**self.edit), alias / "overlay")
        self.assertEqual(original.read_text(), "preserve")

    def test_adafactor_selection_is_restored_after_training(self):
        args = bench_driver.parse_args(["--mode", "grpo-trainer", "--optim", "adafactor",
                                        "--model-dir", "model", "--train-file", "train",
                                        "--out", str(self.root / "out"), "--dtype", "fp32"])
        instances = []

        class Adafactor:
            def step(self):
                pass

        class FastAdafactor(Adafactor):
            pass

        class Trainer:
            def __init__(self, model, args, **kwargs):
                instances.append(self)
                self.model, self.args = model, args
                self.optimizer = self.optimizer_cls_and_kwargs = None
                self.accelerator = MagicMock(device="cuda:0")
                self.state = SimpleNamespace(global_step=1, log_history=[dict(loss=1, num_tokens=4)])
                self.llm = SimpleNamespace(generate=Mock())

            def get_optimizer_cls_and_kwargs(self, config, model):
                return Adafactor, {}

            def create_optimizer(self):
                cls, kwargs = self.optimizer_cls_and_kwargs or (FastAdafactor, {})
                self.optimizer = cls(**kwargs)
                return self.optimizer

            def _generate_and_score_completions(self):
                pass

            def training_step(self):
                self._generate_and_score_completions()

            def train(self):
                self.create_optimizer()
                self.training_step()
                self.optimizer.step()

            def is_world_process_zero(self):
                return True

        class Config(SimpleNamespace):
            def __init__(self, use_vllm=False, **kwargs):
                super().__init__(use_vllm=use_vllm, **kwargs)

        trl = SimpleNamespace(GRPOTrainer=Trainer, GRPOConfig=Config, __file__="trl.py")
        original = Trainer.create_optimizer
        with patch.dict(sys.modules, torch=MagicMock(), trl=trl, datasets=MagicMock()), \
             patch.dict(os.environ, WORLD_SIZE="1", VLLM_BATCH_INVARIANT="1"), \
             patch.object(bench_driver, "load_training_columns", return_value={"prompt": ["test"]}):
            for use_vllm in (False, True):
                with self.subTest(use_vllm=use_vllm):
                    args.use_vllm = use_vllm
                    settings = bench_driver._train_grpo(args, self.root)["profile"]["distributed_config"]
                    self.assertIs(type(instances[-1].optimizer), Adafactor)
                    self.assertEqual(settings["optimizer_cls"], "Adafactor")
                    self.assertIs(settings["deterministic_vllm_seed_wrapped"], use_vllm)
                    self.assertEqual(settings["vllm_batch_invariant"], "1")
                    self.assertIsNone(instances[-1].optimizer_cls_and_kwargs)
                    self.assertIs(Trainer.create_optimizer, original)
                    with patch.object(Adafactor, "__init__", side_effect=RuntimeError("optimizer failed")), \
                         self.assertRaisesRegex(RuntimeError, "optimizer failed"):
                        bench_driver._train_grpo(args, self.root)
                    self.assertIsNone(instances[-1].optimizer_cls_and_kwargs)
                    self.assertIs(Trainer.create_optimizer, original)
            args.optim = "adamw_torch"
            with patch.object(Trainer, "get_optimizer_cls_and_kwargs") as select:
                bench_driver._train_grpo(args, self.root)
                select.assert_not_called()

    def test_seeded_arm_runs_once_and_refuses_symlinks(self):
        adapter = DriverAdapter()
        adapter.driver, adapter.default_targets = "vllm_serve", ("vllm/a.py",)
        spec = Workload(self.repo, self.repo, self.repo)
        source = self.root / "b1"
        (source / "vllm-cache").mkdir(parents=True)
        (source / "vllm-cache/compiled").touch()
        seed_compile_cache(source, self.work)

        def run(cmd, *, cwd, env, **kwargs):
            self.assertTrue((cwd / "vllm-cache/compiled").exists())
            self.assertNotIn("VLLM_BATCH_INVARIANT", env)
            (cwd / "metrics.json").write_text('{"ok":true}')

        with patch.dict(os.environ, clear=True), patch("subprocess.run", run):
            self.assertEqual(adapter.run_arm(spec, self.work, None), {"ok": True})
            (self.work / "driver.log").unlink()
            with self.assertRaisesRegex(FileExistsError, "arm directory already populated"):
                adapter.run_arm(spec, self.work, None)
            (self.work / "metrics.json").unlink()
            (self.work / "driver.log").touch()
            with self.assertRaisesRegex(FileExistsError, "arm directory already populated"):
                adapter.run_arm(spec, self.work, None)
            alias = self.root / "alias"
            alias.symlink_to(source, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "unsafe arm directory"):
                adapter.run_arm(spec, alias, None)

    def test_seed_compile_cache_is_best_effort_and_non_destructive(self):
        source = self.root / "b1"
        destinations = (self.root / "c", self.root / "b2")
        for name in ("cache", "vllm-cache", "triton"):
            path = source / name / "nested"
            path.mkdir(parents=True)
            (path / "compiled.bin").write_bytes(name.encode())
        (destinations[0] / "cache").mkdir(parents=True)
        (destinations[0] / "cache" / "nested").mkdir()
        (destinations[0] / "cache" / "nested" / "compiled.bin").write_bytes(b"keep")
        try:
            (source / "cache" / "skip-link").symlink_to(source / "cache" / "nested" / "compiled.bin")
        except OSError:
            pass

        for destination in destinations:
            seed_compile_cache(source, destination)
        self.assertEqual((destinations[0] / "cache/nested/compiled.bin").read_bytes(), b"keep")
        for destination in destinations:
            for name in ("vllm-cache", "triton"):
                self.assertEqual((destination / name / "nested/compiled.bin").read_bytes(), name.encode())
        self.assertEqual((source / "cache/nested/compiled.bin").read_bytes(), b"cache")
        self.assertFalse((destinations[0] / "cache/skip-link").exists())
        seed_compile_cache(self.root / "missing", self.root / "absent")

    def test_trl_subprocess_cublas_workspace_config(self):
        def driver(cmd, *, cwd, **kwargs):
            (cwd / "metrics.json").write_text(json.dumps(vars(self.base)))

        with (patch.dict(os.environ, clear=True), patch.object(evaluator, "discover_companions", return_value={}),
              patch.object(evaluator.subprocess, "run", side_effect=driver) as run):
            evaluator.run_trl_subprocess(self.spec, self.work)
            self.assertEqual(run.call_args.kwargs["env"]["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            evaluator.run_trl_subprocess(self.spec, self.root / "override")
            self.assertEqual(run.call_args.kwargs["env"]["CUBLAS_WORKSPACE_CONFIG"], ":16:8")

    def test_vllm_subprocess_arguments(self):
        commands = []
        environments = []
        def driver(cmd, **kwargs):
            commands.append(cmd)
            environments.append(kwargs["env"])
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(vars(self.base)))
        with patch.dict(os.environ, clear=True), \
             patch.object(evaluator, "discover_companions", return_value={}), \
             patch.object(evaluator.subprocess, "run", side_effect=driver):
            bounded = replace(self.spec, vllm_max_model_length=2048)
            evaluator.run_trl_subprocess(bounded, self.root / "disabled")
            evaluator.run_trl_subprocess(replace(bounded, use_vllm=True, vllm_mode="server",
                                                 vllm_gpu_memory_utilization=0.5), self.root / "enabled")
            for value in ("0", "1"):
                os.environ["VLLM_BATCH_INVARIANT"] = value
                evaluator.run_trl_subprocess(replace(self.spec, use_vllm=True), self.root / f"explicit-{value}")
        self.assertNotIn("VLLM_BATCH_INVARIANT", environments[0])
        self.assertNotIn("VLLM_BATCH_INVARIANT", environments[1])
        self.assertEqual(environments[2]["VLLM_BATCH_INVARIANT"], "0")
        self.assertEqual(environments[3]["VLLM_BATCH_INVARIANT"], "1")
        flags = ("--use-vllm", "--vllm-mode", "--vllm-gpu-memory-utilization", "--vllm-max-model-length")
        self.assertTrue(all(flag not in commands[0] for flag in flags))
        parsed = bench_driver.parse_args(commands[1][commands[1].index("--mode"):])
        self.assertEqual((parsed.use_vllm, parsed.vllm_mode, parsed.vllm_gpu_memory_utilization),
                         (True, "server", 0.5))
        self.assertEqual(parsed.vllm_max_model_length, 2048)
        self.assertNotIn("--vllm-max-model-length", commands[2])
        default = bench_driver.parse_args(commands[2][commands[2].index("--mode"):])
        self.assertIsNone(default.vllm_max_model_length)

    def test_vllm_isolated_mount_and_overlay_precedence(self):
        package = self.root / "editable" / "vllm"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        overlay = self.root / "overlay"
        overlay.mkdir()
        pipeline = overlay / "_pipeline/grpo_pipeline.py"
        pipeline.parent.mkdir()
        pipeline.touch()
        calls = []
        def launch(command, work, env, **kwargs):
            calls.append((env.copy(), kwargs, command))
            return command, "digest"
        def driver(cmd, **kwargs):
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(vars(self.base)))
        with patch.object(evaluator, "isolated", return_value=True), \
             patch.object(evaluator, "discover_companions", return_value={"vllm": package}) as probe, \
             patch.object(evaluator, "launch_command", side_effect=launch), \
             patch.object(evaluator, "verify_worker"), \
             patch.object(evaluator.subprocess, "run", side_effect=driver):
            evaluator.run_trl_subprocess(replace(self.spec, use_vllm=True), self.work, overlay)
            evaluator.run_trl_subprocess(self.spec, self.root / "disabled")
            (overlay / "vllm").mkdir()
            (overlay / "vllm/__init__.py").touch()
            evaluator.run_trl_subprocess(self.spec, self.root / "shadow", overlay)
            with self.assertRaisesRegex(ValueError, "overlaps worker overlay"):
                evaluator.run_trl_subprocess(self.spec, self.root / "overlap", package)
        self.assertEqual(probe.call_count, 4)
        self.assertIn(package, calls[0][1]["readonly"])
        paths = calls[0][0]["PYTHONPATH"].split(os.pathsep)
        self.assertEqual(paths[0], str(overlay.resolve()))
        self.assertEqual(paths[-1], str(package.parent))
        self.assertIn(package, calls[1][1]["readonly"])
        self.assertNotIn("--pipeline", calls[1][2])
        self.assertNotIn(package, calls[2][1]["readonly"])
        self.assertNotIn(str(package.parent), calls[2][0]["PYTHONPATH"].split(os.pathsep))
        for i in (0, 2):
            command = calls[i][2]
            self.assertEqual(command[command.index("--pipeline") + 1], str(pipeline))

    def test_vllm_probe_uses_isolated_interpreter(self):
        from agent_framework.pilots import worker_launch

        package = self.root / "vllm"
        package.mkdir()
        (package / "__init__.py").touch()
        with (patch.object(worker_launch, "_ENVIRONMENT_PACKAGES", {}),
              patch.object(worker_launch, "run_probe", return_value=Mock(stdout=json.dumps([str(package)]))) as probe):
            self.assertEqual(evaluator.discover_companions(sys.executable, self.repo, "trl"), {"vllm": package})
            self.assertEqual(probe.call_args.args[0][1:5], ["-I", "-B", "-S", "-c"])
        with (patch.object(worker_launch, "_ENVIRONMENT_PACKAGES", {}),
              patch.object(worker_launch, "run_probe", return_value=Mock(stdout="[]"))):
            self.assertEqual(evaluator.discover_companions(sys.executable, self.repo, "trl"), {})

    def test_vllm_config_compatibility(self):
        train = self.root / "train.jsonl"
        train.write_text('{"prompt":"hello"}\n' * 8)
        args = bench_driver.parse_args(["--mode", "grpo-trainer", "--model-dir", "model",
                                        "--train-file", str(train), "--out", str(self.root / "out"),
                                        "--dtype", "fp32", "--use-vllm", "--vllm-mode", "server",
                                        "--vllm-gpu-memory-utilization", "0.5", "--vllm-max-model-length", "2048"])
        seen = []
        class StopConfig(Exception):
            pass
        class SignatureConfig:
            def __init__(self, use_vllm=False, vllm_mode=None, **kwargs):
                seen.append(dict(use_vllm=use_vllm, vllm_mode=vllm_mode, **kwargs))
                raise StopConfig
        @dataclass(init=False)
        class DataclassConfig:
            use_vllm: bool = False
            vllm_mode: str = "colocate"
            vllm_gpu_memory_utilization: float = 0.3
            vllm_max_model_length: int | None = None
            def __init__(self, **kwargs):
                seen.append(kwargs)
                raise StopConfig
        class OldConfig:
            def __init__(self, **kwargs):
                seen.append(kwargs)
                raise StopConfig
        trl = MagicMock()
        with patch.dict(sys.modules, torch=MagicMock(), trl=trl, datasets=MagicMock()):
            for cls in (SignatureConfig, DataclassConfig):
                trl.GRPOConfig = cls
                with self.assertRaises(StopConfig):
                    bench_driver._train_grpo(args, str(self.root))
                self.assertTrue(seen[-1]["use_vllm"])
                self.assertEqual(seen[-1]["vllm_mode"], "server")
            self.assertNotIn("vllm_gpu_memory_utilization", seen[-2])
            self.assertEqual(seen[-1]["vllm_gpu_memory_utilization"], 0.5)
            self.assertNotIn("vllm_max_model_length", seen[-2])
            self.assertEqual(seen[-1]["vllm_max_model_length"], 2048)
            args.vllm_max_model_length = None
            with self.assertRaises(StopConfig):
                bench_driver._train_grpo(args, str(self.root))
            self.assertNotIn("vllm_max_model_length", seen[-1])
            args.vllm_max_model_length = 2048
            trl.GRPOConfig = OldConfig
            with self.assertRaisesRegex(ValueError, "installed trl.GRPOConfig does not support use_vllm"):
                bench_driver._train_grpo(args, str(self.root))
            args.use_vllm = False
            with self.assertRaises(StopConfig):
                bench_driver._train_grpo(args, str(self.root))
            self.assertTrue({"use_vllm", "vllm_mode", "vllm_gpu_memory_utilization"}.isdisjoint(seen[-1]))
            self.assertNotIn("vllm_max_model_length", seen[-1])

    def test_trl_provenance_and_driver_identity(self):
        control = replace(self.base, from_driver=True, mode=self.spec.mode, world_size=1,
                          trl_file=str(self.repo / "trl/__init__.py"), kernel_used="grpo-trainer",
                          device="cuda", dtype="torch.bfloat16", grad_norms=[3] * 4,
                          **training_receipt(100))
        candidate = replace(control, **training_receipt(120))
        self.assertEqual(self.verdict(self.spec, control, candidate).status, "PASS")
        wrong = replace(control, trl_file=str(self.root / "other/trl/__init__.py"))
        for first, last in ((wrong, control), (control, wrong)):
            self.assert_invalid(self.verdict(self.spec, first, candidate, last),
                                "control_trl_source_mismatch")

        # A driver cannot opt out of identity checks via its own metrics file.
        def driver(cmd, **kwargs):
            receipt = dict(vars(candidate), from_driver=False, world_size=None)
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(receipt))

        with (patch.object(evaluator, "discover_companions", return_value={}),
              patch.object(evaluator.subprocess, "run", side_effect=driver)):
            sample = evaluator.run_trl_subprocess(self.spec, self.root / "driver")
        self.assertTrue(sample.from_driver)
        self.assertEqual(sample.receipt_errors, [])
        self.assert_invalid(self.verdict(self.spec, control, sample), "missing_driver_identity")
        for field in ("trl_file", "mode", "world_size"):
            with self.subTest(field=field):
                missing = replace(control, **{field: None})
                self.assert_invalid(self.verdict(self.spec, control, candidate, missing),
                                    "missing_driver_identity")
        propose = Mock()
        with patch.object(loop, "run_trl_subprocess", return_value=wrong) as trial:
            result = loop.run_grpo_loop(self.spec, self.work, propose)
        trial.assert_called_once_with(self.spec, self.work / "baseline_profile", None)
        propose.assert_not_called()
        self.assertEqual((result.termination, result.rounds_run), ("baseline_failed", 0))
        self.assertIn("control_trl_source_mismatch", result.diagnostic)

    def test_kernel_auto_binding_and_fallback_guard(self):
        spec = replace(self.spec, mode="kernel-bench", kernel="auto")
        for files, kernel in (([CHUNKED], "chunked_logprob"), ([ENTROPY], "logprob_entropy"),
                              ([CHUNKED, ENTROPY], "both")):
            self.assertEqual(evaluator.bind_kernel_spec(spec, files).kernel, kernel)
        with self.assertRaises(ValueError):
            evaluator.bind_kernel_spec(replace(spec, kernel="chunked_logprob"), [ENTROPY])

        base = replace(self.base, kernel_used="selective_log_softmax_and_entropy",
                       device="cuda", dtype="torch.float16", shape=[8, 128, 2560, 151936])
        launched = []

        def driver(command, *, cwd, env, **kwargs):
            launched.append(command[command.index("--kernel") + 1])
            root = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            path = root / ENTROPY
            proof = dict(calls=16, path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
            row = replace(base, tokens_per_s=100 if root == self.repo else 120, world_size=1,
                          mode=spec.mode, trl_file=str(root / "trl/__init__.py"),
                          kernel_calls={"logprob_entropy": proof})
            (cwd / "metrics.json").write_text(json.dumps(vars(row)))

        with patch.object(evaluator.subprocess, "run", side_effect=driver):
            result = loop.run_grpo_loop(spec, self.work, lambda *_: self.edit,
                                        config=loop.GrpoLoopConfig(max_rounds=1))
        self.assertEqual(launched, ["logprob_entropy"] * 6)
        self.assertEqual(result.passes, 1, result.history)
        fallback = replace(base, kernel_used="torch_fallback")
        faster = replace(fallback, tokens_per_s=120)
        self.assert_invalid(self.verdict(spec, fallback, faster), "kernel_fallback")
        cpu = replace(base, tokens_per_s=120, device="cpu")
        self.assert_invalid(self.verdict(spec, base, cpu), "device_mismatch")
        explicit = replace(spec, kernel="torch")
        command = evaluator._driver_command(explicit, self.root / "out")
        args = bench_driver.parse_args(command[command.index("--mode"):])
        self.assertEqual(bench_driver.select_kernels(args.kernel, True)[2], "torch_fallback")
        self.assertEqual(self.verdict(explicit, fallback, faster).status, "PASS")

    def test_same_metric_promotion_and_drift_guard(self):
        def propose(idx, history, files):
            return loop.GrpoProposal(f"p{idx}", ENTROPY, [dict(old="tile = ", new=f"tile = {idx} + ")])

        def rate(overall, steady):
            return replace(self.base, tokens_per_s=overall, steady_tokens_per_s=steady)

        # The second child wins on steady throughput but has a drifting overall control.
        base = rate(100, 100)
        arms = [
            base, rate(120, None), base,
            base, rate(114, 180), base,
            base, rate(180, 150), rate(50, 100),
            base, rate(132, 110), base,
            base, rate(170, None), base,
            base, rate(180, 160), rate(100, 60),
        ]
        result = loop.run_grpo_loop(
            self.spec, self.work, propose,
            run_trial_fn=Mock(side_effect=arms[:3] * 2 + arms[3:9] + arms[9:12] * 2 + arms[12:]),
            config=loop.GrpoLoopConfig(max_rounds=6, chain_best=True, confirm_steps=4),
        )
        parent, slower, drift, winner, missing, unstable = result.history
        self.assertEqual(parent["metric_basis"], "overall")
        self.assertEqual(slower["speedup_vs_parent"], 0.95)
        self.assertEqual((drift["status"], drift["metric_basis"]), ("REJECT", "steady"))
        self.assertTrue(drift["steady_valid"])
        self.assertFalse(drift["overall_valid"])
        self.assertEqual(drift["promotion_blocked_reason"], "invalid_overall_metric")
        self.assertEqual(winner["speedup_vs_parent"], 1.1)
        self.assertEqual(missing["promotion_blocked_reason"], "missing_steady_metric")
        self.assertEqual(unstable["status"], "INVALID")
        self.assertIn("baseline_drift", unstable["reasons"])
        self.assertEqual([r["promoted"] for r in result.history], [True, False, False, True, False, False])
        self.assertEqual(result.best_name, "p4")

    def test_steady_stop_and_realistic_confirmation(self):
        # Step 0 warms up. A bad gradient and a slow step each break the window.
        durations = [20, 1, 1, 1, 1, 3, 1, 1, 1, 1]
        gradients = [0, 1, 0, math.nan, 1, 1, 1, 1, 1, 1]
        ticks = iter(t for i, d in enumerate(durations) for t in (30 * i, 30 * i + d))
        callback = bench_driver.SteadyStateEarlyStopCallback(clock=ticks.__next__)
        state = SimpleNamespace(global_step=0, max_steps=12)
        control = SimpleNamespace(should_training_stop=False)
        for grad in gradients:
            callback.on_step_begin(None, state, control)
            state.global_step += 1
            callback.on_log(None, state, control, logs={"grad_norm": grad})
            self.assertEqual(control.should_training_stop, state.global_step == len(durations))
        self.assertTrue(callback.early_stopped_steady)
        self.assertEqual(callback.steady_steps_observed, len(durations) - 1)
        self.assertEqual(callback.step_wall_times_s, durations)

        train = self.root / "train.jsonl"
        train.write_text('{"prompt":"real prompt"}\n')
        launches = []

        def driver(command, *, cwd, env, timeout, **kwargs):
            args = bench_driver.parse_args(command[command.index("--mode"):])
            length = args.max_completion_length
            launches.append((length, cwd.name))
            self.assertEqual(Path(args.train_file), train)
            confirm = length == 512
            self.assertEqual((args.max_steps, args.early_stop_steady, timeout),
                             (8, False, 1200) if confirm else (4, False, 420))
            n = args.max_steps
            source = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            rate = (101 if confirm else 120) if cwd.name == "candidate" else 100
            receipt = dict(peak_mem_mib=500, final_loss=1,
                           loss_curve=[1] * n, steps_completed=n, grad_norm=1, grad_norms=[1] * n,
                           trl_file=str(source / "trl/__init__.py"), mode=args.mode, world_size=1,
                           kernel_used=args.mode, dtype="torch.bfloat16", device="cuda",
                           early_stopped_steady=False, **training_receipt(rate, n))
            args.out.write_text(json.dumps(receipt))

        with (patch.object(evaluator.subprocess, "check_output", return_value=""),
              patch.object(evaluator.subprocess, "run", driver),
              patch.object(transport, "complete", return_value=json.dumps(self.edit)) as api):
            result = loop.run_grpo_loop(replace(self.spec, train_file=str(train)), self.work,
                                        loop.astra_proposer(self.root, self.repo),
                                        config=loop.GrpoLoopConfig(max_rounds=1))
        body = json.loads(api.call_args.args[1].splitlines()[-1])
        self.assertEqual(body["staged_verification"]["stage2_realistic"]["max_completion_length"], 512)
        self.assertEqual(launches, [(128, "baseline_profile")] + [
            (length, arm) for length in (128, 512) for arm in ("baseline", "candidate", "rollback")
        ])
        row, = result.history
        self.assertEqual(row, json.loads((self.work / "summary.json").read_text())["history"][0])
        self.assertEqual(row["stage1_screen"]["status"], "PASS")
        self.assertEqual(row["stage2_realistic"]["status"], "REJECT")
        self.assertEqual(row["reasons"], ["stage2_confirm_failed", "insufficient_speedup"])
        self.assertEqual((row["status"], row["promoted"], result.best_name), ("REJECT", False, None))

    def test_confirmation_value_error_preserves_sanitized_diagnostic(self):
        from agent_framework.pilots.context_memory import build_sliding_window

        base = replace(self.base, steady_tokens_per_s=100)
        faster = replace(base, tokens_per_s=120, steady_tokens_per_s=120)
        trial = Mock(side_effect=[base, faster, base,
                                  ValueError("framework changed during execution; password=hidden")])
        result = loop.run_grpo_loop(
            self.spec, self.work, lambda *_: self.edit, run_trial_fn=trial,
            config=loop.GrpoLoopConfig(max_rounds=1),
        )
        row, = result.history
        self.assertEqual(row["stage1_screen"]["status"], "PASS")
        self.assertEqual(row["status"], "INVALID")
        self.assertEqual(row["reasons"], ["stage2_confirm_failed", "ValueError"])
        self.assertIn("framework changed during execution", row["diagnostic"])
        self.assertNotIn("hidden", json.dumps(row))
        self.assertEqual(row["stage2_realistic"]["diagnostic"], row["diagnostic"])
        remembered = build_sliding_window([row])[0]
        self.assertEqual(remembered["stage2_realistic"]["diagnostic"], row["diagnostic"])
        self.assertIsNone(result.best_name)

    def test_token_accounting_and_gradient_guards(self):
        train = self.root / "train.jsonl"
        train.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(8)))
        args = bench_driver.parse_args(["--mode", self.spec.mode, "--model-dir", "model",
                                        "--train-file", str(train), "--out", str(self.root / "out")])
        trl = MagicMock()
        trl.__file__ = str(self.repo / "trl/__init__.py")
        trainer = trl.GRPOTrainer.return_value
        trainer.accelerator.device = "cuda:0"
        trainer.is_world_process_zero.return_value = True
        trainer.state.global_step = 4
        trainer.state.log_history = [
            dict(loss=1, num_tokens=400 * step, grad_norm=g)
            for step, g in enumerate((3, math.nan, math.inf, 3), 1)
        ]
        with patch.dict(sys.modules, torch=MagicMock(), trl=trl, datasets=MagicMock(), transformers=MagicMock()):
            metrics = bench_driver.grpo_trainer(args)
        class SupportedConfig:
            def __init__(self, use_vllm=False, vllm_mode="colocate",
                         vllm_gpu_memory_utilization=0.3, vllm_max_model_length=None, **kwargs):
                self.use_vllm = use_vllm
                self.vllm_max_model_length = vllm_max_model_length
        trl.GRPOConfig = SupportedConfig
        args.use_vllm, args.vllm_mode, args.vllm_gpu_memory_utilization = True, "server", 0.5
        with patch.dict(sys.modules, torch=MagicMock(), trl=trl, datasets=MagicMock(), transformers=MagicMock()):
            defaults = bench_driver.grpo_trainer(args)
            args.vllm_max_model_length = 2048
            enabled_metrics = bench_driver.grpo_trainer(args)
        settings = enabled_metrics["profile"]["distributed_config"]
        self.assertEqual(trl.GRPOTrainer.call_args.kwargs["args"].vllm_max_model_length, 2048)
        self.assertEqual((settings["use_vllm"], settings["vllm_mode"],
                          settings["vllm_gpu_memory_utilization"]), (True, "server", 0.5))
        self.assertEqual(settings["vllm_max_model_length"], 2048)
        self.assertNotIn("vllm_max_model_length", defaults["profile"]["distributed_config"])
        self.assertEqual(metrics["nonfinite_grad_steps"], [2, 3])
        self.assertEqual(metrics["grad_norms"], [3, 3])
        accounting = metrics["token_accounting"]
        self.assertEqual((accounting["source"], accounting["tokens"]), ("num_tokens", 1600))
        base = replace(self.base, token_accounting=accounting, grad_norms=[3] * 4)
        candidate = replace(base, tokens_per_s=120)
        for reason, changes in (
            ("token_accounting_mismatch", dict(token_accounting=dict(accounting, source="estimate"))),
            ("nonfinite_gradient", dict(nonfinite_grad_steps=metrics["nonfinite_grad_steps"])),
            ("zero_grad_collapse", dict(grad_norm=0, grad_norms=[0] * 4, nonzero_grad_steps=0)),
        ):
            with self.subTest(reason=reason):
                self.assert_invalid(self.verdict(self.spec, base, replace(candidate, **changes)), reason)
        last_zero = replace(candidate, grad_norm=0, grad_norms=[3, 3, 3, 0])
        self.assertIn("grad_mismatch", self.verdict(self.spec, base, last_zero).reasons)

    def test_pascal_fp16_auto_fallback(self):
        args = bench_driver.parse_args(["--out", str(self.root / "out"), "--kernel", "torch",
                                        "--max-steps", "1", "--max-completion-length", "1"])
        for sm, dtype in (((6, 1), "float16"), ((7, 5), "float16"), ((8, 0), "bfloat16")):
            for legacy in (False, True):
                with self.subTest(sm=sm, legacy=legacy):
                    torch, trl = MagicMock(), MagicMock()
                    trl.__file__ = str(self.repo / "trl/__init__.py")
                    torch.cuda.is_available.return_value = True
                    torch.randn.return_value.device = "cuda:0"
                    probe = torch.cuda.is_bf16_supported
                    probe.return_value = sm[0] >= 8
                    if legacy:
                        probe.side_effect = TypeError
                        torch.cuda.get_device_capability.return_value = sm
                    with patch.dict(sys.modules, torch=torch, trl=trl), redirect_stdout(StringIO()):
                        bench_driver.kernel_bench(args)
                    probe.assert_called_once_with(including_emulation=False)
                    for allocate in (torch.nn.Linear, torch.randn):
                        self.assertIs(allocate.call_args.kwargs["dtype"], getattr(torch, dtype))

    def test_exclusive_run_dir_post_proposal_vram_and_prompt(self):
        trace = self.work / "traces/api_round_01_attempt_01.json"
        trace.parent.mkdir(parents=True)
        trace.write_text("previous")
        propose = Mock(return_value=self.edit)
        driver = self.enterContext(patch.object(loop, "run_trl_subprocess"))
        with self.assertRaises(FileExistsError):
            loop.run_grpo_loop(self.spec, self.work, propose)
        self.snapshot.assert_not_called()
        propose.assert_not_called()
        self.assertEqual(trace.read_text(), "previous")
        self.assertEqual(list(self.work.iterdir()), [trace.parent])

        spec = replace(self.spec, mode="kernel-bench", min_free_mem_mib=1000)
        def free_memory(*args, **kwargs):
            return "0, 500, 1500" if propose.called else "0, 2000, 0"

        with patch.object(evaluator.subprocess, "check_output", side_effect=free_memory) as probe:
            result = loop.run_grpo_loop(spec, self.root / "busy", propose)
        self.assertEqual(probe.call_count, 2)
        propose.assert_called_once()
        driver.assert_not_called()
        self.assertIn("gpu_busy_external", result.termination)
        receipt = json.loads((self.root / "busy/round_01/not_started.json").read_text())
        self.assertEqual(receipt["proposal"]["target_file"], ENTROPY)

        devices = [dict(index="0", name="accelerator", compute_cap="9.0", memory_total_mib=81920),
                   dict(index="1", name="other", compute_cap="6.1", memory_total_mib=12288)]
        self.snapshot.return_value = {"gpus": {"devices": devices}}
        stop = json.dumps(dict(action="stop", reason="done", stop_kind="screened", evidence_ids=["A1"]))
        for mode, gpu in (("grpo-trainer", "0"), ("grpo-trainer", "1"),
                          ("kernel-bench", "0"), ("kernel-bench", "1")):
            with (
                self.subTest(mode=mode, gpu=gpu),
                patch.object(transport, "complete", side_effect=[json.dumps(self.edit), stop]) as api,
            ):
                work = self.root / f"{mode}-{gpu}"
                proposer = loop.astra_proposer(self.root, self.repo, trace_dir=work / "traces")
                result = loop.run_grpo_loop(replace(self.spec, mode=mode, devices=(gpu,)), work,
                                            proposer, run_trial_fn=Mock(return_value=self.base))
                self.assertEqual((result.rounds_run, result.rejects), (1, 1))
                self.assertEqual(result.termination, "screened")
                body = json.loads(api.call_args.args[1].splitlines()[-1])
                self.assertEqual(body["mode"], mode)
                self.assertEqual([d["name"] for d in body["hardware"]], [devices[int(gpu)]["name"]])
                self.assertNotIn("fast_path_skill", body)
                self.assertEqual(body["assigned_skills"], {})
