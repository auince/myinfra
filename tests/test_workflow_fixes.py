"""Regression tests for workflow fixes: retry, lock-free polling, cache, backpressure, memory, search."""

import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.multi_task_scheduler import HardwareLeaseQueue, MultiTaskScheduler, ScheduledExperiment
from agent_framework.pilots import context_memory, source_overlay, unified_loop
from agent_framework.pilots.adapters.base import _has_flashinfer_jit_toolchain, _has_ninja
from agent_framework.pilots.proposal_api import request_patch
from agent_framework.pilots.worker_launch import seed_compile_cache


class WorkflowFixesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))

    def test_preflight_retry_feeds_error_back_to_optimizer(self):
        repo = self.root / "repo"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg/__init__.py").touch()
        (repo / "pkg/ops.py").write_text("def step(x):\n    return x * 1\n")
        seen_feedback = []
        replies = iter([
            {"name": "bad", "file_edits": {"pkg/ops.py": [{"old": "missing_line", "new": "x"}]}},
            {"name": "good", "file_edits": {"pkg/ops.py": [{"old": "return x * 1", "new": "return x"}]}},
        ])

        def request(ctx):
            seen_feedback.append(ctx.get("retry_feedback"))
            return next(replies)

        def validate(patch_data):
            source_overlay.preflight_overlay(
                repo, patch_data, ("pkg/ops.py",), package_name="pkg", allow_package_edits=True
            )

        proposal, _ = request_patch(request, {"task_id": "t"}, [], max_attempts=3, validate_patch=validate)
        self.assertEqual(proposal["name"], "good")
        self.assertIsNone(seen_feedback[0])
        self.assertIn("anchor must occur exactly once", seen_feedback[1])
        self.assertFalse((self.root / "overlay").exists())

    def test_lock_free_external_busy_probe_does_not_block_submit_or_release(self):
        probing = threading.Event()
        release_probe = threading.Event()
        probe_calls = []

        def checker(devices):
            probe_calls.append(devices)
            if devices == ("1",):
                probing.set()
                release_probe.wait(5)
                return False
            return True

        queue = HardwareLeaseQueue(self.root, gpu_idle_checker=checker, external_busy_timeout_s=5)
        self.addCleanup(queue.shutdown)
        try:
            blocked = queue.submit_async(ScheduledExperiment(
                "T1", "B1", (), "stage1_screen", lambda d: d, ("1",), gpu_count=1
            ))
            self.assertTrue(probing.wait(5))
            # While checker blocks on GPU 1, submitting and querying pool_status must NOT deadlock.
            t0 = time.monotonic()
            other = queue.submit_async(ScheduledExperiment(
                "T2", "O1", (), "stage1_screen", lambda d: d, ("2",), gpu_count=1
            ))
            status = queue.pool_status(("0", "1"))
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(status["total_gpus"], 2)
            release_probe.set()
            self.assertFalse(blocked.done())
            self.assertIsNotNone(other)
        finally:
            release_probe.set()
        self.assertGreaterEqual(len(probe_calls), 1)

    def test_baseline_compile_cache_copies_flashinfer_dirs(self):
        src = self.root / "b1"
        dst = self.root / "b2"
        for sub in ("cache", "vllm-cache", "triton", "xdg/flashinfer", ".cache"):
            d = src / sub
            d.mkdir(parents=True, exist_ok=True)
            (d / "artifact.bin").write_bytes(b"ok")
        seed_compile_cache(src, dst)
        for sub in ("cache", "vllm-cache", "triton", "xdg/flashinfer", ".cache"):
            self.assertEqual((dst / sub / "artifact.bin").read_bytes(), b"ok")

    def test_has_ninja_checks_target_python_bin_dir(self):
        venv_bin = self.root / "venv/bin"
        venv_bin.mkdir(parents=True)
        py = venv_bin / "python"
        py.write_text("")
        ninja = venv_bin / "ninja"
        ninja.write_text("#!/bin/sh\n")
        os.chmod(ninja, 0o755)
        with patch.dict(os.environ, {"PATH": "/nonexistent_dir_xyz"}):
            self.assertTrue(_has_ninja(str(py)))
            ninja.unlink()
            self.assertFalse(_has_ninja(str(py)))

    def test_has_flashinfer_jit_toolchain_checks_worker_path_and_cuda_home(self):
        tools_bin = self.root / "tools/bin"
        venv_bin = self.root / "other_venv/bin"
        cuda_bin = self.root / "cuda/bin"
        for d in (tools_bin, venv_bin, cuda_bin):
            d.mkdir(parents=True)
        for p in (venv_bin / "ninja", tools_bin / "ninja", cuda_bin / "nvcc"):
            p.write_text("#!/bin/sh\n")
            os.chmod(p, 0o755)
        # ninja only in venv outside worker PATH -> False.
        self.assertFalse(_has_flashinfer_jit_toolchain({"PATH": str(self.root / "empty")}))
        # ninja in worker PATH, nvcc missing everywhere -> False.
        with patch.object(Path, "is_file", return_value=False):
            self.assertFalse(_has_flashinfer_jit_toolchain({"PATH": str(tools_bin)}))
        # ninja in worker PATH and nvcc in CUDA_HOME -> True.
        self.assertTrue(_has_flashinfer_jit_toolchain({"PATH": str(tools_bin), "CUDA_HOME": str(self.root / "cuda")}))
        # ninja in worker PATH and nvcc in CUDA_PATH -> True.
        self.assertTrue(_has_flashinfer_jit_toolchain({"PATH": str(tools_bin), "CUDA_PATH": str(self.root / "cuda")}))
        # Both on worker PATH -> True.
        self.assertTrue(_has_flashinfer_jit_toolchain({"PATH": f"{tools_bin}{os.pathsep}{cuda_bin}"}))

    def test_multi_task_scheduler_forwards_external_busy_timeout(self):
        from agent_framework import multi_task_scheduler as mts
        manifest = self.root / "manifest.json"
        session = self.root / "session"
        manifest.write_text(json.dumps({
            "session_dir": str(session),
            "external_busy_timeout_s": 14400,
            "tasks": [],
        }), encoding="utf-8")
        captured = {}

        class FakeScheduler:
            def __init__(self, directory, specs, **kwargs):
                captured.update(kwargs)
            def run(self):
                return {}

        with patch.object(mts, "MultiTaskScheduler", FakeScheduler):
            mts.main(["--manifest", str(manifest)])
        self.assertEqual(captured["external_busy_timeout_s"], 14400)

        with patch.object(MultiTaskScheduler, "_prepare", return_value=(None, None, {})):
            sched = MultiTaskScheduler(
                session, [mts.TaskSpec("T1", adapter="vllm_serve")], external_busy_timeout_s=14400
            )
        try:
            self.assertEqual(sched.queue._external_busy_timeout, 14400.0)
        finally:
            sched.queue.shutdown()

    def test_datacenter_gpu_hardware_family_and_dead_end_retention(self):
        cases = {
            "NVIDIA L40": "L40",
            "NVIDIA L40S": "L40S",
            "NVIDIA A100-SXM4-80GB": "A100",
            "NVIDIA H100 80GB HBM3": "H100",
            "NVIDIA H200": "H200",
            "NVIDIA H20": "H20",
            "NVIDIA B200": "B200",
            "NVIDIA A10G": "A10G",
            "Tesla V100-SXM2-32GB": "V100",
            "NVIDIA GeForce RTX 4070 Ti SUPER": "RTX 4070 Ti SUPER",
            "TITAN Xp": "TITAN Xp",
            "AMD Instinct MI300X": "MI300X",
            "cpu only host": "cpu",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(context_memory.hardware_family(raw), expected)

        work = self.root / "mem"
        work.mkdir()
        mgr = context_memory.ContextMemoryManager(work=work, adapter="generic", task_id="t", hardware="NVIDIA L40")
        self.assertEqual(mgr.hardware, "L40")
        # Build history with one high-frequency pitfall (repeated 5x) and many 1-off pitfalls.
        rows = []
        r = 1
        for i in range(5):
            rows.append(dict(round=r, wave=r, node_id=f"A{r}", parent_id="base", layer="L1",
                             status="REJECT", files=["pkg/ops.py"], name="frequent_pitfall",
                             speedup=0.9, reasons=["unstable_baseline"]))
            r += 1
        for i in range(15):
            rows.append(dict(round=r, wave=r, node_id=f"A{r}", parent_id="base", layer="L1",
                             status="REJECT", files=["pkg/ops.py"], name=f"oneoff_{i}_" + "x" * 60,
                             speedup=0.9, reasons=["slow_kernel"], diagnostic="d" * 120))
            r += 1
        mgr.hydrate(rows)
        _, ctx = mgr.context("propose", layer="L1", files=["pkg/ops.py"])
        names = [d["focus_or_name"] for d in ctx["tier2_summary"]["dead_ends"]]
        self.assertIn("frequent_pitfall", names)

    def test_optimizer_search_and_symbol_read(self):
        repo = self.root / "repo"
        (repo / "pkg/deep").mkdir(parents=True)
        (repo / "pkg/__init__.py").touch()
        (repo / "pkg/main.py").write_text("def entry(x):\n    return x\n")
        (repo / "pkg/deep/cache_config.py").write_text("class CacheConfig:\n    block_size = 16\n")
        replies = iter([
            {"action": "search", "pattern": "CacheConfig"},
            {"action": "read", "requests": [{"file": "pkg/deep/cache_config.py", "symbol": "CacheConfig"}]},
            {"action": "skip", "reason": "done"},
        ])
        with patch.object(unified_loop, "_complete", side_effect=lambda *a, **kw: next(replies)):
            ctx = {"node_id": "A1", "package_name": "pkg"}
            out = unified_loop._optimize(None, None, repo, ["pkg/main.py"], ctx, None, 0, allow_package_reads=True)
        self.assertEqual(out["action"], "skip")
        self.assertIn("pkg/deep/cache_config.py", ctx["windows"][0]["search"]["files"])
        self.assertIn("block_size = 16", ctx["windows"][1]["lines"])
        # Restricted scope must reject search.
        with patch.object(unified_loop, "_complete", return_value={"action": "search", "pattern": "CacheConfig"}):
            with self.assertRaisesRegex(ValueError, "unapproved"):
                unified_loop._optimize(None, None, repo, ["pkg/main.py"],
                                       {"node_id": "A2", "package_name": "pkg"}, None, 0, allow_package_reads=False)

    def test_search_prioritizes_primary_package_and_pipeline(self):
        repo = self.root / "repo_prio"
        (repo / "vllm").mkdir(parents=True)
        (repo / "vllm/__init__.py").touch()
        (repo / "vllm/target.py").write_text("TARGET_TOKEN = 1\n")
        site = self.root / "site"
        aaa = site / "aaa_companion"
        aaa.mkdir(parents=True)
        (aaa / "__init__.py").touch()
        for i in range(5):
            (aaa / f"m{i}.py").write_text("noise\n")
        pipe = self.root / "vllm_serve_pipeline.py"
        pipe.write_text("TARGET_TOKEN = 2\n")
        res = unified_loop._search_packages(
            repo, "TARGET_TOKEN", "vllm", {"aaa_companion": aaa},
            extra_sources={"_pipeline/vllm_serve_pipeline.py": pipe}, max_files=3,
        )
        self.assertIn("_pipeline/vllm_serve_pipeline.py", res["files"])
        self.assertIn("vllm/target.py", res["files"])
        # Explicitly targeting _pipeline also works.
        res_pipe = unified_loop._search_packages(
            repo, "TARGET_TOKEN", "vllm", {"aaa_companion": aaa},
            target_pkg="_pipeline", extra_sources={"_pipeline/vllm_serve_pipeline.py": pipe},
        )
        self.assertEqual(res_pipe["files"], ["_pipeline/vllm_serve_pipeline.py"])

    def test_stage2_baseline_compile_cache_is_shared_at_task_root(self):
        from types import SimpleNamespace
        from agent_framework.pilots.unified_loop import _measure

        work = self.root / "task"
        a1_s2 = work / "A1/stage2_realistic"
        a2_s2 = work / "A2/stage2_realistic"
        spec = SimpleNamespace(devices=(), source_root=self.root, min_speedup=1.0)
        calls = []

        class FakeAdapter:
            arm_names = ("b1", "c", "b2")
            def run_arm(self, settings, arm, path, bwrap=False):
                calls.append((arm, (arm / "cache/hit.bin").is_file()))
                if path is None and arm.name == "b1":
                    (arm / "cache").mkdir(parents=True, exist_ok=True)
                    (arm / "cache/hit.bin").write_bytes(b"s2")
                return {"device": "cpu"}
            def judge_bcb(self, settings, trial, overlay):
                for p in (None, overlay, None):
                    trial(p)
                return {"status": "PASS", "speedup": 1.1, "correctness_ok": True, "device": "cpu"}

        ad = FakeAdapter()
        _measure(ad, spec, a1_s2, self.root, {"node_id": "A1", "task_id": "t", "parent_ids": ["base"]},
                 "stage2_realistic", None, False, None, time.monotonic, cache_root=work)
        _measure(ad, spec, a2_s2, self.root, {"node_id": "A2", "task_id": "t", "parent_ids": ["base"]},
                 "stage2_realistic", None, False, None, time.monotonic, cache_root=work)
        self.assertTrue((work / "_baseline_compile_cache_stage2_realistic/cache/hit.bin").is_file())
        self.assertFalse((work / "A1/_baseline_compile_cache_stage2_realistic").exists())
        # A2's b1 arm must have been seeded from the shared task-root stage2 cache.
        self.assertEqual(calls[3][1], True)

    def test_malformed_nonempty_patch_triggers_preflight_retry_and_transformers_adapter(self):
        from agent_framework.pilots.transformers_loop.adapter import TransformersAdapter
        repo = self.root / "tf_repo"
        (repo / "transformers").mkdir(parents=True)
        (repo / "transformers/__init__.py").touch()
        (repo / "transformers/model.py").write_text("x = 1\n")
        ad = TransformersAdapter()
        with self.assertRaises(ValueError):
            ad.preflight_proposal(repo, {"name": "bad", "files": {"transformers/model.py": {}}},
                                  ("transformers/model.py",), allow_package_edits=True)
        ad.preflight_proposal(repo, {"name": "ok", "diagnosis": "d", "rationale": "r",
                                     "file_edits": {"transformers/model.py": [{"old": "x = 1", "new": "x = 2"}]}},
                              ("transformers/model.py",), allow_package_edits=True)

    def test_scheduler_dispatches_newly_freed_gpu_during_external_backoff(self):
        def checker(devices):
            return devices != ("1",)

        queue = HardwareLeaseQueue(self.root, gpu_idle_checker=checker, external_busy_timeout_s=5)
        self.addCleanup(queue.shutdown)
        g0_started, release_g0 = threading.Event(), threading.Event()
        self.addCleanup(release_g0.set)
        h = queue.submit_async(ScheduledExperiment(
            "T1", "H0", (), "stage1_screen",
            lambda d: (g0_started.set(), release_g0.wait(5), d)[2], ("0",), gpu_count=1
        ))
        self.assertTrue(g0_started.wait(5))
        # Submit a 1-GPU request that tries GPU 1 (externally busy -> backoff).
        w = queue.submit_async(ScheduledExperiment(
            "T2", "W1", (), "stage1_screen", lambda d: d, ("0", "1"), gpu_count=1
        ))
        time.sleep(0.08)
        # Release GPU 0: W1 must grab GPU 0 immediately without stalling on GPU 1's backoff.
        t0 = time.monotonic()
        release_g0.set()
        self.assertEqual(h.result(5).result, ("0",))
        self.assertEqual(w.result(1).result, ("0",))
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_native_cpp_comment_hash_does_not_fail_directive_check(self):
        from myinfra_native import validate_cpp_source
        validate_cpp_source(
            '// step #1: multiply\n'
            '/* step #2: add\n   multiline #3 */\n'
            '#include <stdint.h>\n'
            'extern "C" void f(int32_t* x) { x[0] = x[0] * 2 + 1; }\n'
        )
        for bad in ('#define A 1\n', '#include <unistd.h>\n'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "unsupported native directive"):
                validate_cpp_source(bad)

    def test_grpo_proposer_supports_search_and_symbol_read(self):
        from agent_framework.pilots.grpo_loop import loop as grpo_loop

        repo = self.root / "grpo_repo"
        (repo / "trl/trainer").mkdir(parents=True)
        (repo / "trl/__init__.py").touch()
        (repo / "trl/trainer/__init__.py").touch()
        (repo / "trl/trainer/grpo_trainer.py").write_text("class GRPOTrainer:\n    pass\n")
        site = self.root / "grpo_site"
        tf_pkg = site / "transformers"
        tf_pkg.mkdir(parents=True)
        (tf_pkg / "__init__.py").touch()
        (tf_pkg / "optimization.py").write_text(
            "def helper():\n    return 0\n\nclass Adafactor:\n    def step(self):\n        return 1\n"
        )
        prompts_seen = []
        replies = iter([
            json.dumps({"action": "search", "pattern": "Adafactor", "package": "transformers"}),
            json.dumps({"action": "read", "requests": [{"file": "transformers/optimization.py", "symbol": "Adafactor"}]}),
            json.dumps({"action": "skip", "reason": "done"}),
        ])

        def fake_complete(cfg, prompt, work, controller, api_retries=0):
            prompts_seen.append(prompt)
            return next(replies)

        propose = grpo_loop.astra_proposer(self.root / "cfg", repo, max_read_turns=3)
        propose.set_source_scope({}, {"transformers": tf_pkg}, True)
        with patch.object(grpo_loop, "complete_with_retry", side_effect=fake_complete):
            out = propose(1, [], ["trl/trainer/grpo_trainer.py"])
        self.assertEqual(out["action"], "skip")
        self.assertIn("transformers/optimization.py", prompts_seen[1])
        self.assertIn("def step(self):", prompts_seen[2])

        # Restricted scope must reject search.
        propose_restricted = grpo_loop.astra_proposer(self.root / "cfg", repo, max_read_turns=3)
        propose_restricted.set_source_scope({}, {"transformers": tf_pkg}, False)
        with patch.object(
            grpo_loop, "complete_with_retry",
            return_value=json.dumps({"action": "search", "pattern": "Adafactor", "package": "transformers"}),
        ):
            with self.assertRaisesRegex(ValueError, "disallowed package search"):
                propose_restricted(1, [], ["trl/trainer/grpo_trainer.py"])

    def test_launch_command_disables_hub_kernels_offline(self):
        from agent_framework.pilots import worker_launch

        work = self.root / "worker"
        work.mkdir()
        env = {}
        worker_launch.launch_command(["python3", "-c", "pass"], work, env, devices=[], restricted=False)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["USE_HUB_KERNELS"], "NO")

    def test_workload_confirmation_scales_timeout(self):
        from agent_framework.pilots.adapters.base import Workload

        base = Workload(self.root, str(self.root), str(self.root), timeout_s=2400)
        self.assertEqual(base.confirmation().timeout_s, 6000.0)
        large = Workload(self.root, str(self.root), str(self.root), timeout_s=7200)
        self.assertEqual(large.confirmation().timeout_s, 7200.0)
        custom = Workload(self.root, str(self.root), str(self.root), timeout_s=2400, confirm_timeout_s=4500)
        self.assertEqual(custom.confirmation().timeout_s, 4500.0)
        with self.assertRaises(ValueError):
            Workload(self.root, str(self.root), str(self.root), confirm_timeout_s=0)

    def test_driver_adapter_retries_transient_baseline_vram_error(self):
        import subprocess
        from agent_framework.pilots.adapters.base import DriverAdapter, Workload

        class _DummyAdapter(DriverAdapter):
            driver = "vllm_serve_driver"
            default_targets = ("vllm/model_executor/models/qwen3.py",)
            rate = "output_tokens_per_s"
            unit = "tokens/s"
            execution = {}

        spec = Workload(self.root, str(self.root), str(self.root), devices=("0",))
        adapter = _DummyAdapter()
        calls = []

        def fake_run(cmd, cwd, env, stdout, stderr, check, timeout):
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                stdout.write(
                    "ValueError: Free memory on device cuda:0 (25.51/44.39 GiB) on startup "
                    "is less than desired GPU memory utilization (0.92, 40.84 GiB).\n"
                )
                stdout.flush()
                raise subprocess.CalledProcessError(1, cmd)
            (Path(cwd) / "metrics.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

        work_base = self.root / "arm_base"
        with (
            patch("agent_framework.pilots.adapters.base.subprocess.run", side_effect=fake_run),
            patch("agent_framework.pilots.adapters.base.launch_command", side_effect=lambda c, *a, **k: (c, "sha")),
            patch("agent_framework.pilots.adapters.base.verify_worker"),
            patch("agent_framework.pilots.adapters.base.time.sleep") as mock_sleep,
        ):
            out = adapter.run_arm(spec, work_base, None, bwrap=False)
        self.assertEqual(out, {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertTrue((work_base / "driver.attempt1.log").is_file())
        mock_sleep.assert_called_once()

        # Candidate overlay must NOT retry on startup VRAM errors.
        cand_dir = self.root / "cand_overlay"
        cand_dir.mkdir()
        (cand_dir / "vllm").mkdir()
        work_cand = self.root / "arm_cand"
        calls.clear()
        with (
            patch("agent_framework.pilots.adapters.base.subprocess.run", side_effect=fake_run),
            patch("agent_framework.pilots.adapters.base.worker_overlay", return_value=(cand_dir, None)),
            patch("agent_framework.pilots.adapters.base.launch_command", side_effect=lambda c, *a, **k: (c, "sha")),
            patch("agent_framework.pilots.adapters.base.verify_worker"),
            patch("agent_framework.pilots.adapters.base.time.sleep"),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                adapter.run_arm(spec, work_cand, cand_dir, bwrap=False)
        self.assertEqual(len(calls), 1)

    def test_should_retry_unstable_stage1_helper(self):
        from agent_framework.pilots import unified_loop

        self.assertTrue(
            unified_loop._should_retry_unstable_stage1(
                {"status": "INVALID", "reasons": ["unstable_baseline"], "speedup": 1.25}, 12.0
            )
        )
        self.assertFalse(
            unified_loop._should_retry_unstable_stage1(
                {"status": "INVALID", "reasons": ["unstable_baseline"], "speedup": 1.25}, 250.0
            )
        )
        self.assertFalse(
            unified_loop._should_retry_unstable_stage1(
                {"status": "INVALID", "reasons": ["unstable_baseline"], "speedup": 0.9}, 10.0
            )
        )
        self.assertFalse(
            unified_loop._should_retry_unstable_stage1(
                {"status": "REJECT", "reasons": ["insufficient_speedup"], "speedup": 1.001}, 10.0
            )
        )

    def test_register_fake_none_fallback_and_local_save(self):
        from agent_framework.pilots.kernel_loop.materialize import _guard

        code = (
            "import torch\n"
            "try:\n"
            "    @torch.library.custom_op('myinfra::op', mutates_args=())\n"
            "    def _op(x: torch.Tensor) -> torch.Tensor:\n"
            "        return x\n"
            "    @_op.register_fake\n"
            "    def _fake(x):\n"
            "        return x.new_empty(x.shape)\n"
            "except Exception:\n"
            "    _op = None\n"
        )
        _guard("", code, allow_runtime_tuning=True)

        # Direct local variable named `save` (non-called, non-imported) is allowed.
        _guard("", "def f(x):\n    save = x\n    return save\n", allow_runtime_tuning=True)

        # Importing or calling save remains forbidden.
        with self.assertRaises(ValueError):
            _guard("", "import torch\ndef f(x):\n    torch.save(x, 'a')\n", allow_runtime_tuning=True)
        with self.assertRaises(ValueError):
            _guard("", "def f(save, x):\n    return save(x)\n", allow_runtime_tuning=True)
        with self.assertRaises(ValueError):
            _guard("", "import torch\nobj = object()\nobj.register_fake(lambda x: x)\n", allow_runtime_tuning=True)

    def test_native_allows_safe_ifdef_guards_but_rejects_define(self):
        from myinfra_native import validate_cpp_source

        validate_cpp_source(
            "#ifdef __CUDACC__\n"
            "__global__ void k(float* x) { x[0] = 1.0f; }\n"
            "#else\n"
            "void k(float* x) { x[0] = 1.0f; }\n"
            "#endif\n"
        )
        validate_cpp_source(
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
            "int v = 1;\n"
            "#endif\n"
        )
        for bad in ("#define FOO 1\n", "#ifdef ARBITRARY_MACRO\n#endif\n", "#if 1\n#endif\n"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "unsupported native directive"):
                validate_cpp_source(bad)

    def test_grpo_pipeline_docstrings_and_default_read_turns(self):
        import inspect
        from agent_framework.pilots.eval_pipelines import grpo_pipeline
        from agent_framework.pilots.grpo_loop import loop as grpo_loop

        ro_doc = inspect.getdoc(grpo_pipeline.runtime_options) or ""
        cfg_doc = inspect.getdoc(grpo_pipeline.grpo_config_overrides) or ""
        prep_doc = inspect.getdoc(grpo_pipeline.prepare_trainer) or ""
        for token in ("allow_tf32", "sdpa_backends", "deterministic"):
            self.assertIn(token, ro_doc)
        for token in ("generation_kwargs", "cache_implementation", "ddp_bucket_cap_mb", "torch_compile"):
            self.assertIn(token, cfg_doc)
        self.assertIn("GRPOTrainer", prep_doc)
        sig = inspect.signature(grpo_loop.astra_proposer)
        self.assertGreaterEqual(sig.parameters["max_read_turns"].default, 6)

    def test_merge_overlays_conflict_fallback(self):
        from agent_framework.pilots.source_overlay import merge_overlays

        base = self.root / "base"
        pa = self.root / "pa"
        pb = self.root / "pb"
        for d in (base, pa, pb):
            (d / "pkg").mkdir(parents=True)
            (d / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (base / "pkg" / "m.py").write_text("x = 1\n", encoding="utf-8")
        (pa / "pkg" / "m.py").write_text("x = 2\n", encoding="utf-8")
        (pb / "pkg" / "m.py").write_text("x = 3\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "merge conflict"):
            merge_overlays(base, pa, pb, self.root / "out_strict", package_name="pkg")

        out = self.root / "out_fallback"
        info = merge_overlays(base, pa, pb, out, package_name="pkg", allow_conflicts=True)
        self.assertIn("pkg/m.py", info["conflicts"])
        self.assertIn("parent_a_diff", info["conflicts"]["pkg/m.py"])
        self.assertIn("parent_b_diff", info["conflicts"]["pkg/m.py"])
        self.assertEqual((out / "pkg" / "m.py").read_text(encoding="utf-8"), "x = 2\n")


if __name__ == "__main__":
    unittest.main()
