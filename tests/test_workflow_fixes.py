"""Regression tests for workflow fixes: retry, lock-free polling, cache, backpressure, memory, search."""

import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.multi_task_scheduler import HardwareLeaseQueue, ScheduledExperiment
from agent_framework.pilots import context_memory, source_overlay, unified_loop
from agent_framework.pilots.adapters.base import _has_ninja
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


if __name__ == "__main__":
    unittest.main()
