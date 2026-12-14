"""Bounded first GPU snapshot, per-run archive, no device or provider calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council, resources, trace_archive
from agent_framework.pilots.kernel_loop.pacing import _pressure

A = "GPU-12345678-0000-1111-2222-333333333333"


class OpeningSamples(unittest.TestCase):
    def test_three_polls_reach_live_pressure_without_changing_thresholds(self):
        m = resources.ResourceMonitor([A])
        m._thread = object()
        with patch.object(resources.subprocess, "run") as smi:
            smi.return_value.stdout = f"{A}, 0, 1, 14, 46068, 40, 28, 100\n"
            m._sample()
            self.assertEqual(_pressure(m.snapshot(), 1), "unknown")
            m._sample()
            self.assertFalse(m._opening.is_set())
            m._sample()
            self.assertTrue(m._opening.is_set())
            m.prime()
            self.assertEqual(_pressure(m.snapshot(), 1), "light")
            self.assertEqual(smi.call_count, 3)

    def test_no_thread_and_incomplete_never_hang(self):
        m = resources.ResourceMonitor([A])
        with patch.object(m._opening, "wait") as wait:
            m.prime()
            wait.assert_not_called()
            m._thread = object()
            m.prime()
            wait.assert_called_once_with(timeout=2.5)
        self.assertEqual(_pressure(m.snapshot(), 1), "unknown")

    def test_faults_do_not_create_idle_capacity(self):
        m = resources.ResourceMonitor([A])
        with patch.object(resources, "_query", side_effect=OSError):
            for _ in range(3):
                m._sample()
        self.assertTrue(m._opening.is_set())
        self.assertEqual(_pressure(m.snapshot(), 1), "unknown")


class PrivateCycle(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dest = root / "runs/C91"
        self.out = root / "vault"
        self.cfg = root / "config"
        self.cfg.mkdir()
        self.flag = self.cfg / "api-trace.enabled"
        self.flag.write_text("private-v1")
        self.flag.chmod(0o600)
        for folder in [self.dest, root / "runs/C9"]:
            path = folder / "director1"
            path.mkdir(parents=True)
            (path / "request.json").write_text("{}")
        self.enterContext(
            patch(
                "sys.argv",
                [
                    "council",
                    str(self.dest),
                    "--site",
                    str(root / "site"),
                    A,
                    "F5",
                    "--config",
                    str(self.cfg),
                    "--trace-archive",
                    str(self.out),
                ],
            )
        )

    def test_only_current_tree_on_director_failure(self):
        old = council.os.umask(0o077)
        try:
            with (
                patch.object(council, "run", return_value="director_failed"),
                patch("builtins.print"),
            ):
                with self.assertRaises(SystemExit) as exc:
                    council.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertTrue((self.out / "requests/runs/C91/director1/request.json").exists())
            self.assertFalse((self.out / "requests/runs/C9").exists())
            self.assertEqual(
                trace_archive.archive(self.out, [self.dest.parent], only_run="C91")["unchanged"], 1
            )
        finally:
            council.os.umask(old)

    def test_no_credentials_or_transmission_if_not_enabled(self):
        self.flag.unlink()
        old = council.os.umask(0o077)
        try:
            with patch.object(council, "run") as run, patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    council.main()
                run.assert_not_called()
        finally:
            council.os.umask(old)

    def test_invalid_run_cannot_walk_parent(self):
        for name in ("../C91", "C91/director1", "C91/..", "..", ""):
            with self.assertRaises(ValueError):
                trace_archive.archive(self.out, [self.dest.parent], only_run=name)
