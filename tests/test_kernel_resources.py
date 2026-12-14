"""Offline device telemetry tests. No GPU or provider is contacted."""

import copy
import json
import subprocess
import threading
import unittest
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import resources

A, B = ("GPU-" + digit * 8 + "-0000-1111-2222-333333333333" for digit in ("a", "b"))


def line(device=A, gpu=0, mem=14, size=46068, extra="39.81, 30, 210", active=1):
    return f"{device}, {gpu}, {active}, {mem}, {size}, {extra}\n"


class ResourceMonitorTest(unittest.TestCase):
    def setUp(self):
        self.smi = self.enterContext(patch.object(resources.subprocess, "run"))
        self.smi.return_value.stdout = line()
        self.clock = self.enterContext(patch.object(resources, "time")).monotonic
        self.clock.return_value = 0

    def snapshot(self, monitor):
        data = monitor.snapshot()
        encoded = json.dumps(data, allow_nan=False)
        self.assertNotIn("GPU-", encoded)
        self.assertEqual(resources.validate_snapshot(json.loads(encoded)), data)
        return data

    def test_order_uuid_allowlist_and_context_lifecycle(self):
        self.smi.return_value.stdout = line(B, 93, 40960) + line(A.upper())
        with resources.ResourceMonitor([A, B]) as monitor:
            data = self.snapshot(monitor)
            self.assertTrue(data["ready"])
            first, second = data["sites"]
            self.assertEqual((first["site"], second["site"]), (0, 1))
            self.assertEqual(first["gpu_pct"]["now"], 0)
            self.assertEqual(second["gpu_pct"]["now"], 93)
            self.assertEqual(second["used_mib"]["now"], 40960)
            self.assertEqual(second["total_mib"], 46068)
            self.assertEqual(second["mem_active_pct"]["avg"], 1)
            self.assertEqual(second["power_w"]["now"], 39.81)
            self.assertEqual(second["temp_c"]["now"], 30)
            self.assertEqual(second["sm_mhz"]["now"], 210)
            self.assertEqual(self.snapshot(monitor), data)
        self.assertFalse(monitor._thread.is_alive())
        self.assertFalse(self.snapshot(monitor)["ready"])
        self.smi.assert_called_once()
        cmd = self.smi.call_args.args[0]
        self.assertEqual(cmd[0], "nvidia-smi")
        self.assertIn(f"--id={A},{B}", cmd)
        self.assertEqual(set(self.smi.call_args.kwargs["env"]), {"PATH", "LC_ALL"})
        self.assertTrue(self.smi.call_args.kwargs["check"])
        self.assertGreater(self.smi.call_args.kwargs["timeout"], 0)

    def test_inflight_query_does_not_block_snapshot_or_extend_freshness(self):
        monitor = resources.ResourceMonitor([A])
        blocked, release = threading.Event(), threading.Event()
        self.clock.side_effect = lambda: 0 if not self.smi.call_count else 4

        def delayed_result(*args, **kwargs):
            if self.smi.call_count == 2:
                blocked.set()
                release.wait(timeout=3)
            return subprocess.CompletedProcess([], 0, line())

        self.smi.side_effect = delayed_result
        with monitor:
            try:
                self.assertTrue(blocked.wait(timeout=2))
                view = self.snapshot(monitor)
                self.assertFalse(view["ready"])
                self.assertEqual(view["sites"][0]["state"], "stale")
            finally:
                release.set()
        self.assertFalse(monitor._thread.is_alive())

    def test_sliding_window_nearest_rank_and_idle_busy(self):
        monitor = resources.ResourceMonitor([A], window_s=10)
        # The first sample falls exactly outside (t-10, t].
        for second, value in enumerate([100, 0, 0, 20, 30, 40, 50, 60, 80, 90, 99]):
            self.clock.return_value = second
            self.smi.return_value.stdout = line(gpu=value, mem=value + 7)
            monitor._sample()
        site = self.snapshot(monitor)["sites"][0]
        self.assertEqual(site["samples"], 10)
        self.assertEqual(site["gpu_pct"], {"avg": 46.9, "now": 99, "p90": 90})
        self.assertEqual(site["used_mib"]["p90"], 97)
        self.assertEqual((site["idle_pct"], site["busy_pct"]), (20, 20))
        self.clock.return_value = 14
        site = self.snapshot(monitor)["sites"][0]
        self.assertEqual(site["state"], "stale")
        self.assertNotIn("gpu_pct", site)
        self.assertNotIn("idle_pct", site)
        self.clock.return_value = 20
        self.assertEqual(self.snapshot(monitor)["sites"][0]["samples"], 0)
        self.assertFalse(self.snapshot(monitor)["ready"])

    def test_missing_card_no_zero_fill_and_recovery(self):
        monitor = resources.ResourceMonitor([A, B])
        for second, output in enumerate(
            (line() + line(B, 99), line(), line() + line(B, 51))
        ):
            self.clock.return_value = second
            self.smi.return_value.stdout = output
            monitor._sample()
            data = self.snapshot(monitor)
            first, second_site = data["sites"]
            self.assertEqual(first["state"], "ready")
            if second == 1:
                self.assertFalse(data["ready"])
                self.assertEqual(second_site["state"], "unavailable")
                self.assertNotIn("gpu_pct", second_site)
        self.assertTrue(data["ready"])
        self.assertEqual(second_site["missed"], 1)
        self.assertEqual(second_site["gpu_pct"]["avg"], 75)

    def test_wrong_or_duplicate_devices_and_nonfinite_or_malformed_metrics(self):
        for output in (
            "",
            line(B),
            line() + line(B),
            line() + line(),
            "bad, output",
            line(gpu="N/A"),
            line(gpu=-1),
            line(gpu=101),
            line(size=0),
            line(mem=90000),
            line(extra="NaN, 10, 10"),
            line(extra="Inf, 10, 10"),
            line(extra="1, 1"),
            line(extra="200, 40, -100"),
            line(extra="200, 40, 100, unknown"),
        ):
            with self.subTest(output=output):
                self.smi.return_value.stdout = output
                monitor = resources.ResourceMonitor([A])
                monitor._sample()
                data = self.snapshot(monitor)
                self.assertFalse(data["ready"])
                self.assertNotIn("gpu_pct", data["sites"][0])

    def test_unsupplied_optional_sensors_stay_unknown(self):
        self.smi.return_value.stdout = line(
            extra="[N/A], N/A, [Not Supported]", active="[N/A]"
        )
        monitor = resources.ResourceMonitor([A])
        monitor._sample()
        site = self.snapshot(monitor)["sites"][0]
        self.assertEqual(site["state"], "ready")
        for name in ("temp_c", "power_w", "sm_mhz", "mem_active_pct"):
            self.assertIsNone(site[name])

    def test_no_attempt_for_invalid_or_alias_ids(self):
        for devices in ([A, "0"], ["--id=1"], [""], [A, A.upper()], ["GPU-not-a-uuid"]):
            with resources.ResourceMonitor(devices) as monitor:
                self.assertFalse(self.snapshot(monitor)["ready"])
        self.smi.assert_not_called()
        for devices in ([], A, None):
            with self.assertRaises(ValueError):
                resources.ResourceMonitor(devices)
        for seconds in [0, -1, True, float("nan")]:
            with self.assertRaises(ValueError):
                resources.ResourceMonitor([A], interval_s=seconds)

    def test_command_failures_do_not_expose_errors_or_last_sample(self):
        for error in (
            OSError(A),
            subprocess.CalledProcessError(1, A),
            subprocess.TimeoutExpired(A, 2),
        ):
            monitor = resources.ResourceMonitor([A])
            self.smi.side_effect = [subprocess.CompletedProcess([], 0, line()), error]
            monitor._sample()
            self.assertTrue(self.snapshot(monitor)["ready"])
            monitor._sample()
            data = self.snapshot(monitor)
            self.assertFalse(data["ready"])
            self.assertNotIn("gpu_pct", data["sites"][0])

    def test_prompt_projection_fails_closed(self):
        monitor = resources.ResourceMonitor([A])
        monitor._sample()
        data = self.snapshot(monitor)
        self.assertEqual(resources.validate_snapshot(data, devices=1), data)
        with self.assertRaises(ValueError):
            resources.validate_snapshot(data, devices=2)
        for key, val in (
            ("device", A),
            ("site", True),
            ("state", "unknown"),
            ("state", "stale"),
            ("idle_pct", 101),
            ("busy_pct", 1),
            ("age_s", 4),
            ("samples", 0),
            ("total_mib", 1),
            ("gpu_pct", None),
            ("missed", -1),
            ("temp_c", {"now": 15, "avg": 28, "p90": float("nan")}),
            ("sm_mhz", {"now": 15, "avg": 28, "p90": 30, "extra": A}),
        ):
            bad = copy.deepcopy(data)
            bad["sites"][0][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                resources.validate_snapshot(bad)
        with self.assertRaises(ValueError):
            resources.validate_snapshot(dict(data, ready=False))
        with self.assertRaises(ValueError):
            resources.validate_snapshot(dict(data, raw=A))
