import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from agent_framework.bench.telemetry import TelemetryAdapter, profiling_capabilities


def usage(result):
    return result["resource_usage"]["telemetry"]


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.params = Path(folder.name) / "params"
        self.clock = Mock(return_value=0.)

    def adapter(self, sampler, uuids=("GPU-A",), **kwargs):
        adapter = TelemetryAdapter(uuids, sampler=sampler, clock=self.clock, **kwargs)
        adapter.discover(path=self.params, euid=501)
        return adapter

    def test_policy_detection_and_unknown_permissions(self):
        for text in ("RmProfilingAdminOnly: 1\n", "other = 1\nRmProfilingAdminOnly=1\n"):
            self.params.write_text(text)
            policy = profiling_capabilities(self.params, euid=501)
            self.assertTrue(policy["restricted"])
            self.assertFalse(policy["ncu_enabled"])
            self.assertIn("nsys profile --cuda-graph-trace=node", policy["fallback"])
            self.assertIn("PyTorch Kineto", policy["fallback"])
            self.assertIn("CUDA Event", policy["fallback"])
            self.assertFalse(profiling_capabilities(self.params, euid=0)["restricted"])
        self.params.write_text("RmProfilingAdminOnly: 0")
        self.assertTrue(profiling_capabilities(self.params, euid=501)["ncu_enabled"])
        self.params.unlink()
        missing = profiling_capabilities(self.params, euid=501)
        self.assertIsNone(missing["restricted"])
        self.assertFalse(missing["ncu_enabled"])

    def test_200ms_cadence_real_deltas_and_authorized_multigpu_energy(self):
        # The manual clock overshoots the second deadline by 100 ms.
        stamps = iter([.2, .5])
        finished = Event()
        waits = []

        def advance(seconds):
            waits.append(seconds)
            self.clock.return_value = next(stamps)
            return len(waits) == 2

        def read(uuid):
            t = self.clock.return_value
            if uuid == "GPU-B" and t == .5:
                finished.set()
            return {
                "power_w": 100 + 100 * t if uuid == "GPU-A" else 50,
                "temperature_c": 40 + 10 * t, "sm_clock_mhz": 1200 - 100 * t,
                "throttle_reasons": 4 if t == .2 else 0,
                "device_used_mib": 1024 if t == .2 else 512,
            }

        sample = Mock(side_effect=read)
        adapter = self.adapter(sample, ["GPU-A", "GPU-B"])
        with patch.object(adapter._stop, "wait", side_effect=advance), adapter:
            self.assertTrue(finished.wait(2))
        self.assertEqual(waits, [.2, .2])
        self.assertEqual(sample.call_args_list, [call("GPU-A"), call("GPU-B")] * 3)
        result = adapter.collect(sample_count=5, tokens=2500, peaks={
            "GPU-A": {"torch_allocated_peak": 800, "torch_reserved_peak": 900,
                      "activation_peak": 250, "activation_source": "saved_tensor_hooks"},
        })
        data = usage(result)
        self.assertEqual(data["source"], "injected")
        self.assertEqual(data["interval_s"], .2)
        self.assertAlmostEqual(data["energy_j"], 87.5)
        self.assertAlmostEqual(data["j_per_sample"], 17.5)
        self.assertAlmostEqual(data["j_per_1k_tokens"], 35)
        gpu = data["by_gpu"]["GPU-A"]
        self.assertEqual(gpu["temperature_c_max"], 45)
        self.assertEqual(gpu["sm_clock_mhz_max"], 1200)
        self.assertEqual(gpu["throttle_reasons"], [0, 4])
        self.assertEqual(gpu["activation_source"], "saved_tensor_hooks")
        self.assertEqual(result["memory_by_gpu_mib"]["GPU-A"], {
            "device_peak": 1024, "torch_allocated_peak": 800,
            "torch_reserved_peak": 900, "activation_peak": 250,
        })
        self.assertIsNone(result["memory_by_gpu_mib"]["GPU-B"]["activation_peak"])
        json.dumps(result, allow_nan=False)

    def test_parity_marks_and_missing_fields(self):
        def capture(watts, mhz, devices, ref=None):
            self.clock.return_value = 0
            sampler = lambda _: {"power_w": watts, "sm_clock_mhz": mhz}
            with self.adapter(sampler, devices, interval_s=60) as active:
                self.clock.return_value = .1
                active.mark("decode")
                self.clock.return_value = .5
            return active.collect(reference=ref)

        base = capture(80, 950, ["GPU-A"])
        change = capture(85, 900, ["GPU-A"], base)
        self.assertEqual(usage(change)["marks"], [{"phase": "decode", "t_s": .1}])
        parity = usage(change)["power_clock_parity"]["by_gpu"]["GPU-A"]
        self.assertEqual(parity, {"power_w_delta": 5, "sm_clock_mhz_delta": -50})
        self.assertIsNone(change["memory_by_gpu_mib"]["GPU-A"]["device_peak"])
        mismatch = capture(100, 1100, ["GPU-B"], base)
        self.assertFalse(usage(mismatch)["power_clock_parity"]["same_devices"])
        self.assertIsNone(usage(mismatch)["power_clock_parity"]["by_gpu"]["GPU-B"]["power_w_delta"])

    def test_no_implicit_device_selection_or_mislabeled_activation(self):
        for devices in ([], [None], [" "], ["GPU-A", "GPU-A"], "GPU-A"):
            with self.assertRaises(ValueError):
                self.adapter(None, devices)
        with self.adapter(lambda _: {}, interval_s=60) as active:
            self.clock.return_value = .2
        for kwargs in ({"peaks": {"GPU-X": {}}}, {"sample_count": True}, {"tokens": -1},
                       {"peaks": {"GPU-A": {"activation_peak": 42}}},
                       {"peaks": {"GPU-A": {"torch_allocated_peak": math.nan}}}):
            with self.assertRaises(ValueError):
                active.collect(**kwargs)

    def test_missing_point_prevents_partial_total_or_interpolation(self):
        sampler = Mock(side_effect=[{"power_w": 100}, {"power_w": 20},
                                   {"power_w": 100}, {"temperature_c": 41}])
        with self.adapter(sampler, ["GPU-A", "GPU-B"], interval_s=60) as active:
            self.clock.return_value = .5
        data = usage(active.collect(sample_count=1, tokens=1000))
        self.assertEqual(data["by_gpu"]["GPU-A"]["energy_j"], 50)
        self.assertIsNone(data["by_gpu"]["GPU-B"]["energy_j"])
        for key in ("energy_j", "j_per_sample", "j_per_1k_tokens"):
            self.assertIsNone(data[key])

    def test_no_hardware_is_missing_evidence(self):
        with patch.dict(sys.modules, {"pynvml": None}), self.adapter(None) as active:
            active.mark("cpu-only")
        result = active.collect(sample_count=0)
        self.assertEqual(usage(result)["errors"], [{"error": "ModuleNotFoundError"}])
        self.assertIsNone(usage(result)["energy_j"])
        self.assertTrue(all(v is None for v in result["memory_by_gpu_mib"]["GPU-A"].values()))

    def test_lazy_nvml_units_partial_support_and_shutdown(self):
        nv = SimpleNamespace(
            nvmlInit=Mock(), nvmlShutdown=Mock(), NVMLError=RuntimeError,
            nvmlDeviceGetHandleByUUID=Mock(return_value=33),
            nvmlDeviceGetUUID=Mock(return_value=b"GPU-A"),
            nvmlDeviceGetPowerUsage=Mock(return_value=125000),
            nvmlDeviceGetTemperature=Mock(side_effect=RuntimeError), NVML_TEMPERATURE_GPU=0,
            nvmlDeviceGetClockInfo=Mock(return_value=1080), NVML_CLOCK_SM=1,
            nvmlDeviceGetCurrentClocksThrottleReasons=Mock(return_value=0),
            nvmlDeviceGetMemoryInfo=Mock(return_value=SimpleNamespace(used=64 * 2**20)),
        )
        with patch.dict(sys.modules, {"pynvml": nv}):
            adapter = self.adapter(None, interval_s=60)
            nv.nvmlInit.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "engine failed"), adapter:
                self.clock.return_value = .5
                raise RuntimeError("engine failed")
            nv.nvmlDeviceGetHandleByUUID.assert_called_once_with(b"GPU-A")
            nv.nvmlShutdown.assert_called_once()
            result = adapter.collect()
            self.assertEqual(usage(result)["energy_j"], 62.5)
            self.assertIsNone(usage(result)["by_gpu"]["GPU-A"]["temperature_c_mean"])
            self.assertEqual(result["memory_by_gpu_mib"]["GPU-A"]["device_peak"], 64)
            nv.nvmlDeviceGetUUID.return_value = "GPU-other"
            with self.adapter(None) as rejected:
                pass
            self.assertEqual(usage(rejected.collect())["errors"], [{"error": "PermissionError"}])
            self.assertEqual(nv.nvmlShutdown.call_count, 2)

    def test_corrupt_sample_and_stopped_clock(self):
        for value in (math.inf, math.nan, -1, True):
            self.clock.return_value = 0.
            with self.adapter(lambda _: {"power_w": value}, interval_s=60) as adapter:
                self.clock.return_value = 1.
            summary = usage(adapter.collect())
            self.assertTrue(summary["errors"])
            self.assertIsNone(summary["energy_j"])
            json.dumps(summary, allow_nan=False)
        with self.adapter(lambda _: {"power_w": 10}, interval_s=60) as adapter:
            pass
        self.assertIsNone(usage(adapter.collect())["energy_j"])

    def test_blocked_sampler_cannot_publish_while_alive(self):
        release = Event()
        entered = Event()

        def blocked(_):
            entered.set()
            release.wait(5)
            return {"power_w": 30}

        adapter = self.adapter(blocked)
        try:
            with self.assertRaises(TimeoutError):
                adapter.start(timeout_s=.03)
            self.assertTrue(entered.wait(2))
            with self.assertRaises(TimeoutError):
                adapter.stop(timeout_s=.01)
            with self.assertRaises(RuntimeError):
                adapter.collect()
        finally:
            release.set()
            adapter.stop()
        adapter.stop()
        self.assertIsNone(usage(adapter.collect())["energy_j"])
        with self.assertRaises(RuntimeError):
            adapter.start()

    def test_late_terminal_sample_does_not_create_energy_after_timeout(self):
        release = Event()

        def sample(_):
            if self.clock.return_value > 0:
                release.wait(5)
            return {"power_w": 30}

        adapter = self.adapter(sample, interval_s=60).start()
        self.clock.return_value = 1.
        try:
            with self.assertRaises(TimeoutError):
                adapter.stop(timeout_s=.02)
        finally:
            release.set()
            adapter.stop()
        data = usage(adapter.collect())
        self.assertEqual(data["errors"], [{"error": "shutdown_timeout"}])
        self.assertIsNone(data["energy_j"])
