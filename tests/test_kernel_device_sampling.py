"""GPU sample recording with synthetic driver output. No devices are contacted."""

import json
import os
import stat
import subprocess
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import device_sampling, utilization
from agent_framework.pilots.kernel_loop.dispatch import Site

A, B, C = ("GPU-" + digit * 8 + "-0000-1111-2222-333333333333" for digit in "abc")
STAMP = "2026/12/14 09:10:02.123"


def line(device, gpu=0, memory=14, stamp=STAMP):
    return f"{stamp}, {device}, {gpu}, {memory}\n"


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / "samples.csv"
        self.sites = [Site(self.root / "one", B, "F1", ""), Site(self.root / "two", A, "F2", "")]
        self.smi = self.enterContext(patch.object(device_sampling.subprocess, "run"))
        self.smi.return_value.stdout = line(A.upper()) + line(B, 93, 46000)

    def assert_private(self, sampler):
        public = self.path.read_text() + json.dumps(sampler.summary(), allow_nan=False)
        self.assertNotIn("GPU-", public)
        self.assertNotIn(str(self.root), public)
        self.assertFalse(any(t.name == "myinfra-device-sampling" for t in threading.enumerate()))

    def test_synchronous_first_sample_site_order_private_file_and_limited_query(self):
        with device_sampling.recording(self.sites, self.path) as sampler:
            self.smi.assert_called_once()
            self.assertEqual(self.path.read_text(), f"{STAMP},0,93,46000\n{STAMP},1,0,14\n")
            self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
            self.assertEqual(sampler.summary()["samples"], 2)
        self.assert_private(sampler)
        self.assertEqual(sampler.summary()["missed"], 0)
        cmd = self.smi.call_args.args[0]
        self.assertEqual(
            cmd,
            [
                "nvidia-smi",
                f"--id={B},{A}",
                "--query-gpu=timestamp,uuid,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
        )
        kwargs = self.smi.call_args.kwargs
        self.assertEqual(kwargs["env"], {"LC_ALL": "C", "PATH": os.defpath})
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(kwargs["check"])
        self.assertGreater(kwargs["timeout"], 0)

    def test_roundtrip_through_existing_utilization_report(self):
        with device_sampling.recording(self.sites, self.path):
            pass
        date = datetime.strptime(STAMP, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=UTC)
        t = int(date.timestamp() * 1e9)
        (self.root / "sites.json").write_text(json.dumps([{"device": B}, {"device": A}]))
        (self.root / "journal.jsonl").write_text(
            json.dumps({"ts_ns": t - 1_000_000_000, "event": "director.request"})
            + "\n"
            + json.dumps({"ts_ns": t + 1_000_000_000, "event": "director.finished"})
            + "\n"
        )
        view = utilization.report(self.root, samples=self.path, zone=UTC)["hardware"]
        self.assertEqual(view["malformed"], 0)
        self.assertEqual(view["devices"][0]["mean_pct"], 93)
        self.assertEqual(view["devices"][1]["peak_mib"], 14)
        self.assertNotIn("GPU-", json.dumps(view))

    def test_foreign_duplicate_and_missing_devices_never_fabricate_zero(self):
        for i, more in enumerate(
            (
                "",
                line(C),
                line(B) + line(B.upper()),
                line(B, "N/A"),
                line(B, 101),
                line(B, 12, -1),
                line(B, stamp=C),
                line(B, 1, 2, "2026/02/30 01:01:01.100"),
            )
        ):
            self.path = self.root / f"sample{i}"
            self.smi.return_value.stdout = line(A, 23, 402) + more
            with device_sampling.recording(self.sites, self.path) as sampler:
                pass
            self.assertEqual(self.path.read_text(), f"{STAMP},1,23,402\n")
            self.assertEqual(sampler.summary()["samples"], 1)
            self.assertEqual(sampler.summary()["missed"], 1)
            self.assertEqual(sampler.summary()["invalid_rows"], int(bool(i)))
            self.assert_private(sampler)

    def test_bad_configuration_or_existing_output_is_rejected_before_query(self):
        for sites in (
            [],
            [Site(self.root, "0", "F1", "")],
            self.sites + [Site(self.root, A.upper(), "", "")],
        ):
            with self.assertRaises(ValueError), device_sampling.recording(sites, self.path):
                self.fail()
        self.assertFalse(self.path.exists())
        target = self.root / "saved"
        target.write_text("unchanged")
        self.path.symlink_to(target)
        for p in (self.path, target):
            with self.assertRaises(FileExistsError), device_sampling.recording(self.sites, p):
                self.fail()
        self.assertEqual(target.read_text(), "unchanged")
        self.smi.assert_not_called()

    def test_initial_query_errors_are_counted_and_redacted(self):
        for i, error in enumerate(
            (OSError(A), subprocess.TimeoutExpired(A, 2), subprocess.CalledProcessError(1, B))
        ):
            self.path = self.root / f"error{i}"
            self.smi.side_effect = error
            with device_sampling.recording(self.sites, self.path) as sampler:
                self.assertEqual(sampler.summary()["failed_polls"], 1)
            self.assertEqual(sampler.summary()["missed"], 2)
            self.assertEqual(self.path.read_bytes(), b"")
            self.assert_private(sampler)

    def test_timer_recovers_and_joins_on_body_exception(self):
        second = threading.Event()

        def query(*args, **kwargs):
            if self.smi.call_count == 1:
                raise OSError(A)
            second.set()
            return subprocess.CompletedProcess([], 0, line(A, 37))

        self.smi.side_effect = query
        with patch.object(device_sampling, "time") as clock:
            # Force the second deadline without waiting a physical second.
            clock.monotonic.side_effect = lambda: 0 if not self.smi.call_count else 1
            with (
                self.assertRaisesRegex(RuntimeError, "body"),
                device_sampling.recording(self.sites, self.path) as sampler,
            ):
                self.assertTrue(second.wait(timeout=2))
                raise RuntimeError("body")
        self.assert_private(sampler)
        self.assertEqual(self.smi.call_count, 2)
        self.assertEqual(sampler.summary()["polls"], 2)
        self.assertEqual(sampler.summary()["samples"], 1)
        self.assertEqual(sampler.summary()["missed"], 3)
        self.assertEqual(sampler.summary()["failed_polls"], 1)

    def test_stop_file_prevents_further_queries(self):
        stop = self.root / "STOP"
        stop.touch()
        with device_sampling.recording(self.sites, self.path) as sampler:
            pass
        self.smi.assert_not_called()
        self.assert_private(sampler)
        self.assertEqual(sampler.summary()["polls"], 0)
        stop.unlink()
        custom = self.root / "custom-stop"
        self.path = self.root / "second.csv"

        def produce_stop(*args, **kwargs):
            custom.touch()
            return subprocess.CompletedProcess([], 0, line(A))

        self.smi.side_effect = produce_stop
        with patch.object(device_sampling, "time") as clock:
            clock.monotonic.side_effect = lambda: 0 if not self.smi.call_count else 1
            with device_sampling.recording(self.sites, self.path, stop_file=custom) as sampler:
                pass
        self.smi.assert_called_once()
        self.assert_private(sampler)

    def test_missed_ticks_do_not_trigger_catchup_queries(self):
        sampler = device_sampling._Recorder((A, B))
        with (
            patch.object(device_sampling, "time") as clock,
            patch.object(sampler._stop, "wait", return_value=True) as wait,
        ):
            clock.monotonic.return_value = 3.25
            sampler._loop(StringIO(), 1, self.root / "STOP")
            wait.assert_called_once_with(0.75)
        self.smi.assert_not_called()
        self.assertEqual(sampler.summary()["skipped_ticks"], 3)

    def test_write_error_stops_worker_and_marks_measurements_missing(self):
        sampler = device_sampling._Recorder((A, B))
        output = StringIO()
        with patch.object(output, "write", side_effect=OSError(A)):
            sampler._sample(output)
        self.assertTrue(sampler._stop.is_set())
        self.assertEqual(sampler.summary()["write_errors"], 1)
        self.assertEqual(sampler.summary()["missed"], 2)
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
