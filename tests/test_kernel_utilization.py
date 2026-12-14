"""Offline synthetic timeline and backwards-compatible council telemetry."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import timezone
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop.utilization import main, report

NS = 1_000_000_000


class SchedulingMetrics(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "C3"
        self.root.mkdir()
        self.write("sites.json", [dict(device="secret-id-a"), dict(device="secret-id-b")])

    def write(self, file, obj, at=None):
        path = self.root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))
        if at is not None:
            os.utime(path, ns=(at * NS, at * NS))

    def log(self, t, event, path="journal.jsonl", **fields):
        with (self.root / path).open("a") as stream:
            print(json.dumps(dict(event=event, ts_ns=t * NS, **fields)), file=stream)

    def job(self, node, device, start, end):
        self.log(start, "device.start", node=node, device=device)
        self.log(end, "device.end", node=node, device=device)

    def test_handoffs_follow_each_device_in_timestamp_order_including_zero_gaps(self):
        self.log(0, "director.request")
        self.job("third", "secret-id-a", 8, 10)
        self.job("first", "secret-id-a", 1, 3)
        self.job("other", "secret-id-b", 2, 6)
        self.job("second", "secret-id-a", 5, 8)
        self.job("last", "secret-id-b", 11, 12)
        self.log(20, "director.finished")
        data = report(self.root)
        self.assertEqual(
            data["devices"]["handoffs"], dict(count=3, mean_s=2.333333, max_s=5, total_s=7)
        )
        self.assertEqual(data["issues"], {})
        self.assertNotIn("secret", json.dumps(data))

    def test_distinct_devices_have_no_handoff_until_next_job_starts(self):
        self.job("first", "secret-id-a", 1, 2)
        self.job("other", "secret-id-b", 4, 6)
        self.assertIsNone(report(self.root, now_ns=8 * NS)["devices"]["handoffs"])
        self.log(9, "device.start", node="running", device="secret-id-a")
        dev = report(self.root, now_ns=13 * NS)["devices"]
        self.assertEqual(dev["in_flight"], 1)
        self.assertEqual(dev["handoffs"], dict(count=1, mean_s=7, max_s=7, total_s=7))
        self.log(14, "director.finished")
        self.assertIsNone(report(self.root)["devices"]["handoffs"])

    def test_same_device_overlap_below_global_capacity_includes_nested_spans(self):
        self.job("first", "secret-id-a", 1, 8)
        self.job("second", "secret-id-a", 2, 4)
        self.job("third", "secret-id-a", 5, 7)
        self.job("fourth", "secret-id-a", 9, 10)
        self.log(11, "director.finished")
        data = report(self.root)
        self.assertEqual(data["issues"], {"device_overlap": 2})
        self.assertIsNone(data["devices"]["handoffs"])
        self.assertIsNone(data["devices"]["capacity_pct"])
        self.assertNotIn("secret", json.dumps(data))

    def test_missing_device_identity_does_not_bridge_a_gap(self):
        self.job("first", "secret-id-a", 1, 3)
        self.log(4, "device.start", node="unknown")
        self.log(5, "device.end", node="unknown")
        self.job("last", "secret-id-a", 6, 7)
        self.log(8, "director.finished")
        data = report(self.root)
        self.assertIsNone(data["devices"]["handoffs"])
        self.assertEqual(data["devices"]["slot_seconds"], 4)

    def test_mismatched_device_events_do_not_create_gaps(self):
        self.job("first", "secret-id-a", 1, 3)
        self.log(4, "device.start", node="ambiguous", device="secret-id-a")
        self.log(5, "device.end", node="ambiguous", device="secret-id-b")
        self.job("last", "secret-id-a", 6, 7)
        self.log(8, "director.finished")
        data = report(self.root)
        self.assertEqual(data["issues"], {"inconsistent_device": 1})
        self.assertIsNone(data["devices"]["handoffs"])
        self.assertNotIn("secret", json.dumps(data))

    def test_overlap_counts_simultaneous_devices_once_and_clips_api(self):
        for i, (start, end) in enumerate(((1, 6), (4, 8))):
            self.log(start, "device.start", node=str(i), device="d" + str(i))
            self.log(end, "device.end", node=str(i), device="d" + str(i))
        for i, (start, end) in enumerate(((0, 2), (3, 7), (5, 7), (8, 10))):
            self.log(start, "api.start", request=str(i))
            self.log(end, "api.end", request=str(i))
        self.log(11, "director.finished")
        d = report(self.root)["api"]["during_jobs"]
        self.assertEqual(
            d, dict(device_wall_s=7, overlap_s=5, mean=1, active_pct=71.428571, peak=2)
        )

    def test_live_overlap_and_missing_end(self):
        self.log(1, "device.start", node="x", device="d")
        self.log(2, "api.start", request="y")
        self.assertEqual(report(self.root, now_ns=3 * NS)["api"]["during_jobs"]["mean"], 0.5)
        self.log(3, "director.finished")
        self.assertIsNone(report(self.root)["api"]["during_jobs"])

    def test_separate_hardware_from_task_occupancy(self):
        self.log(0, "director.request")
        self.log(1, "refill", nodes=["first", "second"])
        self.log(1, "device.start", node="first", device="secret-id-a")
        self.log(5, "device.end", node="first", device="secret-id-a")
        self.log(6, "director.finished")
        samples = self.root / "gpu.csv"
        samples.write_text(
            "1970/01/01 00:00:01.000, 1, 0, 17\n"
            "1970/01/01 00:00:02.500, 1, 50, 211\n"
            "1970/01/01 00:00:08.000, 1, 100, 999\n"
            "1970/01/01 00:00:02.500, 3, [N/A], 55\n"
        )
        data = report(self.root, samples=samples, zone=timezone.utc)
        self.assertEqual(data["nodes"]["refilled"], 2)
        self.assertEqual(data["hardware"]["malformed"], 1)
        self.assertEqual(
            data["hardware"]["devices"],
            {1: dict(samples=2, mean_pct=25.0, peak_pct=50, peak_mib=211)},
        )
        self.assertAlmostEqual(data["devices"]["capacity_pct"], 100 / 3, places=5)

    def test_concurrency_time_weighted_means_and_cli_no_raw_fields(self):
        self.log(0, "director.request")
        self.log(1, "directive", count=4)
        for i in range(4):
            self.log(1, "reserved", node=str(i))
            self.log(1, "planning.start", node=str(i))
            self.log(6, "planning.end", node=str(i))
            self.log(6, "queued", node=str(i))
        for idx, (a, b) in enumerate([(1, 3), (2, 4), (3, 5), (4, 6)]):
            request = f"secret-private-{idx}"
            self.log(a, "api.start", request=request, role="optimizer")
            self.log(b, "api.end", request=request, role="optimizer")
        for i, (a, b) in enumerate([(6, 9), (7, 9)]):
            self.log(a, "device.start", node=str(i), device=f"secret-id-{i}")
            self.log(b, "device.end", node=str(i), device=f"secret-id-{i}")
        for i, status in enumerate(("PASS", "REJECT", "BUILD_REJECT", "INVALID")):
            self.log(9, "node.finished", node=str(i), status=status)
        self.log(10, "director.finished", reason="secret-finish")
        # New journals have precedence over legacy mtime records.
        self.write("director1/request.json", {}, 1)
        self.write("director1/proposal.json", {}, 10)
        output = StringIO()
        with patch("sys.argv", ["usage", str(self.root)]), redirect_stdout(output):
            main()
        self.assertNotIn("secret", output.getvalue())
        data = json.loads(output.getvalue())
        self.assertEqual(data["state"], "finished")
        self.assertEqual(data["elapsed_s"], 10)
        api = data["api"]
        self.assertEqual((api["requests"], api["peak"], api["mean"]), (4, 2, 0.8))
        self.assertEqual((api["active_pct"], api["capacity_pct"]), (50, 0.4))
        dev = data["devices"]
        self.assertEqual((dev["peak"], dev["mean"], dev["capacity_pct"]), (2, 0.5, 25))
        nodes = data["nodes"]
        self.assertEqual(
            (nodes["optimizer_peak"], nodes["assigned"], nodes["reserved"], nodes["queued"]),
            (4, 4, 4, 4),
        )
        self.assertEqual(
            (nodes["measured"], nodes["passed"], nodes["invalid"], nodes["build_rejected"]),
            (2, 1, 1, 1),
        )
        self.assertEqual(data["issues"], {})

    def test_unsealed_monitor_clips_activity_and_tolerates_partial_line(self):
        self.log(5, "api.start", request="director1")
        self.log(6, "planning.start", node="a")
        self.log(7, "device.start", node="b", device="one")
        with (self.root / "journal.jsonl").open("a") as stream:
            stream.write('{"event":"partial')
        data = report(self.root, now_ns=9 * NS)
        self.assertEqual(data["issues"], dict(invalid_log_rows=1))
        self.assertEqual(data["state"], "unsealed")
        self.assertEqual(data["api"]["in_flight"], 1)
        self.assertEqual(data["api"]["mean"], 1)
        self.assertEqual(data["nodes"]["optimizing"], 1)
        self.assertEqual(data["devices"]["capacity_pct"], 25)

    def test_legacy_file_timings_and_node_verifier(self):
        self.log(1, "director.request")
        self.write("director1/request.json", {}, 1)
        self.write("director1/proposal.json", {}, 2)
        self.write("C300001/round1-call1/request.json", {}, 2)
        self.write("C300001/round1-call1/proposal.json", {}, 5)
        self.write("C300002/round1-call1/role.json", {}, 4)
        self.write("C300002/round1-call1/transport.json", {}, 6)
        self.log(5, "device.start", node="c300001r1", observation="F1")
        self.log(9, "verifier.start", path="C300001/journal.jsonl")
        self.log(10, "node.finished", node="c300001r1", status="REJECT")
        self.log(11, "director.finished")
        data = report(self.root)
        self.assertEqual(data["api"]["timing"], "estimated_file_mtime")
        self.assertEqual(data["api"]["requests"], 3)
        self.assertEqual(data["api"]["peak"], 2)
        self.assertEqual(data["api"]["slot_seconds"], 6)
        self.assertEqual(data["devices"]["timing"], "estimated_node_log")
        self.assertEqual(data["devices"]["capacity_pct"], 20)
        self.assertIsNone(data["devices"]["handoffs"])
        self.assertIsNone(data["nodes"]["optimizer_peak"])

    def test_missing_data_is_not_idle(self):
        (self.root / "sites.json").unlink()
        self.assertEqual(report(self.root)["state"], "unavailable")
        self.log(2, "api.start", request="director1")
        self.log(2, "api.start", request="director1")
        self.log(3, "device.end", node="a")
        self.log(4, "director.finished")
        data = report(self.root)
        self.assertIsNone(data["api"]["mean"])
        self.assertEqual(data["api"]["untimed"], 1)
        self.assertIsNone(data["devices"]["capacity_pct"])
        self.assertEqual(data["issues"]["duplicate_events"], 1)
        self.assertEqual(data["issues"]["missing_or_invalid_sites"], 1)

    def test_legacy_time_is_clipped_to_journal_bounds(self):
        self.log(2, "director.request")
        self.write("director1/request.json", {}, 1)
        self.write("director1/proposal.json", {}, 4)
        self.log(5, "director.finished")
        api = report(self.root)["api"]
        self.assertEqual((api["requests"], api["untimed"], api["slot_seconds"]), (1, 0, 2))

    def test_copied_archive_mtime_does_not_create_fake_timing(self):
        self.log(2, "director.request")
        self.write("director1/request.json", {}, 12)
        self.write("director1/proposal.json", {}, 14)
        self.log(5, "director.finished")
        api = report(self.root)["api"]
        self.assertEqual((api["requests"], api["untimed"]), (1, 1))
        self.assertIsNone(api["mean"])
        self.assertIsNone(api["capacity_pct"])
