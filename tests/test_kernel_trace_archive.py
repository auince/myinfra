"""Private offline trace backfill and resumable snapshots. No transport."""

import io
import json
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import trace_archive as archive


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


def request(work):
    write(work / "request.json", {"model": "fixture", "prompt_sha256": "a" * 64})
    return work


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.runs = self.base / "agent-sprint14"
        self.runs.mkdir()
        self.out = self.base / "archive"
        self.index = self.out / "index.jsonl"
        self.tree = self.runs / "C83"
        self.work = self.tree / "C8300017" / "round1-call2"
        self.copy = self.out / "requests" / self.work.relative_to(self.base)

    def sync(self, *more):
        return archive.archive(self.out, [self.runs, *more])

    def rows(self):
        return [json.loads(row) for row in self.index.read_text().splitlines()]

    def event(self, when, what, **fields):
        with (self.tree / "journal.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(fields, event=what, ts_ns=when)) + "\n")

    def test_legacy_receipts_join_node_and_role_without_copying_unrelated_files(self):
        request(self.work)
        write(self.work / "role.json", {"role": "optimizer", "skill_sha256": "b" * 64})
        write(self.work / "memory.json", {"lessons": ["private memory"]})
        write(self.work / "proposal.json", {"text": "private answer"})
        for path in (
            "api.key",
            "config.toml",
            "secret.json",
            "journal.jsonl",
            "api-trace/debug.log",
        ):
            write(self.work / path, {"credential": "do not copy"})
        key = "C8300017/round1-call2"
        self.event(12, "api.start", request=key, role="optimizer", private="do not copy")
        self.event(70, "api.end", request=key, role="optimizer")
        self.event(85, "device.start", node="c8300017r1", device="DEVICE_CANARY")
        self.event(98, "node.finished", node="c8300017r1", status="REJECT")
        self.assertEqual(self.sync()["added"], 1)
        (row,) = self.rows()
        self.assertEqual((row["status"], row["coverage"]), ("completed", "legacy"))
        self.assertEqual((row["role"], row["skill_sha256"]), ("optimizer", "b" * 64))
        self.assertEqual((row["node"], row["node_status"]), ("c8300017r1", "REJECT"))
        self.assertEqual(
            (row["latency_ns"], row["device_start_ns"], row["node_finished_ns"]), (58, 85, 98)
        )
        self.assertEqual(self.out / row["path"], self.copy)
        self.assertEqual(
            set(row["files"]), {"request.json", "role.json", "memory.json", "proposal.json"}
        )
        for p in (self.out, *self.out.rglob("*")):
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o700 if p.is_dir() else 0o600)
            if p.is_file():
                self.assertNotIn("do not copy", p.read_text())
                self.assertNotIn("DEVICE_CANARY", p.read_text())
        self.assertNotIn("private answer", self.index.read_text())
        self.assertNotIn("private memory", self.index.read_text())
        original = self.index.read_bytes()
        self.assertEqual(self.sync()["unchanged"], 1)
        self.assertEqual(self.index.read_bytes(), original)

    def test_incremental_live_trace_tracks_terminal_and_later_node_receipts(self):
        request(self.work)
        trace = self.work / "api-trace"
        write(trace / "input.json", {"input": "private prompt"})
        stream = trace / "events.jsonl"
        stream.write_bytes(b'{"tick":1}\n{"tick":')
        self.event(100, "api.start", request="C8300017/round1-call2", role="optimizer")
        self.assertEqual(self.sync()["incomplete"], 1)
        self.assertEqual((self.copy / "api-trace/events.jsonl").read_bytes(), b'{"tick":1}\n')
        with stream.open("ab") as f:
            f.write(b"2}\n")
        write(
            trace / "summary.json",
            {
                "status": "completed",
                "duration_ns": 96,
                "first_text_ns": 12,
                "usage": {"input_tokens": 5, "total_tokens": 12, "private": "hidden"},
            },
        )
        write(self.work / "proposal.json", {"text": "ok"})
        self.assertEqual(self.sync()["incomplete"], 1)
        self.event(201, "api.end", request="C8300017/round1-call2", role="optimizer")
        self.assertEqual(self.sync()["updated"], 1)
        row = self.rows()[-1]
        self.assertEqual((row["coverage"], row["status"]), ("full", "completed"))
        self.assertEqual(
            (row["latency_ns"], row["duration_ns"], row["first_text_ns"]), (101, 96, 12)
        )
        self.assertEqual(row["usage"], {"input_tokens": 5, "total_tokens": 12})
        self.assertEqual(stream.read_bytes(), (self.copy / "api-trace/events.jsonl").read_bytes())
        self.assertNotIn("node_status", row)
        self.event(300, "node.finished", node="c8300017r1", status="PASS")
        self.assertEqual(self.sync()["updated"], 1)
        self.assertEqual(self.rows()[-1]["node_status"], "PASS")
        self.assertEqual(self.sync()["unchanged"], 1)
        self.assertEqual(len(self.rows()), 4)

    def test_history_and_nonstandard_tests_are_not_filtered_by_council_number(self):
        for name in ("C1", "C2", "C7", "C83", "L1"):
            request(self.runs / name / "director1")
        other = self.base / "astra14-transport"
        for name in ("test-stream-1", "test.v2", "qwen_dynamic"):
            write(request(other / name) / "transport.json", {"reason": "provider_failed_upstream"})
        for name in ("checkout", "vllm", ".git", "scratch"):
            request(self.runs / name / "not-a-call")
        request(self.runs / "deep" / "a" / "b" / "c")
        result = self.sync(other)
        self.assertEqual((result["requests"], result["incomplete"], result["failed"]), (8, 5, 3))
        failures = [r for r in self.rows() if r["status"] == "failed"]
        self.assertTrue(
            all(
                r["error_class"] == "provider_failed_upstream" and "latency_ns" not in r
                for r in failures
            )
        )
        self.assertTrue(
            (self.out / "requests" / other.name / "test-stream-1" / "transport.json").is_file()
        )

    def test_live_summary_fault_timing_and_receipt_digest_are_preserved(self):
        trace = request(self.work) / "api-trace"
        write(trace / "input.json", {"input": "private"})
        write(trace / "events.jsonl", {"seq": 0, "kind": "failed"})
        write(self.work / "transport.json", {"reason": "unknown_transport_or_protocol"})
        summary = {
            "status": "failed",
            "fault": "timeout",
            "http_status": 504,
            "headers_ns": 5,
            "start_ns": 10,
            "end_ns": 121,
            "input_sha256": sha256((trace / "input.json").read_bytes()).hexdigest(),
            "events_sha256": sha256((trace / "events.jsonl").read_bytes()).hexdigest(),
        }
        write(trace / "summary.json", summary)
        self.assertEqual(self.sync()["failed"], 1)
        (row,) = self.rows()
        self.assertEqual((row["fault"], row["http_status"], row["headers_ns"]), ("timeout", 504, 5))
        self.assertEqual((row["trace_start_ns"], row["trace_end_ns"]), (10, 121))
        self.assertNotIn("start_ns", row)
        write(trace / "events.jsonl", {"seq": 0, "kind": "changed"})
        with self.assertRaises(ValueError):
            self.sync()
        self.assertEqual(archive.archive(self.base / "other", [self.runs])["inconsistent"], 1)

    def test_scan_that_crosses_stream_completion_is_not_frozen(self):
        trace = request(self.work) / "api-trace"
        write(trace / "input.json", {"input": "fixture"})
        write(trace / "events.jsonl", {"seq": 0, "kind": "post"})
        original = archive._read

        def crossing(folder, name):
            data = original(folder, name)
            if name == "events.jsonl":
                with (trace / "events.jsonl").open("a") as stream:
                    stream.write('{"seq":1,"kind":"completed"}\n')
                write(self.work / "proposal.json", {"text": "ok"})
                write(trace / "summary.json", {"status": "completed"})
            return data

        with patch.object(archive, "_read", side_effect=crossing):
            self.assertEqual(self.sync()["incomplete"], 1)
        self.assertEqual(self.sync()["completed"], 1)
        self.assertEqual(
            (self.copy / "api-trace/events.jsonl").read_bytes(),
            (trace / "events.jsonl").read_bytes(),
        )

    def test_conflicting_request_or_nonprefix_event_does_not_overwrite(self):
        request(self.work)
        write(self.work / "api-trace/events.jsonl", {"i": 1})
        self.sync()
        for name in ("request.json", "api-trace/events.jsonl"):
            original = (self.work / name).read_bytes()
            write(self.work / name, {"conflict": True})
            with self.assertRaises(ValueError):
                self.sync()
            self.assertEqual((self.copy / name).read_bytes(), original)
            (self.work / name).write_bytes(original)
        self.assertEqual(self.sync()["unchanged"], 1)

    def test_insecure_destination_or_escape_is_rejected(self):
        request(self.work)
        self.out.mkdir(mode=0o700)
        self.out.chmod(0o755)
        with self.assertRaises(ValueError):
            self.sync()
        self.out.chmod(0o700)
        with self.assertRaises(ValueError):
            archive.archive(self.runs / "output", [self.runs])
        with self.assertRaises(ValueError):
            archive.archive(self.out, [self.runs / ".." / "agent-sprint14"])
        self.sync()
        (self.copy / "request.json").chmod(0o644)
        with self.assertRaises(ValueError):
            self.sync()

    def test_symlinks_and_hardlinks_cannot_redirect_reads_or_writes(self):
        request(self.work)
        target = self.base / "external"
        target.write_text('{"secret": "canary"}')
        alias = self.base / "link"
        alias.symlink_to(self.runs, target_is_directory=True)
        with self.assertRaises((ValueError, OSError)):
            archive.archive(self.out, [alias])
        for p in (
            self.work / "proposal.json",
            self.tree / "journal.jsonl",
            self.work / "api-trace",
            self.out / "requests",
        ):
            p.symlink_to(target)
            with self.assertRaises((ValueError, OSError)):
                self.sync()
            p.unlink()
        (self.work / "role.json").hardlink_to(target)
        with self.assertRaises((ValueError, OSError)):
            self.sync()
        self.assertEqual(target.read_text(), '{"secret": "canary"}')
        self.assertFalse(self.rows())

    def test_cli_prints_counts_only(self):
        request(self.work)
        write(self.work / "proposal.json", {"text": "CANARY"})
        output = io.StringIO()
        with (
            patch("sys.argv", ["trace_archive", "--output", str(self.out), str(self.runs)]),
            redirect_stdout(output),
        ):
            archive.main()
        counts = json.loads(output.getvalue())
        self.assertEqual(counts["requests"], 1)
        self.assertTrue(all(type(n) is int for n in counts.values()))
        self.assertNotIn("CANARY", output.getvalue())
        self.assertNotIn(self.runs.name, output.getvalue())
