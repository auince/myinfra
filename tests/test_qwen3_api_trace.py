"""End-to-end private recorder checks with an offline transport."""

import json
import unittest
from hashlib import sha256
from io import BytesIO
from urllib.error import HTTPError

import test_qwen3_transport as base

from agent_framework.pilots.kernel_loop.trace_archive import archive
from agent_framework.pilots.qwen3_loop import transport


class PrivateTraceTests(unittest.TestCase):
    def setUp(self):
        self.case = base.TransportTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.flag = self.case.directory / "api-trace.enabled"
        self.flag.write_text("private-v1\n")
        self.flag.chmod(0o600)
        self.trace = self.case.work / "api-trace"

    def result(self):
        summary = json.loads((self.trace / "summary.json").read_bytes())
        raw = (self.trace / "events.jsonl").read_bytes()
        self.assertEqual(self.trace.stat().st_mode & 0o777, 0o700)
        self.assertEqual(summary["events_sha256"], sha256(raw).hexdigest())
        self.assertEqual(
            summary["input_sha256"], sha256((self.trace / "input.json").read_bytes()).hexdigest()
        )
        events = list(map(json.loads, raw.splitlines()))
        self.assertEqual([e["seq"] for e in events], list(range(summary["events"])))
        self.assertEqual(events[-1]["elapsed_ns"], summary["duration_ns"])
        for p in self.trace.iterdir():
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            self.assertNotIn(base.SECRET, p.read_text())
        return summary, events

    def test_detailed_sse(self):
        reply = dict(
            base.REPLY,
            usage=dict(
                input_tokens=123,
                output_tokens=15,
                total_tokens=138,
                output_tokens_details=dict(reasoning_tokens=7),
                debug=base.SECRET,
            ),
        )
        self.case.post.return_value = base.stream(
            b": heartbeat\n\n"
            + base.event(dict(type=base.SECRET, delta=base.SECRET))
            + base.event(dict(type="response.output_text.delta", delta=base.SECRET))
            + base.event(dict(type="response.completed", response=reply))
        )
        self.assertEqual(self.case.invoke(), "edit")
        summary, events = self.result()
        self.assertEqual(
            summary["usage"],
            dict(input_tokens=123, output_tokens=15, total_tokens=138, reasoning_tokens=7),
        )
        self.assertEqual(summary["first_text_ns"], events[-3]["elapsed_ns"])
        self.assertEqual(summary["output_sha256"], sha256(b"edit").hexdigest())
        self.assertEqual(
            summary["request_sha256"], sha256(self.case.post.call_args.args[0].data).hexdigest()
        )
        self.assertEqual(
            json.loads((self.trace / "input.json").read_bytes()),
            json.loads(self.case.post.call_args.args[0].data),
        )
        self.assertEqual([x["kind"] for x in events][:4], ["post", "headers", "heartbeat", "other"])
        dest = self.case.directory / "vault"
        self.assertEqual(archive(dest.resolve(), [self.case.work.resolve()])["completed"], 1)

    def test_timeout_without_retry(self):
        self.case.post.side_effect = TimeoutError(base.SECRET)
        with self.assertRaises(transport.TransportError):
            self.case.invoke()
        meta, events = self.result()
        self.assertEqual(meta["fault"], "timeout")
        self.assertIsNone(meta["first_text_ns"])
        self.assertEqual(meta["status"], "failed")
        self.assertFalse(meta["retry"])
        self.case.post.assert_called_once()

    def test_http_error(self):
        self.case.post.side_effect = HTTPError(
            base.ENDPOINT, 400, base.SECRET, {}, BytesIO(base.SECRET.encode())
        )
        with self.assertRaises(transport.TransportError):
            self.case.invoke()
        meta, _ = self.result()
        self.assertEqual(meta["http_status"], 400)
        self.assertEqual(meta["reason"], "http_400_unclassified")

    def test_no_content_retained_on_failed_events(self):
        self.case.post.return_value = base.stream(
            base.event(
                dict(
                    type="response.failed",
                    error={"code": "upstream_failed", "message": base.SECRET},
                )
            )
        )
        with self.assertRaisesRegex(transport.TransportError, "provider_failed_upstream_failed"):
            self.case.invoke()
        self.assertEqual(self.result()[0]["status"], "failed")
        self.assertFalse((self.case.work / "proposal.json").exists())

    def test_no_stream(self):
        self.case.post.return_value = base.stream(
            json.dumps(base.REPLY).encode(), "application/json"
        )
        self.assertEqual(self.case.invoke(), "edit")
        meta, _ = self.result()
        self.assertIsNone(meta["first_text_ns"])
        self.assertEqual(meta["status"], "completed")

    def test_setting_link_rejected_before_post(self):
        self.flag.unlink()
        self.flag.symlink_to(self.case.directory / "api.key")
        with self.assertRaises(PermissionError):
            self.case.invoke()
        self.case.post.assert_not_called()
        self.assertFalse(self.trace.exists())

    def test_trace_never_reused(self):
        self.trace.mkdir()
        with self.assertRaises(FileExistsError):
            self.case.invoke()
        self.case.post.assert_not_called()
