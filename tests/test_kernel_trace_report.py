"""Aggregate only verified private receipts. No model, GPU or network calls."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import trace_archive, trace_report
from agent_framework.pilots.qwen3_loop import api_trace


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


class TraceReport(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.base = Path(tmp).resolve()
        self.root = self.base / "private-user-canary"
        self.out = self.base / "private-vault"
        self.index = self.out / "index.jsonl"
        self.ms = 0
        clock = SimpleNamespace(
            monotonic_ns=lambda: self.ms * 10**6, time_ns=lambda: (self.ms + 1000) * 10**6
        )
        self.enterContext(patch.object(api_trace, "time", clock))

    def sync(self):
        trace_archive.archive(self.out, [self.root])

    def request(self, name="director1", run="C91", role="director"):
        work = self.root / run / name
        save(work / "request.json", {"prompt_sha256": "a" * 64, "model": "name-canary"})
        save(work / "role.json", {"role": role, "skill_sha256": "c" * 64})
        return work

    def begin(self, n=1):
        work = self.request(f"C910000{n}/round1-call1", role="optimizer")
        self.ms = 0
        body = {"model": "name-canary", "input": "prompt-canary"}
        stream = api_trace.Trace(work / "api-trace", body, "offline", json.dumps(body).encode())
        self.addCleanup(stream.events.close)
        self.ms = 5
        headers = Message()
        headers["Content-Type"] = "text/event-stream"
        stream.headers(SimpleNamespace(status=200, headers=headers))
        self.ms = 7
        stream.event("heartbeat", bytes=12)
        return stream

    def finish(self, stream, at=100, *, failure=None):
        work = stream.root.parent
        if failure != "before_frame":
            self.ms = 10
            stream.frame({"type": "response.created"}, 10)
        if failure not in ("before_frame", "before_text"):
            self.ms = 20
            stream.frame({"type": "response.output_text.delta"}, 10)
        self.ms = at
        if failure:
            reason = "unknown_transport_or_protocol"
            save(work / "transport.json", {"billing": "unconfirmed", "reason": reason})
            stream.finish(reason=reason, fault="timeout")
        else:
            stream.frame(
                {
                    "type": "response.completed",
                    "response": {
                        "usage": {"input_tokens": 8, "output_tokens": 6, "total_tokens": 14}
                    },
                },
                10,
            )
            save(work / "proposal.json", {"text": "answer-canary"})
            stream.finish(answer="answer-canary")

    def test_independent_role_coverage_groups_and_phase_denominators(self):
        legacy = self.request()
        save(legacy / "proposal.json", {"text": "private"})
        with (legacy.parent / "journal.jsonl").open("w") as log:
            for event, ms in (("api.start", 1), ("api.end", 51)):
                print(
                    json.dumps(
                        {
                            "event": event,
                            "ts_ns": ms * 10**6,
                            "role": "director",
                            "request": "director1",
                        }
                    ),
                    file=log,
                )
        self.finish(self.begin(1))
        self.finish(self.begin(2), 300, failure="before_frame")
        self.finish(self.begin(3), 500, failure="after_text")
        self.sync()
        data = trace_report.report(self.out)
        self.assertEqual(data["archive"]["verified"], 4)
        self.assertEqual(data["overall"]["error_pct"], 50)
        self.assertEqual(
            data["overall"]["billing"], {"unconfirmed": 2, "unknown": 2, "known_cost": None}
        )
        groups = {(g["role"], g["coverage"]): g for g in data["groups"]}
        old = groups["director", "legacy"]
        self.assertEqual(old["timing_ms"]["request"]["p50"], 50)
        self.assertEqual(old["timing_ms"]["first_text"]["n"], 0)
        self.assertIsNone(old["tokens"]["total_tokens"]["known"])
        current = groups["optimizer", "detailed"]
        self.assertEqual(current["timing_ms"]["request"], {"n": 3, "p50": 300, "p95": 480})
        self.assertEqual(current["timing_ms"]["first_event"], {"n": 2, "p50": 10, "p95": 10})
        self.assertEqual(current["timing_ms"]["first_text"]["p50"], 20)
        self.assertEqual(current["read_timeouts"], 2)
        self.assertEqual(current["timing_ms"]["timeout_waiting_first_frame"]["p50"], 295)
        self.assertEqual(current["failure_phase"], {"after_text": 1, "awaiting_first_frame": 1})
        self.assertEqual(current["errors"]["read_timeout"], {"count": 2, "pct_closed": 66.6667})
        self.assertEqual(
            current["tokens"]["total_tokens"], {"known": 14, "n": 1, "missing_pct": 66.6667}
        )

    def test_incremental_updates_count_once_and_check_previously_archived_prefix(self):
        stream = self.begin()
        self.sync()
        first = trace_report.report(self.out)
        self.assertEqual(first["overall"]["incomplete"], 1)
        self.assertEqual(first["overall"]["incomplete_phase"], {"awaiting_first_frame": 1})
        self.assertIsNone(first["overall"]["error_pct"])
        self.finish(stream, failure="before_text")
        self.sync()
        final = trace_report.report(self.out)
        self.assertEqual(final["archive"]["index_rows"], 2)
        self.assertEqual(final["overall"]["requests"], 1)
        self.assertEqual(final["overall"]["failure_phase"], {"after_frame_before_text": 1})
        self.assertEqual(final["overall"]["incomplete"], 0)
        records = list(map(json.loads, self.index.read_text().splitlines()))
        records[0]["files"]["api-trace/events.jsonl"] = "f" * 64
        self.index.write_text("".join(json.dumps(r) + "\n" for r in records))
        bad = trace_report.report(self.out)
        self.assertEqual(bad["archive"]["issues"], {"prefix": 1})
        self.assertEqual(bad["overall"]["requests"], 0)

    def test_before_headers_timeout_and_upstream_errors_are_not_read_timeouts(self):
        work = self.request()
        body = {"model": "name-canary"}
        stream = api_trace.Trace(work / "api-trace", body, "offline", json.dumps(body).encode())
        self.ms = 300
        reason = "unknown_transport_or_protocol"
        save(work / "transport.json", {"billing": "unconfirmed", "reason": reason})
        stream.finish(reason=reason, fault="timeout")
        save(
            self.request("director2") / "transport.json",
            {"reason": "provider_failed_upstream_failed"},
        )
        self.sync()
        result = trace_report.report(self.out)["overall"]
        self.assertEqual(result["read_timeouts"], 0)
        self.assertEqual(result["errors"]["before_headers_timeout"]["count"], 1)
        self.assertEqual(result["errors"]["provider_failed_upstream_failed"]["count"], 1)
        self.assertEqual(result["failure_phase"], {"before_headers": 1, "unknown": 1})
        self.assertEqual(result["billing"]["unconfirmed"], 1)

    def test_standalone_calls_and_missing_trace_evidence_remain_distinct(self):
        save(self.root / "test-stream-1" / "request.json", {"model": "secret"})
        save(self.root / "test-stream-1" / "proposal.json", {"text": "reply"})
        trace = self.begin()
        self.finish(trace)
        (trace.root / "events.jsonl").unlink()
        self.sync()
        result = trace_report.report(self.out)
        self.assertEqual(result["overall"]["incomplete"], 1)
        self.assertEqual(result["overall"]["completed"], 1)
        self.assertEqual(result["overall"]["incomplete_phase"], {"terminal_missing_evidence": 1})
        self.assertEqual(result["overall"]["timing_ms"]["request"]["n"], 0)
        self.assertIsNone(result["overall"]["tokens"]["total_tokens"]["known"])
        self.assertEqual({g["role"] for g in result["groups"]}, {"optimizer", "unknown"})

    def test_only_latest_consistent_receipts_contribute_to_metrics(self):
        save(self.request() / "proposal.json", {"text": "before"})
        self.finish(self.begin())
        self.sync()
        target = self.out / "requests" / self.root.name / "C91" / "director1" / "proposal.json"
        save(target, {"text": "after"})
        data = trace_report.report(self.out)
        self.assertEqual(data["archive"]["issues"], {"digest": 1})
        self.assertEqual(data["overall"]["requests"], 1)
        self.assertEqual(data["groups"][0]["role"], "optimizer")

    def test_mid_write_request_is_open_until_its_prompt_hash_can_be_checked(self):
        work = self.request()
        save(work / "role.json", {"role": "director", "prompt_sha256": "a" * 64})
        (work / "request.json").write_text('{"prompt_sha256":')
        self.sync()
        self.assertEqual(trace_report.report(self.out)["overall"]["incomplete"], 1)
        save(work / "request.json", {"prompt_sha256": "a" * 64})
        save(work / "proposal.json", {"text": "ok"})
        self.sync()
        result = trace_report.report(self.out)
        self.assertEqual(result["overall"]["completed"], 1)
        self.assertEqual(result["archive"]["index_rows"], 2)

    def test_rehashed_nonmonotonic_event_and_forged_usage_are_excluded(self):
        stream = self.begin()
        self.finish(stream)
        path = stream.root / "events.jsonl"
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        rows[2]["elapsed_ns"] = 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary = stream.root / "summary.json"
        save(
            summary,
            dict(
                json.loads(summary.read_bytes()),
                events_sha256=sha256(path.read_bytes()).hexdigest(),
            ),
        )
        self.finish(self.begin(2))
        self.sync()
        entries = list(map(json.loads, self.index.read_text().splitlines()))
        entries[1]["usage"]["total_tokens"] += 1
        self.index.write_text("".join(json.dumps(r) + "\n" for r in entries))
        data = trace_report.report(self.out)
        self.assertEqual(data["archive"]["issues"], {"timing": 1, "index_projection": 1})
        self.assertEqual(data["overall"]["requests"], 0)

    def test_filtered_cli_cannot_echo_request_paths_or_provider_error_labels(self):
        self.finish(self.begin())
        save(self.request() / "transport.json", {"reason": "name_canary", "billing": "unconfirmed"})
        save(self.request(run="C910") / "proposal.json", {"text": "NEVER_ECHO"})
        self.sync()
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["trace_report", str(self.out), "--run", "C91"]),
            redirect_stdout(stdout),
        ):
            trace_report.main()
        output = stdout.getvalue()
        self.assertEqual(json.loads(output)["overall"]["requests"], 2)
        for forbidden in (
            "canary",
            "C91",
            "NEVER_ECHO",
            str(self.out),
            "director1",
            "prompt_sha256",
        ):
            self.assertNotIn(forbidden, output)
        self.assertEqual(trace_report.report(self.out, run="C9")["overall"]["requests"], 0)

    def test_unsafe_private_paths_and_ambiguous_index_are_not_followed(self):
        save(self.request() / "proposal.json", {"text": "ok"})
        self.sync()
        with self.index.open("a") as f:
            f.write('{"path":"requests/../escape"}\n{"path":"x","path":"requests/user"}\n')
        self.assertEqual(trace_report.report(self.out)["archive"]["invalid_index_rows"], 2)
        target = self.out / "requests" / self.root.name / "C91" / "director1" / "request.json"
        target.unlink()
        target.symlink_to(self.request() / "request.json")
        self.assertEqual(trace_report.report(self.out)["archive"]["integrity_failed"], 1)
        self.out.chmod(0o755)
        errors = io.StringIO()
        with (
            patch("sys.argv", ["trace_report", str(self.out)]),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            trace_report.main()
        self.assertNotIn(str(self.out), errors.getvalue())
