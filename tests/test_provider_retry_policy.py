"""Explicit refusals and permanent request failures must not be billed repeatedly."""

import json
import unittest
from email.message import Message
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots import proposal_api, unified_loop
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.task_registry import GenericWorkloadSpec


def response(part):
    return dict(id="example", status="completed", model="alias",
                output=[dict(type="message", role="assistant", content=[part])])


class ProviderRetryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        package = self.root / "repo" / "example"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        self.spec = GenericWorkloadSpec(package.parent, package.name)
        self.plan = json.dumps(dict(action="branch", parent_id="base", reason="measure", branches=[
            dict(focus="example", hypothesis="copy", instructions="reduce")]))

    def run_loop(self, name):
        return unified_loop.run_unified_loop(
            self.spec, self.root / name, self.root, max_rounds=5, api_retries=2,
            snapshot_fn=lambda *args, **kwargs: {}, measure_fn=self.fail)

    def test_structured_refusal_and_explicit_pin_stop_once_in_both_roles(self):
        alias = response(dict(type="output_text", text="valid"))
        self.assertEqual(transport._text(alias, "requested"), "valid")
        for role in ("director", "optimizer"):
            for reason in ("refusal", "strict_mismatch", "http_404"):
                def complete(config, prompt, trace):
                    if role == "optimizer" and trace.name.startswith("director_"):
                        return self.plan
                    if reason == "refusal":
                        return transport._text(response(dict(type="refusal", refusal="private detail")), "requested")
                    if reason == "strict_mismatch":
                        return transport._text(alias, "requested", strict_model_match=True)
                    raise transport.TransportError(reason)

                with self.subTest(role=role, reason=reason), patch.object(
                        transport, "complete", side_effect=complete) as post:
                    result = self.run_loop(f"{role}-{reason}")
                    self.assertEqual(post.call_count, 1 if role == "director" else 2)
                    self.assertEqual((result["rounds_run"], result["termination"]), (1, "provider_failed"))
                    self.assertNotIn("private detail", json.dumps(result))

    def test_refusal_in_stream_and_error_body(self):
        stream = BytesIO(b'data: {"type":"response.refusal.done","refusal":"private detail"}\n\n')
        stream.headers = Message()
        stream.headers["Content-Type"] = "text/event-stream"
        with self.assertRaisesRegex(transport.TransportError, "^provider_failed_refusal$"):
            transport._read(stream)
        self.assertEqual(transport._terminal_failure({"response": {"error": {"code": "refusal"}}}),
                         "provider_failed_refusal")

    def test_transient_and_format_recovery_remain_independent(self):
        for label in ("http_429", "http_408", "http_503", "http_400_upstream_error", "incomplete_stream"):
            replies = [transport.TransportError(label), "bad JSON", self.plan, '{"action":"skip","reason":"no edit"}']
            with self.subTest(label=label), patch.object(transport, "complete", side_effect=replies) as post:
                result = unified_loop.run_unified_loop(
                    self.spec, self.root / label, self.root, max_rounds=1, api_retries=1,
                    snapshot_fn=lambda *args, **kwargs: {}, measure_fn=self.fail)
                self.assertEqual(post.call_count, 4)
                self.assertEqual(result["abstentions"], 1)
        for quota in transport.QUOTA_ERRORS:
            self.assertFalse(transport.is_permanent_error(quota))
        self.assertTrue(proposal_api._retryable("non_text_output"))

    def test_over_size_invalidates_only_affected_branch_without_stopping_loop(self):
        self.assertEqual(transport.LIMIT, 32 * 1024 * 1024)
        self.assertTrue(transport.is_permanent_error("over_size"))
        self.assertTrue(transport.is_node_local_error("over_size"))
        self.assertTrue(transport.is_node_local_error("provider_failed_max_output_tokens"))
        self.assertFalse(transport.is_node_local_error("http_401"))
        opt_calls = 0

        def complete(config, prompt, trace):
            nonlocal opt_calls
            if trace.name.startswith("director_"):
                return self.plan
            opt_calls += 1
            if opt_calls == 1:
                raise transport.TransportError("over_size")
            return '{"action":"skip","reason":"done"}'

        with patch.object(transport, "complete", side_effect=complete):
            result = unified_loop.run_unified_loop(
                self.spec, self.root / "oversize", self.root, max_rounds=2, api_retries=2,
                snapshot_fn=lambda *args, **kwargs: {}, measure_fn=self.fail)
        self.assertEqual(opt_calls, 2)
        self.assertEqual(result["rounds_run"], 2)
        self.assertNotEqual(result["termination"], "provider_failed")
        self.assertEqual(result["history"][0]["reasons"], ["over_size"])
        self.assertEqual(result["abstentions"], 1)

        # Three consecutive over_size rounds still trip the campaign safety cap.
        streak_calls = 0

        def always_oversize(config, prompt, trace):
            nonlocal streak_calls
            if trace.name.startswith("director_"):
                return self.plan
            streak_calls += 1
            raise transport.TransportError("over_size")

        with patch.object(transport, "complete", side_effect=always_oversize):
            stopped = unified_loop.run_unified_loop(
                self.spec, self.root / "oversize_streak", self.root, unlimited=True, api_retries=2,
                snapshot_fn=lambda *args, **kwargs: {}, measure_fn=self.fail)
        self.assertEqual(streak_calls, 3)
        self.assertEqual((stopped["rounds_run"], stopped["termination"]), (3, "provider_failed"))
        self.assertTrue(proposal_api.provider_failure_limit(stopped["history"]))
