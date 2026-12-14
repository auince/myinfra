from contextlib import asynccontextmanager
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError
from uuid import uuid4

from agent_framework import a0
from agent_framework.drivers import api


CONFIG = """
model_provider = "custom"
model = "test-model"
service_tier = "fast"
[model_providers.custom]
wire_api = "responses"
base_url = "https://example.invalid/v1/"
"""
RESPONSE = {"id": "resp_test", "status": "completed", "output": [
    {"type": "function_call", "name": "run_a0", "arguments": "{}"}
]}


class ResponsesTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "provider.toml"
        self.path.write_text(CONFIG)
        self.args = SimpleNamespace(ssh="example.invalid", port=22, deployment="/test",
                                    python="python", model=None, api_config=self.path,
                                    job_id=str(uuid4()))
        self.record = {"job_id": self.args.job_id, "driver": "api", "status": "succeeded"}
        self.enterContext(patch.dict(os.environ, {"MYINFRA_API_KEY": "test-only",
                                                "OPENAI_API_KEY": "unrelated"}, clear=True))
        self.site = self.enterContext(patch.object(a0, "query_site", return_value=self.record))
        @asynccontextmanager
        async def stream(_):
            yield None, None

        def result_for(tool, arguments):
            self.assertEqual(arguments, {})
            receipt = {"job_id": self.args.job_id}
            if tool == "reserve_a0":
                receipt["accepted"] = True
            else:
                self.assertEqual(tool, "run_a0")
            return SimpleNamespace(is_error=False, structured_content=receipt)

        self.client = SimpleNamespace(initialize=AsyncMock(),
                                      call_tool=AsyncMock(side_effect=result_for))

        @asynccontextmanager
        async def session(*args, **kwargs):
            yield self.client

        self.enterContext(patch.dict(sys.modules, {
            "mcp": SimpleNamespace(ClientSession=session, StdioServerParameters=SimpleNamespace),
            "mcp.client.stdio": SimpleNamespace(stdio_client=stream),
        }))
        self.opener = self.enterContext(patch.object(api, "build_opener")).return_value
        self.opener.open.return_value = io.BytesIO(json.dumps(RESPONSE).encode())

    def test_custom_provider_and_trusted_result(self):
        result = a0.execute(self.args, "api", new_attempt=True)
        request = self.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only")
        self.assertEqual(self.opener.open.call_args.kwargs["timeout"], 45)
        body = json.loads(request.data)
        self.assertEqual((body["model"], body["service_tier"]), ("test-model", "fast"))
        self.assertFalse(body["store"])
        self.assertEqual(body["tool_choice"], {"type": "function", "name": "run_a0"})
        self.assertEqual([c.args for c in self.client.call_tool.call_args_list],
                         [("reserve_a0", {}), ("run_a0", {})])
        self.site.assert_called_once_with(self.args, "status")
        self.assertEqual(result, {**self.record, "session_ref": "resp_test"})

    def test_stdin_and_default_routes_are_separate(self):
        with patch.object(api.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(CONFIG.encode()))):
            target = api.load_target("override", "-")
        self.assertEqual(target.model, "override")
        self.assertEqual(target.key_env, "MYINFRA_API_KEY")
        api.request_call(api.prepare_request(api.load_target("original")))
        request = self.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer unrelated")
        self.assertNotIn("service_tier", json.loads(request.data))

    def test_missing_key_does_not_fall_back_or_cancel(self):
        for path, key in [(self.path, "MYINFRA_API_KEY"), (None, "OPENAI_API_KEY")]:
            self.args.api_config, self.args.model = path, "test"
            with patch.dict(os.environ, {key: ""}), self.assertRaisesRegex(RuntimeError, key):
                a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.assert_not_called()
        self.client.call_tool.assert_not_called()
        self.site.assert_not_called()

    def test_invalid_config_never_sends_a_request(self):
        for bad in ("http://example.invalid", "https://name@host", "https://host/?k=v",
                    "https://host/#frag", "https://", "https://host:abc"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.path.write_text(CONFIG.replace("https://example.invalid/v1/", bad))
                a0.execute(self.args, "api", new_attempt=True)
        self.path.write_text(CONFIG.replace("responses", "chat"))
        with self.assertRaises(ValueError):
            a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.assert_not_called()
        self.site.assert_not_called()

    def test_preflight_errors_cannot_dispatch_or_cancel(self):
        self.opener.open.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.side_effect = HTTPError("https://example.invalid", 401,
                                                "private detail", {}, None)
        with self.assertRaisesRegex(RuntimeError, "HTTP 401$"):
            a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.side_effect = None
        self.opener.open.return_value = io.BytesIO(b'{"id":"resp_test","status":"completed","output":[]}')
        with self.assertRaises(ValueError):
            a0.execute(self.args, "api", new_attempt=True)
        self.assertEqual([c.args[0] for c in self.client.call_tool.call_args_list],
                         ["reserve_a0"] * 3)
        self.site.assert_not_called()

    def test_terminal_replay_and_driver_mismatch_do_not_call_model(self):
        result = a0.execute(self.args, "api")
        self.assertEqual(result, {**self.record, "session_ref": None})
        self.site.return_value = {**self.record, "driver": "codex"}
        with self.assertRaises(RuntimeError):
            a0.execute(self.args, "api")
        self.opener.open.assert_not_called()
        self.client.call_tool.assert_not_called()
        self.assertEqual([c.args[1] for c in self.site.call_args_list], ["status", "status"])

    def test_inflight_replay_never_cancels_existing_job(self):
        self.site.return_value = {**self.record, "status": "running"}
        result = a0.execute(self.args, "api")
        self.assertEqual(result, {**self.site.return_value, "session_ref": None})
        self.opener.open.assert_not_called()
        self.client.call_tool.assert_not_called()
        self.site.assert_called_once_with(self.args, "status")

    def test_new_attempt_lost_transport_does_not_cancel(self):
        accepted = SimpleNamespace(
            is_error=False, structured_content={"job_id": self.args.job_id, "accepted": True})
        self.client.call_tool.side_effect = [accepted, TimeoutError()]
        with self.assertRaises(TimeoutError):
            a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.assert_called_once()
        self.site.assert_not_called()

    def test_missing_or_mismatched_reservation_never_sends_http(self):
        self.client.call_tool.side_effect = [
            SimpleNamespace(is_error=False, structured_content={"accepted": True}),
            SimpleNamespace(is_error=True, structured_content={"job_id": self.args.job_id,
                                                              "accepted": True}),
            SimpleNamespace(is_error=False, structured_content={"job_id": self.args.job_id,
                                                               "accepted": 1}),
        ]
        for _ in range(3):
            with self.assertRaisesRegex(RuntimeError, "invalid reservation"):
                a0.execute(self.args, "api", new_attempt=True)
        self.opener.open.assert_not_called()
        self.site.assert_not_called()
