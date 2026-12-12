import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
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
        self.submit = self.enterContext(patch.object(api, "submit"))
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
        self.submit.assert_called_once()
        self.assertNotIn("test-only", repr(self.submit.call_args))
        self.site.assert_called_once_with(self.args, "status")
        self.assertEqual(result, {**self.record, "session_ref": "resp_test"})

    def test_stdin_and_default_routes_are_separate(self):
        with patch.object(api.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(CONFIG.encode()))):
            target = api.load_target("override", "-")
        self.assertEqual(target.model, "override")
        self.assertEqual(target.key_env, "MYINFRA_API_KEY")
        api.request_call(api.load_target("original"))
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
        self.submit.assert_not_called()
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
        self.submit.assert_not_called()
        self.site.assert_not_called()

    def test_terminal_replay_and_driver_mismatch_do_not_call_model(self):
        result = a0.execute(self.args, "api")
        self.assertEqual(result, {**self.record, "session_ref": None})
        self.site.return_value = {**self.record, "driver": "codex"}
        with self.assertRaises(RuntimeError):
            a0.execute(self.args, "api")
        self.opener.open.assert_not_called()
        self.submit.assert_not_called()
        self.assertEqual([c.args[1] for c in self.site.call_args_list], ["status", "status"])

    def test_inflight_replay_never_cancels_existing_job(self):
        self.site.return_value = {**self.record, "status": "running"}
        with self.assertRaisesRegex(RuntimeError, "before the site completed"):
            a0.execute(self.args, "api")
        self.assertTrue(all(c.args[1] == "status" for c in self.site.call_args_list))

    def test_new_attempt_lost_transport_still_cancels(self):
        self.submit.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            a0.execute(self.args, "api", new_attempt=True)
        self.site.assert_called_once_with(self.args, "cancel")
