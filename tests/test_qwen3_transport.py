"""Offline contract checks for the Qwen Responses transport. No real provider or GPU."""
from email.message import Message
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from agent_framework.pilots.qwen3_loop import transport as t


ENDPOINT = "https://offline.invalid/v1/responses"
SECRET = "synthetic-credential"
MODEL = "fixture-model"
PROMPT = "A private source fragment."
REPLY = dict(id="test-id", status="completed", model=MODEL, output=[
    dict(type="reasoning"), dict(type="message", role="assistant",
                                 content=[dict(type="output_text", text="edit")]),
])


def stream(data, mime="text/event-stream"):
    raw = BytesIO(data)
    raw.headers = Message()
    raw.headers["Content-Type"] = mime + "; charset=utf-8"
    return raw


def event(payload):
    return b"data: " + json.dumps(payload).encode() + b"\r\n\r\n"


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.work = self.directory / "job"
        self.work.mkdir(mode=0o700)
        for filename, data in {
            "config.toml": f'model_provider="local"\nmodel="{MODEL}"\nservice_tier="fast"\n'
                           '[model_providers.local]\nbase_url="https://offline.invalid/v1"\nwire_api="responses"\n',
            "api.key": SECRET,
            "allowed_endpoint.sha256": sha256(ENDPOINT.encode()).hexdigest(),
        }.items():
            path = self.directory / filename
            path.write_text(data)
            path.chmod(0o600)
        factory = patch.object(t, "build_opener")
        self.builder = factory.start()
        self.addCleanup(factory.stop)
        self.post = self.builder.return_value.open

    def invoke(self):
        return t.complete(self.directory, PROMPT, self.work)

    def assert_failure(self, reason):
        with self.assertRaisesRegex(t.TransportError, "^" + reason + "$"):
            self.invoke()
        self.assertFalse((self.work / "proposal.json").exists())
        self.assertEqual(json.loads((self.work / "transport.json").read_text()),
                         {"reason": reason, "retry": False, "billing": "unconfirmed"})
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.post.assert_called_once()
        for file in self.work.iterdir():
            self.assertNotIn(SECRET, file.read_text())
            self.assertNotIn(PROMPT, file.read_text())

    def test_stream_uses_final_output_and_reserves_once(self):
        data = b": heartbeat\r\n\r\n" + event({"type": "response.output_text.delta", "delta": "partial"})
        data += b"event: response.completed\r\n" + event({"type": "response.completed", "response": REPLY})
        self.post.return_value = stream(data)
        self.assertEqual(self.invoke(), "edit")
        req = self.post.call_args.args[0]
        self.assertEqual((req.full_url, req.get_method(), req.get_header("Accept")),
                         (ENDPOINT, "POST", "text/event-stream"))
        self.assertIsInstance(self.builder.call_args.args[0], t._NoRedirect)
        self.assertEqual(json.loads(req.data), {
            "model": MODEL, "stream": True, "store": False, "service_tier": "fast",
            "instructions": t.INSTRUCTIONS,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": PROMPT}]}],
        })
        self.assertEqual(json.loads((self.work / "proposal.json").read_text()),
                         dict(response=sha256(b"test-id").hexdigest(), model=MODEL, text="edit"))
        self.assertNotIn(PROMPT, (self.work / "request.json").read_text())
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.post.assert_called_once()

    def test_partial_sse_never_produces_an_edit(self):
        self.post.return_value = stream(event({"type": "response.output_text.delta", "delta": "partial"}))
        self.assert_failure("incomplete_stream")

    def test_closed_stream_without_completed_event(self):
        self.post.return_value = stream(b"data: [DONE]\n\n")
        self.assert_failure("incomplete_stream")

    def test_malformed_event_does_not_retry(self):
        self.post.return_value = stream(b"data: not-json\n\n")
        self.assert_failure("unknown_transport_or_protocol")

    def test_failed_event_sanitized(self):
        self.post.return_value = stream(event(dict(type="response.failed", error=SECRET + PROMPT)))
        self.assert_failure("provider_failed")

    def test_unexpected_model(self):
        self.post.return_value = stream(event(dict(type="response.completed", response=dict(REPLY, model="other"))))
        self.assert_failure("model_mismatch")

    def test_timeout_is_never_retried(self):
        self.post.side_effect = TimeoutError(SECRET + PROMPT)
        self.assert_failure("unknown_transport_or_protocol")

    def test_400_classification_keeps_details_private(self):
        payload = dict(error=dict(type="upstream_error", message="请求被拒绝", debug=SECRET + PROMPT))
        self.post.side_effect = HTTPError(ENDPOINT, 400, "Bad request", {}, BytesIO(json.dumps(payload).encode()))
        self.assert_failure("http_400_upstream_rejected")
        self.assertEqual(t._classify(400, b'{"error":{"type":"invalid_request_error"}}'),
                         "http_400_invalid_request")
        self.assertEqual(t._classify(400, b"<html>Bad request</html>"), "http_400_unclassified")
        self.assertEqual(t._classify(429, b""), "http_429")

    def test_wrong_pin_prevents_requests(self):
        (self.directory / "allowed_endpoint.sha256").write_text("0" * 64)
        with self.assertRaises(PermissionError):
            self.invoke()
        self.builder.assert_not_called()

    def test_json_final_response_needs_no_second_request(self):
        self.post.return_value = stream(json.dumps(REPLY).encode(), "application/json")
        self.assertEqual(self.invoke(), "edit")
        self.post.assert_called_once()

    def test_sending_key_as_prompt_fails_before_reservation(self):
        with self.assertRaises(PermissionError):
            t.complete(self.directory, SECRET, self.work)
        self.builder.assert_not_called()
        self.assertFalse((self.work / "request.json").exists())

    def test_stale_reservation_fences_resubmission(self):
        (self.work / "request.json").touch()
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.builder.assert_not_called()
