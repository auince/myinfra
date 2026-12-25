import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_framework.pilots.kernel_loop import trace_archive
from agent_framework.pilots.qwen3_loop import api_trace, transport


def _write_private(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o600)


def _setup_provider(root: Path, mode: str | None, *, key: str = "sk-test-secret-value-12345") -> Path:
    cfg = root / "provider"
    cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    endpoint = "https://api.example.invalid/v1/responses"
    _write_private(
        cfg / "config.toml",
        'model = "DeepSeek-V4.1-Flash-1214"\n'
        'model_provider = "test"\n'
        'strict_model_match = false\n\n'
        '[model_providers.test]\n'
        'base_url = "https://api.example.invalid/v1"\n'
        'wire_api = "responses"\n',
    )
    _write_private(cfg / "api.key", key + "\n")
    _write_private(cfg / "allowed_endpoint.sha256", hashlib.sha256(endpoint.encode()).hexdigest() + "\n")
    if mode is not None:
        _write_private(cfg / "api-trace.enabled", mode + "\n")
    return cfg


def _sse_stream(reasoning_text: str, answer_text: str) -> bytes:
    completed = {
        "id": "resp_test_001",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "error": None,
        "model": "DeepSeek-V4.1-Flash-1214",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_001",
                "status": "completed",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": reasoning_text}],
            },
            {
                "type": "message",
                "id": "msg_001",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": answer_text, "annotations": []}],
            },
        ],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 25,
            "total_tokens": 35,
            "output_tokens_details": {"reasoning_tokens": 18},
        },
    }
    events = [
        {"type": "response.created", "response": {"id": "resp_test_001", "status": "in_progress"}},
        {"type": "response.reasoning_text.delta", "delta": reasoning_text[:10]},
        {"type": "response.reasoning_text.done", "text": reasoning_text},
        {"type": "response.output_text.delta", "delta": answer_text},
        {"type": "response.completed", "response": completed},
    ]
    return "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8")


class _FakeHeaders:
    def __init__(self, ctype="text/event-stream"):
        self._ctype = ctype

    def get_content_type(self):
        return self._ctype


class _FakeResponse(io.BytesIO):
    def __init__(self, body: bytes):
        super().__init__(body)
        self.status = 200
        self.headers = _FakeHeaders()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class _FakeOpener:
    def __init__(self, body: bytes):
        self._body = body

    def open(self, req, timeout=180):
        return _FakeResponse(self._body)


class ApiReasoningTraceTests(unittest.TestCase):
    def test_private_v1_omits_reasoning_and_output_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = _setup_provider(root, "private-v1")
            work = root / "run" / "call_1"
            work.mkdir(mode=0o700, parents=True)
            body = _sse_stream("step 1: analyze\nstep 2: propose", '{"action":"continue"}')
            with mock.patch.object(transport, "build_opener", return_value=_FakeOpener(body)):
                answer = transport.complete(cfg, "hello", work)
            self.assertEqual(answer, '{"action":"continue"}')
            trace_dir = work / "api-trace"
            self.assertTrue((trace_dir / "summary.json").exists())
            self.assertFalse((trace_dir / "reasoning.json").exists())
            self.assertFalse((trace_dir / "output.json").exists())
            summary = json.loads((trace_dir / "summary.json").read_text())
            self.assertEqual(summary["schema"], 1)
            self.assertNotIn("has_reasoning", summary)

    def test_private_v2_records_verbatim_reasoning_and_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = _setup_provider(root, "private-v2")
            runs_parent = root / "runs"
            work = runs_parent / "A1" / "call_1"
            work.mkdir(mode=0o700, parents=True)
            cot = "Step 1: check memory bandwidth.\nStep 2: fuse RMSNorm."
            body = _sse_stream(cot, '{"action":"continue"}')
            with mock.patch.object(transport, "build_opener", return_value=_FakeOpener(body)):
                answer = transport.complete(cfg, "hello", work)
            self.assertEqual(answer, '{"action":"continue"}')

            trace_dir = work / "api-trace"
            reasoning = json.loads((trace_dir / "reasoning.json").read_text())
            output = json.loads((trace_dir / "output.json").read_text())
            summary = json.loads((trace_dir / "summary.json").read_text())

            self.assertEqual(reasoning["text"], cot)
            self.assertEqual(reasoning["chars"], len(cot))
            self.assertEqual(reasoning["item_count"], 1)
            self.assertEqual(output["id"], "resp_test_001")
            self.assertEqual(output["output"][0]["type"], "reasoning")
            self.assertEqual(summary["schema"], 2)
            self.assertTrue(summary["has_reasoning"])
            self.assertEqual(summary["reasoning_chars"], len(cot))
            self.assertIsNotNone(summary["first_reasoning_ns"])
            self.assertEqual(
                summary["reasoning_sha256"],
                hashlib.sha256((trace_dir / "reasoning.json").read_bytes()).hexdigest(),
            )
            self.assertEqual(
                summary["output_json_sha256"],
                hashlib.sha256((trace_dir / "output.json").read_bytes()).hexdigest(),
            )

            # Archive cleanly into a disjoint vault.
            vault = root / "vault"
            counts = trace_archive.archive(vault, [runs_parent])
            self.assertEqual(counts["requests"], 1)
            self.assertEqual(counts["completed"], 1)
            self.assertEqual(counts["full"], 1)
            idx_row = json.loads((vault / "index.jsonl").read_text().splitlines()[-1])
            self.assertIn("api-trace/reasoning.json", idx_row["files"])
            self.assertIn("api-trace/output.json", idx_row["files"])

    def test_private_v2_blocks_secret_in_reasoning(self):
        secret = "sk-test-secret-value-12345"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = _setup_provider(root, "private-v2", key=secret)
            work = root / "run" / "call_secret"
            work.mkdir(mode=0o700, parents=True)
            body = _sse_stream(f"leaked {secret} here", '{"action":"continue"}')
            with mock.patch.object(transport, "build_opener", return_value=_FakeOpener(body)):
                with self.assertRaises(transport.TransportError) as ctx:
                    transport.complete(cfg, "hello", work)
            self.assertEqual(str(ctx.exception), "unsafe_output")
            self.assertFalse((work / "proposal.json").exists())
            self.assertFalse((work / "api-trace" / "reasoning.json").exists())
            self.assertFalse((work / "api-trace" / "output.json").exists())

    def test_invalid_marker_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = _setup_provider(root, "private-v9")
            with self.assertRaises(PermissionError):
                api_trace.enabled(cfg)


if __name__ == "__main__":
    unittest.main()
