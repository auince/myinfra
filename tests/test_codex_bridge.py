import concurrent.futures
from contextlib import closing
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from agent_framework.drivers import codex_bridge as bridge
from agent_framework.drivers.api import load_target
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.unified_prompts import UNIFIED_DIRECTOR_PROMPT


class TargetTests(unittest.TestCase):
    def test_http_only_on_explicit_loopback_port(self):
        config = Path(self.enterContext(TemporaryDirectory())) / "provider.toml"

        def target(url):
            config.write_text('model = "alias"\nmodel_provider = "bridge"\n[model_providers.bridge]\n'
                              f'wire_api = "responses"\nbase_url = "{url}"\n')
            return load_target(None, config).endpoint

        url = "http://127.0.0.1:18789/v1"
        self.assertEqual(target(url), url + "/responses")
        for bad in ("http://example.com/v1", "http://10.0.0.1/v1", "http://127.0.0.1/v1",
                    "http://127.0.0.1:0/v1", "http://localhost:18789/v1", "http://127.0.0.1.example:88/v1",
                    "http://user@127.0.0.1:18789/v1", "ftp://127.0.0.1:18789/v1"):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                target(bad)


# Real child processes exercise stdin length, timeouts, live file descriptors and concurrency.
FAKE = r'''
import json, os, sys, time
from pathlib import Path

Path("invoked").touch()
if sys.argv[1:] == ["--version"]:
    print("codex-cli test")
    sys.exit()
assert sys.argv[1:4] == ["-a", "never", "exec"]
assert sys.argv[-2:] == ["--json", "-"]
assert sys.argv[sys.argv.index("-C") + 1] == os.getcwd()
assert sys.argv[sys.argv.index("-s") + 1] == "read-only"
assert sys.argv[sys.argv.index("--reasoning-summary") + 1] == "detailed"
prompt = sys.stdin.buffer.read().decode()
os.write(2, b"warning\r\n\x00\xff")
if prompt == "legacy":
    print('{"type":"session.started","session_id":"previous"}')
    print('{"type":"agent_message","message":"legacy reply"}')
    sys.exit()
os.write(1, b'{"type":"thread.started","thread_id":"abc"}\r\n')
if prompt in ("timeout", "failure", "empty"):
    os.write(1, b'{"partial":')
    if prompt == "timeout":
        time.sleep(60)
    sys.exit(1 if prompt == "failure" else 0)
if prompt.startswith("slow"):
    with open("intervals", "a") as f:
        f.write(f"{time.monotonic_ns()} 1\n")
    time.sleep(0.25)
    with open("intervals", "a") as f:
        f.write(f"{time.monotonic_ns()} -1\n")
print('{"type":"item.completed","item":{"type":"agent_message","text":"interim"}}')
print(json.dumps(dict(type="item.completed", item=dict(type="agent_message", text="  " + prompt + "\n"))))
print('{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":7,"output_tokens":5,"reasoning_output_tokens":2}}')
'''


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.archive = self.root / "archive"
        self.binary = self.root / "fake"
        self.binary.write_text(f"#!{sys.executable}\n" + FAKE)
        self.binary.chmod(0o700)
        self.args = bridge.parse_args(["--port", "0", "--archive-dir", str(self.archive),
                                       "--codex-bin", str(self.binary), "--codex-cd", str(self.root),
                                       "--token-file", "unused", "--max-concurrency", "2"])
        self.token = secrets.token_hex()
        self.server = self.enterContext(bridge.Bridge(self.args, self.token))
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, body=None, *, auth=True):
        with closing(HTTPConnection(*self.server.server_address, timeout=10)) as client:
            if body is None:
                client.request("GET", "/health")
            else:
                headers = {}
                if auth is not None:
                    headers["Authorization"] = "Bearer " + (self.token if auth else secrets.token_hex())
                client.request("POST", "/v1/responses", json.dumps(body).encode(), headers)
            with client.getresponse() as response:
                return response.status, response.headers.get_content_type(), response.read()

    def post(self, text, **options):
        status, mime, raw = self.request(dict(input=text, **options))
        self.assertEqual(status, 200)
        if options.get("stream"):
            self.assertEqual(mime, "text/event-stream")
            event = json.loads(raw.split(b"data: ")[1])
            self.assertEqual(event["type"], "response." + event["response"]["status"])
            return event["response"]
        self.assertEqual(mime, "application/json")
        return json.loads(raw)

    def test_auth_health_and_bind(self):
        for auth in (None, False):
            status, _, data = self.request(dict(input="abc"), auth=auth)
            self.assertEqual(status, 401)
            self.assertIn("error", json.loads(data))
        self.assertEqual(self.request(dict(input=self.token))[0], 400)
        self.assertEqual(self.request(dict(input=[{}]))[0], 400)
        self.assertFalse(list(self.archive.iterdir()))
        status, _, raw = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["status"], "ok")
        self.assertFalse(self.token.encode() in raw)
        self.args.host = "0.0.0.0"
        with self.assertRaises(ValueError):
            bridge.Bridge(self.args, self.token)

    def test_credentials_rejected_but_python_annotations_allowed(self):
        value = secrets.token_hex(10)
        for secret in ("sk-" + value, "sh_" + value[:16], "github_pat_" + value, "ghp_" + value,
                       "AKIA" + value[:16].upper(), "Bearer " + value, "-----BEGIN RSA PRIVATE KEY-----"):
            with self.subTest(secret=secret):
                self.assertEqual(self.request(dict(input=secret))[0], 400)
        self.assertFalse(list(self.archive.iterdir()))
        prompt = 'def f(api_key: str | None = None, password: str = ""):\n    access_token = None'
        self.assertEqual(transport._text(self.post(prompt), self.args.model), "  " + prompt + "\n")

    def test_probes_skip_subprocess(self):
        for stream in (False, True):
            response = self.post([dict(role="system", content="diagnostic"),
                                  dict(role="user", content=[dict(type="input_text", text=" ping\n")])],
                                 instructions="Reply OK.", max_output_tokens=1, stream=stream)
            self.assertEqual(transport._text(response, self.args.model), "OK")
        self.binary.chmod(0o600)
        self.assertEqual(self.post("ping", max_output_tokens=1)["status"], "failed")
        self.assertFalse((self.root / "invoked").exists())
        self.assertFalse(list(self.archive.glob("call_*")))
        probes = self.archive / "probes.jsonl"
        self.assertEqual([json.loads(line)["ok"] for line in probes.read_bytes().splitlines()], [True, True, False])
        self.assertEqual(probes.stat().st_mode & 0o777, 0o600)

    def test_director_verbatim_archive_and_strict_model(self):
        task = dict(task_id="abc", wave=3, node_id="C1", round=5, history=[{"node_id": "old"}])
        text = UNIFIED_DIRECTOR_PROMPT + json.dumps(task)
        content = [dict(role="user", content=[dict(type="input_text", text=text)])]
        response = self.post(content, model="alias", instructions="Respond.")
        prompt = "Respond.\n\n" + text
        final = "  " + prompt + "\n"
        self.assertEqual(transport._text(response, "alias", strict_model_match=True), final)
        self.assertEqual(response["codex_thread_id"], "abc")
        self.assertEqual(response["response_id_sha256"], hashlib.sha256(response["id"].encode()).hexdigest())
        self.assertEqual(transport.api_trace._usage(response["usage"]),
                         dict(input_tokens=12, output_tokens=5, total_tokens=17, cached_tokens=7, reasoning_tokens=2))
        root = self.archive / ("call_000001_" + response["id"])
        self.assertEqual(root.stat().st_mode & 0o777, 0o700)
        self.assertEqual({p.name for p in root.iterdir()}, {"request.json", "codex_cmd.json", "codex_events.jsonl",
                                                            "codex_stderr.log", "final_output.txt", "response.json"})
        index = self.archive / "index.jsonl"
        for path in [index, *root.iterdir()]:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertFalse(self.token.encode() in path.read_bytes())
        req = json.loads((root / "request.json").read_bytes())
        self.assertEqual(req["input"], content)
        self.assertEqual(req["prompt_sha256"], hashlib.sha256(prompt.encode()).hexdigest())
        for item in (req, json.loads(index.read_bytes())):
            for k in ("task_id", "wave", "node_id", "round"):
                self.assertEqual(item[k], task[k])
            self.assertEqual((item["role"], item["effort"]), ("director", "high"))
        cmd = json.loads((root / "codex_cmd.json").read_bytes())
        self.assertEqual(cmd["codex_version"], "codex-cli test")
        self.assertEqual(cmd["exit_code"], 0)
        self.assertEqual(cmd["argv"][cmd["argv"].index("--effort") + 1], "high")
        self.assertEqual(cmd["argv"][cmd["argv"].index("--model") + 1], self.args.model)
        self.assertNotIn(prompt, cmd["argv"])
        self.assertEqual((root / "final_output.txt").read_bytes(), final.encode())
        self.assertEqual(json.loads((root / "response.json").read_bytes()), response)
        self.assertEqual((root / "codex_stderr.log").read_bytes(), b"warning\r\n\x00\xff")
        expected = (b'{"type":"thread.started","thread_id":"abc"}\r\n'
                    b'{"type":"item.completed","item":{"type":"agent_message","text":"interim"}}\n'
                    + json.dumps(dict(type="item.completed", item=dict(type="agent_message", text=final))).encode()
                    + b'\n{"type":"turn.completed","usage":{"input_tokens":12,"cached_input_tokens":7,'
                      b'"output_tokens":5,"reasoning_output_tokens":2}}\n')
        self.assertEqual((root / "codex_events.jsonl").read_bytes(), expected)

    def test_stream_keepalive_optimizer_and_large_input(self):
        with patch.object(bridge, "KEEPALIVE_S", 0.04):
            status, mime, raw = self.request(dict(input="slow", stream=True))
        self.assertEqual((status, mime), (200, "text/event-stream"))
        self.assertTrue(raw.startswith(b": keepalive\n\n"))
        self.assertEqual(json.loads(raw.split(b"data: ")[1])["type"], "response.completed")
        row = json.loads((self.archive / "index.jsonl").read_bytes())
        self.assertEqual((row["role"], row["effort"]), ("optimizer", "medium"))
        cmd = json.loads((self.archive / row["archive"] / "codex_cmd.json").read_bytes())
        self.assertEqual(cmd["argv"][cmd["argv"].index("--effort") + 1], "medium")
        text = "x" * 300000
        self.assertEqual(transport._text(self.post(text), self.args.model), "  " + text + "\n")

    def test_legacy_events(self):
        response = self.post("legacy")
        self.assertEqual(response["codex_thread_id"], "previous")
        self.assertEqual(transport._text(response, self.args.model), "legacy reply")

    def test_queued_stream_survives_disconnect(self):
        self.server.daemon_threads = False  # server_close waits for the abandoned request
        with self.server.slots, self.server.slots, patch.object(bridge, "KEEPALIVE_S", 0.03):
            with closing(HTTPConnection(*self.server.server_address, timeout=3)) as client:
                body = json.dumps(dict(stream=True, input='{"mode":"live_observe"}'))
                client.request("POST", "/v1/responses", body, {"Authorization": "Bearer " + self.token})
                with client.getresponse() as response:
                    self.assertEqual(response.readline(), b": keepalive\n")
                    self.assertFalse((self.root / "invoked").exists())
        self.server.shutdown()
        self.server.server_close()
        row = json.loads((self.archive / "index.jsonl").read_bytes())
        self.assertEqual((row["role"], row["status"]), ("director", "completed"))
        self.assertTrue((self.archive / row["archive"] / "response.json").is_file())

    def test_timeout_nonzero_and_empty_are_retryable(self):
        self.args.timeout_s = 0.5
        for i, prompt in enumerate(("failure", "empty", "timeout"), 1):
            response = self.post(prompt, stream=True)
            self.assertEqual(response["status"], "failed")
            self.assertEqual(response["error"]["code"], "server_error")
            self.assertTrue(transport.is_transient_outage_error(transport._terminal_failure({"response": response})))
            root = self.archive / f"call_{i:06d}_{response['id']}"
            self.assertEqual((root / "codex_events.jsonl").read_bytes(),
                             b'{"type":"thread.started","thread_id":"abc"}\r\n{"partial":')
            self.assertEqual((root / "codex_stderr.log").read_bytes(), b"warning\r\n\x00\xff")
            self.assertEqual((root / "final_output.txt").read_bytes(), b"")
            self.assertEqual(json.loads((root / "response.json").read_bytes()), response)
            cmd = json.loads((root / "codex_cmd.json").read_bytes())
            self.assertEqual(cmd["timed_out"], prompt == "timeout")
            self.assertEqual(cmd["exit_code"] == 0, prompt == "empty")
        self.assertEqual(json.loads(self.request()[2])["failed_calls"], 3)

    def test_max_concurrency(self):
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            responses = list(pool.map(self.post, ["slow"] * 5))
        self.assertEqual({r["status"] for r in responses}, {"completed"})
        active = maximum = 0
        for line in sorted((self.root / "intervals").read_text().splitlines()):
            active += int(line.split()[1])
            maximum = max(active, maximum)
        self.assertEqual((active, maximum), (0, 2))
        rows = [json.loads(line) for line in (self.archive / "index.jsonl").read_bytes().splitlines()]
        self.assertEqual(sorted(r["seq"] for r in rows), [1, 2, 3, 4, 5])
        self.assertEqual({r["response_id"] for r in rows}, {r["id"] for r in responses})
