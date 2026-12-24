"""Loopback Responses endpoint backed by read-only, noninteractive Codex turns."""

import argparse
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime, timezone
from functools import cached_property
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from uuid import uuid4


CODEX_BIN = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
KEEPALIVE_S = 10
DIRECTOR = re.compile(
    r'"mode"\s*:\s*"(?:wave_plan|live_observe)"|UNIFIED_DIRECTOR_PROMPT|You are the Director|你是 MyInfra 总控。'
)
CREDENTIAL = re.compile(
    r'-----BEGIN [^-]*PRIVATE KEY-----'
    r'|\b(?:sk-[A-Za-z0-9_-]{20,}|sh_[A-Za-z0-9_-]{16,}|github_pat_[A-Za-z0-9_]{20,}'
    r'|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})'
    r"""|\b(?i:bearer)\s+(?![{\["'<])[A-Za-z0-9._+/=-]{20,}"""
)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _private(path, append=False):
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_APPEND if append else os.O_EXCL)
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "ab" if append else "wb")


def _save(path, data, *, append=False):
    with _private(path, append) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def _input_text(value):
    if isinstance(value, str):
        return value, value
    if not isinstance(value, list):
        raise ValueError
    texts, users = [], []
    for item in value:
        content = item["content"]
        if isinstance(content, list):
            if any(part["type"] != "input_text" for part in content):
                raise ValueError
            content = "\n\n".join(part["text"] for part in content)
        texts.append(content)
        if item.get("role") == "user":
            users.append(content)
    return "\n\n".join(texts), "\n\n".join(users)


def _context(prompt):
    # The role instructions include example objects before the actual task JSON.
    keys = ("task_id", "wave", "node_id", "round")
    fields = dict.fromkeys(keys)
    decoder = json.JSONDecoder()
    pos = 0
    while (start := prompt.find("{", pos)) >= 0:
        try:
            obj, pos = decoder.raw_decode(prompt, start)
        except (ValueError, RecursionError):
            pos = start + 1
            continue
        if any(k in obj for k in keys):
            fields = {k: obj.get(k) for k in keys if isinstance(obj.get(k), (str, int, type(None)))}
    return fields


def _usage(raw):
    def count(*values):
        return next((n for n in values if type(n) is int and n >= 0), 0)

    def detail(key, field):
        value = raw.get(key)
        return value.get(field) if isinstance(value, dict) else None

    inputs, outputs = count(raw.get("input_tokens")), count(raw.get("output_tokens"))
    cached = count(raw.get("cached_input_tokens"), raw.get("cached_tokens"),
                   detail("input_tokens_details", "cached_tokens"))
    reasoning = count(raw.get("reasoning_output_tokens"), raw.get("reasoning_tokens"),
                      detail("output_tokens_details", "reasoning_tokens"))
    return dict(input_tokens=inputs, output_tokens=outputs,
                total_tokens=count(raw.get("total_tokens"), inputs + outputs),
                cached_tokens=cached, reasoning_tokens=reasoning,
                input_tokens_details=dict(cached_tokens=cached),
                output_tokens_details=dict(reasoning_tokens=reasoning))


def _read_events(path):
    thread_id, text, usage = None, "", {}
    with path.open("rb") as events:
        for line in events:
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue  # A killed turn may end mid-event. Keep the raw file intact.
            if not isinstance(event, dict):
                continue
            if isinstance(event.get("msg"), dict):
                event = event["msg"]
            identifier = event.get("thread_id") or event.get("session_id")
            if isinstance(identifier, str):
                thread_id = identifier
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            if event.get("type") == "item.completed":
                event = event.get("item")
            elif event.get("type") == "event_msg":
                event = event.get("payload")
            if not isinstance(event, dict) or event.get("role", "assistant") != "assistant":
                continue
            if event.get("type") in ("agent_message", "message", "assistant_message"):
                message = event.get("text", event.get("message", event.get("content")))
                if isinstance(message, list):
                    message = "".join(part["text"] for part in message
                                      if isinstance(part, dict) and isinstance(part.get("text"), str))
                if isinstance(message, str):
                    text = message
    return thread_id, text, _usage(usage)


def _response(response_id, model, text, thread_id=None, usage=None, *, failed=False):
    response = dict(id=response_id, object="response", model=model, codex_thread_id=thread_id,
                    response_id_sha256=_sha(response_id), usage=usage or _usage({}),
                    status="failed" if failed else "completed", output=[], error=None)
    if failed:
        response["error"] = dict(code="server_error", message="Codex turn failed")
    else:
        response["output"].append(dict(type="message", role="assistant", status="completed",
                                       content=[dict(type="output_text", text=text)]))
    return response


class Bridge(ThreadingHTTPServer):
    def __init__(self, args, token):
        if args.host != "127.0.0.1":
            raise ValueError("Only 127.0.0.1 is allowed")
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("Invalid token file")
        if args.max_concurrency < 1 or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
            raise ValueError("Expected positive concurrency and timeout")
        self.args, self.token = args, token
        self.root = args.archive_dir
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(args.max_concurrency)
        self.inflight = self.total_calls = self.failed_calls = 0
        previous = (re.match(r"call_(\d+)_", p.name) for p in self.root.glob("call_*"))
        self.seq = max((int(m[1]) for m in previous if m), default=0)
        # Never forward the controller's provider credentials to Codex.
        self.env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "LANG", "CODEX_HOME")
                    if k in os.environ}
        super().__init__((args.host, args.port), Handler)

    def probe(self, response_id, model):
        binary = self.args.codex_bin
        ok = os.path.isfile(binary) and os.access(binary, os.X_OK)
        row = dict(received_at_utc=_utc(), model=model, ok=ok, response_id=response_id)
        with self.lock:
            _save(self.root / "probes.jsonl", _json(row) + b"\n", append=True)
        return _response(response_id, model, "OK", failed=not ok)

    @cached_property
    def version(self):
        # Probes must not launch any process, including a version check.
        with suppress(OSError, subprocess.SubprocessError):
            return subprocess.check_output(
                [self.args.codex_bin, "--version"], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                cwd=self.args.codex_cd, env=self.env, timeout=5).decode(errors="replace").strip()

    def execute(self, root, prompt, effort):
        args = self.args
        argv = [args.codex_bin, "-a", "never", "exec", "-C", args.codex_cd, "-s", "read-only",
                "--ignore-user-config", "--ephemeral", "--model", args.model, "--effort", effort,
                "--reasoning-summary", "detailed", "--json", "-"]
        version = self.version
        start = time.monotonic()
        cmd = dict(argv=argv, cwd=args.codex_cd, codex_version=version, started_at_utc=_utc(),
                   exit_code=None, timed_out=False)
        events = root / "codex_events.jsonl"
        with _private(events) as stdout, _private(root / "codex_stderr.log") as stderr:
            try:
                # The child writes directly to private files, even if the client disconnects.
                with subprocess.Popen(argv, cwd=args.codex_cd, env=self.env, start_new_session=True,
                                      stdin=subprocess.PIPE, stdout=stdout, stderr=stderr) as process:
                    try:
                        process.communicate(prompt.encode(), timeout=args.timeout_s)
                    except subprocess.TimeoutExpired:
                        cmd["timed_out"] = True
                        with suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    cmd["exit_code"] = process.returncode
            except OSError:
                pass  # A launch failure has no exit code. Don't expose exception details.
            os.fsync(stdout.fileno())
            os.fsync(stderr.fileno())
        cmd.update(finished_at_utc=_utc(), elapsed_s=time.monotonic() - start)
        _save(root / "codex_cmd.json", _json(cmd))
        thread_id, text, usage = _read_events(events)
        _save(root / "final_output.txt", text.encode())
        return cmd, thread_id, text, usage

    def turn(self, request, prompt):
        with self.lock:
            self.seq += 1
            self.total_calls += 1
            seq = self.seq
        response_id = request["response_id"]
        root = self.root / f"call_{seq:06d}_{response_id}"
        root.mkdir(mode=0o700)
        role = "director" if DIRECTOR.search(prompt) else "optimizer"
        effort = self.args.director_effort if role == "director" else self.args.optimizer_effort
        meta = dict(seq=seq, role=role, effort=effort, prompt_sha256=_sha(prompt), **_context(prompt))
        _save(root / "request.json", _json(dict(**request, **meta)))
        with self.slots:
            with self.lock:
                self.inflight += 1
            try:
                cmd, thread_id, text, usage = self.execute(root, prompt, effort)
            finally:
                with self.lock:
                    self.inflight -= 1
        failed = cmd["timed_out"] or cmd["exit_code"] != 0 or not text.strip()
        response = _response(response_id, request["model"], text, thread_id, usage, failed=failed)
        _save(root / "response.json", _json(response))
        row = dict(**meta, response_id=response_id, model=request["model"], status=response["status"],
                   received_at_utc=request["received_at_utc"], finished_at_utc=cmd["finished_at_utc"],
                   response_id_sha256=response["response_id_sha256"],
                   codex_thread_id=thread_id, usage=usage, elapsed_s=cmd["elapsed_s"],
                   exit_code=cmd["exit_code"], timed_out=cmd["timed_out"], archive=root.name)
        with self.lock:
            self.failed_calls += int(failed)
            _save(self.root / "index.jsonl", _json(row) + b"\n", append=True)
        return response


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # No request lines, headers or provider messages in server logs.

    def send_json(self, status, data):
        payload = _json(data)
        with suppress(OSError):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/health":
            return self.send_json(404, {"error": {"code": "not_found"}})
        s = self.server
        with s.lock:
            data = dict(status="ok", model=s.args.model, max_concurrency=s.args.max_concurrency,
                        inflight=s.inflight, total_calls=s.total_calls, failed_calls=s.failed_calls,
                        archive_dir=str(s.root))
        self.send_json(200, data)

    @contextmanager
    def keepalive(self):
        done = threading.Event()

        def pump():
            with suppress(OSError):
                while not done.wait(KEEPALIVE_S):
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()

        with suppress(OSError):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def do_POST(self):
        s = self.server
        if self.path != "/v1/responses":
            return self.send_json(404, {"error": {"code": "not_found"}})
        auth = self.headers.get("Authorization", "")
        if not hmac.compare_digest(auth.encode(), ("Bearer " + s.token).encode()):
            return self.send_json(401, {"error": {"code": "unauthorized"}})
        try:
            size = int(self.headers["Content-Length"])
            if size <= 0:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            text, user_text = _input_text(body["input"])
            instructions = body.get("instructions") or ""
            model = body.get("model") or s.args.model
            stream = body.get("stream", False)
            limit = body.get("max_output_tokens")
            if (not isinstance(stream, bool) or not isinstance(model, str)
                    or (limit is not None and type(limit) is not int)):
                raise ValueError
            prompt = instructions + "\n\n" + text if instructions else text
            # Refuse credentials before creating a verbatim archive or starting a turn.
            if (_json(s.token)[1:-1] in _json([model, instructions, body["input"]])
                    or CREDENTIAL.search(prompt) or CREDENTIAL.search(model)):
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
            return self.send_json(400, {"error": {"code": "invalid_request_error"}})

        response_id = "resp_" + uuid4().hex
        with self.keepalive() if stream else nullcontext():
            try:
                if limit == 1 and user_text.strip() == "ping":
                    response = s.probe(response_id, model)
                else:
                    request = dict(response_id=response_id, model=model, stream=stream, max_output_tokens=limit,
                                   instructions=instructions, input=body["input"], received_at_utc=_utc())
                    response = s.turn(request, prompt)
            except OSError:
                response = _response(response_id, model, "", failed=True)
        if not stream:
            return self.send_json(200, response)
        event = dict(type="response." + response["status"], response=response)
        with suppress(OSError):
            self.wfile.write(b"data: " + _json(event) + b"\n\n")
            self.wfile.flush()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", type=int, default=18789)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--codex-bin", default=CODEX_BIN)
    parser.add_argument("--codex-cd", default="/Users/auince/Documents/ChatGPT/antigravity-use")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--director-effort", default="high")
    parser.add_argument("--optimizer-effort", default="medium")
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=600)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    with Bridge(args, args.token_file.read_text().strip()) as server:
        server.serve_forever()
