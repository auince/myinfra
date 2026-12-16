"""Run a local, read-only view of experiment artifacts with a task-local mailbox."""

import argparse
import json
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import director_chat as chat
from . import studio_data as data
from .studio_fleet import AmbiguousTask, FleetManager

STATIC = Path(__file__).resolve().parents[1] / "web/studio"
TYPES = {"html": "text/html", "css": "text/css", "mjs": "text/javascript"}
ASSETS = {"index.html", "styles.css", "app.mjs", "dashboard.mjs", "charts.mjs",
          "tasks.mjs", "agent_panel.mjs", "tree.mjs", "api.mjs", "nodes.mjs"}
API = "/api/v1/"


def director_reply(config, detail, message):
    task = detail["task"]
    recent = [t for t in detail["conversations"] if t["role"] == "verdict"][-3:]
    verdicts = "，".join(f"{v['node_id']} {v['status']}" for v in recent) or "暂无评测"
    speed = task["best_speedup"]
    best = f"{speed:.4f}×" if speed else "暂无测速"
    state = (f"{task['id']} 当前层级 {task['active_layer'] or '未报告'}，最优节点 "
             f"{task['best_node']}（{best}）。近期评测为 {verdicts}。")
    receipt = "建议已入队，将在下一次规划或优化时读取。" if message["kind"] == "guidance" else ""
    if config:
        try:
            # Only a configured provider needs the pilot runtime (including tomllib).
            from .pilots.qwen3_loop import transport

            prompt = ("你是本任务的总控。根据以下运行状态简短回答，不能执行操作或声称建议已生效。\n"
                      + state + receipt + "\n" + message["text"])
            with tempfile.TemporaryDirectory() as work:
                answer = chat.clean_text(transport.complete(config, prompt, Path(work)))
            if answer:
                return receipt + answer
        except Exception:
            # Transport errors may contain provider details. Fall back without logging.
            pass
    return receipt + state


class Studio(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, runs_dirs, config_dir=None, *, poll_interval=1.5, fleet_config=None, demo=False):
        self.roots = [Path(root).resolve() for root in runs_dirs]
        self.config = Path(config_dir) if config_dir else None
        self.interval = poll_interval
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.checked = 0
        self.version = 0
        self.signature = None
        self.fleet = FleetManager(self.roots, fleet_config, demo=demo)
        try:
            super().__init__(address, Handler)
        except Exception:
            self.fleet.close()
            raise

    def revision(self):
        with self.lock:
            if time.monotonic() >= self.checked:
                signature = self.fleet.signature()
                if signature != self.signature:
                    self.version += 1
                    self.signature = signature
                self.checked = time.monotonic() + self.interval
            return self.version

    def server_close(self):
        self.stop.set()
        self.fleet.close()
        super().server_close()

    def handle_error(self, request, client_address):
        # No request targets, traceback paths, or provider errors in access logs.
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        super().end_headers()

    def send_body(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def respond(self, value, status=200):
        body = json.dumps(chat.public_data(value), ensure_ascii=False, allow_nan=False).encode()
        self.send_body(body, "application/json", status)

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        version = None
        heartbeat = 0
        while not self.server.stop.is_set():
            new = self.server.revision()
            if new != version:
                version = new
                self.wfile.write(f'event: update\ndata: {{"version":{version}}}\n\n'.encode())
            elif time.monotonic() - heartbeat >= 12:
                self.wfile.write(b": heartbeat\n\n")
            else:
                self.server.stop.wait(self.server.interval)
                continue
            self.wfile.flush()
            heartbeat = time.monotonic()
            self.server.stop.wait(self.server.interval)

    def body(self):
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            raise ValueError
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 16384:
            raise ValueError
        body = json.loads(self.rfile.read(size))
        if not isinstance(body, dict):
            raise ValueError
        return body

    def route(self, post):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if url.netloc or url.scheme or "\\" in path or ".." in path.split("/") or "\0" in path:
            raise ValueError
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self.respond({"error": "forbidden"}, 403)
        if not post and not path.startswith(API):
            name = "index.html" if path == "/" else path.removeprefix("/web/studio/").removeprefix("/")
            asset = STATIC / name
            if name in ASSETS and data.regular(asset) and asset.resolve().is_relative_to(STATIC):
                return self.send_body(asset.read_bytes(), TYPES[asset.suffix[1:]])
            return self.respond({"error": "not found"}, 404)
        if not post and path == API + "stream":
            return self.stream()
        fleet = self.server.fleet
        if path == API + "nodes" and self.command != "DELETE":
            return self.respond(fleet.add_node(self.body()) if post else fleet.list_nodes())
        if path == API + "nodes/probe" and self.command == "POST":
            return self.respond(fleet.probe_node(self.body()))
        match = re.fullmatch(API + r"nodes/([a-zA-Z0-9_-]+)(?:/(test|sync|toggle|delete))?", path)
        if match and post:
            name, action = match.groups()
            if (self.command == "DELETE" and not action) or (self.command == "POST" and action == "delete"):
                return self.respond(fleet.remove_node(name))
            if self.command == "POST":
                if action == "toggle":
                    body = self.body() if self.headers.get("Content-Length", "0") != "0" else {}
                    return self.respond(fleet.toggle_node(name, body.get("enabled")))
                if action in ("test", "sync"):
                    return self.respond((fleet.probe_node if action == "test" else fleet.sync_node)(name))
        if self.command == "DELETE":
            raise KeyError
        query = parse_qs(url.query, keep_blank_values=True)
        if any(len(query.get(k, [])) > 1 for k in ("session", "node")):
            raise ValueError
        scope = (query.get("node", [""])[0], query.get("session", [""])[0])
        if not post and path == API + "overview":
            return self.respond(fleet.aggregate_overview(*scope))
        if not post and path == API + "tasks":
            return self.respond(fleet.aggregate_tasks(*scope))
        match = re.fullmatch(API + r"tasks/([^/]+)(/chat)?", path)
        if match and bool(match[2]) == post:
            if post:
                return self.respond(fleet.post_task_chat(match[1], self.body(), self.server.config, *scope))
            return self.respond(fleet.get_task_detail(match[1], *scope))
        self.respond({"error": "not found"}, 404)

    def do_GET(self):
        post = self.command != "GET"
        if post:
            self.close_connection = True
        try:
            self.route(post)
        except KeyError:
            self.respond({"error": "not found"}, 404)
        except AmbiguousTask:
            self.respond({"error": "ambiguous task, specify session"}, 409)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except (ValueError, TypeError, RecursionError, OverflowError):
            self.respond({"error": "invalid request"}, 400)
        except (OSError, RuntimeError):
            self.respond({"error": "unavailable"}, 503)

    do_POST = do_GET
    do_DELETE = do_GET


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, action="append", default=[])
    parser.add_argument("--fleet-config", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)
    if not args.runs_dir and not args.demo and not args.fleet_config:
        parser.error("provide --runs-dir, --fleet-config or --demo")
    with Studio((args.host, args.port), args.runs_dir, args.config_dir,
                fleet_config=args.fleet_config, demo=args.demo) as server:
        print(f"MyInfra Studio http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
