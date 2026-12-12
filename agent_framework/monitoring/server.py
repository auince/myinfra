"""Read-only, loopback HTTP transport for monitoring and optional UI assets."""

import mimetypes
import os
import re
import sqlite3
import stat
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from . import query as read_model, schema, store, tree


PUBLIC_SUFFIXES = {
    ".html", ".css", ".js", ".mjs", ".png", ".jpg", ".jpeg", ".webp", ".avif",
    ".gif", ".ico", ".svg", ".woff", ".woff2", ".ttf", ".otf", ".webmanifest", ".wasm",
}
ASSET_SEGMENT = re.compile(r"[\w@+-][\w@.+-]{0,239}")
BAD_PERCENT = re.compile(r"%(?![a-fA-F0-9]{2})")
QUERY_INTEGER = re.compile(r"[0-9]{1,19}")
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def parameters(query, names):
    result = {}
    for name, value in parse_qsl(query, keep_blank_values=True, encoding="utf-8", errors="strict", max_num_fields=12):
        schema.require(name in names and name not in result, "invalid_parameters")
        result[name] = value
    return result


def query_integer(args, name, default, minimum, maximum):
    value = args.get(name)
    if value is None:
        return default
    schema.require(QUERY_INTEGER.fullmatch(value), "invalid_parameters")
    integer = int(value)
    schema.require(minimum <= integer <= maximum, "invalid_parameters")
    return integer


def response_body(db, meta, route, query, now, as_of):
    if route in (["runs"], ["tasks"]):
        is_tasks = route == ["tasks"]
        extra = "has_tree" if is_tasks else "group_by"
        args = parameters(query, {"q", "type", "status", "freshness", "sort", "cursor", "limit",
                                  "task_id", extra})
        filters = {}
        for field, allowed in (("type", schema.TYPES), ("status", schema.STATUSES),
                               ("freshness", schema.FRESHNESS)):
            if args.get(field):
                filters[field] = schema.choice(args[field], allowed)
        if args.get("q"):
            schema.require(len(args["q"]) <= 160 and args["q"].isprintable(), "invalid_parameters")
            filters["q"] = args["q"].casefold()
        sort = schema.choice(args.get("sort") or "-updated_at", {"-updated_at", "updated_at"})
        limit = query_integer(args, "limit", 50, 1, 200)
        cursor = args.get("cursor")
        schema.require(cursor is None or len(cursor) <= 4096, "invalid_cursor")
        task = schema.optional(args.get("task_id"), schema.task_handle)
        if is_tasks:
            has_tree = schema.optional(args.get("has_tree"),
                                       lambda value: schema.choice(value, {"true", "false"}) == "true")
            return read_model.list_tasks(db, meta, filters, sort, limit, cursor, now, as_of, task, has_tree)
        group = schema.optional(args.get("group_by"), lambda value: schema.choice(value, {"task"}))
        return read_model.list_runs(db, meta["cursor_key"], filters, sort, limit, cursor, now, as_of, task, group)
    if len(route) == 2 and route[0] == "runs":
        args = parameters(query, {"attempt_id"})
        return read_model.detail(
            db, schema.identifier(route[1]), schema.optional(args.get("attempt_id"), schema.identifier), as_of
        )
    if len(route) == 5 and route[0] == "runs" and route[2] == "attempts" and route[4] == "events":
        args = parameters(query, {"after_seq", "limit"})
        after = query_integer(args, "after_seq", 0, 0, schema.MAX_INTEGER)
        limit = query_integer(args, "limit", 200, 1, 1000)
        return read_model.event_page(db, schema.identifier(route[1]), schema.identifier(route[3]), after, limit)
    if len(route) == 3 and route[0] == "tasks" and route[2] == "optimization-tree":
        parameters(query, set())
        return tree.public_tree(db, schema.task_handle(route[1]))
    raise schema.MonitorError("route_not_found", 404)


def public_asset(root, path):
    if root is None:
        raise schema.MonitorError("route_not_found", 404)
    parts = ["index.html"] if path == "/" else path.split("/")[1:]
    if (not parts or not all(ASSET_SEGMENT.fullmatch(part) for part in parts)
            or Path(parts[-1]).suffix.lower() not in PUBLIC_SUFFIXES):
        raise schema.MonitorError("route_not_found", 404)
    parent = os.dup(root)
    descriptor = None
    try:
        for part in parts[:-1]:
            child = os.open(part, DIR_FLAGS, dir_fd=parent)
            os.close(parent)
            parent = child
        descriptor = os.open(parts[-1], FILE_FLAGS, dir_fd=parent)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise schema.MonitorError("route_not_found", 404)
        asset = os.fdopen(descriptor, "rb")
        descriptor = None
        suffix = Path(parts[-1]).suffix.lower()
        content_type = {".js": "text/javascript", ".mjs": "text/javascript"}.get(
            suffix, mimetypes.guess_type(parts[-1])[0] or "application/octet-stream"
        )
        return asset, info.st_size, content_type
    except OSError:
        raise schema.MonitorError("route_not_found", 404) from None
    finally:
        os.close(parent)
        if descriptor is not None:
            os.close(descriptor)


class MonitoringHTTPServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, path, port=8765, static_dir=None, as_of=None, clock=schema.utc_now):
        self.db_path = Path(path).resolve()
        self.as_of = None if as_of is None else schema.timestamp(as_of)
        self.clock = clock
        with store.database(self.db_path) as (_, meta):
            self.data_kind = meta["data_kind"]
        schema.require(self.as_of is None or self.data_kind == "simulated", "as_of_requires_simulated")
        self.asset_root = None
        super().__init__(("127.0.0.1", port), Handler)
        if static_dir is not None:
            try:
                self.asset_root = os.open(Path(static_dir), DIR_FLAGS)
            except OSError:
                # An unbuilt or unavailable UI leaves all API endpoints usable.
                pass

    def server_close(self):
        super().server_close()
        if self.asset_root is not None:
            os.close(self.asset_root)
            self.asset_root = None

    def handle_error(self, request, client_address):
        # Default logging includes tracebacks and request details.
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = "myInfra-monitor"
    sys_version = ""

    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, _format, *_args):
        pass

    def headers_for(self, status, content_type, size):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if status == 405:
            self.send_header("Allow", "GET")
        self.end_headers()

    def json_response(self, status, payload):
        body = schema.dumps(payload).encode("utf-8")
        self.headers_for(status, "application/json; charset=utf-8", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def error_response(self, status, code, **details):
        self.json_response(status, {
            "schema_version": "v0", "data_kind": self.server.data_kind, "acceptance_eligible": False,
            "error": {"code": code}, **details,
        })

    def send_error(self, code, message=None, explain=None):
        # Also covers unsupported verbs and HTTP parser errors without echoing the request.
        if code == 501:
            self.error_response(405, "method_not_allowed")
        else:
            self.error_response(code, "invalid_request")

    def do_GET(self):
        try:
            port = self.server.server_port
            hosts = {"localhost", "127.0.0.1", f"localhost:{port}", f"127.0.0.1:{port}"}
            supplied = self.headers.get_all("Host", [])
            schema.require(not supplied or len(supplied) == 1 and supplied[0].lower() in hosts,
                           "invalid_host")
            schema.require(self.path.startswith("/") and not BAD_PERCENT.search(self.path), "invalid_parameters")
            target = urlsplit(self.path)
            schema.require(not target.netloc and not target.fragment and not target.scheme, "invalid_parameters")
            raw_parts = target.path.split("/")[1:]
            parts = [unquote(part, errors="strict") for part in raw_parts]
            schema.require(all("/" not in part and "\\" not in part and
                               (not part or part.isprintable()) for part in parts), "invalid_parameters")
            if parts[0] == "api":
                if parts[:2] != ["api", "v1"]:
                    raise schema.MonitorError("route_not_found", 404)
                now = self.server.clock()
                with store.database(self.server.db_path) as (db, meta):
                    schema.require(meta["data_kind"] == self.server.data_kind, "data_kind_mismatch")
                    body = response_body(db, meta, parts[2:], target.query, now, self.server.as_of or now)
                body.update(schema_version="v0", data_kind=self.server.data_kind, acceptance_eligible=False)
                self.json_response(200, body)
            else:
                asset, size, content_type = public_asset(self.server.asset_root, "/" + "/".join(parts))
                with asset as handle:
                    self.headers_for(200, content_type, size)
                    while True:
                        chunk = handle.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
        except schema.MonitorError as error:
            self.error_response(error.status, error.code, **error.details)
        except (ValueError, UnicodeError):
            self.error_response(400, "invalid_parameters")
        except sqlite3.Error:
            self.error_response(503, "store_unavailable")
