"""Reproduce the native startup boundary only. Never continue into a model turn."""

import argparse
import json
import os
from pathlib import Path
import signal
from socketserver import StreamRequestHandler, TCPServer
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from integration.native_codex import diagnosis, isolation, launch


class Stop(StreamRequestHandler):
    """Count the first request line and reject it. Never parse or persist headers or bodies."""

    def handle(self):
        self.server.connections += 1
        self.connection.settimeout(2)
        line = self.rfile.readline(256)
        if line.startswith(b"POST /v1/responses HTTP/"):
            self.server.requests += 1
        self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")


class Listener(TCPServer):
    connections = requests = 0

    def handle_error(self, request, client_address):
        # A socket timeout or disconnect must not expose request data or paths.
        self.interrupted = True


def command(prefix):
    return [*prefix, "exec", "--sandbox", "read-only", "--strict-config", "--ignore-rules",
            "--skip-git-repo-check", "--json", "Inspect the offline method catalog."]


def classify(code, stderr):
    if code == 1 and b"Failed to synchronize managed preferences" in stderr:
        return "managed_preferences"
    return "different_stop"


def counters(scope, server):
    path = scope / "state/observer"
    events = path.read_text().splitlines() if path.exists() else []
    return dict(connections=server.connections, responses_requests=server.requests,
                service_children=events.count("child"), stdio_starts=events.count("stdio"),
                tool_calls=events.count("tool"))


def invoke(argv, scope, report, *, diagnose=False):
    start = time.time()
    with subprocess.Popen(argv, env=isolation.environment(scope), cwd=scope / "work",
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          start_new_session=True) as proc:
        try:
            _, error = proc.communicate(timeout=30)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            report["cli_exit"] = proc.returncode
    report["stop"] = classify(proc.returncode, error)
    if diagnose and report["stop"] == "managed_preferences":
        report["in_process_init"] = b"failed to initialize in-process app-server client" in error
        report["kernel_denials"] = diagnosis.denials(proc.pid, start, time.time(), scope)


def reproduce(cli, wheels, root, report, *, diagnose=False):
    report["stop"] = "source"
    isolation.source(cli)
    for name in ("tmp", "home", "codex"):
        (root / name).mkdir(mode=0o700)
    report["stop"] = "export"
    tree = isolation.export(root)
    report["manifest"] = isolation.MANIFEST
    report["stop"] = "dependencies"
    py = isolation.runtime(root, wheels)
    report["wheel_lock"] = isolation.LOCK
    scope = root / "client"
    launch.prepare(scope, tree)
    report["stop"] = "sandbox_or_version"
    with Listener(("127.0.0.1", 0), Stop) as server:
        prefix = isolation.preflight(cli, py, scope, server.socket)
        report.update(sandbox=True, version=isolation.VERSION, binary_sha256=isolation.BINARY)
        port = server.server_address[1]
        if diagnose:
            argv = diagnosis.explicit_command(prefix, scope, py, port)
        else:
            launch.configure(scope, py, port)
            argv = command(prefix)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        report["stop"] = "exec"
        try:
            invoke(argv, scope, report, diagnose=diagnose)
        finally:
            server.shutdown()
            worker.join()
            report.update(counters(scope, server))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true", required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true",
                        help="Use explicit controller flags and count this launch's kernel denials")
    args = parser.parse_args()
    mode = "native_diagnosis" if args.diagnose else "native_startup"
    report = dict(mode=mode, formal=False, real_model=False, status="unverified",
                  stop="interpreter")
    try:
        isolation.require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
                          "use -IBS")
        with TemporaryDirectory(dir="/tmp") as tmp:
            reproduce(args.cli, args.wheels, Path(tmp).resolve(), report, diagnose=args.diagnose)
    except Exception as error:
        report["failure"] = type(error).__name__
    print(json.dumps(report, sort_keys=True))
    # Neither a reproducible block nor advancing to the rejecting listener proves acceptance.
    return 2


if __name__ == "__main__":
    sys.exit(main())
