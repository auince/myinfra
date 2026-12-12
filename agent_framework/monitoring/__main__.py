"""Run the offline monitor importer or the loopback read-only HTTP server."""

import argparse
import sqlite3
import sys

from . import importer, schema
from .server import MonitoringHTTPServer


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -m agent_framework.monitoring")
    subcommands = parser.add_subparsers(dest="command", required=True)
    records = subcommands.add_parser("import-events", help="import a sanitized append-only JSONL stream")
    records.add_argument("--db", required=True)
    records.add_argument("--input", required=True)
    records.add_argument("--data-kind", choices=("simulated", "live"), required=True)
    records.add_argument("--stream", required=True, help="stable identifier for this file generation")
    records.add_argument("--task-source", help="stable source namespace across file generations")
    replay = subcommands.add_parser("import-replay", help="import a sanitized v0 replay JSON package")
    replay.add_argument("--db", required=True)
    replay.add_argument("--input", required=True)
    replay.add_argument("--task-source", help="stable source namespace for this replay")
    serve = subcommands.add_parser("serve", help="start the read-only server at 127.0.0.1")
    serve.add_argument("--db", required=True)
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--static-dir", help="optional public UI build directory")
    serve.add_argument("--as-of", help="UTC clock override for simulated telemetry only")
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            schema.integer(args.port, 0, 65535)
            with MonitoringHTTPServer(args.db, args.port, args.static_dir, args.as_of) as server:
                print(f"Monitoring: http://127.0.0.1:{server.server_port}", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        elif args.command == "import-events":
            result = importer.import_jsonl(args.db, args.input, args.data_kind, args.stream, args.task_source)
            print(schema.dumps(dict(result, data_kind=args.data_kind, acceptance_eligible=False)))
        elif args.command == "import-replay":
            result = importer.import_bundle(args.db, args.input, args.task_source)
            print(schema.dumps(dict(result, data_kind="replay", acceptance_eligible=False)))
    except schema.MonitorError as error:
        print(schema.dumps({"error": {"code": error.code}}), file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error):
        print(schema.dumps({"error": {"code": "local_io_error"}}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
