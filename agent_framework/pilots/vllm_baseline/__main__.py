"""Prepare offline, then collect two native service windows or run the CPU demo."""

import argparse
import asyncio
import json
from pathlib import Path
import signal

from agent_framework.schemas import canonical_digest
from .archive import record_pair
from .freeze import example, load, prepare, require, snapshot, write
from .service import Demo, bind_service


async def run(args):
    plan, frozen = load(args.input), load(args.prepared)
    require(canonical_digest(prepare(plan)) == canonical_digest(frozen), "frozen workload")
    if plan["mode"] == "demo":
        require(all(x is None for x in (args.target, args.attestation, args.model_dir,
                                        args.task_id, args.source_proof)),
                "service options in demo")
        service = Demo()
    else:
        service = bind_service(frozen, args.target, args.attestation, args.model_dir,
                               task_id=args.task_id, source_proof=args.source_proof)
    cancel = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, cancel.set)
    try:
        index = await record_pair(plan, frozen, args.output, service, cancel)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
    print(json.dumps({"mode": index["mode"], "runs": [r["status"] for r in index["runs"]],
                      "pair": index["pair"], "manifest_sha256": index["manifest"]["sha256"]}))
    return 0 if index["pair"]["greedy_exact_match_rate"] == 1 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("snapshot").add_argument("--model-dir", type=Path, required=True)
    for name in ("example", "prepare", "run"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--output", type=Path, required=True, help="new file or new run directory")
        if name != "example":
            cmd.add_argument("--input", type=Path, required=True, help="private plan JSON")
        if name == "run":
            cmd.add_argument("--prepared", type=Path, required=True)
            cmd.add_argument("--target", help="explicit http://127.0.0.1:PORT for service mode")
            cmd.add_argument("--attestation", type=Path)
            cmd.add_argument("--model-dir", type=Path)
            cmd.add_argument("--task-id", help="site task owning the service")
            cmd.add_argument("--source-proof", type=Path, help="in-process vLLM and PyTorch receipt")
    args = parser.parse_args()
    try:
        if args.action == "example":
            write(args.output, example())
        elif args.action == "snapshot":
            print(json.dumps(snapshot(args.model_dir)))
        elif args.action == "prepare":
            frozen = prepare(load(args.input))
            write(args.output, frozen)
            print(frozen["workload_sha256"])
        else:
            return asyncio.run(run(args))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        # Don't echo source paths, unexpected fields, server responses or prompts.
        message = str(exc) if type(exc) is ValueError and str(exc).startswith("invalid ") else type(exc).__name__
        parser.error(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
