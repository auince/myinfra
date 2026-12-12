"""Run with python3.11 -B -m agent_framework.pilots.grpo_baseline."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

from agent_framework.schemas import canonical_digest

from .archive import record, replay, staging
from .config import ARMS, SITE, TRAIN, parse_json, preflight, runtime_checks
from .source import encode


def demo(root):
    from .example import example_rows, fixture
    root = root.absolute()
    config = fixture(root)
    registry = staging(root / "staging", create=True)
    runs = {}
    for arm in ARMS:
        plan = preflight(config, arm)
        raw = b"".join(encode(row) + b"\n" for row in example_rows(plan))
        (root / f"{arm}.jsonl").write_bytes(raw)
        result = record(registry, config, arm, raw)
        key = result["run_id"]
        checked, _ = replay(staging(root / "staging"), key)
        runs[arm] = {k: checked[k] for k in ("run_id", "workload_ref", "training", "judge")}
    return {"data_kind": "simulated", "runs": runs}


def execute(args):
    if args.command == "demo":
        return demo(args.directory)
    if args.command == "r7":
        from .events import simulated_r7
        return simulated_r7()
    if args.command == "preflight":
        if not args.config:
            train = args.train_file or Path(SITE["readonly_paths"][0]) / TRAIN
            reasons = runtime_checks(args.arm, train) + ["provide --config to freeze inputs"]
            raise ValueError("\n".join(reasons))
        plan = preflight(parse_json(args.config.read_bytes()), args.arm)
        return {"status": "prepared", "binding_sha256": canonical_digest(plan), "plan": plan}
    registry = staging(args.directory, create=args.command == "record")
    if args.command == "record":
        config = parse_json(args.config.read_bytes())
        key = record(registry, config, args.arm, args.log.read_bytes())["run_id"]
    else:
        key = args.key
    result, trace = replay(registry, key)
    if args.events:
        from .events import project
        with args.events.open("xb") as stream:
            stream.write(encode(project(result, trace)) + b"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("preflight", help="inspect local blockers or freeze specified inputs")
    check.add_argument("arm", choices=ARMS)
    inputs = check.add_mutually_exclusive_group()
    inputs.add_argument("--config", type=Path)
    inputs.add_argument("--train-file", type=Path)
    commands.add_parser("demo").add_argument("directory", type=Path)
    commands.add_parser("r7")
    for command in ("record", "replay"):
        sub = commands.add_parser(command)
        sub.add_argument("directory", type=Path)
        if command == "record":
            sub.add_argument("arm", choices=ARMS)
            sub.add_argument("config", type=Path)
            sub.add_argument("log", type=Path)
        else:
            sub.add_argument("key")
        sub.add_argument("--events", type=Path, help="optional new v0 output file")
    args = parser.parse_args()
    try:
        print(json.dumps(execute(args), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
        print(json.dumps({"status": "blocked", "reasons": str(error).splitlines()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
