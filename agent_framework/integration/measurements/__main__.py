"""Run both CPU pilots through shared timing and an isolated B0 registry."""

import argparse
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new, exclusive directory for evidence")
    args = parser.parse_args()
    try:
        from .offline import demo
        summary = demo(args.output)
    except (ImportError, OSError, ValueError, KeyError, sqlite3.Error) as error:
        print(json.dumps({"status": "blocked", "error": type(error).__name__,
                          "reason": str(error)}))
        return 2
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
