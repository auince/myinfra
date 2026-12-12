"""Print a machine-readable preflight. Exit 2 means blocked."""

import json

from . import preflight


if __name__ == "__main__":
    report = preflight()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["ok"] else 2)
