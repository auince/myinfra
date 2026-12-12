"""Print a machine-readable preflight. Exit 2 means blocked."""

import argparse
import json

from . import PROFILES, preflight, unavailable


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES)
    try:
        report = preflight(profile=parser.parse_args().profile)
    except ValueError:
        report = unavailable("Unknown integration profile")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["ok"] else 2)
