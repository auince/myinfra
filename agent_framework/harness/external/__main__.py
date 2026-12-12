"""Controller-side offline command. Never install in the optimizer tool registry."""

import argparse
import json
from pathlib import Path

from .evidence import decode, directory, private_root, read
from .review import ExternalReview, _guard


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--assignment-sha256", required=True)
    parser.add_argument("--previous", nargs=2, metavar=("PRIVATE", "SHA256"),
                        help="require owner-approved reacceptance against the prior archive")
    parser.add_argument("--result", help="read an existing result by request ID")
    args = parser.parse_args()
    previous = ExternalReview(*args.previous) if args.previous else None
    review = ExternalReview(args.private, args.assignment_sha256, previous=previous)
    if args.result is not None:
        result = review.result(args.result)
    else:
        result = _guard(lambda: review.submit(decode(read(
            directory(private_root(args.private) / "ws") / "FINAL.json"))))
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "offline_verified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
