"""Command-line transport for the importable numerical evidence functions."""

import argparse

from . import calibrate, compare, loo, record, selftest, tost, traj_compare, traj_freeze, traj_loo
from .validation import array, canonical, mapping, read, write


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(message)


def _arguments(argv):
    parser = Parser(description="Numerical evidence only. No release decision.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name):
        sub = commands.add_parser(name)
        sub.add_argument("--out", help="also save the JSON result")
        return sub

    capture = command("record")
    capture.add_argument("--input", required=True)
    capture.add_argument("--sketch-dim", type=int)
    capture.add_argument("--dtype-trace", help="expected dtype trace JSON file")
    capture.add_argument("--math-mode", help="expected math mode from the capture plan")

    for name in ("calibrate", "loo"):
        sub = command(name)
        sub.add_argument("--reference", required=True)
        sub.add_argument("--repeat", required=True)
        sub.add_argument("--plan", required=True)
        sub.add_argument("--variant", action="append", required=True)
        sub.add_argument("--control", action="append", required=True)

    check = command("compare")
    check.add_argument("--calibration", required=True)
    check.add_argument("--candidate", required=True)
    check.add_argument("--stand-in")
    check.add_argument("--fp64")
    command("selftest").add_argument("--calibration", required=True)

    for name in ("traj-freeze", "traj-loo"):
        sub = command(name)
        sub.add_argument("--ref-dir", required=True)
        sub.add_argument("--repeat-dir")
        sub.add_argument("--spec", required=True)
        sub.add_argument("--k", type=float, default=2.0, help="TOST diagnostic only")
        if name == "traj-loo":
            sub.add_argument("--variant-dir", action="append", required=True)
            sub.add_argument("--control-dir", action="append", required=True)
            sub.add_argument("--alpha", type=float, default=0.05)

    paired = command("traj-compare")
    paired.add_argument("--cand-dir", required=True)
    paired.add_argument("--frozen", required=True)
    paired.add_argument("--alpha", type=float, default=0.05)
    paired.add_argument("--final", action="store_true", help="request only, never resolves uncertainty")

    stats = command("tost")
    stats.add_argument("--diffs", required=True, help="JSON array file, ordered candidate - reference")
    stats.add_argument("--delta", required=True, type=float)
    stats.add_argument("--alpha", type=float, default=0.05)
    stats.add_argument("--higher-is-better", action=argparse.BooleanOptionalAction)
    return parser.parse_args(argv)


def _run(args):
    def optional(path):
        return mapping(read(path), path) if path is not None else None

    if args.command == "record":
        return record(read(args.input), sketch_dim=args.sketch_dim,
                      dtype_trace=optional(args.dtype_trace), math_mode=args.math_mode)
    if args.command in ("calibrate", "loo"):
        evaluate = calibrate if args.command == "calibrate" else loo
        return evaluate(read(args.reference), read(args.repeat), [read(p) for p in args.variant],
                        [read(p) for p in args.control], read(args.plan))
    if args.command == "compare":
        return compare(read(args.calibration), read(args.candidate),
                       stand_in=optional(args.stand_in), fp64=optional(args.fp64))
    if args.command == "selftest":
        return selftest(read(args.calibration))
    if args.command == "traj-freeze":
        return traj_freeze(args.ref_dir, args.spec, k=args.k, repeat_dir=args.repeat_dir)
    if args.command == "traj-loo":
        return traj_loo(args.ref_dir, args.variant_dir, args.control_dir, args.spec,
                        k=args.k, alpha=args.alpha, repeat_dir=args.repeat_dir)
    if args.command == "traj-compare":
        return traj_compare(args.cand_dir, args.frozen, alpha=args.alpha, final=args.final)
    if args.command == "tost":
        return tost(array(read(args.diffs), "diffs"), args.delta, args.alpha, args.higher_is_better)
    raise ValueError("Unknown command")


def main(argv=None):
    try:
        args = _arguments(argv)
        result = _run(args)
        payload = canonical(result)
        if args.out is not None:
            write(args.out, result)
        state = result.get("status", result.get("verdict"))
        if state in ("INCORRECT", "different"):
            code = 2
        elif state in ("PASS", "equivalent") or (
            state is None and args.command in ("record", "traj-freeze")
        ):
            code = 0
        else:
            code = 3
    except (OSError, ValueError, TypeError, ArithmeticError, LookupError, RecursionError) as exc:
        payload = canonical({"status": "ERROR", "reason": str(exc)})
        code = 3
    print(payload)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
