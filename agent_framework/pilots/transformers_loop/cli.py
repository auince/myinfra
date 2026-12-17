"""Optimize a local CausalLM using a pristine Transformers checkout and private provider config."""

import argparse
import json
import sys
from pathlib import Path

from agent_framework.time_budget import parse_round_limit

from ..kernel_loop.trace_archive import archive
from ..qwen3_loop import api_trace
from .evaluator import TransformersWorkloadSpec
from .loop import run_transformers_loop


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, metavar="WORK_DIR")
    parser.add_argument("--config", type=Path, required=True, help="private provider configuration directory")
    parser.add_argument("--trace-archive", type=Path, help="private vault, requires api-trace.enabled")
    parser.add_argument("--transformers-repo", required=True, help="checkout root or its src directory")
    parser.add_argument("--model-dir", default="Qwen/Qwen3-4B", help="local path or cached model ID")
    parser.add_argument("--train-file", default="data/train_mixed.jsonl")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--devices", default="0", help="comma-separated GPU indices")
    parser.add_argument("--device-map", choices=("auto", "cuda:0"), default="cuda:0")
    parser.add_argument("--targets", help="comma-separated package paths")
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--confirm-max-new-tokens", type=int,
                        help="default max(512, screen length), 0 for screen-only runs")
    parser.add_argument("--confirm-num-prompts", type=int, default=8)
    parser.add_argument("--confirm-min-steady-prompts", type=int, default=4)
    parser.add_argument("--confirm-timeout-s", type=float, default=1200)
    parser.add_argument("--min-speedup", type=float, default=1.02)
    parser.add_argument("--screen-min-speedup", type=float)
    parser.add_argument("--min-free-mem-mib", type=float, default=8192)
    parser.add_argument("--timeout-s", type=float, default=420)
    parser.add_argument("--max-rounds", type=parse_round_limit, help="default 6, or unlimited with --duration")
    parser.add_argument("--unlimited", action="store_true")
    parser.add_argument("--duration", help="soft wall-clock budget, e.g. 1h30m")
    parser.add_argument("--grace-s", type=int, help="grace period for an admitted trial")
    parser.add_argument("--chain-best", action="store_true")
    parser.add_argument("--branches-per-wave", type=int, default=3)
    args = parser.parse_args(argv)
    if args.grace_s is not None and (args.duration is None or args.grace_s < 0):
        parser.error("--grace-s requires --duration and a nonnegative value")
    if not Path(args.train_file).is_file():
        parser.error("--train-file must point to a local JSONL dataset")
    try:
        spec = TransformersWorkloadSpec(
            args.model_dir, args.train_file, args.transformers_repo, args.python,
            devices=tuple(d.strip() for d in args.devices.split(",")), device_map=args.device_map,
            num_prompts=args.num_prompts, max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens, min_new_tokens=args.min_new_tokens,
            confirm_max_new_tokens=args.confirm_max_new_tokens,
            confirm_num_prompts=args.confirm_num_prompts,
            confirm_min_steady_prompts=args.confirm_min_steady_prompts,
            confirm_timeout_s=args.confirm_timeout_s,
            screen_min_speedup=args.screen_min_speedup,
            min_speedup=args.min_speedup, min_free_mem_mib=args.min_free_mem_mib,
            timeout_s=args.timeout_s,
        )
        if args.trace_archive:
            if not api_trace.enabled(args.config):
                parser.error("--trace-archive requires the private api-trace.enabled marker")
            vault = args.trace_archive.resolve()
            run = args.run.resolve()
            if vault.is_relative_to(spec.checkout) or vault.is_relative_to(run) or run.is_relative_to(vault):
                parser.error("keep the archive separate from the run and outside the checkout")
        summary = run_transformers_loop(
            spec, args.run, args.config, unlimited=args.unlimited,
            targets=tuple(t.strip() for t in args.targets.split(",")) if args.targets is not None else None,
            max_rounds=args.max_rounds, duration_s=args.duration, grace_s=args.grace_s,
            chain_best=args.chain_best, branches_per_wave=args.branches_per_wave,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.trace_archive:
        summary["api_trace_archive"] = archive(vault, [run])
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
