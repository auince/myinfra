import argparse
import hashlib
import importlib
import json
import math
import time
from pathlib import Path


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def percentile(xs, p=95):
    return sorted(xs)[math.ceil(len(xs) * p / 100) - 1]


def stamp(device):
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    return time.perf_counter()


def cli(run, argv=None):
    p = argparse.ArgumentParser(description=run.__doc__)
    for key in ("data", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--package")
    p.add_argument("--root", type=Path)
    p.add_argument("--num-clips", type=int)
    args = p.parse_args(argv)
    if args.package:
        module = importlib.import_module(args.package)
        if not Path(module.__file__).resolve().is_relative_to(args.root / args.package):
            raise ValueError("source overlay shadowed")
    if args.device.startswith("cuda"):
        import torch

        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
    result = run(args)
    if args.device.startswith("cuda"):
        result["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    args.out.write_text(json.dumps(dict(result, device=args.device), allow_nan=False))
