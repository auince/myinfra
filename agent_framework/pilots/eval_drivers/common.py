import argparse
import hashlib
import importlib
import importlib.util
import sys
import json
import math
import time
from pathlib import Path


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def digest(obj):
    """Preserve iteration order when hashing work as consumed."""
    return hashlib.sha256(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def percentile(xs, p=95):
    return sorted(xs)[math.ceil(len(xs) * p / 100) - 1]


def stamp(device):
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    return time.perf_counter()


def load_pipeline(args, default_module_name):
    if getattr(args, "pipeline", None) is None:
        return importlib.import_module("agent_framework.pilots.eval_pipelines." + default_module_name)
    if getattr(args, "root", None) is None:
        raise ValueError("pipeline requires an overlay root")
    path = args.pipeline.resolve(strict=True)
    if not path.is_relative_to(args.root.resolve(strict=True)) or path.suffix != ".py" or not path.is_file():
        raise ValueError("expected a Python pipeline inside the overlay")
    name = "_pipeline." + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def cli(run, argv=None, *, configure=None):
    p = argparse.ArgumentParser(description=run.__doc__)
    for key in ("data", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--package")
    p.add_argument("--root", type=Path)
    p.add_argument("--pipeline", type=Path)
    if configure:
        configure(p)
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
