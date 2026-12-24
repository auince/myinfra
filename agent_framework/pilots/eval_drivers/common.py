import argparse
import hashlib
import importlib
import importlib.util
import sys
import json
import math
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path

from .profiler import StageTracer, capture_memory_breakdown, write_stage_trace


@contextmanager
def driver_trace(args, stages=("load", "forward", "backward", "optim", "eval")):
    """Keep auxiliary timings out of the fixed metrics receipt, even on failure."""
    trace = StageTracer()
    try:
        yield trace
    except BaseException as exc:
        trace.set_exception("driver", type(exc))
        raise
    finally:
        if getattr(args, "out", None) is not None:
            data = trace.to_dict()
            for stage in stages:
                data[stage + "_s"] = data.pop(stage, 0.0) / 1000
            data["memory_breakdown_mib"] = capture_memory_breakdown(args.device)
            write_stage_trace(Path(args.out).parent, data)


@contextmanager
def training_stages(model, trace):
    """Measure host dispatch inside an editable training loop without CUDA fences.

    The driver runs one arm in its own process. Scope the backward timer to that
    call, avoiding module backward hooks that can change tensor view semantics.
    """
    starts = {}

    def hooks(name, before, after):
        def begin(*_):
            starts[name] = time.perf_counter()

        def end(*_):
            start = starts.pop(name, None)
            if start is not None:
                trace.record(name, (time.perf_counter() - start) * 1000)

        cleanup.callback(before(begin).remove)
        cleanup.callback(after(end).remove)

    with ExitStack() as cleanup:
        try:
            from torch import autograd
            from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

            hooks("forward", model.register_forward_pre_hook, model.register_forward_hook)
            hooks("optim", register_optimizer_step_pre_hook, register_optimizer_step_post_hook)
            backward = autograd.backward

            @wraps(backward)
            def timed_backward(*args, **kwargs):
                with trace.stage("backward"):
                    return backward(*args, **kwargs)

            cleanup.callback(setattr, autograd, "backward", backward)
            autograd.backward = timed_backward
        except (AttributeError, ImportError, TypeError):
            cleanup.close()  # Missing optional hooks on older runtimes.
        try:
            yield
        except BaseException as exc:
            trace.set_exception(next(reversed(starts), "training"), type(exc))
            raise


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
    stage = "package_import"
    try:
        if args.package:
            module = importlib.import_module(args.package)
            if not Path(module.__file__).resolve().is_relative_to(args.root / args.package):
                raise ValueError("source overlay shadowed")
        stage = "cuda_init"
        if args.device.startswith("cuda"):
            import torch

            torch.cuda.set_device(0)
            torch.cuda.reset_peak_memory_stats()
    except BaseException as exc:
        write_stage_trace(args.out.parent, dict(
            exception_stage=stage, exception_type=type(exc).__name__,
            memory_breakdown_mib=capture_memory_breakdown(args.device)))
        raise
    result = run(args)
    if args.device.startswith("cuda"):
        result["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    args.out.write_text(json.dumps(dict(result, device=args.device), allow_nan=False))
