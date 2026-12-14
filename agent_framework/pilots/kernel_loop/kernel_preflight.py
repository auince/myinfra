"""Preflight callable kernels in a disposable process. This is not a security sandbox.

Inputs are positional arguments, supplied as a JSON list or an expression such
as "(torch.randn(1024, device=device),)". Use Python wrappers for raw GPU kernels.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import linecache
import math
import os
import re
import statistics
import subprocess
import sys
import time
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class KernelCase:
    name: str
    inputs_expr: str | list
    rtol: float = 1e-3
    atol: float = 1e-3


@dataclass
class PreflightSpec:
    candidate_code: str
    reference_code: str
    fn_name: str
    cases: list[KernelCase]
    warmup: int = 3
    repeats: int = 10
    min_speedup: float = 1.0
    device: str = "auto"
    timeout_s: float = 30.0


@dataclass
class PreflightResult:
    status: str
    decision: str = "REJECT_PREFLIGHT"
    compile_ms: float = 0.0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    ref_ms: float | None = None
    cand_ms: float | None = None
    speedup: float | None = None
    case_results: list[dict] = field(default_factory=list)
    error: str | None = None


def _spec(data):
    return PreflightSpec(**{**data, "cases": [KernelCase(**c) for c in data["cases"]]})


def run_preflight(spec: PreflightSpec) -> PreflightResult:
    """Return a rejection even if the worker hangs or exits without a report."""
    return _run_child([sys.executable, __file__, "--worker"], asdict(spec), spec.timeout_s)


def _run_child(command, payload, timeout_s):
    try:
        child = subprocess.run(
            command, input=json.dumps(payload).encode(), capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return PreflightResult("TIMEOUT", error=f"Exceeded {timeout_s}s")
    except OSError as exc:
        return PreflightResult("CRASH", error=str(exc))
    if child.returncode == 0:
        try:
            return PreflightResult(**json.loads(child.stdout))
        except (ValueError, TypeError):
            pass
    detail = child.stderr[-1500:].decode(errors="replace")
    return PreflightResult("CRASH", error=f"Worker exit {child.returncode}: {detail}")


def detect_kernel_files(repo: Path, meta: dict) -> list[Path]:
    """Find modified files containing Triton or inline extension markers."""
    paths = []
    for record in meta.get("files") or [meta]:
        if not record.get("file"):
            continue
        path = repo / record["file"]
        if not path.is_file():
            continue
        source = path.read_bytes()
        if any(marker in source for marker in (b"@triton.jit", b"triton.language", b"load_inline")):
            paths.append(path)
    return paths


def auto_preflight_candidate(
    repo: Path, meta: dict, *, spec: PreflightSpec | None = None, timeout_s: float = 30.0,
) -> PreflightResult:
    """Statically check detected Python sources, or run an explicit benchmark."""
    if spec is not None:
        return run_preflight(spec)
    try:
        paths = detect_kernel_files(repo, meta)
    except OSError as exc:
        return PreflightResult("CRASH", error=str(exc))
    if not paths:
        return PreflightResult("SKIPPED", "PROMOTE_TO_E2E")
    return _run_child(
        [sys.executable, "-I", "-S", __file__, "--check-files"],
        {"repo": str(repo), "files": [str(p.relative_to(repo)) for p in paths]},
        timeout_s,
    )


def _is_triton_jit(decorator):
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (isinstance(target, ast.Attribute) and target.attr == "jit"
            and isinstance(target.value, ast.Name) and target.value.id == "triton")


def _check_kernel_source(source, filename):
    # Parsing alone misses invalid signatures such as duplicate arguments.
    compile(source, filename, "exec", dont_inherit=True)
    tree = ast.parse(source, filename)
    kernels = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if not any(map(_is_triton_jit, fn.decorator_list)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.AsyncFunctionDef):
                invalid = "async def"
            elif isinstance(node, (ast.Yield, ast.YieldFrom)):
                invalid = "yield"
            elif node is fn and isinstance(fn, ast.ClassDef):
                invalid = "class"
            else:
                continue
            raise SyntaxError(f"line {node.lineno}: {invalid} in @triton.jit {fn.name}")
        kernels.append(fn.name)
    return kernels


def _check_files(repo, files):
    """Compile without importing or executing candidate modules."""
    start = time.perf_counter()
    result = PreflightResult("PASS", "PROMOTE_TO_E2E")
    for filename in files:
        row = {"file": filename, "kernels": [], "status": "PASS"}
        result.case_results.append(row)
        try:
            row["kernels"] = _check_kernel_source((Path(repo) / filename).read_bytes(), filename)
        except (SyntaxError, ValueError, OverflowError, OSError) as exc:
            result.status = "CRASH" if isinstance(exc, OSError) else "COMPILE_FAIL"
            result.decision = "REJECT_PREFLIGHT"
            result.error = f"{filename}: {type(exc).__name__}: {exc}"
            row.update(status=result.status, error=result.error)
            break
    result.compile_ms = (time.perf_counter() - start) * 1000
    return result


def _environment(spec):
    env = {"device": spec.device}
    source = "\n".join([spec.reference_code, spec.candidate_code] +
                       [c.inputs_expr for c in spec.cases if isinstance(c.inputs_expr, str)])
    if re.search(r"\b(torch|triton)\b", source) or spec.device.startswith("cuda"):
        import torch

        env["torch"] = torch
        if spec.device == "auto":
            env["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    elif spec.device == "auto":
        env["device"] = "cpu"
    if re.search(r"\b(np|numpy)\b", source):
        import numpy

        env["np"] = env["numpy"] = numpy
    return env


def _load(name, code, fn_name, env):
    # Triton decorators use inspect.getsource during JIT initialization.
    filename = f"<{name}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(env, __file__=filename)
    exec(compile(code, filename, "exec", dont_inherit=True), module.__dict__)
    fn = getattr(module, fn_name)
    if not callable(fn):
        raise TypeError(f"{name}.{fn_name} is not callable")
    return fn


def _sync(device):
    torch = sys.modules.get("torch")
    if torch is not None and (device.startswith("cuda") or torch.cuda.is_initialized()):
        torch.cuda.synchronize(device if device.startswith("cuda") else None)


def _compare(ref, cand, case):
    absolute = relative = 0.0
    mismatch = False

    def visit(r, c):
        nonlocal absolute, relative, mismatch
        if hasattr(r, "shape") and hasattr(c, "shape") and tuple(r.shape) != tuple(c.shape):
            raise ValueError(f"Shape mismatch: {r.shape} vs {c.shape}")
        # Reduce dense arrays on their device, transferring only scalar metrics.
        torch = sys.modules.get("torch")
        np = sys.modules.get("numpy")
        if torch and isinstance(r, torch.Tensor) and isinstance(c, torch.Tensor):
            if not r.numel():
                return
            dtype = torch.complex128 if r.is_complex() or c.is_complex() else torch.float64
            r, c = r.detach().to(dtype), c.detach().to(device=r.device, dtype=dtype)
            array = torch
        elif np and isinstance(r, np.ndarray) and isinstance(c, np.ndarray):
            if not r.size:
                return
            dtype = np.complex128 if np.iscomplexobj(r) or np.iscomplexobj(c) else np.float64
            r, c = r.astype(dtype, copy=False), c.astype(dtype, copy=False)
            array = np
        else:
            array = None
        if array is not None:
            diff = abs(c - r)
            if not array.isfinite(diff).all():
                raise ValueError("NaN or Inf in output or error")
            magnitude = abs(r)
            absolute = max(absolute, float(diff.max()))
            relative = max(relative, float((diff / magnitude.clip(1e-12, None)).max()))
            mismatch |= bool((diff > case.atol + case.rtol * magnitude).any())
            return
        if hasattr(r, "tolist"):
            r = r.tolist()
        if hasattr(c, "tolist"):
            c = c.tolist()
        if isinstance(r, (tuple, list)) or isinstance(c, (tuple, list)):
            if not (isinstance(r, (tuple, list)) and isinstance(c, (tuple, list))
                    and len(r) == len(c)):
                raise ValueError("Shape mismatch")
            for left, right in zip(r, c):
                visit(left, right)
            return
        if not (math.isfinite(r) and math.isfinite(c)):
            raise ValueError("NaN or Inf in output")
        diff = abs(c - r)
        if not math.isfinite(diff):
            raise ValueError("Non-finite absolute error")
        absolute = max(absolute, diff)
        relative = max(relative, diff / max(abs(r), 1e-12))
        mismatch |= diff > case.atol + case.rtol * abs(r)

    visit(ref, cand)
    return absolute, relative, mismatch


def _bench(fn, inputs, spec, device):
    # Each sample times one sweep over all cases. Exclude input preparation.
    samples = []
    for i in range(spec.warmup + spec.repeats):
        args = copy.deepcopy(inputs)
        _sync(device)
        start = time.perf_counter_ns()
        for values in args:
            fn(*values)
        _sync(device)
        if i >= spec.warmup:
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def _worker(spec):
    result = PreflightResult("COMPILE_FAIL")
    start = time.perf_counter()
    try:
        env = _environment(spec)
        ref = _load("_preflight_reference", spec.reference_code, spec.fn_name, env)
        cand = _load("_preflight_candidate", spec.candidate_code, spec.fn_name, env)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        result.compile_ms = (time.perf_counter() - start) * 1000

    if not spec.cases or spec.warmup < 0 or spec.repeats < 1 or not math.isfinite(spec.min_speedup):
        return PreflightResult("CRASH", error="Invalid cases, iteration count or speedup")
    inputs = []
    device = env["device"]
    for case in spec.cases:
        row = {"name": case.name}
        result.case_results.append(row)
        try:
            if not all(math.isfinite(t) and t >= 0 for t in (case.rtol, case.atol)):
                raise ValueError("Invalid tolerance")
            expr = case.inputs_expr
            args = eval(expr, env) if isinstance(expr, str) else expr
            if not isinstance(args, (list, tuple)):
                raise ValueError("Expected a list or tuple of arguments")
            inputs.append(args)
            expected = ref(*copy.deepcopy(args))
            actual = cand(*copy.deepcopy(args))
            _sync(device)
        except Exception as exc:
            # Triton and CUDA may defer compilation until the first call.
            kind = type(exc).__name__
            compiler_error = re.search(r"compil|ptxas|nvcc|nvrtc|ninja", f"{kind} {exc}", re.I)
            if isinstance(exc, SyntaxError) or compiler_error:
                result.status = "COMPILE_FAIL"
            else:
                result.status = "CRASH"
            result.error = f"{case.name}: {kind}: {exc}"
            row.update(status=result.status, error=result.error)
            return result
        try:
            absolute, relative, mismatch = _compare(expected, actual, case)
            row.update(max_abs_err=absolute, max_rel_err=relative)
            result.max_abs_err = max(result.max_abs_err or 0, absolute)
            result.max_rel_err = max(result.max_rel_err or 0, relative)
            if mismatch:
                raise ValueError("Output exceeds tolerance")
            row["status"] = "PASS"
        except (ValueError, TypeError, OverflowError) as exc:
            row.update(status="NUMERIC_FAIL", error=str(exc))
            result.status = "NUMERIC_FAIL"
            result.error = result.error or f"{case.name}: {exc}"
        del expected, actual

    if result.status == "NUMERIC_FAIL":
        return result
    result.ref_ms = _bench(ref, inputs, spec, device)
    result.cand_ms = _bench(cand, inputs, spec, device)
    result.speedup = result.ref_ms / result.cand_ms
    if result.speedup < spec.min_speedup:
        result.status = "SLOW"
    else:
        result.status = "PASS"
        result.decision = "PROMOTE_TO_E2E"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--spec", help="Inline JSON preflight specification")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--check-files", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_files:
        print(json.dumps(asdict(_check_files(**json.load(sys.stdin)))))
    elif args.worker:
        # Reserve the original stdout for JSON, even if native code prints.
        with os.fdopen(os.dup(1), "w") as report, open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            result = _worker(_spec(json.load(sys.stdin)))
            print(json.dumps(asdict(result), allow_nan=False), file=report)
    else:
        result = run_preflight(_spec(json.loads(args.spec)))
        print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
