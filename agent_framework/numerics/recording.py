"""Typed CPU tensor evidence. Hash the supplied values, never a caller-provided summary."""

from copy import deepcopy
from hashlib import sha256
import math
import struct

from .validation import (
    array, canonical, digest, identifier, integer, mapping, number, precision, require,
)


def _encode(value, dtype):
    if dtype == "int64":
        require(-(2**63) <= integer(value, dtype) < 2**63, "int64 out of range")
        return struct.pack("<q", value)
    require(dtype in ("bfloat16", "float32", "float64"), "Unsupported floating dtype")
    value = number(value, dtype)
    fmt = "<d" if dtype == "float64" else "<f"
    raw = struct.pack(fmt, value)
    require(struct.unpack(fmt, raw)[0] == value, "Value not representable at recorded dtype")
    if dtype == "bfloat16":
        require(raw[:2] == b"\x00\x00", "Value not representable in bfloat16")
        return raw[2:]
    return raw


def _fingerprint(tensor, sketch_dim):
    require(mapping(tensor, "tensor").keys() == {"dtype", "shape", "values"}, "Bad tensor fields")
    shape = tensor["shape"]
    require(isinstance(shape, list) and all(integer(n, "dimension") > 0 for n in shape),
            "Invalid tensor shape")
    values = array(tensor["values"], "values")
    require(math.prod(shape) == len(values), "Tensor length does not match shape")
    h = sha256()
    # Sparse CountSketch with a deterministic hash shared across runs. Diagnostic only.
    buckets = {}
    for i, value in enumerate(values):
        h.update(_encode(value, tensor["dtype"]))
        if sketch_dim is not None:
            bits = sha256(struct.pack("<Q", i)).digest()
            key = str(int.from_bytes(bits[:8], "little") % sketch_dim)
            signed = value if bits[8] & 1 else -value
            buckets[key] = number(buckets.get(key, 0.0) + signed, "sketch")
    return {"sha256": h.hexdigest(), "sketch": buckets if sketch_dim else None}


def _sample_key(row):
    return (identifier(row.get("case_id"), "case_id"), integer(row.get("seed"), "seed"),
            integer(row.get("step"), "step"))


def _capture(data, sketch_dim=None, *, golden=False):
    require(mapping(data, "run").keys() == {"run_id", "kind", "samples"}, "Invalid run fields")
    identifier(data["run_id"], "run_id")
    kind = data["kind"]
    require(kind in ("training", "inference"), "Unknown run kind")
    if sketch_dim is not None:
        require(integer(sketch_dim, "sketch_dim") > 0, "Expected positive sketch_dim")
    required = {"loss", "grad", "delta", "optim"} if kind == "training" else {"greedy", "logprob"}
    previous = {}
    fingerprints = []
    for row in array(data["samples"], "samples"):
        require(mapping(row, "sample").keys() == {"case_id", "seed", "step", "metadata", "tensors"},
                "Invalid sample fields")
        case, seed, step = _sample_key(row)
        require(step > previous.get((case, seed), -1), "Duplicate, negative or out-of-order step")
        previous[case, seed] = step
        precision(row["metadata"], kind, golden)
        tensors = mapping(row["tensors"], "tensors")
        require(required <= tensors.keys(), f"Missing tensors: {sorted(required - tensors.keys())}")
        hashes = {}
        for name, tensor in tensors.items():
            identifier(name, "tensor name")
            dtype = mapping(tensor, "tensor").get("dtype")
            if name == "greedy":
                require(dtype == "int64", "Greedy output must contain token IDs")
            elif name == "optim":
                require(dtype == ("float64" if golden else "float32"), "Invalid optimizer precision")
            else:
                require(dtype in ({"float64"} if golden else {"float32", "bfloat16"}),
                        f"Invalid tensor dtype for {name}")
            hashes[name] = _fingerprint(tensor, sketch_dim)
        fingerprints.append(hashes)
    evidence = {"schema": "numerics-record@1", "data": deepcopy(data),
                "sketch_dim": sketch_dim, "fingerprints": fingerprints}
    return {**evidence, "sha256": digest(evidence)}


def record(data, *, sketch_dim=None, dtype_trace=None, math_mode=None):
    """Cross-check external capture expectations without replacing observed precision."""
    result = _capture(data, sketch_dim)
    for row in result["data"]["samples"]:
        observed = row["metadata"]
        if dtype_trace is not None:
            expected = mapping(dtype_trace, "expected dtype trace")
            require(canonical(expected) == canonical(observed["dtype_trace"]), "Dtype trace mismatch")
        if math_mode is not None:
            require(identifier(math_mode, "expected math mode") == observed["math_mode"],
                    "Math mode mismatch")
    return result


def checked(data):
    if mapping(data, "record").get("schema") == "numerics-record@1":
        actual = record(data.get("data"), sketch_dim=data.get("sketch_dim"))
        require(canonical(actual) == canonical(data), "Stale or corrupt record")
        return actual["data"]
    return record(data)["data"]
