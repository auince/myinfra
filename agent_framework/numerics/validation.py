"""Shared validation at the numerical evidence boundary. No implicit JSON coercion."""

import hashlib
import json
import math
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def mapping(value, label):
    require(isinstance(value, dict) and value, f"Expected non-empty object: {label}")
    return value


def array(value, label):
    require(isinstance(value, list) and value, f"Expected non-empty array: {label}")
    return value


def identifier(value, label):
    require(isinstance(value, str) and value.strip() == value and value, f"Invalid {label}")
    return value


def integer(value, label):
    require(type(value) is int, f"Expected integer: {label}")
    return value


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"Expected finite number: {label}")
    require(type(value) is float or float(value) == value, f"Precision loss: {label}")
    return float(value)


def unique(items, check, label):
    values = [check(value, label) for value in array(items, label)]
    require(len(set(values)) == len(values), f"Duplicate {label}")
    return values


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def loads(text):
    value = json.loads(text, object_pairs_hook=_object)
    canonical(value)  # includes NaN/Infinity and exponent overflow, also inside metadata
    return value


def read(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    data = canonical(value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data + "\n", encoding="utf-8")


def metadata(meta):
    """Exact fields shared by single-step and paired trajectory records."""
    mapping(meta, "metadata")
    for field in ("input_id", "rng", "cache", "math_mode"):
        identifier(meta.get(field), field)
    mapping(meta.get("config"), "config")
    array(meta.get("order"), "order")
    for item in meta["order"]:
        identifier(item, "order entry")
    for key, count in mapping(meta.get("workload"), "workload").items():
        identifier(key, "workload key")
        require(integer(count, key) > 0, "Expected positive workload counters")
    for key, dtype in mapping(meta.get("dtype_trace"), "dtype_trace").items():
        identifier(key, "trace key")
        identifier(dtype, "dtype")
    canonical(meta)
    return meta


def precision(meta, kind, golden=False):
    trace = metadata(meta)["dtype_trace"]
    require(meta["math_mode"].lower() not in {"tf32", "fp16", "float16", "fp8", "int8"},
            "Disallowed math mode")
    counters = {"per_rank_batch", "tokens"} if kind == "training" else {"requests", "tokens"}
    require(counters <= meta["workload"].keys(), "Missing workload counters")
    require(meta.get("quantized") is False, "Missing no-quantization evidence")
    expected = {"weights": "bfloat16", "activations": "bfloat16", "reduction": "float32"}
    if kind == "training":
        expected["optimizer"] = "float32"
    else:
        expected["kv"] = "bfloat16"
    for key, dtype in expected.items():
        require(trace.get(key) == ("float64" if golden else dtype), f"Unexpected {key} precision")
    require(all(dtype in ({"float64"} if golden else {"bfloat16", "float32"})
                for dtype in trace.values()), "Unrecognized internal precision")
