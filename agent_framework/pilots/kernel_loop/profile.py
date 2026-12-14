import collections
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path


def family(n):
    t = n.lower()
    for f, keys in [
        ("matmul", ("gemm", "gemv", "cublaslt")),
        ("attention", ("flash_fwd", "flash::", "flashinfer")),
        ("residual_norm", ("fused_add_rms",)),
        (
            "qk_norm_rope",
            ("rms_norm_kernel", "rotary_embedding_kernel", "qk_rope", "qk_norm_rope", "qkr_"),
        ),
        ("silu", ("act_and_mul", "silu_")),
        ("kv_cache", ("reshape_and_cache",)),
        ("sampler", ("gumbel", "argmax")),
    ]:
        if any(k in t for k in keys):
            return f
    return "other"


def rank(trace):
    opens = gzip.open if trace.suffix == ".gz" else open
    with opens(trace, "rb") as f:
        events = json.load(f)["traceEvents"]
    kernels = collections.defaultdict(list)
    total = 0.0
    groups = collections.Counter()
    for e in events:
        if e.get("cat") != "kernel" or e["ph"] != "X":
            continue
        name = e["name"]
        size = tuple(e["args"].get("grid", []))
        kernels[name, size].append(e["dur"])
        groups[family(name)] += e["dur"]
        total += e["dur"]
    assert total > 0
    rows = [
        dict(
            name=k[0][:150],
            grid=k[1],
            n=len(v),
            us=round(sum(v), 2),
            median_us=round(statistics.median(v), 2),
            share=round(sum(v) * 100 / total, 3),
        )
        for k, v in kernels.items()
    ]
    return dict(
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
        num_kernels=sum(map(len, kernels.values())),
        total_us=round(total, 2),
        pct={k: round(t * 100 / total, 3) for k, t in groups.most_common()},
        kernels=sorted(rows, key=lambda r: -r["us"]),
    )


if __name__ == "__main__":
    r = rank(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(r, indent=2))
    print(r["num_kernels"], r["total_us"], r["pct"])
