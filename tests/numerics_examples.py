"""Create fresh, deterministic CPU input files for all nine numerical commands."""
import json
from pathlib import Path
import sys


def metadata(seed, lr=1.0):
    return {
        "input_id": f"input-{seed}", "rng": f"rng-{seed}", "cache": "cold",
        "math_mode": "strict", "order": ["x", "y"], "config": {"lr": lr, "center": False},
        "workload": {"tokens": 4, "per_rank_batch": 2},
        "dtype_trace": {"weights": "bfloat16", "activations": "bfloat16",
                        "reduction": "float32", "optimizer": "float32"},
        "quantized": False,
    }


def sample(run_id, bias=0.0, lr=1.0):
    def tensor(*values):
        return {"dtype": "float32", "shape": [len(values)], "values": list(values)}

    return {
        "run_id": run_id, "kind": "training",
        "samples": [
            {"case_id": "a", "seed": seed, "step": 0, "metadata": metadata(seed, lr),
             "tensors": {"loss": tensor(seed + bias), "grad": tensor(1.0, -1.0),
                         "delta": tensor(0.25), "optim": tensor(2.0)}}
            for seed in (1, 2, 3)
        ],
    }


def plan():
    return {"cases": ["a"], "seeds": [1, 2, 3], "steps": [0], "target": "loss",
            "metric": "max_abs", "floors": {"loss": 0.0, "grad": 0.0},
            "control_lr_factor": 1.02, "stand_in": False}


def spec():
    return {"cases": ["a"], "seeds": [1, 2, 3], "endpoints": ["step_0_loss"],
            "rule": "paired_3sigma", "control_lr_factor": 1.02}


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


def generate(root):
    write(root / "plan.json", plan())
    write(root / "trace.json", metadata(1)["dtype_trace"])
    write(root / "spec.json", spec())
    write(root / "zero.json", [0, 0, 0])
    write(root / "bias.json", [2.5, 2.5, 2.5])
    write(root / "unclear.json", [4, -4, 0])
    for name, bias in [("ref", 0), ("repeat", 0), ("v1", 0.125), ("v2", -0.125),
                       ("control", 10), ("weak", 0), ("good", 0.25), ("bad", 10),
                       ("wrong", 0), ("broken", 0)]:
        lr = 1.02 if name in {"control", "weak"} else 1.0
        arm = sample(name, bias, lr)
        if name == "wrong":
            arm["samples"][0]["metadata"]["workload"]["tokens"] = 3
        if name == "broken":
            del arm["samples"][0]["tensors"]["grad"]
        write(root / f"{name}.json", arm)
        for seed in (1, 2, 3):
            value = "NaN" if name == "broken" else seed + bias
            doc = {"schema": "numerics-trajectory@1", "case_id": "a", "seed": seed,
                   "run_id": name, "metadata": metadata(seed, lr),
                   "steps": [{"step": 9 if name == "wrong" else 0, "loss": value}]}
            write(root / name / f"{seed}.json", doc)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
