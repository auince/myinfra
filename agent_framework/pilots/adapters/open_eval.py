"""Fixed two-stage work counts and control/candidate parity checks."""

import math

from .base import DriverAdapter, mean, number


class Evaluation(DriverAdapter):
    elapsed = "elapsed_s"
    vectors = ()
    relative = ()
    absolute = ()
    latency = ()
    exact = ()

    def metrics(self, spec, row):
        measured = number(self.units(row), True) / number(row[self.elapsed], True)
        if not math.isclose(number(row[self.rate], True), measured):
            raise ValueError("throughput inconsistent with work and time")
        for key in (*self.relative, *self.absolute, *self.latency):
            values = row[key] if key in self.vectors else [row[key]]
            for value in values:
                if number(value, key in self.latency) > 1 and key in self.absolute:
                    raise ValueError("invalid bounded score")
        if not row["inputs"]:
            raise ValueError("missing input fingerprint")
        for key, value in self.expected(spec.stage).items():
            if row[key] != value:
                raise ValueError("incomplete workload: " + key)
        return row

    def _score_regressed(self, x, y, z, baseline, candidate):
        return abs(number(y) - baseline) > 0.001

    def compare(self, spec, a, c, b):
        reasons = []
        for key in ("inputs", *self.exact):
            if a[key] != b[key]:
                reasons.append("unstable_baseline")
            elif c[key] != a[key]:
                reasons.append(key + "_mismatch")
        for key in (*self.relative, *self.absolute, *self.latency):
            series = [r[key] if isinstance(r[key], list) else [r[key]] for r in (a, c, b)]
            for x, y, z in zip(*series, strict=True):
                baseline = mean(number(x), number(z))
                if key in self.absolute:
                    if self._score_regressed(x, y, z, baseline, c):
                        reasons.append(key + "_regression")
                        break
                    continue
                diff = number(y) - baseline
                relative = 0.05 if key == "grad_norm" else 0.01
                tolerance = relative * baseline
                if y > baseline * spec.max_p95_ratio if key in self.latency else abs(diff) > tolerance:
                    reasons.append(key + "_regression")
                    break
        return dict(c, speedup=c[self.rate] / mean(a[self.rate], b[self.rate])), reasons


class SFT(Evaluation):
    name = "sft_lora"
    driver = "sft_lora_driver"
    pipeline_file = "sft_lora_pipeline.py"
    default_targets = ("peft/tuners/lora/layer.py",)
    rate = "supervised_tokens_per_s"

    def units(self, row):
        return row["supervised_tokens"]

    vectors = ("loss", "grad_norm")
    relative = (*vectors, "held_out_nll")
    exact = ("input_tokens", "padding_tokens", "supervised_tokens")

    def expected(self, stage):
        n = 256 if stage == 1 else 1024
        return {
            "conversations": n,
            "steps": n // 16,
            "held_out": n // 4,
            "reload_ok": True,
            "padding_tokens": 0,
        }

    def metrics(self, spec, row):
        super().metrics(spec, row)
        if (
            any(len(row[k]) != row["steps"] for k in ("loss", "grad_norm"))
            or not 0 < row["supervised_tokens"] <= row["input_tokens"]
            or row["reload_ok"] is not True
        ):
            raise ValueError("invalid training receipt")
        return row


class Food(Evaluation):
    name = "resnet_food101"
    driver = "resnet_food101_driver"
    pipeline_file = "resnet_food101_pipeline.py"
    default_targets = ("torchvision/models/resnet.py",)
    rate = "images_per_s"

    def units(self, row):
        return sum(row["batches"])

    relative = ("loss", "train_loss")
    absolute = ("top1",)

    def _score_regressed(self, x, y, z, baseline, candidate):
        if type(y) not in (int, float) or not 0 <= y <= 1:
            return True
        if y >= min(x, z):
            return False
        # Allow the observed control spread plus one validation image.
        count = max(1, int(candidate.get("validation") or 202))
        return y < baseline - max(0.015, abs(x - z) + 1.0 / count)

    def expected(self, stage):
        full, tail = divmod(2020 if stage == 1 else 10100, 128)
        return {"batches": [128] * full + [tail], "validation": 202}


class Retrieval(Evaluation):
    name = "embed_retrieval"
    driver = "embed_retrieval_driver"
    pipeline_file = "embed_retrieval_pipeline.py"
    default_targets = ("transformers/models/qwen3/modeling_qwen3.py",)
    elapsed = "index_s"
    rate = "docs_per_s"

    def units(self, row):
        return row["scifact_docs"] + row["fiqa_docs"]

    absolute = tuple(
        name + "_" + metric for name in ("scifact", "fiqa") for metric in ("ndcg_at_10", "recall_at_100")
    )
    latency = ("query_p95_ms",)

    def expected(self, stage):
        n, q = (1024, 32) if stage == 1 else (4096, 128)
        return {"scifact_docs": n, "fiqa_docs": n, "scifact_queries": q, "fiqa_queries": q}

    def metrics(self, spec, row):
        for name in ("scifact", "fiqa"):
            row.update({name + "_" + k: v for k, v in row[name].items()})
        return super().metrics(spec, row)


class Serving(Evaluation):
    name = "vllm_serve"
    driver = "vllm_serve_driver"
    pipeline_file = "vllm_serve_pipeline.py"
    default_targets = ("vllm/model_executor/models/qwen3.py",)
    rate = "output_tokens_per_s"

    def units(self, row):
        return row["output_tokens"]

    exact = ("1_exact", "4_exact", "output_tokens")
    latency = tuple(name + "_" + metric + "_p95_ms" for name in ("1", "4") for metric in ("ttft", "tpot"))

    def expected(self, stage):
        n = 128 if stage == 1 else 512
        return {"requests": n, "1_completed": n, "4_completed": n}

    def metrics(self, spec, row):
        for name in ("1", "4"):
            row.update({name + "_" + k: v for k, v in row[name].items()})
            if not row[name]["exact"]:
                raise ValueError("missing responses")
        return super().metrics(spec, row)
