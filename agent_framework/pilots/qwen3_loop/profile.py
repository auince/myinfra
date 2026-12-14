"""Distill service timing without sending prompts to the controller."""
import json
import math
from pathlib import Path


def summarize(root):
    rows = []
    for c in (1, 2, 4):
        window = json.loads((Path(root) / f"measure{c}.json").read_bytes())
        metrics = window["metrics"]
        if (window["warmup"] is not False or window["concurrency"] != c or
                window["matched"] != 64 or metrics["successful_requests"] != 64 or
                metrics["output_tokens"] != 64*24 or not metrics["window_s"] > 0):
            raise ValueError("missing or failed service probe")
        before, after = window["engine"]
        values = [64*24 / metrics["window_s"]]
        for stage in ("prefill", "decode", "queue"):
            key = f"request_{stage}_time_seconds_sum"
            values.append(1000 * (after[key] - before[key]) / 64)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("invalid engine measurements")
        rows.append([c, *[round(v, 3) for v in values]])
    return rows


def instruction(eager, graph):
    data = {"eager": summarize(eager), "decode_graph": summarize(graph)}
    return """Diagnose the measured L40 Qwen3-4B bottleneck and choose a graph policy.
Compare [concurrency, output tok/s, prefill ms, decode ms, queue ms] from exploratory
probes. The host remeasures all builds on one GPU. Return a brief rationale and
one fenced Python block inserted before default_config in VllmConfig.__post_init__.
Only use one if tree. Required conditions joined by and:
'qwen3-4b' in self.model_config.model.lower() (absolute folder),
self.model_config.dtype == torch.bfloat16, not self.model_config.enforce_eager,
self.model_config.max_model_len == 2048, self.scheduler_config.max_num_seqs == 4,
self.parallel_config.tensor_parallel_size == 1, self.model_config.quantization is None,
self.compilation_config.mode == CompilationMode.NONE,
self.compilation_config.cudagraph_mode is None.
Only assign self.compilation_config.cudagraph_mode to CUDAGraphMode.FULL or
CUDAGraphMode.FULL_DECODE_ONLY. Optionally assign [1,2,3,4] to
self.compilation_config.cudagraph_capture_sizes if it is None. No imports or new
variables. Log activation with logger.info("ASTRA_L40 ..."). Measured probes:
""" + json.dumps(data, allow_nan=False)
