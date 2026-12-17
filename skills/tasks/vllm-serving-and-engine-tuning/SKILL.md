---
name: vllm-serving-and-engine-tuning
description: EngineArgs runtime tuning in _pipeline/vllm_serve_pipeline.py combined with in-place vllm model/attention/norm fusion, compilation caching, and greedy parity adapted from vllm-skills and TensorRT-LLM.
roles:
  - director
  - optimizer
tags:
  - vllm
  - inference
  - serving
  - L3
  - L5
---

# Serving and engine tuning

Read the declared arrival pattern, output constraints, cache policy, concurrency and SLO before comparing engine settings.
When engine_options is editable, consider scheduling budgets, prefill chunking, memory headroom and graph capture. The driver owns the model, seed, length limits and cache semantics.
Measure each concurrency and cold or warm condition independently. Confirm request identities and output digests, actual prefill and decode counts, completed requests, EOS and valid latency samples.
Separate queuing, prefill and per-token delays. Explain which measured bottleneck should move before changing model or kernel code. Recheck any precision change with the task's quality policy.
