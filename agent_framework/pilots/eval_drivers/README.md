# Local development runs

Run from the repository root with a prepared Python environment. Each CLI writes one arm of metrics. For example,

    python -m agent_framework.pilots.eval_drivers.sft_lora_driver \
      --model /models/Qwen3-1.7B-Base --data /data/ultrachat.jsonl --stage 1 --out arm.json

Use stage 2 for confirmation. The scheduler runs both stages with fresh baseline, candidate and rollback workers. Set `source_root` to the directory **containing** the editable Python package, including any required native extensions. Use one physical GPU index in `devices`. It becomes CUDA device 0 inside each worker. Empty devices explicitly select CPU for compatible workloads. The local vLLM engine requires CUDA.

| Adapter | Worker module | Editable package | Local model and data |
|---|---|---|---|
| whisper | whisper_driver | whisper | OpenAI Whisper small .pt and JSONL with unique id, path relative to JSONL, text. Requires soundfile and ffmpeg. |
| sft_lora | sft_lora_driver | peft | Qwen3-1.7B-Base directory and UltraChat messages JSONL. Reserve a separate file for serving. |
| embed_retrieval | embed_retrieval_driver | transformers | Qwen3-Embedding-0.6B and parent of scifact and fiqa directories with corpus.jsonl, queries.jsonl and qrels/train.tsv |
| resnet_food101 | resnet_food101_driver | torchvision | ImageNet ResNet-18 state dict and Food-101 root with official metadata or class subfolders of training JPEGs |
| vllm_serve | vllm_serve_driver | vllm | Qwen3-4B directory and directory with gsm8k.jsonl and ultrachat.jsonl |

Example scheduler task entry for a manifest ordered by development prefix. Set clip counts from cumulative unique audio durations for the 15 and 60 minute cuts. The CLI uses `--num-clips` for either cut.

```json
{"task_id":"audio","adapter":"whisper","source_root":"/src/whisper","data":"/data/audio.jsonl","model":"/weights/small.pt","devices":["0"],"num_clips":90,"confirm_num_clips":360,"config_dir":"/config","unlimited":true}
```

## Evidence and acceptance

Adapters publish the metric, unit, direction, confirmation size and quality bounds to the planner. Each receipt records both control values, the candidate value and control drift. The default maximum primary-metric drift is 0.10 relative to the control mean, configurable with `max_baseline_drift`. A control pair too far apart to satisfy the fixed quality margins is invalid. A noisy pair never increases the candidate tolerance.

- Whisper transcribes English, folds case and evaluates word errors and character errors without spaces. Omitted `confirm_num_clips` uses the complete manifest. Clip and checkpoint content are fingerprinted outside timing. The default permitted error deltas are zero. The 5% P95 limit applies both to all clips and to the group above the duration P90, always including the longest clips.
- SFT splits unique encoded sequences. The frozen worker captures effective input IDs and target labels at the model boundary, grouped by actual optimizer step. A different physical batch layout is acceptable when active sequences, supervision and per-update membership are preserved. Padding must be masked. Unsupported packed formats without verifiable sequence boundaries are ineligible. This requires PyTorch forward pre-hooks with keyword arguments and optimizer post-hooks. Loss and gradient norm tolerances are 1% and 5% respectively.
- Food holds out two images per class, checks model batch sizes and includes validation time in the training throughput denominator. The absolute Top-1 margin is 0.015. Retrieval uses a 0.001 absolute score margin and includes document and question order in its input fingerprint.
- Serving replays each independent request at both concurrency levels with prefix caching disabled. The editable pipeline returns tuning parameters through `engine_options`. The worker owns model identity, context length, seed, sampling and cache policy. The default `max_tokens` of 256 is a generation ceiling. EOS is preserved, one-token completions are counted separately and zero TPOT samples cannot satisfy a TPOT constraint. Set `min_mean_output_tokens` to require a particular decode load at each concurrency. Report the measured output lengths and avoid drawing long-decode conclusions from short answers.
