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

Whisper uses English transcription, case-folded word tokens and CER without spaces. Both error deltas default to zero. P95 can increase by at most 5% by default. Training loss and gradient norm traces use 1% relative tolerance. Top-1 and retrieval scores use 0.001 absolute tolerance. Food holds out two images per class and includes validation time in the training throughput denominator. Serving replays the same independent set at both concurrency levels, checks every generated token ID by ordered request digest, and excludes one-token answers from per-request TPOT. These are development stages only.
