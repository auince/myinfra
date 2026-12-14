#!/usr/bin/env bash
set -euo pipefail

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: $0 [--dry-run] [WORK_DIR]" >&2
    exit 2
fi

devices=${MYINFRA_GRPO_DEVICES:-0,1}
case "$devices" in
    0|1|0,1|1,0) ;;
    *) echo "Only GPUs 0 and 1 are allowed" >&2; exit 2 ;;
esac

work=${1:-artifacts/grpo_l40_$(date +%Y%m%d_%H%M%S)}
cmd=(python3 -m agent_framework.pilots.grpo_loop.loop --run "$work"
    --config "${MYINFRA_CONFIG_DIR:-/home/user/.config/myinfra}"
    --trl-repo "${MYINFRA_TRL_REPO:-/data/lch/Projects/MyInfra/trl}"
    --model-dir "${MYINFRA_MODEL_DIR:-/data/ycj/projects/ckpts/Qwen3-4B}"
    --train-file "${MYINFRA_TRAIN_FILE:-/data/lch/Projects/GRPO/data/train_mixed.jsonl}"
    --python "${MYINFRA_TRAIN_PYTHON:-/data/lch/Projects/MyInfra/artifacts/source21.QCjMgfYu/train/bin/python}"
    --devices "$devices" --mode "${MYINFRA_GRPO_MODE:-kernel-bench}"
    --kernel "${MYINFRA_GRPO_KERNEL:-auto}"
    --targets "${MYINFRA_GRPO_TARGETS:-trl/kernels/chunked_logprob.py,trl/kernels/logprob_entropy.py}")
if "$dry_run"; then
    printf '%q' "${cmd[0]}"
    printf ' %q' "${cmd[@]:1}"
    printf '\n'
    exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$devices"
IFS=, read -ra selected <<< "$devices"
while true; do
    ready=true
    for gpu in "${selected[@]}"; do
        used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
        if [[ ! $used =~ ^[0-9]+$ ]]; then
            echo "Invalid memory reading for GPU $gpu" >&2
            exit 1
        fi
        if (( 10#$used >= 500 )); then
            ready=false
        fi
    done
    if "$ready"; then
        exec "${cmd[@]}"
    fi
    echo "Waiting for GPUs $devices to fall below 500 MiB each" >&2
    sleep 30
done
