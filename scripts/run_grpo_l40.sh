#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 [--dry-run] [WORK_DIR] [--mode MODE] [--chain-best|--no-chain-best]" >&2
    exit 2
}

dry_run=false
work=
mode=${MYINFRA_GRPO_MODE:-grpo-trainer}
chain_best=${MYINFRA_GRPO_CHAIN_BEST:-1}
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --mode)
            [[ -n ${2:-} && $2 != -* ]] || usage
            mode=$2
            shift
            ;;
        --mode=*) mode=${1#*=} ;;
        --chain-best) chain_best=1 ;;
        --no-chain-best) chain_best=0 ;;
        -*) usage ;;
        *) [[ -z $work ]] || usage; work=$1 ;;
    esac
    shift
done
case "$mode" in
    grpo-trainer|kernel-bench|synthetic) ;;
    *) usage ;;
esac

devices=${MYINFRA_GRPO_DEVICES:-0,1}
num_generations=${MYINFRA_GRPO_NUM_GENERATIONS:-4}
case "$devices" in
    0|1) default_batch_size=$num_generations ;;
    0,1|1,0) default_batch_size=2 ;;
    *) echo "Only GPUs 0 and 1 are allowed" >&2; exit 2 ;;
esac
IFS=, read -ra selected <<< "$devices"
batch_size=${MYINFRA_GRPO_BATCH_SIZE:-$default_batch_size}
# Leave room for the two-device product in Bash's signed arithmetic.
positive_int='^[1-9][0-9]{0,17}$'
if [[ ! $batch_size =~ $positive_int || ! $num_generations =~ $positive_int ]]; then
    echo "MYINFRA_GRPO_BATCH_SIZE and MYINFRA_GRPO_NUM_GENERATIONS must be positive integers (up to 18 digits)" >&2
    exit 2
fi
if (( batch_size * ${#selected[@]} % num_generations != 0 )); then
    echo "Batch size ($batch_size) times device count (${#selected[@]}) must be divisible by num_generations ($num_generations)" >&2
    exit 2
fi

work=${work:-artifacts/grpo_l40_$(date +%Y%m%d_%H%M%S)}
cmd=(python3 -m agent_framework.pilots.grpo_loop.loop --run "$work"
    --config "${MYINFRA_CONFIG_DIR:-/home/user/.config/myinfra}"
    --trl-repo "${MYINFRA_TRL_REPO:-/data/lch/Projects/MyInfra/trl}"
    --model-dir "${MYINFRA_MODEL_DIR:-/data/ycj/projects/ckpts/Qwen3-4B}"
    --train-file "${MYINFRA_TRAIN_FILE:-/data/lch/Projects/GRPO/data/train_mixed.jsonl}"
    --python "${MYINFRA_TRAIN_PYTHON:-/data/lch/Projects/MyInfra/artifacts/source21.QCjMgfYu/train/bin/python}"
    --devices "$devices" --mode "$mode"
    --batch-size "$batch_size" --num-generations "$num_generations"
    --min-free-mem-mib "${MYINFRA_MIN_FREE_MEM_MIB:-24000}"
    --kernel "${MYINFRA_GRPO_KERNEL:-auto}"
    --targets "${MYINFRA_GRPO_TARGETS:-trl/kernels/chunked_logprob.py,trl/kernels/logprob_entropy.py}")
[[ $chain_best == 0 ]] || cmd+=(--chain-best)
if "$dry_run"; then
    printf '%q' "${cmd[0]}"
    printf ' %q' "${cmd[@]:1}"
    printf '\n'
    exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$devices"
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
