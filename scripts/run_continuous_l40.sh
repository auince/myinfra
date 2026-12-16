#!/usr/bin/env bash
# Run from the sprint directory with sites/*/UNSYS*.control and a config/ directory.
# Dry runs show all bindings without checking GPU availability or changing files.
set -euo pipefail
shopt -s nullglob
umask 077

dry=0
if [[ ${1:-} == --dry-run ]]; then
    dry=1
    shift
fi
if (( $# )); then
    echo "Usage: $0 [--dry-run]" >&2
    exit 2
fi

python=${MYINFRA_PYTHON:-python3.11}
sprint=${MYINFRA_SPRINT_DIR:-$PWD}
code=${MYINFRA_CODE_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
config=${MYINFRA_CONFIG:-$sprint/config}
vault=${MYINFRA_VAULT:-}
cache=${MYINFRA_BUILD_CACHE:-$sprint/build-cache}
weights=${MYINFRA_WARM_WEIGHTS_DIR:-/data/ycj/projects/ckpts/Qwen3-4B}
budget=${MYINFRA_BUDGET:-48}
retries=${MYINFRA_RETRIES:-3}
stagnant=${MYINFRA_MAX_STAGNANT:-0}
nsys_id=${MYINFRA_NSYS_ID:-}
stop=$sprint/STOP_CONTINUOUS
export PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}"

site_uuid() {
    local controls=("$1"/UNSYS*.control)
    (( ${#controls[@]} )) || return 1
    local ids
    ids=$(grep -ahEo 'GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}' "${controls[@]}" | sort -u) || return 1
    [[ -n $ids && $ids != *$'\n'* ]] || return 1
    printf '%s\n' "$ids"
}

idle() {
    local used apps
    used=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    [[ $used =~ ^[0-9]+$ ]] && (( 10#$used < 500 )) || return 1
    apps=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    [[ -z $apps ]]
}

resume_if_safe() {
    local pause=$1/PAUSED.json
    [[ -e $pause || -L $pause ]] || return 0
    # Idleness alone cannot resolve SiteUnsafe or control_recovery_failed.
    "$python" -B - "$pause" <<'PY'
import json
import stat
import sys
from pathlib import Path

pause = Path(sys.argv[1])
try:
    before = pause.lstat()
    if not stat.S_ISREG(before.st_mode):
        sys.exit(1)
    data = json.loads(pause.read_bytes())
    transient = ("idle", "external", "gpu_busy", "operator_pause")
    if not isinstance(data, dict) or data.get("reason") not in transient:
        sys.exit(1)
    after = pause.lstat()
    if (before.st_ino, before.st_ctime_ns) != (after.st_ino, after.st_ctime_ns):
        sys.exit(1)
    pause.unlink()
except (OSError, ValueError):
    sys.exit(1)
PY
}

[[ ! -e $stop ]] || exit 0
if (( ! dry )) && [[ ! -d $config ]]; then
    echo "Expected an existing config directory. Create config/ in the sprint directory or set MYINFRA_CONFIG." >&2
    exit 2
fi
# Council accepts one letter and at most eight digits. Reserve four for C1..C9999.
if [[ -n $nsys_id && ! $nsys_id =~ ^[A-Z][0-9]{1,4}$ ]]; then
    echo "MYINFRA_NSYS_ID must be an uppercase letter followed by 1-4 digits" >&2
    exit 2
fi
sites=("$sprint"/sites/*/)
if (( ! ${#sites[@]} )); then
    sites=("$sprint"/*/)
fi
bindings=()
devices=" "
for dir in "${sites[@]}"; do
    site=${dir%/}
    controls=("$site"/UNSYS*.control)
    (( ${#controls[@]} )) || continue
    if ! uuid=$(site_uuid "$site"); then
        echo "Missing or ambiguous GPU UUID in $site" >&2
        exit 1
    fi
    if [[ $devices == *" $uuid "* ]]; then
        echo "Duplicate GPU binding for $site" >&2
        exit 1
    fi
    devices+="$uuid "
    bindings+=("$site" "$uuid")
done
if (( ! ${#bindings[@]} )); then
    echo "No sites with UNSYS controls under $sprint" >&2
    exit 1
fi

occupied() {
    local number=$1 capture=$2 index directory artifact
    local -a matches artifacts
    [[ ! -e $sprint/C$number ]] || return 0
    artifacts=("D$number" "UBD${number}.control" "UPROFD${number}.control")
    if [[ -n $capture ]]; then
        artifacts+=("nsys-$capture" "UNSYS${capture}.control" "UNSYS${capture}.log"
                    "UNSYS${capture}.mem" "scratch/UNSYS${capture}")
    fi
    for ((index=0; index<${#bindings[@]}; index+=2)); do
        directory=${bindings[index]}
        matches=("$directory/build-c$number"* "$directory/checkout-c$number"*
                 "$directory/c$number"[0-9][0-9][0-9][0-9][0-9]r*.json)
        (( ${#matches[@]} == 0 )) || return 0
        for artifact in "${artifacts[@]}"; do
            [[ -e $directory/$artifact || -L $directory/$artifact ]] && return 0
        done
    done
    return 1
}

number=1
while [[ ! -e $stop ]]; do
    while true; do
        (( number <= 9999 )) || exit 1
        capture=
        if [[ -n $nsys_id ]]; then
            printf -v capture '%s%04d' "$nsys_id" "$number"
        fi
        occupied "$number" "$capture" || break
        ((number+=1))
    done
    cmd=("$python" -B -m agent_framework.pilots.kernel_loop.council "$sprint/C$number"
         --config "$config")
    if [[ -z ${MYINFRA_DURATION:-} || -n ${MYINFRA_BUDGET:-} ]]; then
        cmd+=(--budget "$budget")
    fi
    [[ -z ${MYINFRA_DURATION:-} ]] || cmd+=(--duration "$MYINFRA_DURATION")
    [[ -z ${MYINFRA_GRACE_S:-} ]] || cmd+=(--grace-s "$MYINFRA_GRACE_S")
    cmd+=(--director-retries "$retries"
         --director-validation-retries "${MYINFRA_DIRECTOR_VALIDATION_RETRIES:-2}"
         --build-cache-dir "$cache" --monitor-report
         --adaptive --low-water --lookahead 16 --prefetch)
    [[ ${MYINFRA_AUTO_PREFLIGHT:-1} == 0 ]] || cmd+=(--auto-preflight)
    if [[ -n ${MYINFRA_WARM_WEIGHTS_DIR:-} || -d $weights ]]; then
        cmd+=(--warm-weights-dir "$weights")
    fi
    [[ -z $capture ]] || cmd+=(--nsys "$capture")
    [[ -z $vault ]] || cmd+=(--trace-archive "$vault")
    [[ $stagnant == 0 ]] || cmd+=(--max-stagnant-epochs "$stagnant")
    [[ -z ${MYINFRA_START_LAYER:-} ]] || cmd+=(--start-layer "$MYINFRA_START_LAYER")
    [[ -z ${MYINFRA_FAST_REJECT_MARGIN:-} ]] || cmd+=(--fast-reject-margin "$MYINFRA_FAST_REJECT_MARGIN")

    ready=0
    max_files=3
    for ((i=0; i<${#bindings[@]}; i+=2)); do
        site=${bindings[i]}
        uuid=${bindings[i+1]}
        if (( ! dry )); then
            idle "$uuid" || continue
            [[ ! -e $stop ]] || exit 0
            if ! resume_if_safe "$site"; then
                echo "Keeping site paused pending review: $site" >&2
                continue
            fi
        fi
        # All selected sites must support bundles. Council verifies the launcher digests.
        [[ -f $site/bundle-release.json ]] || max_files=1
        cmd+=(--site "$site" "$uuid" "D$number")
        ready=1
    done
    if (( ready )); then
        cmd+=(--max-files "$max_files")
        printf '%q ' "${cmd[@]}"
        printf '\n'
        (( ! dry )) || exit 0
        [[ ! -e $stop ]] || exit 0
        start=$SECONDS
        rc=0
        "${cmd[@]}" || rc=$?
        if (( rc != 0 && SECONDS - start < 15 )); then
            echo "Rapid council failure ($rc), stopping" >&2
            exit "$rc"
        fi
        ((number+=1))
    fi
    [[ ! -e $stop ]] || break
    sleep 10
done
