#!/usr/bin/env bash
set -euo pipefail
calibration_root=$1
code_root=$2
arx_cache=$3
frozen_runner=$4
campaign=$5

run_slice() {
    local gpu=$1 first=$2 stop=$3 shard
    printf -v shard '%03d-%03d' "$first" "$stop"
    python3 "$code_root/env_run.py" red "$gpu" "$frozen_runner/run_red_r5_matched.py" \
        ours fixed --first "$first" --stop "$stop" --arx-cache "$arx_cache" \
        --output "$calibration_root/learned/$campaign/$shard" \
        > "$calibration_root/logs/learned.$campaign.$shard.log" 2>&1
}
export calibration_root code_root arx_cache frozen_runner campaign
export -f run_slice
printf '%s\n' '0 0 16' '1 16 32' '2 32 48' '3 48 64' '0 64 80' '1 80 100' \
    | xargs -n 3 -P 6 bash -c 'run_slice "$@"' _
