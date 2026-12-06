#!/usr/bin/env bash
set -euo pipefail

run_root=/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/red
paired_code=/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202
workers=${1:-10}
gpu=${2:-0}

run_slice() {
    local first=$1 stop=$2 label log attempt=0
    printf -v label '%03d-%03d' "$first" "$stop"
    log="$run_root/logs/red_arx_train_data.$label.log"
    while [[ -e $log ]]; do
        attempt=$((attempt + 1))
        log="$run_root/logs/red_arx_train_data.$label.retry$attempt.log"
    done
    python3 "$paired_code/env_run.py" red "$gpu" "$run_root/scripts/prepare_red_arx_setting2.py" generate \
        --first "$first" --stop "$stop" > "$log" 2>&1
}

export run_root paired_code gpu
export -f run_slice
exec 9>"$run_root/data.lock"
flock -n 9
for first in $(seq 0 6 90); do
    printf '%s %s\n' "$first" "$((first + 6))"
done | xargs -r -n 2 -P "$workers" bash -c 'run_slice "$@"' _
python3 "$paired_code/env_run.py" red "$gpu" "$run_root/scripts/prepare_red_arx_setting2.py" collect
