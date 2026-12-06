#!/usr/bin/env bash
set -uo pipefail

run_root=/opt/ego2multi/workspace/others/humanego/setting1_aligned_20261203/red
paired_code=/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202
gpu1_workers=${1:-10}
gpu3_workers=${2:-4}

run_shard() {
    local gpu=$1 robot=$2 condition=$3 view=$4 first=$5 stop=$6 label cell out log attempt=0
    printf -v label '%03d-%03d' "$first" "$stop"
    cell=$run_root/full/$robot/$condition/$view
    out=$cell/$label
    log=$run_root/logs/full.$robot.$condition.$view.${out##*/}.log
    while [[ -e $out || -e $log ]]; do
        if [[ -s $out/receipt.json ]]; then
            return 0
        fi
        attempt=$((attempt + 1))
        out=$cell/$label.retry$attempt
        log=$run_root/logs/full.$robot.$condition.$view.${out##*/}.log
    done
    python3 "$paired_code/env_run.py" red "$gpu" "$run_root/scripts/eval_red_setting1_aligned.py" \
        --robot "$robot" --condition "$condition" --view "$view" --first "$first" --stop "$stop" --output "$out" \
        > "$log" 2>&1
}

run_gpu() {
    local gpu=$1 cap=$2 index=0 range start stop robot condition view slot
    local group_count=$((gpu1_workers + gpu3_workers))
    for range in 0:24 24:48 48:72 72:100; do
        IFS=: read -r start stop <<< "$range"
        for condition in fixed moved fixed_screen fixed_black; do
            for robot in xarm7 panda ur5e arx_r5; do
                for view in single dual; do
                    slot=$((index % group_count))
                    if [[ $gpu == 1 && $slot -lt $gpu1_workers ]] || [[ $gpu == 3 && $slot -ge $gpu1_workers ]]; then
                        printf '%s\n' "$gpu $robot $condition $view $start $stop"
                    fi
                    index=$((index + 1))
                done
            done
        done
    done | xargs -r -n 6 -P "$cap" bash -c 'run_shard "$@"' _
}

if [[ $gpu1_workers -lt 1 || $gpu3_workers -lt 0 ]]; then
    printf '%s\n' 'Expected positive GPU1 concurrency and nonnegative GPU3 concurrency' >&2
    exit 2
fi

export run_root paired_code
export -f run_shard
exec 9>"$run_root/full.lock"
flock -n 9 || exit 2
run_gpu 1 "$gpu1_workers" &
worker1=$!
if [[ $gpu3_workers -gt 0 ]]; then
    run_gpu 3 "$gpu3_workers" &
    worker3=$!
fi
status=0
wait "$worker1" || status=1
if [[ -n ${worker3:-} ]]; then
    wait "$worker3" || status=1
fi
exit "$status"
