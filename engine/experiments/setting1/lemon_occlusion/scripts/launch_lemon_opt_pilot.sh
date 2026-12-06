#!/usr/bin/env bash
set -euo pipefail
job_root=$1
pair_code=$2
export job_root pair_code
run_one() {
    local gpu=$1 robot=$2 condition=$3 view=$4 first=$5 stop=$6
    python3 "$pair_code/env_run.py" lemon "$gpu" "$job_root/pilot_code/eval_lemon_occlusion_optimized.py" \
        --robot "$robot" --view "$view" --condition "$condition" --first "$first" --stop "$stop" \
        --smoke --label pilot_v1 > "$job_root/logs/pilot_v1.$robot.$condition.$view.log" 2>&1
}
export -f run_one
printf '%s\n' \
    '0 arx_r5 fixed_black single 0 8' '0 arx_r5 fixed_black dual 0 8' \
    '1 ur5e fixed_black single 0 8' '1 ur5e fixed_black dual 0 8' \
    '2 xarm7 fixed_black single 48 56' '2 xarm7 fixed_black dual 48 56' \
    '3 panda fixed_screen single 0 8' '3 panda fixed_screen dual 0 8' | xargs -n 6 -P 8 bash -c 'run_one "$@"' _
