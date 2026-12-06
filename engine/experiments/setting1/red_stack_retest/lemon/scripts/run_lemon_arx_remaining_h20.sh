#!/usr/bin/env bash
# Evaluate the remaining ARX R5 placements using the current paired Lemon checkpoints.
set -euo pipefail

root=$1
test "$(realpath "$root")" = "$root"
case "$root" in
    /opt/ego2multi/workspace/others/humanego/*/lemon) ;;
    *) exit 2 ;;
esac
runtime=/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202/env_run.py
entry="$root/scripts/eval_lemon_arx_setting1.py"
test -s "$root/arx_reset/reset.json"
mkdir -p "$root/logs"
exec 8>"$root/full_launch.lock"
flock -n 8

pids=()
gpu=0
for variant in tcp-direct pinch-direct pinch-adapted; do
    for span in "000 008" "008 025" "025 050" "050 075" "075 100"; do
        read -r first stop <<< "$span"
        name="$first-$stop"
        output="$root/$variant/arx_r5/$name"
        if test -s "$output/receipt.json"; then continue; fi
        if test -e "$output"; then
            mv "$output" "$output.incomplete-$(date +%s%N)"
        fi
        python3 "$runtime" lemon "$gpu" "$entry" evaluate \
            --reset "$root/arx_reset/reset.json" --variant "$variant" \
            --first "$((10#$first))" --stop "$((10#$stop))" --output "$output" \
            </dev/null >> "$root/logs/lemon_arx_${variant}_${name}.log" 2>&1 &
        pids+=("$!")
        gpu=$(( (gpu+1) % 4 ))
    done
done
status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then status=1; fi
done
printf '%s\n' "$status" > "$root/full_eval.exit"
exit "$status"
