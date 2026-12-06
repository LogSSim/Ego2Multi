#!/usr/bin/env bash
# Fit the paired Lemon policy and compare four native bodies on the fixed bank.
set -euo pipefail

if (( $# != 1 )); then
    printf '%s\n' 'Usage: bash run_lemon_setting1_pinch.sh /opt/ego2multi/workspace/others/humanego/lemon_setting1_pinch_20261203' >&2
    exit 2
fi

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
run="$(realpath -m "$1")"
paired=/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202
previous=/opt/ego2multi/workspace/others/humanego/lemon_setting1_target_smooth_20261203
source=/opt/ego2multi/workspace/data/humanego/lemon_setting1_target_smooth_20261203/lemon/free/marker

case "$run" in
    /opt/ego2multi/workspace/others/humanego/lemon_setting1_pinch_*) ;;
    *) printf '%s\n' 'Expected a new Lemon Setting 1 run directory under /opt/ego2multi/workspace/others/humanego.' >&2; exit 2 ;;
esac

test -f "$source/manifest.json"
test -f "$previous/marker/policy.pt"
test -f "$paired/env_run.py"
mkdir -p "$run/logs"
cd "$run"
exec 8>"$run/pipeline.lock"
flock -n 8

python3 "$paired/env_run.py" lemon_train 0 "$scripts/lemon_train_canonical_pinch.py" \
    --source "$source" --out "$run" >> "$run/logs/train.log" 2>&1
test -f "$run/training_complete.json"

evaluation="$run/eval_fixed"
options=(
    --output "$evaluation"
    --robots xarm7 aloha2 panda ur5e --methods ours --conditions fixed --controllers guard-off
    --shard-size 25 --gpus 0 1 2 3 --slots-per-gpu 4
    --model tcp-direct "$previous/marker/policy.pt" "$source/manifest.json"
    --model pinch-direct "$run/marker/policy.pt" "$run/marker_data/manifest.json"
    --model pinch-adapted "$run/marker/policy.pt" "$run/marker_data/manifest.json"
)
python3 "$scripts/eval_lemon_canonical_transfer.py" campaign "${options[@]}" >> "$run/logs/eval.log" 2>&1

test -s "$evaluation/per_body.csv"
test -s "$evaluation/pooled.csv"
printf '%s\n' "$evaluation/per_body.csv" "$evaluation/pooled.csv"
