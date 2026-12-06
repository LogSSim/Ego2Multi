#!/usr/bin/env bash
# Run the isolated Lemon Setting 1 render, fit, and guarded-off evaluation.
set -euo pipefail

run=$1
bank=$2
paired_code=$3
train_script="$run/scripts/lemon_near_target_train.py"
eval_script="$run/scripts/eval_lemon_transfer_h20.py"
mkdir -p "$run/logs"
cd "$run"

python3 "$paired_code/env_run.py" lemon 0 "$train_script" render \
    --bank "$bank" --run "$run" --workers 20 > "$run/logs/render.log" 2>&1
python3 "$paired_code/env_run.py" lemon 0 "$train_script" manifest \
    --bank "$bank" --run "$run" > "$run/logs/manifest.log" 2>&1
python3 "$paired_code/env_run.py" lemon_train 0 "$train_script" train \
    --bank "$bank" --run "$run" > "$run/logs/train.log" 2>&1

python3 "$eval_script" campaign --output "$run/eval_smoothed" --methods ours \
    --model smoothed "$run/marker/policy.pt" "$bank/marker/manifest.json" \
    --gpus 0 1 2 3 --slots-per-gpu 8 --shard-size 25 > "$run/logs/eval_smoothed.log" 2>&1
