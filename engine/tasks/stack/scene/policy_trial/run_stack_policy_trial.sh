#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0

out="$1"
original="$2"
optimized="$3"
data="$4"
code="$(dirname "$(realpath "$0")")"
stack="$(dirname "$code")"
project="$(dirname "$stack")"
shared="/opt/ego2multi/workspace/others/humanego"
prep="$shared/new_skill_1118/env/bin/python"
sim="/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python"
paper="$project/humanego_paper_repro_20261130"
red_flow="$project/red_block_bowl_flowmatching_20261130"
lemon="$project/lemon_right_rgbd_benchmark_20261130"
bowls="$project/stack_bowls_20261130"
cache="$shared/stack_bowls_20261130/perception/hub"
calibration="$shared/two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"
reference="$shared/camera_marker_rgb_20261126/realsense_1057/scene/reconstruction.json"
weights="$lemon/reference_metadata.json"
base_path="$code:$stack:$red_flow:$lemon/preours/two_head_marker_ict:$lemon/preours/ego_scene_v1"
base_path+=":$project/red_block_bowl_20261130:$bowls/preours/stack_bowls"
base_path+=":$bowls/preours/two_head_marker_ict:$bowls/preours/ego_scene_v1:$bowls/scripts:$bowls:$project/repo"
runtime="/opt/ego2multi/workspace/others/HumanEgo/runtime_matching"
prep_path="$base_path:$project/red_block_bowl_51_20261130:$bowls/dependencies:$runtime"
paper_path="$paper/upstream/simulation:$paper/upstream/inference:$paper/upstream:$paper:$base_path:$runtime"

export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 ULTRALYTICS_AUTOINSTALL=false WANDB_MODE=disabled
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0

cd "$out"
mkdir -p logs stage yolo/clean
exec 9>trial.lock
flock -n 9

state() {
    printf '%s\n' "$2" > "stage/$1.tmp"
    mv -f "stage/$1.tmp" "stage/$1"
}

logged() {
    log="$1"
    shift
    {
        printf '%q ' "$@"
        printf '\n'
        "$@"
    } >> "logs/$log.log" 2>&1
}

trial_flag=--allow-below-replay-threshold
logged inputs env PYTHONPATH="$base_path" "$prep" -u "$code/stack_trial_inputs.py" \
    --out "$out" --original "$original" --optimized "$optimized" "$trial_flag"

manifest="$out/ours_input/manifest.json"
placements="$out/evaluation/placements.json"
conditions=(fixed moved fixed_screen fixed_black)

fit_flow() {
    export CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$base_path"
    state ours "preparing physical replays"
    logged prepare_flow "$sim" -u "$code/prepare_stack_flow.py" --out "$out" --metadata "$weights" \
        --calibration "$calibration" --reference-scene "$reference" --workers 10 "$trial_flag"
    if [[ ! -s "$placements" ]]; then
        logged placements "$sim" -u "$stack/stack_test_bank.py" --replay "$out/replay" \
            --manifest "$manifest" --out "$placements"
    fi
    state ours "training 48 epochs"
    if [[ ! -s "$out/ours_training/policy.pt" ]]; then
        logged train_flow "$prep" -u "$red_flow/train_red_flow.py" --data "$out/ours_input" \
            --out "$out/ours_training" --scratch-metadata "$weights" --epochs 48 --batch 64
    fi
    state ours complete
}

fit_humanego() {
    state humanego "cleaning captured HEAD images"
    local gpus=(2 3 2 3 2 3)
    local tasks=() shard task rc=0
    for shard in "${!gpus[@]}"; do
        logged "clean_$shard" env CUDA_VISIBLE_DEVICES="${gpus[$shard]}" \
            YOLO_CONFIG_DIR="$out/yolo/clean" PYTHONPATH="$prep_path" \
            "$prep" -u "$code/clean_stack_humanego.py" --data "$data" --out "$out" --cache "$cache" \
            --shards "${#gpus[@]}" --shard "$shard" "$trial_flag" &
        tasks+=("$!")
    done
    for task in "${tasks[@]}"; do wait "$task" || rc=1; done
    [[ "$rc" == 0 ]]

    export CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$paper_path"
    state humanego "packaging 30 Hz camera-frame input"
    logged prepare_humanego "$prep" -u "$code/prepare_stack_humanego.py" --out "$out" \
        --upstream "$paper/upstream" "$trial_flag"
    state humanego "training 400 epochs"
    if [[ ! -s "$out/humanego_training/latest.pt" ]]; then
        logged train_humanego "$prep" -u "$paper/reproduce_humanego_lemon.py" --upstream "$paper/upstream" \
            --dataset "$out/humanego_input/cam0" train --out "$out/humanego_training" --epochs 400 --workers 10
    fi
    state humanego complete
}

state experiment training
(trap 'rc=$?; if (( rc )); then state ours "failed $rc"; fi' EXIT; fit_flow) &
flow_pid=$!
(trap 'rc=$?; if (( rc )); then state humanego "failed $rc"; fi' EXIT; fit_humanego) &
humanego_pid=$!
train_rc=0
wait "$flow_pid" || train_rc=1
wait "$humanego_pid" || train_rc=1
if (( train_rc )); then
    state experiment "training branch failed"
    exit "$train_rc"
fi

eval_args=(--replay "$out/replay" --manifest "$manifest" --placements "$placements"
           --calibration "$calibration" --reference-scene "$reference")

evaluate() {
    local method="$1" gpu="$2" condition target
    local layout=fix
    if [[ "$method" == ours ]]; then layout=fix_right; fi
    export CUDA_VISIBLE_DEVICES="$gpu"
    for condition in "${conditions[@]}"; do
        state "$method-eval" "$condition"
        target="$out/evaluation/$method/$condition"
        if [[ -s "$target/summary.json" ]]; then continue; fi
        if [[ "$method" == humanego ]]; then
            logged "eval_${method}_$condition" env PYTHONPATH="$paper_path" "$sim" -u \
                "$stack/evaluate_stack_humanego.py" "${eval_args[@]}" --condition "$condition" \
                --checkpoint "$out/humanego_training/latest.pt" --out "$target"
        else
            logged "eval_${method}_$condition" env PYTHONPATH="$base_path" "$sim" -u \
                "$stack/evaluate_stack_flow.py" "${eval_args[@]}" --layout "$layout" --condition "$condition" \
                --checkpoint "$out/ours_training/policy.pt" --out "$target"
        fi
    done
    state "$method-eval" complete
}

state experiment evaluating
evaluate ours 1 &
dual_pid=$!
evaluate humanego 2 &
baseline_pid=$!
evaluate single_fix 3 &
single_pid=$!
eval_rc=0
for pid in "$dual_pid" "$baseline_pid" "$single_pid"; do wait "$pid" || eval_rc=1; done
if (( eval_rc )); then
    state experiment "evaluation branch failed"
    exit "$eval_rc"
fi
logged audit env PYTHONPATH="$base_path" "$prep" -u "$stack/summarize_stack_models.py" --out "$out"
state experiment complete
