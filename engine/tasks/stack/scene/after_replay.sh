#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
out="$1"
data='/opt/ego2multi/workspace/data/humanego/stack_blocks_20261201'
prep='/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python'
sim='/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python'
weights='/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/reference_metadata.json'
calibration='/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json'
reference='/opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene/reconstruction.json'
paper='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130'
prep_path='/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_20261130:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/stack_bowls:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/scripts:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130:/opt/ego2multi/workspace/code/HumanEgo/repo:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_51_20261130:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/dependencies:/opt/ego2multi/workspace/others/HumanEgo/runtime_matching'
sim_path='/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_20261130:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/stack_bowls:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/scripts:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130:/opt/ego2multi/workspace/code/HumanEgo/repo'
paper_path='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream/simulation:/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream/inference:/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream:/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130:/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_blocks_20261201:/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_20261130:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/stack_bowls:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/two_head_marker_ict:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/preours/ego_scene_v1:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/scripts:/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130:/opt/ego2multi/workspace/code/HumanEgo/repo:/opt/ego2multi/workspace/others/HumanEgo/runtime_matching'
cache='/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130/perception/hub'
export HF_HUB_OFFLINE=1 ULTRALYTICS_AUTOINSTALL=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
exec 9>"$out/training_pipeline.lock"
flock -n 9

while ! "$prep" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$out/replay/summary.json" 2>/dev/null; do
    sleep 15
done
qualification=$("$prep" - "$out" <<'PY'
from pathlib import Path
import json, sys
from transport import json_write
p=Path(sys.argv[1])
summary=json.loads((p/"replay/summary.json").read_text())
upload=json.loads((p/"upload_verified.json").read_text())
assert summary["complete"] and summary["total"] == upload["episode_count"]
assert [row["episode"] for row in summary["results"]] == [row["episode"] for row in upload["episodes"]]
assert summary["successes"] == sum(r["success"] for r in summary["results"])
qualifies = 100*summary["successes"] >= 95*summary["total"]
assert qualifies == summary["training_qualified"]
json_write(p/"training_decision.json",dict(qualified=qualifies,successes=summary["successes"],
               total=summary["total"],recorded_replay_gate=.95))
print("qualified" if qualifies else "below_threshold")
PY
)
printf '%s\n' "$qualification"
if [ "$qualification" != qualified ]; then
    exit 0
fi

train_ours() {
    export CUDA_VISIBLE_DEVICES=1
    PYTHONPATH="$sim_path" "$sim" -u prepare_stack_flow.py --out "$out" --metadata "$weights" \
        --calibration "$calibration" --reference-scene "$reference" --workers 7
    if ! test -s "$out/ours_training/policy.pt"; then
        PYTHONPATH="$sim_path" "$prep" -u '/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130/train_red_flow.py' \
            --data "$out/ours_input" --out "$out/ours_training" --scratch-metadata "$weights" --epochs 48 --batch 64
    fi
}

train_humanego() {
    mkdir -p "$out/yolo/clean" "$out/humanego_training"
    export YOLO_CONFIG_DIR="$out/yolo/clean"
    readarray -t gpus < <(printf '%s\n' 2 3 2 3 2 3)
    tasks=()
    for shard in "${!gpus[@]}"; do
        CUDA_VISIBLE_DEVICES="${gpus[shard]}" PYTHONPATH="$prep_path" \
            "$prep" -u clean_stack_humanego.py --data "$data" --out "$out" --cache "$cache" \
            --shards "${#gpus[@]}" --shard "$shard" > "$out/logs/clean_${shard}.log" 2>&1 &
        tasks+=("$!")
    done
    clean_failed=0
    for task in "${tasks[@]}"; do
        wait "$task" || clean_failed=1
    done
    test "$clean_failed" = 0
    PYTHONPATH="$paper_path" "$prep" -u prepare_stack_humanego.py --out "$out" --upstream "$paper/upstream"
    if ! test -s "$out/humanego_training/latest.pt"; then
        CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$paper_path" "$prep" -u "$paper/reproduce_humanego_lemon.py" \
            --upstream "$paper/upstream" --dataset "$out/humanego_input/cam0" train \
            --out "$out/humanego_training" --epochs 400 --workers 10
    fi
}

train_ours >> "$out/logs/ours_training.log" 2>&1 &
ours_pid=$!
train_humanego >> "$out/logs/humanego_training.log" 2>&1 &
human_pid=$!
train_failed=0
wait "$ours_pid" || train_failed=1
wait "$human_pid" || train_failed=1
test "$train_failed" = 0

manifest="$out/ours_input/manifest.json"
placements="$out/evaluation/placements.json"
PYTHONPATH="$sim_path" "$sim" -u stack_test_bank.py --replay "$out/replay" --manifest "$manifest" --out "$placements"
arguments=(--replay "$out/replay" --manifest "$manifest" --calibration "$calibration"
           --reference-scene "$reference" --placements "$placements")
for cond in fixed moved fixed_screen fixed_black; do
    tasks=()
    for layout in fix fix_right; do
        method=ours
        gpu=1
        if [ "$layout" = fix ]; then
            method=single_fix
            gpu=3
        fi
        target="$out/evaluation/$method/$cond"
        if ! test -s "$target/summary.json"; then
            CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$sim_path" "$sim" -u evaluate_stack_flow.py "${arguments[@]}" \
                --checkpoint "$out/ours_training/policy.pt" --layout "$layout" --condition "$cond" --out "$target" \
                >> "$out/logs/eval_${method}_${cond}.log" 2>&1 &
            tasks+=("$!")
        fi
    done
    target="$out/evaluation/humanego/$cond"
    if ! test -s "$target/summary.json"; then
        CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$paper_path" "$sim" -u evaluate_stack_humanego.py "${arguments[@]}" \
            --checkpoint "$out/humanego_training/latest.pt" --condition "$cond" --out "$target" \
            >> "$out/logs/eval_humanego_${cond}.log" 2>&1 &
        tasks+=("$!")
    fi
    eval_failed=0
    for task in "${tasks[@]}"; do
        wait "$task" || eval_failed=1
    done
    test "$eval_failed" = 0
done
"$prep" -u summarize_stack_models.py --out "$out"
