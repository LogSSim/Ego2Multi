#!/bin/bash
set -euo pipefail
stage=/opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/status
printf 'training\n' > "$stage"
for (( poll=0; poll<450; poll++ )); do
  if grep -q '"state": "complete"' /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/training/status.json 2>/dev/null; then break; fi
  if ! pgrep -f '/opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130/train_red_flow.py --data /opt/ego2multi/workspace/data/humanego/red_block_bowl_flowmatching_20261130/replays_scale_matched' > /dev/null; then
    printf 'training failed\n' > "$stage"
    exit 1
  fi
  sleep 12
done
if ! grep -q '"state": "complete"' /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/training/status.json; then printf 'training incomplete\n' > "$stage"; exit 1; fi
printf 'evaluating\n' > "$stage"
for condition in fixed moved fixed_screen fixed_black; do
  result=/opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/evaluation/fix_right/"$condition"
  if test -s "$result/summary.json"; then continue; fi
  /opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python -u /opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130/evaluate_red_flow.py --old /opt/ego2multi/workspace/others/humanego/red_block_bowl_20261130/replay --new /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/recorded_new --manifest /opt/ego2multi/workspace/data/humanego/red_block_bowl_flowmatching_20261130/replays_scale_matched/manifest.json --calibration /opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json --reference-scene /opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene/reconstruction.json --checkpoint /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/training/policy.pt --out "$result" --layout fix_right --condition "$condition" > /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/scale_matched/logs/eval_"$condition".log 2>&1 || { printf 'evaluation failed\n' > "$stage"; exit 1; }
done
flock /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130/comparison.lock /opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python -u /opt/ego2multi/workspace/code/HumanEgo/red_block_bowl_flowmatching_20261130/summarize_red_comparison.py --root /opt/ego2multi/workspace/others/humanego/red_block_bowl_flowmatching_20261130
printf 'complete\n' > "$stage"
