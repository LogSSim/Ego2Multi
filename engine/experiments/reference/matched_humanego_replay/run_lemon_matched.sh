#!/usr/bin/env bash
set -eu
cd '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202'
stage=prepare
status() {
    printf '%s\n' "$1" > pipeline.status.partial
    mv pipeline.status.partial pipeline.status
}
trap 'rc=$?; if test "$rc" -ne 0; then status "$stage failed ($rc)"; fi' EXIT
status "prepare running"
'/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' '-u' '/opt/ego2multi/workspace/code/HumanEgo/matched_humanego_replay_20261202/matched_humanego_replay.py' '--config' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/lemon.json' 'prepare' '--workers' '24' >> prepare.log 2>&1
stage=train
status "train running"
env CUDA_VISIBLE_DEVICES=3 '/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python' '-u' '/opt/ego2multi/workspace/code/HumanEgo/matched_humanego_replay_20261202/matched_humanego_replay.py' '--config' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/lemon.json' 'train' '--epochs' '48' '--out' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/training' >> training.log 2>&1
stage=evaluate
status "evaluate running"
'/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' '-u' '/opt/ego2multi/workspace/code/HumanEgo/matched_humanego_replay_20261202/run_humanego_paper_lemon_eval.py' '--adapter' '/opt/ego2multi/workspace/code/HumanEgo/matched_humanego_replay_20261202/evaluate_matched_lemon.py' '--baseline-execution' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/paired_cells.json' '--checkpoint' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/training/latest.pt' '--out' '/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202/evaluation' '--gpus' '0' '1' '2' '3' '--workers-per-gpu' '4' '--trials' '100' >> evaluation.log 2>&1
status "complete"
