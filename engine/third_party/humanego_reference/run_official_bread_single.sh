#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
printf 'running paper single 100\n' > bread_single_paper.status
nice -n 10 '/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' -u '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream/simulation/scripts/evaluate.py' --mode single --profile production --seed 9001 --final --n 100 --workers 8 --set control.look_ahead_offset=25 --set control.policy_period=0.1 --set control.alpha_rot=0.5 > bread_single_paper.log 2>&1
stage=$?
printf 'single paper controller %s\n' "$stage" > bread_single_paper.exit
exit "$stage"
