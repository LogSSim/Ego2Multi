#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
printf 'running release single 100\n' > bread_single_default.status
nice -n 10 '/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' -u '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream/simulation/scripts/evaluate.py' --mode single --profile production --seed 9001 --final --n 100 --workers 8 > bread_single_default.log 2>&1
stage=$?
printf 'single release controller %s\n' "$stage" > bread_single_default.exit
exit "$stage"
