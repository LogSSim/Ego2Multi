#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
runner='/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python'
score='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream/simulation/scripts/evaluate.py'
printf 'running smoke\n' > bread_pipeline.status
nice -n 12 "$runner" -u "$score" --profile production --seed 7777 --n 1 --workers 1 > bread_smoke.log 2>&1
test_status=$?
printf 'smoke %s\n' "$test_status" > bread_pipeline.status
if test "$test_status" -ne 0; then exit "$test_status"; fi
printf 'running official 100 and paper controller 40\n' > bread_pipeline.status
nice -n 12 "$runner" -u "$score" --profile production --seed 9001 --final --n 100 --workers 10 > bread_production.log 2>&1
test_status=$?
printf 'production %s\n' "$test_status" > bread_production.exit
if test "$test_status" -ne 0; then exit "$test_status"; fi
nice -n 12 "$runner" -u "$score" --profile production --seed 9001 --final --n 40 --workers 10 --set control.look_ahead_offset=25 --set control.policy_period=0.1 > bread_paper_d.log 2>&1
test_status=$?
printf 'paper_control %s\n' "$test_status" > bread_paper_d.exit
exit "$test_status"
