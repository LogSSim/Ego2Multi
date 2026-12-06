#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
export PYTHONPATH='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream'
export CUDA_VISIBLE_DEVICES=3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner='/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python'
adapter='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/reproduce_humanego_lemon.py'
printf 'preparing\n' > lemon_pipeline.status
if test ! -s '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_20261130/dataset.json'; then
    "$runner" -u "$adapter" --upstream '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream' --dataset '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_20261130' prepare --previous '/opt/ego2multi/workspace/others/humanego/1112_50_head_ICT_49train1val_20261119/dataset' --cleaned '/opt/ego2multi/workspace/others/humanego/1112_50_new_skill_1118_20261119/data/head/ours' > lemon_prepare.log 2>&1
    stage=$?
    if test "$stage" -ne 0; then printf 'prepare failed %s\n' "$stage" > lemon_pipeline.status; exit "$stage"; fi
fi
printf 'training\n' > lemon_pipeline.status
"$runner" -u "$adapter" --upstream '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream' --dataset '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_20261130' train --out '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/lemon_train' --normalization '/opt/ego2multi/workspace/others/humanego/1112_50_head_ICT_49train1val_20261119/runs/head_obj_ICT/normalization.json' > lemon_training.log 2>&1
stage=$?
printf 'training exit %s\n' "$stage" > lemon_pipeline.status
exit "$stage"
