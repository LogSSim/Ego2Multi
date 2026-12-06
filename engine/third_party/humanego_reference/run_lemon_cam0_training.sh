#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
export PYTHONPATH='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream'
export CUDA_VISIBLE_DEVICES=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner='/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python'
adapter='/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/reproduce_humanego_lemon.py'
printf 'retiming\n' > lemon_cam0_30hz_pipeline.status
if test ! -s '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_cam0_30hz_20261130/dataset.json'; then
    "$runner" -u "$adapter" --upstream '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream' --dataset '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_cam0_30hz_20261130' retime --previous '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_20261130' > lemon_cam0_30hz_retime.log 2>&1
    stage=$?
    if test "$stage" -ne 0; then printf 'retime failed %s\n' "$stage" > lemon_cam0_30hz_pipeline.status; exit "$stage"; fi
fi
printf 'training\n' > lemon_cam0_30hz_pipeline.status
"$runner" -u "$adapter" --upstream '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/upstream' --dataset '/opt/ego2multi/workspace/data/humanego/humanego_paper_lemon_cam0_30hz_20261130' train --out '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/lemon_cam0_30hz_train' > lemon_cam0_30hz_training.log 2>&1
stage=$?
printf 'training exit %s\n' "$stage" > lemon_cam0_30hz_pipeline.status
exit "$stage"
