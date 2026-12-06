#!/bin/bash
set -u
cd '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130' || exit 1
tier="$1"
printf 'waiting for checkpoint %s\n' "$tier" > "$tier.status"
if test "$tier" = lemon_cam0_final; then
    until grep -qx 'training exit 0' lemon_cam0_30hz_pipeline.status; do
        if grep -qE '^training exit [1-9]|^prepare failed' lemon_cam0_30hz_pipeline.status; then exit 2; fi
        sleep 15
    done
    gpus=(1 2 3)
    config=(--workers-per-gpu 11)
else
    until grep -qE '^EP 05[1-9]/400|^EP (0[6-9][0-9]|[1-4][0-9]{2})/400' lemon_cam0_30hz_training.log; do
        if grep -qE '^training exit [1-9]|^prepare failed' lemon_cam0_30hz_pipeline.status; then exit 2; fi
        sleep 12
    done
    gpus=(3)
    config=(--workers-per-gpu 2 --cell panda/rigid/fixed --cell panda/rigid/fixed_black)
fi
staging="$tier/checkpoint"
mkdir -p "$staging"
if test ! -s "$staging/latest.pt"; then
    cp --reflink=auto '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/lemon_cam0_30hz_train/latest.pt' "$staging/latest.tmp"
    mv "$staging/latest.tmp" "$staging/latest.pt"
fi
cp '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/lemon_cam0_30hz_train/config.json' '/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/lemon_cam0_30hz_train/dataset_stats.json' "$staging/"
'/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' - "$staging" <<'PY'
import json
from pathlib import Path
import sys
import torch
root = Path(sys.argv[1])
ckpt = torch.load(root / "latest.pt", map_location="cpu", weights_only=False)
epoch = ckpt["epoch"]
if ("final" in str(root) and epoch != 400) or epoch < 50:
    raise ValueError(f"Incorrect checkpoint epoch {epoch}")
(root/"epoch.json").write_text(json.dumps({"epoch": epoch}) + "\n")
PY
stage=$?
if test "$stage" -ne 0; then printf 'snapshot failed %s\n' "$stage" > "$tier.status"; exit "$stage"; fi
printf 'evaluating\n' > "$tier.status"
nice -n 12 '/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python' -u '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/run_humanego_paper_lemon_eval.py' --adapter '/opt/ego2multi/workspace/code/HumanEgo/humanego_paper_repro_20261130/eval_humanego_paper.py' --baseline-execution '/opt/ego2multi/workspace/others/humanego/embodied_camera_benchmark_20261130/baseline/execution.json' --checkpoint "$staging/latest.pt" --out "$tier" --trials 100 --gpus "${gpus[@]}" "${config[@]}" > "$tier.eval.log" 2>&1
stage=$?
printf 'evaluation exit %s\n' "$stage" > "$tier.status"
exit "$stage"
