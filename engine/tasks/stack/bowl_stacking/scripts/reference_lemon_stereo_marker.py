#!/usr/bin/env python3
"""Compute a reference directly with the frozen trainer model and saved camera states."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

parser=argparse.ArgumentParser()
parser.add_argument('--bundle',type=Path,required=True)
args=parser.parse_args()
root=args.bundle.resolve()
torch.set_num_threads(4)
sys.path.insert(0,str(root/'source_snapshot'))
from act_rgbd_standard_policy import StandardACTRGBD
saved=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
model=StandardACTRGBD(dict(saved['model_config'],vendor_path=str(root/'source_snapshot/act_official_vendor')),pretrained=False)
model.load_state_dict(saved['model'],strict=True)
model.eval()
stats=saved['stats']
with np.load(root/'sample_input.npz',allow_pickle=False) as z:
    state=z['current_state10'].astype(np.float32)
    camera=z['camera_state18'].astype(np.float32)
    state[:3]=(state[:3]-np.asarray(stats['pos_mean'],np.float32))/np.asarray(stats['pos_std'],np.float32)
    camera.reshape(2,9)[:,:3]=(camera.reshape(2,9)[:,:3]-np.asarray(stats['camera_mean'],np.float32).reshape(2,3))/np.asarray(stats['camera_std'],np.float32).reshape(2,3)
    data=dict(rgb=torch.from_numpy(z['rgb'].transpose(0,3,1,2).copy())[None].float()/255.,
              depth=torch.from_numpy(z['depth_m'].copy())[None],
              state=torch.from_numpy(np.r_[state,camera].copy())[None])
with torch.inference_mode():
    result=model(**data)['actions'][0].float().numpy()
assert result.shape==(8,10) and np.isfinite(result).all()
np.savez(root/'reference_prediction.npz',actions_normalized=result,state_normalized=data['state'].numpy())
print(json.dumps(dict(reference='frozen training model, FP32 CPU, persisted camera_state18',checkpoint_epoch=int(saved['epoch']),shape=list(result.shape))))
