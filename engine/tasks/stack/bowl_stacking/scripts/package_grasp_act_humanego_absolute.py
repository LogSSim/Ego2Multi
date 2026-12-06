#!/usr/bin/env python3
"""Package the completed absolute RGB ACT and its frozen visual runtime."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'our_data/policy_data/act_training'
RUN = BASE/'nn_v5_humanego_rgb_absolute_clean_2000'
OUT = BASE/'deploy_act_grasp_nn_v5_humanego_rgb_absolute_2000'
REMOTE = '/home/operator/Ego/policy/'+OUT.name


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def link(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if sha(source)!=sha(destination):
            raise ValueError(f'Existing bundle member differs: {destination}')
    else:
        os.link(source.resolve(),destination)


def main():
    torch.set_num_threads(4)
    status=json.loads((RUN/'status.json').read_text())
    assert status['status']=='complete' and status['epoch']==2000 and status['best_epoch']==1240
    OUT.mkdir(exist_ok=True)
    link(RUN/'best.pt',OUT/'best.pt')
    for name in ('config.json','model_config.json','normalization.json','metrics.json',
                 'status.json','split.json','dataset.json','provenance.json','input_sha256.json',
                 'absolute_contract_qa.json','visual_contract_qa.json'):
        shutil.copy2(RUN/name,OUT/name)
    shutil.copytree(RUN/'source_snapshot',OUT/'source_snapshot',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    provenance=json.loads((RUN/'provenance.json').read_text())
    for name,expected in provenance['source_sha256'].items():
        assert sha(OUT/'source_snapshot'/name)==expected,name
    runtime=ROOT/'deployment/humanego_absolute_rgb'
    if runtime.is_dir():
        shutil.copytree(runtime,OUT,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    integration=ROOT/'deployment/humanego_absolute_integration'
    if integration.is_dir():
        shutil.copytree(integration,OUT,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    calibration=BASE/'deploy_act_grasp_nn_v5_zed_rgb_2000/calibration'
    shutil.copytree(calibration,OUT/'calibration',dirs_exist_ok=True)
    path=OUT/'calibration/deployment.json'
    geometry=json.loads(path.read_text())
    geometry.update(source_calibration=REMOTE+'/calibration/extrinsics_zed.yaml',
                    camera_extrinsics_model_input=False,
                    calibration_role='fixed projection configuration for current-state virtual gripper, not neural input')
    write(path,geometry)
    # Preserve Hugging Face cache lookup layout with ordinary hard-linked files.
    # Dereference source cache symlinks so the release has no external targets.
    cache=ROOT/'preours/post_cache/hub'
    repositories=('models--IDEA-Research--grounding-dino-tiny',
                  'models--facebook--sam2-hiera-tiny','models--Carve--LaMa-ONNX')
    for repository in repositories:
        for path in sorted((cache/repository).rglob('*')):
            if path.is_file() and ('refs' in path.relative_to(cache).parts or
                                   'snapshots' in path.relative_to(cache).parts):
                link(path,OUT/'preours/post_cache/hub'/path.relative_to(cache))
    snapshot=OUT/'source_snapshot'
    sys.path.insert(0,str(snapshot))
    from train_our_data_act_humanego_rgb_absolute import read_rgb_episode,RGBAbsoluteEpisodeDataset
    from act_rgb_absolute_policy import ACTRGBAbsolutePolicy,decode_absolute_actions,rotation6_to_matrix
    saved=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
    config,stats=saved['config'],saved['stats']
    assert saved['epoch']==1240 and config['action_encoding']=='absolute_base_flange'
    assert not config['use_depth'] and not config['use_camera_extrinsics']
    write(OUT/'runtime_contract.json',config['visual_preprocessing_contract'])
    split=json.loads((OUT/'split.json').read_text())
    episode=split['test'][0]
    prepared=BASE/'prepared_humanego_object_rgb/episodes'/f'{episode}.npz'
    data=read_rgb_episode(prepared,config['image_size'],config['visual_variant'])
    dataset=RGBAbsoluteEpisodeDataset([data],config,stats)
    _,row=dataset.samples[0]
    sample=dataset[0]
    state=data['state_action10'][row]
    observation=dict(flange_xyz_m=state[:3],flange_rotation_matrix=rotation6_to_matrix(state[3:9]).astype(np.float32),
                     grasp_state=np.uint8(state[9]),T_base_zed=np.asarray(geometry['T_base_zed'],np.float64))
    np.savez_compressed(OUT/'sample_input.npz',rgb=data['rgb'][row],**observation)
    frame_index=int(data['frame_index'][row])
    raw_path=ROOT/'our_data/policy_data/grasp'/episode/'frames'/f'{frame_index:06d}.npz'
    with np.load(raw_path,allow_pickle=False) as source:
        raw_rgb=source['zed_left_rgb'].copy()
    assert raw_rgb.shape==(720,1280,3) and raw_rgb.dtype==np.uint8
    np.savez_compressed(OUT/'sample_raw_input.npz',rgb=raw_rgb,**observation)
    model_config=dict(saved['model_config'],vendor_path=str(snapshot/'act_official_vendor'))
    model=ACTRGBAbsolutePolicy(model_config,pretrained=False).float().cpu().eval()
    model.load_state_dict(saved['model'],strict=True)
    rgb=sample['rgb'][None].float()/255.
    normalized_state=sample['state'][None].float()
    with torch.inference_mode():
        output=model(rgb,normalized_state)['actions'][0].numpy()
    physical=decode_absolute_actions(output,stats,project_rotation=True)
    np.savez_compressed(OUT/'reference_prediction.npz',actions_normalized=output,
        actions_physical=physical,flange_xyz_m=physical[:,:3],
        flange_rotation_matrix=rotation6_to_matrix(physical[:,3:9]).astype(np.float32),
        state_normalized=normalized_state.numpy(),rgb_normalized=rgb.numpy())
    write(OUT/'sample_metadata.json',dict(episode=episode,split='test',prepared_row=int(row),
        frame_index=frame_index,time_s=float(data['time_s'][row]),
        processed_episode_sha256=sha(prepared),raw_frame_sha256=sha(raw_path),
        sample_input='already processed training-domain RGB; predict_preprocessed only',
        sample_raw_input='original full-resolution human demonstration, not a real robot image',
        input_state='same-frame human-derived causal flange proxy, not actual robot feedback',
        reference='frozen training model, zero-z prior, CPU FP32; independent of deployment wrapper'))
    write(OUT/'package_metadata.json',dict(schema_version=1,name=OUT.name,
        source_run=str(RUN),remote_directory=REMOTE,checkpoint_epoch=1240,trained_epochs=2000,
        checkpoint_sha256=sha(RUN/'best.pt'),action_encoding='absolute_base_flange',
        output_reference_frame='robot_base',state_dim=10,horizon=8,
        use_depth=False,use_camera_extrinsics=False,visual_alignment_required=True,
        visual_preprocessing_id=config['visual_variant'],source_snapshot_provenance_verified=True,
        current_training_state_is_measured_robot_feedback=False,
        hardware_connections=0,robot_commands_sent=False))
    print(json.dumps(dict(status='assets_ready',directory=str(OUT),checkpoint_epoch=1240,
                          checkpoint_sha256=sha(OUT/'best.pt')),indent=2))


if __name__=='__main__':
    main()
