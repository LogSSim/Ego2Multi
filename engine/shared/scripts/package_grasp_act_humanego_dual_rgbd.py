#!/usr/bin/env python3
"""Package frozen dual-view RGB-D ACT weights, calibration and reference inputs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
RUN = BASE / 'nn_v5_humanego_dual_rgbd_2000'
DATA = BASE / 'prepared_humanego_dual_rgbd'
OUT = BASE / 'deploy_act_grasp_nn_v5_humanego_dual_rgbd_2000'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f'Existing file differs: {target}')
    else:
        os.link(source.resolve(), target)


def main():
    torch.set_num_threads(4)
    status = json.loads((RUN / 'status.json').read_text())
    assert status['status'] == 'complete' and status['epoch'] == 2000
    OUT.mkdir(exist_ok=True)
    link(RUN / 'best.pt', OUT / 'best.pt')
    for name in ('config.json', 'model_config.json', 'normalization.json', 'metrics.json',
                 'status.json', 'split.json', 'dataset.json', 'provenance.json', 'input_sha256.json'):
        shutil.copy2(RUN / name, OUT / name)
    shutil.copytree(RUN / 'source_snapshot', OUT / 'source_snapshot', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative, expected in json.loads((RUN / 'provenance.json').read_text())['source_sha256'].items():
        assert sha(OUT / 'source_snapshot' / relative) == expected, relative
    visual = OUT / 'source_snapshot/visual_preprocessing/preprocess'
    visual.mkdir(parents=True, exist_ok=True)
    for name in ('EmbodimentCleanRGB.py',):
        shutil.copy2(ROOT / 'preprocess' / name, visual / name)
    for name in ('prepare_humanego_dual_rgbd.py', 'stereo_rgbd_utils.py'):
        shutil.copy2(ROOT / 'scripts' / name, OUT / 'source_snapshot' / name)
    shutil.copy2(ROOT / 'scripts/stereo_rgbd_utils.py', OUT / 'stereo_rgbd_utils.py')
    shutil.copy2(ROOT / 'deployment/humanego_absolute_rgb/bootstrap_runtime.py', OUT / 'bootstrap_runtime.py')
    shutil.copy2(DATA / 'runtime_contract.json', OUT / 'runtime_contract.json')
    shutil.copy2(DATA / 'preparation_report.json', OUT / 'preparation_report.json')
    # Share immutable assets locally using hard links, preserving portable files.
    cache = ROOT / 'preours/post_cache/hub'
    for repo in ('models--IDEA-Research--grounding-dino-tiny',
                 'models--facebook--sam2-hiera-tiny', 'models--Carve--LaMa-ONNX'):
        for path in sorted((cache / repo).rglob('*')):
            if path.is_file() and ('refs' in path.relative_to(cache).parts or
                                   'snapshots' in path.relative_to(cache).parts):
                link(path, OUT / 'preours/post_cache/hub' / path.relative_to(cache))
    source_cal = ROOT / 'our_data/policy_data/right_calibration_20261028'
    right = yaml.safe_load((source_cal / 'extrinsics_zed_right.yaml').read_text())
    for path in source_cal.glob('*.yaml'):
        (OUT / 'calibration').mkdir(exist_ok=True)
        shutil.copy2(path, OUT / 'calibration' / path.name)
    saved = torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True)
    assert saved['epoch'] == status['best_epoch']
    config, stats = saved['config'], saved['stats']
    assert config['use_depth'] and config['camera_names'] == ['zed_left', 'zed_right']
    assert config['state_dim'] == 28 and config['horizon'] == 8
    split = json.loads((OUT / 'split.json').read_text())
    episode = split['test'][0]
    prepared = DATA / 'episodes' / (episode + '.npz')
    sys.path.insert(0, str(OUT / 'source_snapshot'))
    from train_our_data_act_rgb_standard import read_rgb_episode, RGBEpisodeDataset
    from act_rgbd_standard_policy import StandardACTRGBD
    from train_our_data_act import rotation_decode
    data = read_rgb_episode(prepared, config['image_size'], 'nn_v5', True)
    dataset = RGBEpisodeDataset([data], config, stats)
    _, row = dataset.samples[0]
    sample = dataset[0]
    with np.load(prepared, allow_pickle=False) as source:
        kl = source['original_camera_matrix']
        tl = source['T_base_zed']
        tool = source['T_flange_pinch_open']
        camera18 = source['camera_state9'][row]
        depth = source['depth'][row]
        mask = source['arm_removal_mask'][row]
    geometry = dict(schema_version=1, convention='T_A_B maps B coordinates into A',
        camera_names=['zed_left', 'zed_right'],
        camera_matrix_left_original=kl.tolist(), camera_matrix_right_original=right['camera']['K'],
        T_base_zed_left=tl.tolist(), T_base_zed_right=right['T_base_zed_right'],
        # Aliases let the existing single-camera viewer use the left optical frame.
        T_base_zed=tl.tolist(), camera_matrix_original=kl.tolist(),
        T_flange_pinch_open=tool.tolist(), original_image_hw=[720, 1280], model_image_hw=[180, 320],
        camera={'serial':'19518649','K':kl.tolist(),'image_size':[1280,720]},
        zed_serial=19518649, baseline_m=0.06284166127443314,
        right_depth_source='derived from left metric optical-Z using K_left, K_right, baseline; native z-buffer',
        output_reference_frame='robot_base', pose_point='URDF link_eef flange', units='meters',
        tool_mapping_mode='fixed_open_nominal_URDF', binary_state_tool_compensation=False,
        camera_extrinsics_model_input=True,
        right_calibration_validation_status=right.get('validation_status'),
        source_left_calibration='Oct22; unchanged camera confirmed by user',
        source_right_calibration='Oct28 right rectified optical hand-eye calibration')
    write(OUT / 'calibration/deployment.json', geometry)
    state = data['state_action10'][row]
    rotation = rotation_decode(torch.from_numpy(state[None]))[0].numpy()
    observation = dict(flange_xyz_m=state[:3], flange_rotation_matrix=rotation,
                       grasp_state=np.uint8(state[9]), current_state10=state,
                       camera_state18=camera18, T_base_zed=tl)
    np.savez_compressed(OUT / 'sample_input.npz', rgb=data['rgb'][row], depth=depth,
                        arm_removal_mask=mask, **observation)
    frame_index = int(data['frame_index'][row])
    raw_episode = ROOT / 'our_data/policy_data/grasp' / episode
    rows = [json.loads(line) for line in (raw_episode / 'frames.jsonl').read_text().splitlines() if line.strip()]
    raw_path = raw_episode / rows[row]['file']
    with np.load(raw_path, allow_pickle=False) as raw:
        np.savez_compressed(OUT / 'sample_raw_input.npz', zed_left_rgb=raw['zed_left_rgb'],
            zed_right_rgb=raw['zed_right_rgb'], zed_depth_m=raw['zed_depth_m'],
            rgb=raw['zed_left_rgb'], rgb_right=raw['zed_right_rgb'], depth_m=raw['zed_depth_m'],
            **observation)
    model_config = dict(saved['model_config'], vendor_path=str(OUT / 'source_snapshot/act_official_vendor'))
    model = StandardACTRGBD(model_config, pretrained=False).float().cpu().eval()
    model.load_state_dict(saved['model'], strict=True)
    with torch.inference_mode():
        prediction = model(sample['rgb'][None].float()/255., sample['state'][None].float(),
                           sample['depth'][None].float())['actions'][0].numpy()
    physical = prediction.copy()
    physical[:, :3] = physical[:, :3] * np.asarray(stats['pos_std']) + np.asarray(stats['pos_mean'])
    rotations = rotation_decode(torch.from_numpy(physical)).numpy()
    np.savez_compressed(OUT / 'reference_prediction.npz', actions_normalized=prediction,
        actions_physical=physical, flange_xyz_m=physical[:, :3], flange_rotation_matrix=rotations,
        state_normalized=sample['state'][None].numpy())
    write(OUT / 'sample_metadata.json', dict(episode=episode, split='test', prepared_row=int(row),
        frame_index=frame_index, time_s=float(data['time_s'][row]), raw_frame_sha256=sha(raw_path),
        processed_episode_sha256=sha(prepared), sample_input='already preprocessed; offline/reference entry only',
        sample_raw_input='raw synchronized human demonstration, not real robot observation',
        reference='independent frozen training model; CPU FP32 zero-z prior'))
    write(OUT / 'package_metadata.json', dict(schema_version=1, name=OUT.name,
        checkpoint_epoch=int(saved['epoch']), training_epochs=2000, checkpoint_sha256=sha(OUT / 'best.pt'),
        camera_names=config['camera_names'], state_dim=28, action_dim=10, horizon=8,
        use_depth=True, action_encoding='absolute_base_flange', source_run=str(RUN),
        remote_directory='/home/operator/Ego/policy/' + OUT.name,
        preprocessing_contract=sha(OUT / 'runtime_contract.json'),
        hardware_connections=0, robot_commands_sent=False))
    print(json.dumps(dict(status='assets_ready', directory=str(OUT), checkpoint_epoch=int(saved['epoch']))))


if __name__ == '__main__':
    main()
