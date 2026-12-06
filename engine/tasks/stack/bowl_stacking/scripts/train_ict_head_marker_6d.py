#!/usr/bin/env python3
"""Head-left / marker-action ICT using the same verified 2000-epoch engine.

The paired fixed-camera object SE(3) labels are shared in the common marker
frame. Current head-camera SE(3) and gripper-in-camera SE(3) form a fourth token.
"""
from pathlib import Path
import shutil

import train_ict_fix_left_6d as engine
from ict_head_6d_data import load_datasets as head_datasets
from prepare_ict_object_6d import digest


ORIGINAL_CONFIG = engine.base_config
ROOT = Path(__file__).resolve().parents[1]


def head_config(args):
    config = ORIGINAL_CONFIG(args)
    adapters = [Path(__file__), ROOT/'scripts/ict_head_6d_data.py']
    config.update(camera_names=['head_left'], training_camera_role='head', deployment_camera_role='fix',
        input_reference_frame='desk_marker', output_reference_frame='desk_marker',
        action_encoding='absolute_marker_grasp', pose_point='marker grasp center, not robot flange',
        entity_order=['gripper', 'ring (anchor)', 'lemon', 'head camera', 'padding'],
        object_pose_source='paired FIX RGB-D full SE3 in shared desk-marker frame, reused without recomputing actions',
        camera_marker_relation_in_input=True, camera_token_type_id=5,
        camera_relation='T_marker_head and inverse(T_marker_head) @ T_marker_grasp, both full SE3',
        observation_pairing='original paired capture; not hardware exposure sync; object pose masked above 100ms exposure skew',
        spotlight_requires_anchor_in_image=True,
        deployment_frontend_requires='fixed left RGB plus metric depth and current marker/camera/base calibration, as previously requested',
        head_adapter_sha256={str(p.relative_to(ROOT)):digest(p)for p in adapters},
        differences_from_released_config=['ZED Head left instead of Aria; fixed camera used at deployment per user configuration',
            '8-step horizon for previous ACT comparison instead of 50',
            'marker grasp actions from older ours data', 'extra current-camera SE3/relation token',
            'paired FIX-derived geometric object SE3', 'no image/target temporal augmentation',
            'missing or out-of-image anchor spotlight disabled'])
    return config


def load_head_datasets(old_root, pose_root, config, output=None):
    result = head_datasets(old_root, pose_root, config, output)
    if output:
        snapshot = Path(output)/'source_snapshot/scripts'
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in ['train_ict_head_marker_6d.py', 'ict_head_6d_data.py']:
            shutil.copy2(ROOT/'scripts'/name, snapshot/name)
    return result


if __name__ == '__main__':
    # The shared trainer has no frame-specific mathematics in its optimizer,
    # ODE sampler, evaluation or checkpoint selection. Inject only its two
    # explicit experiment-specific interfaces; do not modify the FIX source.
    engine.base_config = head_config
    engine.load_datasets = load_head_datasets
    engine.main()
