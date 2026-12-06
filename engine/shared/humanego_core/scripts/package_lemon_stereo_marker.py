#!/usr/bin/env python3
"""Package the completed stereo checkpoints and one native held-out observation."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from lemon_multiview_data import ROOT, OUT, write_json, sha

sys.path.insert(0,str(OUT/'runtime_deps'))
import h5py

DEPLOY = ROOT/'deployment/lemon_stereo_marker_integration'


def pose(state):
    value = np.eye(4)
    columns = state[3:9].reshape(3,2)
    value[:3,:3] = np.column_stack([columns,np.cross(columns[:,0],columns[:,1])])
    value[:3,3] = state[:3]
    return value


def package(role):
    name = role+'_marker'
    run = OUT/'train'/role/'runs'/(role+'_stereo_rgbd_marker_2000ep')
    assert json.loads((run/'status.json').read_text())['epoch']==2000
    bundle = OUT/'deployment'/name
    bundle.mkdir(parents=True,exist_ok=True)
    for field in ['best.pt','config.json','model_config.json','normalization.json','split.json',
                  'metrics.json','status.json','dataset.json','provenance.json','input_sha256.json',
                  'learning_curves.png']:
        shutil.copy2(run/field,bundle/field)
    shutil.copytree(run/'source_snapshot',bundle/'source_snapshot',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for file in (DEPLOY/'bundle_template').iterdir():
        if file.is_file():shutil.copy2(file,bundle/file.name)
    rows = json.loads((OUT/'intake/sources.json').read_text())['episodes']
    test = json.loads((run/'split.json').read_text())['test']
    eligible = [r for r in rows if r['episode'] in test and Path(r['raw_path']).is_file()
                and (OUT/'intake/verified_sources'/(r['episode']+'.json')).is_file()]
    assert eligible,'No verified local native held-out source'
    row = sorted(eligible,key=lambda r:r['frames'])[0]
    with np.load(OUT/'data'/role/'episodes'/(row['episode']+'.npz'),allow_pickle=False) as z:
        valid = z['valid']
        choices = [i for i in range(len(valid)-8) if valid[i:i+9].all()]
        index = choices[len(choices)//3]
        state = z['state_action10'][index].copy()
        cameras = z['camera_state9'][index].copy()
        left_marker = np.linalg.inv(z['T_marker_camera'][index,0])
        canonical = dict(rgb=z['rgb'][index].copy(),depth_m=z['depth'][index].copy(),
                         current_state10=state,T_left_marker=left_marker,camera_state18=cameras)
        raw_expected = z['raw_rgb'][index].copy()
    with h5py.File(row['raw_path'],'r') as store:
        rgb = store['data'][role+'_left_rgb'][index]
        right = store['data'][role+'_right_rgb'][index]
        depth = store['data'][role+'_depth_m'][index]
    import cv2
    np.testing.assert_array_equal(np.stack([cv2.resize(v,(320,180),interpolation=cv2.INTER_AREA)
                                          for v in (rgb,right)]),raw_expected)
    fixed = json.loads((DEPLOY/'remote_baseline/calibration.lemon_close090_head_rgbd.json').read_text())
    prior = json.loads((DEPLOY/'remote_baseline/calibration.lemon_act_v2.json').read_text())
    camera = row['cameras'][role]
    calibration = dict(schema_version=1,convention='T_A_B maps B coordinates into A',
        translation_unit='metres',pose_point='URDF link_eef flange',
        dynamic_marker_camera=True,camera_role=role,
        marker_camera_mode='current_frame' if role=='head' else 'fixed_session',
        marker_transform_source='fixed_marker_base' if role=='head' else 'calibrated_camera',
        marker_id=0,marker_dictionary='DICT_APRILTAG_36h11',marker_size_m=.1,
        zed_serial=int(camera['serial']),camera_names=['zed_left','zed_right'],
        trained_camera_names=[role+'_left',role+'_right'],
        camera_matrix_original=camera['left']['K'],camera_matrix_left_original=camera['left']['K'],
        camera_matrix_right_original=camera['right']['K'],K_left=camera['left']['K'],K_right=camera['right']['K'],
        baseline_m=camera['stereo_baseline_m'],original_image_hw=[720,1280],model_image_hw=[180,320],fps=15,
        T_tcp_gripper=prior['T_tcp_gripper'],T_marker_base=prior['T_marker_base'],
        tool_mapping_mode=prior['tool_mapping_mode'],tool_calibration_measured=False,
        robot_arm_processing=True,synthetic_gripper=True,
        deployment_preprocessing_user_choice='humanego_lama_virtual_gripper_v1',
        robot_ip='example.invalid',gripper_open_position=850,gripper_closed_position=0,
        marker_base_calibration_source='/home/operator/Ego/policy/calibration.lemon_act_v2.json',
        marker_base_calibration_source_sha256=sha(DEPLOY/'remote_baseline/calibration.lemon_act_v2.json'),
        marker_snapshot_path=prior.get('marker_snapshot_path'),
        marker_snapshot_sha256=prior.get('marker_snapshot_sha256'))
    if role=='fix':
        calibration.update(T_base_zed=fixed['T_base_zed'],T_base_zed_left=fixed['T_base_zed'],
                           source_calibration=fixed['source_calibration'],
                           source_calibration_sha256=fixed['source_calibration_sha256'],
                           validation_status=fixed['validation_status'],
                           provisional_use_acknowledged=fixed['provisional_use_acknowledged'])
        left_right = np.eye(4);left_right[0,3]=camera['stereo_baseline_m']
        calibration['T_base_zed_right'] = (np.asarray(fixed['T_base_zed'])@left_right).tolist()
        base_left = np.asarray(fixed['T_base_zed'])
        marker_base = np.linalg.inv(base_left@left_marker)
    else:
        calibration.update(marker_base_calibration_mode='existing_ID0_100mm_desk_marker_snapshot',
                           marker_camera_pose_policy='must_detect_current_frame; no temporal fallback')
        marker_base = np.asarray(prior['T_marker_base'])
        base_left = np.linalg.inv(marker_base)@np.linalg.inv(left_marker)
    write_json(bundle/'calibration/deployment.json',calibration)
    raw = dict(rgb=rgb,rgb_right=right,depth_m=depth,current_state10=state,T_left_marker=left_marker)
    np.savez_compressed(bundle/'sample_input.npz',**canonical)
    np.savez_compressed(bundle/'sample_raw_input.npz',**raw)
    base_flange = np.linalg.inv(marker_base)@pose(state)@np.linalg.inv(np.asarray(prior['T_tcp_gripper']))
    viewer = dict(rgb=rgb,rgb_right=right,depth_m=depth,flange_xyz_m=base_flange[:3,3],
                  flange_rotation_matrix=base_flange[:3,:3],grasp_state=np.asarray(state[9]),
                  T_base_zed=base_left,T_head_marker=left_marker,visual_preprocessed=np.asarray(False))
    np.savez_compressed(bundle/'sample_viewer_input.npz',**viewer)
    metadata = dict(role=role,episode=row['episode'],frame_index=index,source_capture_sha256=row['sha256'],
                    native_source_verified=True,held_out_split='test',
                    source='offline_human_demonstration',robot_feedback_measured=False,
                    robot_base_pose='virtual transform of the saved marker grasp through the documented calibration',
                    training_finished_epochs=2000,best_epoch=json.loads((run/'status.json').read_text())['best_epoch'],
                    checkpoint_sha256=sha(bundle/'best.pt'),
                    visual_training='arm removal plus current-state virtual gripper',
                    visual_deployment='Frozen training DINO/SAM2/LaMa and per-eye current-state virtual gripper; robot-domain removal with aligned depth masks',
                    right_depth='correct native rectified stereo reprojection; zero holes')
    write_json(bundle/'package_metadata.json',metadata)
    return dict(role=role,bundle=str(bundle),sample=row['episode'],frame_index=index,
                checkpoint_sha256=metadata['checkpoint_sha256'])


if __name__=='__main__':
    print(json.dumps([package(role) for role in ['head','fix']],ensure_ascii=False))
