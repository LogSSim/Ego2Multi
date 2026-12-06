#!/usr/bin/env python3
"""Package the completed 1112_50 ours ACTs with per-frame object positions with their exact input contracts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'our_data/1112_50_act_ours_targets_v1'
DATA = ROOT / 'our_data/1112_50_marker'
TEMPLATE = ROOT / 'deployment/skill_marker_ours_targets_integration/bundle_template'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def pose(state):
    result = np.eye(4)
    result[:3, :2] = state[3:9].reshape(3, 2)
    result[:3, 2] = np.cross(result[:3, 0], result[:3, 1])
    result[:3, 3] = state[:3]
    return result


def geometry(name, role):
    with np.load(DATA / 'geometry' / name / role / 'geometry.npz', allow_pickle=False) as z:
        fields = ['T_fix_marker', 'T_primary_backup', 'T_head_marker']
        fields += [f'native_{role}_tag{tag}_corners_px' for tag in (0, 1)]
        return {k: z[k].copy() for k in fields}


def marker_masks(g, role, index):
    masks = []
    for eye in (0, 1):
        native = np.zeros((720, 1280), np.uint8)
        for tag in (0, 1):
            corners = g[f'native_{role}_tag{tag}_corners_px'][index, eye]
            if np.isfinite(corners).all():
                cv2.fillConvexPoly(native, np.rint(corners).astype(np.int32), 255)
        native = cv2.dilate(native, np.ones((5, 5), np.uint8))
        masks.append((cv2.resize(native, (320, 180), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255)
    return np.stack(masks)


def package(mode):
    role = 'head' if mode == 'head_marker' else 'fix'
    run = TRAIN / 'runs' / mode
    status = json.loads((run / 'status.json').read_text())
    if status.get('status') != 'complete' or status['epoch'] != 2000:
        raise ValueError('Training is not complete: ' + mode)
    bundle = TRAIN / 'deployment' / mode
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ['best.pt', 'config.json', 'model_config.json', 'normalization.json',
                 'split.json', 'metrics.json', 'status.json', 'dataset.json',
                 'provenance.json', 'input_sha256.json']:
        source, target = run / name, bundle / name
        if not target.exists():
            shutil.copy2(source, target)
        if sha(source) != sha(target):
            raise ValueError('Existing package differs from training: ' + name)
    shutil.copytree(run / 'source_snapshot', bundle / 'source_snapshot', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    provenance = json.loads((bundle / 'provenance.json').read_text())
    for path, expected in provenance['source_sha256'].items():
        if sha(bundle / 'source_snapshot' / path) != expected:
            raise ValueError('Frozen training source mismatch: ' + path)
    for path in TEMPLATE.iterdir():
        if path.is_file():
            shutil.copy2(path, bundle / path.name)
    helpers = bundle / 'deployment_helpers'
    helpers.mkdir(exist_ok=True)
    shutil.copy2(ROOT / 'scripts/stereo_rgbd_utils.py', helpers / 'stereo_rgbd_utils.py')
    write(helpers / 'provenance.json', {
        'source_sha256': {'stereo_rgbd_utils.py': sha(helpers / 'stereo_rgbd_utils.py')},
        'purpose': 'Native calibrated right-depth reprojection used by skill_marker_visual.py',
        'training_source_snapshot_unchanged': True})
    split = json.loads((run / 'split.json').read_text())
    # Use a training recording for physical table calibration; a validation
    # recording supplies the visual example. Test metrics are not recomputed.
    reference_name = sorted(split['train'])[0]
    calibration_geometry = geometry(reference_name, 'fix')
    cal_source = TRAIN / 'fix_robot/calibration/deployment.json'
    fixed = json.loads(cal_source.read_text())
    base_fix = np.asarray(fixed['T_base_zed'], np.float64)
    tool = np.asarray(fixed['T_tcp_gripper'], np.float64)
    base_marker = base_fix @ calibration_geometry['T_fix_marker']
    name = split['validation'][0]
    camera = json.loads((DATA / 'converted' / name / 'metadata.json').read_text())['cameras'][role]
    g = geometry(name, role)
    with np.load(TRAIN / mode / 'episodes' / (name + '.npz'), allow_pickle=False) as z:
        valid = z['valid']
        choices = [i for i in range(len(valid) - 8) if valid[i:i + 9].all()]
        index = choices[len(choices) // 3]
        state = z['state_action10'][index].copy()
        camera_state = z['camera_state9'][index].copy()
        objects = z['object_position6'][index].copy()
        object_valid = z['object_valid2'][index].copy()
        rgb = z['rgb'][index].copy()
        depth = z['depth'][index].copy()
        removal = z['arm_removal_mask'][index].copy()
        reference = (np.linalg.inv(z['T_marker_camera'][index, 0]) if role == 'head'
                     else np.linalg.inv(z['T_base_camera'][0]))
    calibration = dict(fixed)
    for key in list(calibration):
        if key.startswith(('T_base_zed', 'camera_matrix', 'K_left', 'K_right')):
            calibration.pop(key)
    calibration.update(
        schema_version=2, translation_unit='metres', pose_point='URDF link_eef flange',
        convention='T_A_B maps B coordinates into A', camera_role=role,
        dataset_source='1112_50', trained_camera_names=[role + '_left', role + '_right'],
        camera_names=['zed_left', 'zed_right'], zed_serial=int(camera['serial']),
        K_left=camera['left']['K'], K_right=camera['right']['K'],
        camera_matrix_original=camera['left']['K'],
        camera_matrix_left_original=camera['left']['K'],
        camera_matrix_right_original=camera['right']['K'],
        baseline_m=camera['stereo_baseline_m'], original_image_hw=[720, 1280],
        model_image_hw=[180, 320], fps=15, T_tcp_gripper=tool.tolist(),
        robot_arm_processing=True, synthetic_gripper=True,
        T_marker_base=np.linalg.inv(base_marker).tolist(),
        marker_id=0, backup_marker_id=1, marker_size_m=.1,
        marker_dictionary='DICT_APRILTAG_36h11',
        T_primary_backup=calibration_geometry['T_primary_backup'].tolist(),
        marker_reference_episode=reference_name,
        marker_base_source='1112_50 training fixed-camera primary pose and unchanged camera/base calibration',
        marker_base_equation='T_base_marker=T_base_fix@T_fix_marker',
        marker_base_source_geometry_sha256=sha(DATA / 'geometry' / reference_name / 'fix/geometry.npz'),
        marker_relation_equation='T_camera_primary=T_camera_backup@inverse(T_primary_backup)',
        dynamic_marker_camera=role == 'head',
        marker_camera_mode='current_frame' if role == 'head' else 'unused',
        marker_transform_source='fixed_marker_base' if role == 'head' else 'not_used',
        source_calibration=str(cal_source), source_calibration_sha256=sha(cal_source),
        fixed_camera_unchanged_user_confirmation='2026-11-13',
        tool_calibration_measured=False)
    if role == 'fix':
        offset = np.eye(4)
        offset[0, 3] = camera['stereo_baseline_m']
        calibration.update(T_base_zed=base_fix.tolist(), T_base_zed_left=base_fix.tolist(),
                           T_base_zed_right=(base_fix @ offset).tolist())
    write(bundle / 'calibration/deployment.json', calibration)
    records = [json.loads(line) for line in (DATA / 'converted' / name / 'frames.jsonl').read_text().splitlines()]
    source_frame = DATA / 'converted' / name / records[index]['file']
    with np.load(source_frame, allow_pickle=False) as z:
        native = {key: z[role + '_' + key].copy() for key in ['left_rgb', 'right_rgb', 'depth_m']}
    canonical = dict(rgb=rgb, depth_m=depth, current_state10=state,
                     T_left_reference=reference, camera_state18=camera_state,
                     object_position6=objects,object_valid2=object_valid,
                     removal_mask=removal, marker_protection_masks=marker_masks(g, role, index))
    np.savez_compressed(bundle / 'sample_input.npz', **canonical)
    np.savez_compressed(bundle / 'sample_raw_input.npz',
                        rgb=native['left_rgb'], rgb_right=native['right_rgb'],
                        depth_m=native['depth_m'], current_state10=state,
                        object_position6=objects,object_valid2=object_valid,
                        T_left_marker=g['T_head_marker'][index],
                        T_left_reference=reference, marker_protection_masks=canonical['marker_protection_masks'])
    current_flange = base_marker @ pose(state) @ np.linalg.inv(tool) if role == 'head' else pose(state)
    base_left = base_marker @ np.linalg.inv(reference) if role == 'head' else base_fix
    viewer = dict(rgb=native['left_rgb'], rgb_right=native['right_rgb'], depth_m=native['depth_m'],
                  flange_xyz_m=current_flange[:3, 3], flange_rotation_matrix=current_flange[:3, :3],
                  grasp_state=np.asarray(state[9]), T_base_zed=base_left,
                  visual_preprocessed=np.asarray(False))
    if role == 'head':
        viewer['T_head_marker'] = reference
    np.savez_compressed(bundle / 'sample_viewer_input.npz', **viewer)
    write(bundle / 'package_metadata.json', dict(
        created_utc=datetime.now(timezone.utc).isoformat(), dataset_source='1112_50',
        dataset_variant=json.loads((run / 'config.json').read_text())['dataset_variant'],
        name=mode, role=role, training_finished_epochs=2000, best_epoch=status['best_epoch'],
        checkpoint_sha256=sha(bundle / 'best.pt'), sample_episode=name, sample_split='validation',
        sample_row=index, sample_frame_index=records[index]['index'],
        sample_native_source_sha256=sha(source_frame),
        sample_state_source='offline temporally fitted human demonstration',
        sample_robot_feedback_measured=False, test_evaluations_added=0,
        visual_training='human arm removed, task objects and two tags protected, current ours virtual grasp',
        visual_deployment='robot arm removed, task objects and two tags protected, live-feedback virtual grasp',
        input_state_dim=36,object_inputs='same-frame marker-frame lemon XYZ3 + ring XYZ3 + validity2',
        object_position_source='raw left RGB and measured optical depth before visual cleanup',
        object_position_future_frames=False,object_position_hold=False,
        right_depth='native left optical Z reprojected before resize; independent per-eye masks; zero holes',
        deployment_limit='Training current states and rendered grasps use offline temporal estimates; live states use robot feedback'))
    return dict(name=mode, bundle=str(bundle), best_epoch=status['best_epoch'], sample_row=index)


if __name__ == '__main__':
    reports=[package(name) for name in ['head_marker', 'fix_robot']]
    head=TRAIN/'deployment/head_marker'
    fixed=TRAIN/'deployment/fix_robot'
    with np.load(fixed/'sample_viewer_input.npz',allow_pickle=False) as z:
        example={key:z[key].copy() for key in z.files}
    with np.load(fixed/'sample_raw_input.npz',allow_pickle=False) as z:
        example['T_head_marker']=z['T_left_marker'].copy()
    np.savez_compressed(head/'sample_fixed_camera_input.npz',**example)
    print(json.dumps(reports, ensure_ascii=False))
