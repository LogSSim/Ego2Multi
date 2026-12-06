#!/usr/bin/env python3
"""Prepare valid ours RGB-D segments with same-frame object positions for head_marker / fix_robot ACT.

Source recordings, marker products and their receipts are read-only. The current
state is the same ours pose used by the saved virtual-gripper renderer. Both
that state and the future labels are offline demonstration estimates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil

import numpy as np

from lemon_multiview_data import ROOT, save_archive, sha, write_json
from prepare_lemon_fix_robot import convert_actions, encode, poses, rigid

VERSIONS = dict(head_marker='skill_marker_ours_targets_v1', fix_robot='skill_fix_robot_ours_targets_v1')


def now():
    return datetime.now(timezone.utc).isoformat()


def receipt_hash(source, episode, role, path, stage):
    receipt = json.loads((source/'receipts'/f'{episode}_{role}_{stage}.json').read_text())
    expected = receipt['artifacts'][str(path.resolve())]
    actual = sha(path)
    if actual != expected:
        raise ValueError('Source differs from processing receipt: '+str(path))
    return actual


def prepare_one(source, output, name, mode, calibration, conditions):
    source, output = Path(source), Path(output)
    role = 'head' if mode == 'head_marker' else 'fix'
    data_dir = source/'data'/role/'ours'/name
    source_path = data_dir/'rgbd.npz'
    source_hash = receipt_hash(source, name, role, source_path, 'visual')
    target_path = data_dir/'actions_marker_ours.npz'
    target_hash = receipt_hash(source, name, role, target_path, 'ours')
    condition_dir = Path(conditions)/role/name
    condition_path = condition_dir/'conditions.npz'
    condition_receipt = json.loads((condition_dir/'receipt.json').read_text())
    condition_hash = sha(condition_path)
    if condition_receipt['status'] != 'passed' or condition_hash != condition_receipt['sha256']:
        raise ValueError('Object condition receipt mismatch')
    destination = output/'episodes'/(name+'.npz')
    if destination.exists():
        row = json.loads((output/'diagnostics'/(name+'.json')).read_text())
        if row['source_sha256'] != source_hash or row['calibration_sha256'] != calibration.get('sha256'):
            raise ValueError('Prepared dataset identity changed: '+name)
        if row['condition_sha256'] != condition_hash:
            raise ValueError('Per-frame object estimates changed: '+name)
        if row['prepared_npz_sha256'] != sha(destination):
            raise ValueError('Prepared dataset changed: '+name)
        return row
    fields = ('rgb', 'depth', 'arm_removal_mask', 'frame_index', 'time_s', 'action',
              'action_valid', 'camera_matrix', 'original_camera_matrix',
              'T_marker_camera', 'camera_pose_encoding18')
    with np.load(source_path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in fields}
        metadata = json.loads(str(archive['metadata_json']))
    if metadata['camera_role'] != role or metadata['stage'] != 'ours_xyz_span_interpolation':
        raise ValueError('Expected independently extracted ours camera actions')
    contract = metadata['visual_preprocessing_contract']
    if contract['rendered_pose_variant'] != 'ours' or not contract['rendered_pose_target_guided']:
        raise ValueError('Expected ours rendering with the exact distance-repaired current pose')
    with np.load(target_path, allow_pickle=False) as target:
        for key in ('action', 'action_valid', 'frame_index', 'time_s'):
            np.testing.assert_array_equal(data[key], target[key])
        camera_timestamp = target['head_image_timestamp_ns'].copy()
    records = [json.loads(line) for line in (source/'converted'/name/'frames.jsonl').read_text().splitlines()]
    capture = json.loads((source/'converted'/name/'metadata.json').read_text())
    camera = capture['cameras'][role]
    n = len(records)
    np.testing.assert_array_equal(data['frame_index'], [row['index'] for row in records])
    np.testing.assert_array_equal(camera_timestamp, [row[role]['image_timestamp_ns'] for row in records])
    if not metadata['right_depth_is_derived']:
        raise ValueError('Right depth provenance must remain explicit')
    if data['rgb'].shape != (n, 2, 180, 320, 3) or data['depth'].shape != (n, 2, 180, 320):
        raise ValueError('Unexpected RGB-D layout')
    if data['rgb'].dtype != np.uint8 or data['depth'].dtype != np.float32:
        raise ValueError('Unexpected RGB-D types')
    depth = data['depth']
    if not (np.isfinite(depth).all() and ((depth == 0) | ((depth > .05) & (depth < 5.))).all()):
        raise ValueError('Depth must be finite optical-Z metres or zero')
    if np.any(depth[data['arm_removal_mask'] > 0]):
        raise ValueError('Removed arm pixels must have zero depth')
    visual = json.loads((source/'viewer'/role/name/'visual_report.json').read_text())
    if not visual['protected_pixels_checked_all_frames']:
        raise ValueError('Marker/object protection was not checked')
    valid = data.pop('action_valid').astype(bool)
    valid &= np.isfinite(data['camera_pose_encoding18']).all(1)
    visual_review = np.isin(data['frame_index'], visual['review_frame_indices'])
    valid &= ~visual_review
    repair_report = json.loads((data_dir/'report.json').read_text())
    source_unresolved = np.asarray(repair_report['unresolved_frames'],dtype=np.int64)
    if valid[source_unresolved].any():
        raise ValueError('Unresolved ours frames remained valid')
    # Verify every retained adjacent pair in each constrained phase. A window
    # can never span the explicitly excluded source frames.
    for phase in repair_report['phases']:
        start,end=phase['start'],phase['end_exclusive']
        distance=np.linalg.norm(data['action'][start:end,:3]-phase['target_marker_m'],axis=1)
        active=(valid[start:end-1] & valid[start+1:end]
                & (np.diff(data['time_s'][start:end])<=.12))
        if ((np.diff(distance)>1e-5)&active).any():
            raise ValueError('A retained ours action pair still retreats from its phase target')
    with np.load(condition_path,allow_pickle=False) as conditions_archive:
        description=json.loads(str(conditions_archive['metadata_json']))
        if not (description['positions_same_frame'] is True
                and description['positions_use_future_frames'] is False
                and description['camera_role']==role):
            raise ValueError('Object conditions must come from this camera and current frame')
        np.testing.assert_array_equal(conditions_archive['frame_index'],data['frame_index'])
        np.testing.assert_array_equal(conditions_archive['camera_image_timestamp_ns'],camera_timestamp)
        objects=conditions_archive['object_position6'].copy()
        object_valid=conditions_archive['object_valid2'].copy()
    if objects.shape!=(n,6) or object_valid.shape!=(n,2) or not np.isfinite(objects).all():
        raise ValueError('Unexpected object condition dimensions')
    original_action = data.pop('action')
    marker_cameras = data['T_marker_camera']
    rigid(marker_cameras[valid])
    np.testing.assert_allclose(data['camera_pose_encoding18'][valid], encode(marker_cameras[valid]).reshape(-1,18), atol=2e-7, rtol=0)
    camera_state = data.pop('camera_pose_encoding18')
    action = original_action.astype(np.float32)
    render_error, roundtrip_error = 0., 0.
    baseline = float(camera['stereo_baseline_m'])
    if mode == 'fix_robot':
        cal = calibration['data']
        if str(cal['zed_serial']) != str(camera['serial']):
            raise ValueError('Calibration camera serial differs from capture')
        base_left = rigid(cal['T_base_zed'])
        tool = rigid(cal.get('T_tcp_gripper', cal.get('T_flange_pinch_open')))
        left_right = np.eye(4); left_right[0,3] = baseline
        base_cameras = np.stack([base_left, base_left @ left_right])
        base_marker = base_left @ np.linalg.inv(marker_cameras[:,0])
        action = convert_actions(original_action, base_marker, tool)
        rigid(poses(action[valid]))
        # Independent vector-form tool compensation, including its rotation.
        marker_pose = poses(original_action[valid])
        rotation = base_marker[valid,:3,:3] @ marker_pose[:,:3,:3] @ tool[:3,:3].T
        position = np.einsum('nij,nj->ni',base_marker[valid,:3,:3],original_action[valid,:3])+base_marker[valid,:3,3]
        position -= np.einsum('nij,j->ni',rotation,tool[:3,3])
        np.testing.assert_allclose(action[valid,:3],position,atol=1e-7,rtol=0)
        np.testing.assert_allclose(action[valid,3:9],rotation[:,:,:2].reshape(-1,6),atol=1e-7,rtol=0)
        reconstructed = np.linalg.inv(base_marker[valid]) @ poses(action[valid]) @ tool
        roundtrip_error = float(np.max(np.abs(encode(reconstructed)-original_action[valid,:9])))
        before = np.linalg.inv(marker_cameras[valid]) @ marker_pose[:,None]
        after = np.linalg.inv(base_cameras)[None] @ poses(action[valid])[:,None] @ tool
        render_error = float(np.max(np.abs(before-after)))
        if max(roundtrip_error,render_error)>2e-6:
            raise ValueError('Coordinate conversion changed physical gripper geometry')
        camera_state = np.broadcast_to(encode(base_cameras).reshape(18),(n,18)).astype(np.float32).copy()
        data.update(T_base_marker=base_marker,T_base_camera=base_cameras,T_flange_grasp=tool)
    np.testing.assert_array_equal(action[:,9],original_action[:,9])
    geometry = metadata.pop('geometry_metadata')
    metadata.update(target_version=VERSIONS[mode],variant='ours',camera_names=[role+'_left',role+'_right'],
        coordinate_frame='robot_base' if mode=='fix_robot' else 'desk_marker',
        controlled_frame='URDF_flange' if mode=='fix_robot' else 'grasp_center_not_flange',
        action_encoding='absolute_base_flange' if mode=='fix_robot' else 'absolute_marker_grasp',
        current_state_causal=False,state_uses_future_frames=True,observation_timing='same_frame',
        offline_observation_reason='NN_v5 temporal hand fit, marker geometry and ours distance repair use future frames; same ours current pose drives saved RGB gripper',
        current_state_matches_saved_virtual_gripper=True,target_uses_offline_future_frames=True,
        source_prepared_rgbd=str(source_path.resolve()),source_prepared_rgbd_sha256=source_hash,
        source_ours_actions_sha256=target_hash,normal_labels_only=False,ours_goal_distance_repair_applied=True,
        close_threshold=.90,reopen_threshold=1.,calibration_sha256=calibration.get('sha256'),
        marker_dictionary=geometry['dictionary'],marker_id=geometry['marker_id'],backup_marker_id=geometry['backup_marker_id'],
        marker_size_m=geometry['marker_size_m'],rgb_depth_and_grasp_unchanged=True)
    metadata.update(object_positions_same_frame=True,object_positions_use_future_frames=False,
                    object_reference_frame='desk_marker',object_condition_source=str(condition_path),
                    object_condition_sha256=condition_hash,object_condition_dimensions=8,
                    object_position_definition=description['object_definition'],
                    source_ours_status=repair_report['status'],
                    source_unresolved_frames_explicitly_excluded=source_unresolved.tolist())
    data.update(state_action10=action,target_action10=action.copy(),camera_state9=camera_state,
        valid=valid,state_valid=valid.copy(),target_valid=valid.copy(),
        object_position6=objects,object_valid2=object_valid,
        camera_image_timestamp_ns=np.repeat(camera_timestamp[:,None],2,axis=1),
        stereo_baseline_m=np.asarray(baseline),metadata_json=np.asarray(json.dumps(metadata,ensure_ascii=False,allow_nan=False)))
    digest = save_archive(destination,data)
    # Ensure the visual source did not change during the export.
    if sha(source_path)!=source_hash:
        raise ValueError('Source changed during preparation')
    row=dict(status='passed',episode=name,frames=n,valid_frames=int(valid.sum()),
        condition_sha256=condition_hash,object_valid_counts=object_valid.sum(0).tolist(),
        source_ours_status=repair_report['status'],excluded_unresolved_frames=source_unresolved.tolist(),
        retained_pairs_verified_nonincreasing_distance=True,
        excluded_visual_review_frames=int(visual_review.sum()),source_sha256=source_hash,
        ours_actions_sha256=target_hash,prepared_npz_sha256=digest,calibration_sha256=calibration.get('sha256'),
        pose_roundtrip_max_abs=roundtrip_error,both_camera_renderer_geometry_max_abs=render_error,
        current_state_matches_saved_virtual_gripper=True,rgb_depth_masks_and_grasp_unchanged=True)
    write_json(output/'diagnostics'/(name+'.json'),row)
    return row


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=VERSIONS,required=True)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--conditions',type=Path,required=True)
    args=parser.parse_args()
    args.source=args.source.resolve();args.output=args.output.resolve()
    if args.output==args.source or args.output.is_relative_to(args.source):
        parser.error('Use a separate training directory; processing source is read-only')
    if args.mode=='fix_robot' and args.calibration is None:
        parser.error('fix_robot requires the current fixed-camera/tool calibration')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'preparation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((args.source/'status.json').read_text())
    if state['completed_camera_episodes']!=100 or state['failed_camera_episodes']:
        raise ValueError('Expected all 50 x 2 completed camera extractions')
    names=sorted({task['episode'] for task in state['tasks'].values()})
    if len(names)!=50:raise ValueError('Expected 50 complete recordings')
    order=np.random.default_rng(7).permutation(names).tolist()
    split=dict(train=sorted(order[:48]),validation=order[48:49],test=order[49:])
    split_path=args.output/'split.json'
    if split_path.exists() and json.loads(split_path.read_text())!=split:raise ValueError('Split changed')
    write_json(split_path,split)
    role='head' if args.mode=='head_marker' else 'fix'
    calibration={}
    if args.calibration:
        calibration=dict(data=json.loads(args.calibration.read_text()),sha256=sha(args.calibration))
        (args.output/'calibration').mkdir(exist_ok=True)
        shutil.copy2(args.calibration,args.output/'calibration/deployment.json')
    report=dict(status='preparing',mode=args.mode,target_version=VERSIONS[args.mode],variant='ours',
        source=str(args.source),created_utc=now(),camera_names=[role+'_left',role+'_right'],
        coordinate_frame='robot_base' if args.mode=='fix_robot' else 'desk_marker',
        action_conversion='T_base_flange=T_base_fix @ inverse(T_marker_fix) @ T_marker_grasp @ inverse(T_flange_grasp)',
        camera_pose_equation='T_base_right=T_base_left @ T_left_right' if args.mode=='fix_robot' else 'T_marker_camera=inverse(T_camera_marker); T_marker_right=T_marker_left @ T_left_right',
        close_threshold=.90,reopen_threshold=1.,state_dim=36,action_dim=10,split_counts=[48,1,1],
        normal_labels_only=False,renderer_geometry_invariant=True,grasp_timestamps_and_validity_unchanged=True,
        calibration_sha256=calibration.get('sha256'),
        calibration_validation_status=calibration.get('data',{}).get('validation_status'),
        tool_calibration_measured=calibration.get('data',{}).get('tool_calibration_measured'),
        episodes=[],failures=[],converter_sha256=sha(Path(__file__)))
    with np.load(args.source/'data'/role/'ours'/names[0]/'rgbd.npz',allow_pickle=False) as a:
        contract=json.loads(str(a['metadata_json']))['visual_preprocessing_contract']
    report.update(visual_preprocessing_id=contract['id'],visual_preprocessing_contract=contract)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(prepare_one,str(args.source),str(args.output),name,args.mode,calibration,str(args.conditions)):name for name in names}
        for future in as_completed(futures):
            try:report['episodes'].append(future.result())
            except Exception as error:report['failures'].append(dict(episode=futures[future],error=repr(error)))
            write_json(args.output/'preparation_report.json',report)
            print(json.dumps(dict(mode=args.mode,prepared=len(report['episodes']),failed=len(report['failures']),episode=futures[future])),flush=True)
    if report['failures']:raise RuntimeError(report['failures'])
    report.update(status='passed',completed_utc=now(),total_frames=sum(row['frames'] for row in report['episodes']),
                  valid_frames=sum(row['valid_frames'] for row in report['episodes']))
    write_json(args.output/'preparation_report.json',report)


if __name__=='__main__':
    main()
