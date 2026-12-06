#!/usr/bin/env python3
"""Export only HEAD-left 1118 observations to HumanEgo's per-frame schema."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import time

import cv2
import numpy as np

from new_skill_1118_remote_runtime import read, write, sha
from prepare_ict_object_6d import CausalObjectOrientations, crop_mask, lift_mask, plane_rotation, proper_rotation


def export_episode(config, episode):
    import h5py
    from humanego_head_1118_data import strict_starts
    cv2.setNumThreads(1)
    baseline = Path(config['baseline'])/'episodes'/episode
    semantic = Path(config['semantics'])/'head'/episode
    source = Path(config['processed'])/'data/head/ours'/episode
    destination = Path(config['prepared'])/'sessions'/episode
    receipt_path = destination/'receipt.json'
    validation = json.loads((source/'validation.json').read_text())
    if validation['status'] != 'passed' or validation['actions_sha256'] != sha(source/'actions_marker_ours.npz'):
        raise ValueError('Unverified 1118 action sequence')
    condition_receipt = json.loads((semantic/'receipt.json').read_text())
    identity = dict(version='humanego_head_left_1118_v1', episode=episode,
        exporter_sha256=sha(__file__), data_adapter_sha256=sha(Path(__file__).with_name('humanego_head_1118_data.py')),
        horizon=config['horizon'], source_action_sha256=validation['actions_sha256'],
        source_rgbd_sha256=sha(source/'rgbd.npz'), condition_sha256=sha(semantic/'conditions.npz'),
        diagnostics_sha256=sha(semantic/'diagnostics.jsonl'), geometry_sha256=sha(baseline/'head/geometry.npz'))
    assert identity['condition_sha256'] == condition_receipt['sha256']
    assert identity['geometry_sha256'] == condition_receipt['identity']['geometry_sha256']
    assert sha(baseline/'frames.jsonl') == condition_receipt['identity']['source_records_sha256']
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['identity'] != identity:
            raise ValueError('Changed training preparation source')
        return receipt
    data = read(source/'rgbd.npz'); actions = read(source/'actions_marker_ours.npz')
    geometry = read(baseline/'head/geometry.npz'); conditions = read(semantic/'conditions.npz')
    description = json.loads(str(data['metadata_json']))
    assert description['recipe_id'] == 'ours_hawor_pinch_v1' and description['source_camera'] == 'head'
    assert description['orientation_input_camera_role'] == 'head'
    semantics = json.loads(str(conditions['metadata_json']))
    assert semantics['camera_role'] == 'head' and not semantics['positions_use_future_frames']
    assert not semantics['actions_used_for_detection']
    ids, timestamps = actions['frame_index'], actions['head_image_timestamp_ns']
    n = len(ids); marker_valid = geometry['head_marker_valid']
    for item in [data, geometry, conditions]:
        np.testing.assert_array_equal(item['frame_index'], ids)
    np.testing.assert_array_equal(conditions['camera_image_timestamp_ns'], timestamps)
    np.testing.assert_array_equal(data['head_image_timestamp_ns'], timestamps)
    np.testing.assert_array_equal(actions['action_valid'], data['action_valid'])
    camera_from_marker = geometry['T_head_marker']
    marker_from_camera = data['T_marker_camera'][:, 0]
    np.testing.assert_allclose(marker_from_camera[marker_valid] @ camera_from_marker[marker_valid],
                               np.broadcast_to(np.eye(4), (marker_valid.sum(), 4, 4)), atol=1e-7)
    valid = actions['action_valid'] & marker_valid
    starts = strict_starts(valid, ids, timestamps, config['horizon'])
    diagnostics = [json.loads(line) for line in (semantic/'diagnostics.jsonl').read_text().splitlines()]
    positions = conditions['object_position6'].reshape(n, 2, 3)
    observed = conditions['object_valid2']
    poses = np.broadcast_to(np.eye(4), (n, 2, 4, 4)).copy(); object_valid = np.zeros((n, 2), bool)
    evidence = []; tracker = CausalObjectOrientations()
    raw_path = Path(config['raw'])/episode/'episode.hdf5'
    with h5py.File(raw_path, 'r') as capture:
        metadata = json.loads(capture.attrs['metadata_json']); records = [json.loads(v) for v in capture['frames']]
        K = np.asarray(metadata['cameras']['head']['left']['K'])
        np.testing.assert_array_equal(ids, [r['index'] for r in records])
        np.testing.assert_array_equal(timestamps, [r['head']['image_timestamp_ns'] for r in records])
        np.testing.assert_allclose(K, geometry['K_head'], atol=1e-8)
        for row in range(n):
            if row and (ids[row]-ids[row-1] != 1 or not 0 < (timestamps[row]-timestamps[row-1])/1e9 <= .12):
                tracker = CausalObjectOrientations()
            rgb = capture['data/head_left_rgb'][row]; depth = capture['data/head_depth_m'][row]
            row_evidence = []
            for target in range(2):
                info = dict(valid=False)
                try:
                    if not marker_valid[row] or not observed[row, target]:
                        raise ValueError('Current HEAD marker/object observation is invalid')
                    target_info = diagnostics[row]['targets'][target]
                    if not target_info['valid']:
                        raise ValueError('No current HEAD semantic detection')
                    if target == 0:
                        mask = crop_mask(rgb, 0, target_info['segmentation']['box_xyxy'])
                        points = lift_mask(depth, mask, K)
                        rotation, quality = tracker.lemon(points)
                        position = positions[row, target]
                    else:
                        ellipse = target_info['ring_interior']; mask = np.zeros(depth.shape, np.uint8)
                        cv2.ellipse(mask, (tuple(ellipse['center_px']), tuple(.60*np.asarray(ellipse['outer_ellipse_sizes_px'])),
                                          ellipse['angle_deg']), 255, -1)
                        points = lift_mask(depth, mask, K, trim_depth=False)
                        rotation, quality = plane_rotation(points, camera_from_marker[row, :3, 2], camera_from_marker[row, :3, 0])
                        ray = np.linalg.solve(K, np.r_[ellipse['center_px'], 1.])
                        normal = rotation[:, 2]; center = np.asarray(quality['plane_center_camera_m'])
                        point = ray*(normal@center)/(normal@ray)
                        if not .15 < point[2] < 2.5:
                            raise ValueError('Invalid ring plane intersection')
                        position = (marker_from_camera[row] @ np.r_[point, 1])[:3]
                    poses[row, target, :3, :3] = camera_from_marker[row, :3, :3].T @ rotation
                    poses[row, target, :3, 3] = position
                    if not proper_rotation(poses[row, target, :3, :3]) or not np.isfinite(poses[row, target]).all():
                        raise ValueError('Invalid object rigid transform')
                    object_valid[row, target] = True; info.update(valid=True, **quality)
                except (ValueError, np.linalg.LinAlgError) as error:
                    info['error'] = str(error)
                    if target == 0: tracker = CausalObjectOrientations()
                row_evidence.append(info)
            evidence.append(dict(frame_index=int(ids[row]), targets=row_evidence))
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination/'object_poses.npz', T_marker_object=poses, object_valid2=object_valid,
        frame_index=ids, camera_image_timestamp_ns=timestamps,
        metadata_json=np.asarray(json.dumps(dict(camera_role='head', actual_image_field='data/head_left_rgb',
            geometry_frontend_depth_field='data/head_depth_m', future_frames_used=False, hand_actions_used=False,
            ring_axial_yaw_observable=False, ring_yaw_gauge='marker X tangent to measured table plane',
            lemon_frame='PCA surface initialization and causal rigid registration', cad_pose_ground_truth=False))))
    write(destination/'object_diagnostics.json', evidence)
    all_data = destination/'preprocess/all_data'; images = []
    for row in range(n):
        frame = all_data/f'{row:05d}'; frame.mkdir(parents=True, exist_ok=True)
        image = frame/'rgb_WoArm_WArmObjKpts.png'
        left = data['rgb'][row, 0]
        if not cv2.imwrite(str(image), left[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError(image)
        np.testing.assert_array_equal(cv2.imread(str(image))[:, :, ::-1], left)
        images.append(dict(row=row, sha256=sha(image)))
        hands = {'left': dict(T_hand_to_world=actions['T_marker_grasp'][row], grasp=int(actions['grasp_state'][row]))} if valid[row] else {}
        objects = {}
        for target, key in [(1, 'obj1'), (0, 'obj2')]:
            if object_valid[row, target]: objects[key] = dict(T_obj_to_world=poses[row, target], name='ring' if target else 'lemon')
        camera = marker_from_camera[row] if marker_valid[row] else None
        document = dict(metadata=dict(idx=row, original_frame_index=int(ids[row]), image_timestamp_ns=int(timestamps[row]),
            time_s=float(actions['time_s'][row]), w=left.shape[1], h=left.shape[0], k=data['camera_matrix'][0],
            c2w=camera, world_transforms=dict(cam0=camera, virtual_static_anchor=np.eye(4)), anchor_key='obj1',
            is_finished=int(row == n-1), complete_valid_future_steps=config['horizon'] if starts[row] else 0,
            world_frame='desk_marker', camera_role='head', image_eye='left', recipe_id='ours_hawor_pinch_v1'),
            entities=dict(hands=hands, objects=objects),
            obs=dict(rgb_path=str(image), rgb_WoArm_WArmObjKpts_path=str(image), objects_kpts={}))
        write(frame/'training_data.json', document)
    write(destination/'images.json', images)
    receipt = dict(identity=identity, status='passed', frames=n, valid_actions=int(valid.sum()),
        complete_50_step_windows=int(starts.sum()), object_valid_counts=object_valid.sum(0).tolist(),
        policy_images='HEAD left RGB only; same current 1118 hand removal and virtual gripper',
        policy_depth_input=False, policy_right_input=False, policy_pointcloud_input=False,
        object_observations='same HEAD left RGB and current measured left depth; no FIX camera',
        future_object_observations_used=False, source_binary_grasp_preserved=True,
        offline_future_fitted_current_grasp=True, object_pose_sha256=sha(destination/'object_poses.npz'))
    write(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--episode', action='append')
    args = parser.parse_args(); config = json.loads(args.config.read_text())
    prepared = Path(config['prepared']); prepared.mkdir(parents=True, exist_ok=True)
    pending_names = set(args.episode or config['episodes']); futures = {}; completed = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        while pending_names or futures:
            for episode in sorted(pending_names):
                state = Path(config['processed'])/'states'/f'{episode}_head.json'
                if state.exists() and json.loads(state.read_text())['status'] == 'complete':
                    futures[pool.submit(export_episode, config, episode)] = episode
                    pending_names.remove(episode)
            if futures:
                done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    episode = futures.pop(future); receipt = future.result(); completed.append(receipt)
                    print(json.dumps(dict(episode=episode, **{k:receipt[k] for k in ['frames','complete_50_step_windows','object_valid_counts']})), flush=True)
            elif pending_names:
                status = json.loads((Path(config['processed'])/'status.json').read_text())
                if status['phase'] in ['failed', 'complete_with_failures', 'complete']:
                    raise RuntimeError('Missing completed HEAD data: '+str(sorted(pending_names)))
                time.sleep(5)
            write(prepared/'preparation_status.json', dict(status='preparing', completed=len(completed), expected=len(config['episodes']),
                waiting_for_head_processing=sorted(pending_names), active=len(futures)))
    if args.episode:
        write(prepared/'pilot_preparation.json', dict(status='passed', episodes=completed))
        return
    from humanego_head_1118_data import split_episodes
    split = split_episodes(config['episodes'], config['validation_episode'])
    write(prepared/'split.json', split)
    write(prepared/'dataset.json', dict(status='passed', source=config['processed'], recipe_id='ours_hawor_pinch_v1',
        split_counts=[49, 1], horizon=config['horizon'], camera='head', image_eye='left', frames=sum(r['frames'] for r in completed),
        windows=sum(r['complete_50_step_windows'] for r in completed), receipts=completed))
    write(prepared/'preparation_status.json', dict(status='complete', completed=50, expected=50))


if __name__ == '__main__': main()
