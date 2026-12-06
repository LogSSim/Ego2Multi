#!/usr/bin/env python3
"""Fuse aligned ZED-left depth position with existing WiLoR gripper orientation.

The 2D samples are WiLoR-projected keypoints, not an independent 2D detector.
This writes offline camera-frame poses and never sends robot commands.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from convert_wilor_to_robot_actions import actions, continuous_quaternions, safe_json


ROOT = Path(__file__).resolve().parents[1]
STEM = 'wilor_depth_fused_actions'
ANCHORS = (5, 6, 8, 11)
PATCH_RADIUS = 3
MIN_PATCH_VALID = 20
PATCH_SPAN_M = .04
MIN_DEPTH_M, MAX_DEPTH_M = .2, 3.0
ANCHOR_CLUSTER_M = .04
MIN_ANCHOR_INLIERS = 3
MAX_OFFSET_M = .25
TIP_AGREEMENT_M = .03


def sample_depth(depth, uv, K):
    """Return per-joint optical-Z samples and their camera-frame backprojections."""
    samples = np.full(21, np.nan)
    points = np.full((21, 3), np.nan)
    valid = np.zeros(21, bool)
    mad = np.full(21, np.nan)
    height, width = depth.shape
    for j, (u, v) in enumerate(uv):
        if not np.isfinite([u, v]).all():
            continue
        x, y = np.rint([u, v]).astype(int)
        if x < PATCH_RADIUS or y < PATCH_RADIUS or x >= width - PATCH_RADIUS or y >= height - PATCH_RADIUS:
            continue
        patch = depth[y-PATCH_RADIUS:y+PATCH_RADIUS+1, x-PATCH_RADIUS:x+PATCH_RADIUS+1]
        z = patch[np.isfinite(patch) & (patch > MIN_DEPTH_M) & (patch < MAX_DEPTH_M)]
        if len(z) < MIN_PATCH_VALID or np.percentile(z, 90) - np.percentile(z, 10) > PATCH_SPAN_M:
            continue
        value = float(np.median(z))
        samples[j] = value
        mad[j] = float(np.median(np.abs(z - value)))
        points[j] = [(u-K[0, 2])*value/K[0, 0], (v-K[1, 2])*value/K[1, 1], value]
        valid[j] = True
    return samples, points, valid, mad


def anchor_offset(depth_points, depth_valid, wilor_points):
    """Find a compact palm translation cluster before accepting any tip depth."""
    ids = np.array([j for j in ANCHORS if depth_valid[j] and np.isfinite(wilor_points[j]).all()])
    inliers = np.zeros(21, bool)
    # Wrist and thumb MCP stay on broad, visible hand surfaces. Prefer their
    # mutual agreement so loss of thin finger depth does not reset translation.
    if all(j in ids for j in (5, 6)):
        seed_offsets = depth_points[[5, 6]] - wilor_points[[5, 6]]
        seed = np.mean(seed_offsets, axis=0)
        if np.linalg.norm(seed_offsets[0] - seed_offsets[1]) <= ANCHOR_CLUSTER_M and np.linalg.norm(seed) <= MAX_OFFSET_M:
            offsets = depth_points[ids] - wilor_points[ids]
            best = np.linalg.norm(offsets - seed, axis=1) <= ANCHOR_CLUSTER_M
            offset = np.median(offsets[best], axis=0)
            if np.linalg.norm(offset) <= MAX_OFFSET_M:
                inliers[ids[best]] = True
                return offset, inliers
    if len(ids) < MIN_ANCHOR_INLIERS:
        return None, inliers
    offsets = depth_points[ids] - wilor_points[ids]
    options = []
    for center in offsets:
        distances = np.linalg.norm(offsets - center, axis=1)
        mask = distances <= ANCHOR_CLUSTER_M
        options.append((int(mask.sum()), float(distances[mask].sum()), mask))
    _, _, best = max(options, key=lambda item: (item[0], -item[1]))
    if best.sum() < MIN_ANCHOR_INLIERS:
        return None, inliers
    offset = np.median(offsets[best], axis=0)
    if np.linalg.norm(offset) > MAX_OFFSET_M:
        return None, inliers
    inliers[ids[best]] = True
    return offset, inliers


def build_episode(ep):
    source_path = ep / 'hand_pose_wilor_official.npz'
    action_path = ep / 'wilor_robot_actions.npz'
    with np.load(source_path, allow_pickle=False) as z:
        source = {k: z[k] for k in ('frame_index', 'zed_image_timestamp_ns',
                                   'keypoints_projection_px', 'keypoints_camera_m', 'camera_matrix')}
    with np.load(action_path, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files if k != 'metadata_json'}
    capture_meta = json.loads((ep / 'metadata.json').read_text())['cameras']['zed']
    if not capture_meta['left']['rectified'] or 'optical Z in meters' not in capture_meta['saved_depth']:
        raise ValueError(f'Expected rectified ZED-left optical-Z depth in metres: {ep}')
    np.testing.assert_array_equal(np.asarray(capture_meta['left']['K']), source['camera_matrix'])
    if str(old['camera_name']) != 'zed_left' or bool(old['robot_base_calibrated']):
        raise ValueError(f'Expected uncalibrated ZED-left actions: {action_path}')
    for key in ('frame_index', 'zed_image_timestamp_ns', 'camera_matrix'):
        np.testing.assert_array_equal(old[key], source[key])
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    n = len(old['frame_index'])
    if len(records) != n or any(record['index'] != int(old['frame_index'][i]) for i, record in enumerate(records)):
        raise ValueError(f'Frame manifest mismatch: {ep}')
    if any(record['zed']['image_timestamp_ns'] != int(old['zed_image_timestamp_ns'][i])
           for i, record in enumerate(records)):
        raise ValueError(f'ZED timestamp mismatch: {ep}')
    original = old['T_camera_gripper'].astype(np.float64)
    pose = original.copy()
    samples = np.full((n, 21), np.nan)
    points = np.full((n, 21, 3), np.nan)
    sample_valid = np.zeros((n, 21), bool)
    patch_mad = np.full((n, 21), np.nan)
    anchor_inlier = np.zeros((n, 21), bool)
    support_count = np.zeros(n, np.int16)
    offsets = np.full((n, 3), np.nan)
    offsets[old['valid']] = 0.0
    position_source = np.full(n, 'wilor_fallback', dtype='<U14')
    uv = source['keypoints_projection_px'][:, 1]
    xyz = source['keypoints_camera_m'][:, 1].astype(np.float64)
    K = source['camera_matrix']
    for i, record in enumerate(records):
        frame_path = ep / record['file']
        if not frame_path.is_file():
            raise FileNotFoundError(frame_path)
        with np.load(frame_path, allow_pickle=False) as frame:
            depth = frame['zed_depth_m']
            rgb_shape = frame['zed_left_rgb'].shape
        if depth.shape != rgb_shape[:2] or depth.dtype != np.float32:
            raise ValueError(f'ZED depth must align with left RGB and be float32 metres: {frame_path}')
        if not old['valid'][i]:
            continue
        samples[i], points[i], sample_valid[i], patch_mad[i] = sample_depth(depth, uv[i], K)
        offset, inlier = anchor_offset(points[i], sample_valid[i], xyz[i])
        anchor_inlier[i] = inlier
        support_count[i] = inlier.sum()
        if offset is None:
            continue
        tip_ok = all(sample_valid[i, j] and np.linalg.norm(points[i, j] - xyz[i, j] - offset) <= TIP_AGREEMENT_M
                     for j in (0, 1))
        midpoint = ((points[i, 0] + points[i, 1]) / 2 if tip_ok
                    else original[i, :3, 3] + offset)
        pose[i, :3, 3] = midpoint
        offsets[i] = midpoint - original[i, :3, 3]
        position_source[i] = 'tip_depth' if tip_ok else 'palm_depth'
    fused_valid = old['valid'] & (position_source != 'wilor_fallback')
    valid = old['valid']
    relative = np.full_like(pose, np.nan)
    first = np.flatnonzero(valid)
    if len(first):
        relative[valid] = np.linalg.inv(pose[first[0]]) @ pose[valid]
    action10, action7 = actions(pose, old['grasp_state'], valid)
    relative10, relative7 = actions(relative, old['grasp_state'], valid)
    data = dict(old, T_camera_gripper=pose, T_camera_gripper_wilor=original,
        keypoints_fused_camera_m=xyz + offsets[:, None, :],
        keypoints_wilor_camera_m=xyz, keypoints_projection_px_wilor=uv,
        thumb_tip_camera_m_wilor=xyz[:, 0], index_tip_camera_m_wilor=xyz[:, 1],
        thumb_tip_camera_m=xyz[:, 0] + offsets, index_tip_camera_m=xyz[:, 1] + offsets,
        action_camera_10d=action10, action_camera_xyz_rpy_grasp=action7,
        T_first_gripper=relative, relative_first_action_10d=relative10,
        relative_first_xyz_rpy_grasp=relative7,
        quaternion_xyzw=continuous_quaternions(pose, valid),
        depth_sample_m=samples, keypoints_depth_camera_m=points,
        depth_sample_valid=sample_valid, depth_patch_mad_m=patch_mad,
        anchor_inlier=anchor_inlier, depth_support_count=support_count,
        translation_offset_m=offsets, position_source=position_source,
        fused_valid=fused_valid)
    return data, dict(episode=ep.name, frames=n, valid_frames=int(valid.sum()),
        depth_fused_frames=int(fused_valid.sum()), tip_depth_frames=int(np.sum(position_source == 'tip_depth')),
        palm_depth_frames=int(np.sum(position_source == 'palm_depth')),
        wilor_fallback_frames=int(np.sum(valid & ~fused_valid)),
        source_wilor_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        source_actions_sha256=hashlib.sha256(action_path.read_bytes()).hexdigest(),
        camera_name='zed_left', robot_base_calibrated=False,
        position_sources={'tip_depth':'both fingertips agree with palm depth',
                          'palm_depth':'robust palm offset applied to WiLoR midpoint',
                          'wilor_fallback':'no trusted palm depth; original WiLoR midpoint'},
        thresholds={'patch_radius_px':PATCH_RADIUS, 'patch_min_valid_pixels':MIN_PATCH_VALID,
                    'patch_depth_range_m':[MIN_DEPTH_M, MAX_DEPTH_M], 'patch_p90_p10_max_m':PATCH_SPAN_M,
                    'palm_anchor_indices':list(ANCHORS), 'palm_cluster_radius_m':ANCHOR_CLUSTER_M,
                    'preferred_anchor_pair':[5,6], 'preferred_pair_distance_max_m':ANCHOR_CLUSTER_M,
                    'preferred_pair_min_inliers':2,
                    'palm_min_inliers':MIN_ANCHOR_INLIERS, 'palm_max_offset_norm_m':MAX_OFFSET_M,
                    'tip_offset_agreement_m':TIP_AGREEMENT_M},
        two_d_source='WiLoR projected 2D keypoints; no independent 2D model',
        depth_source='ZED left-registered optical-Z in metres',
        rotation_source='unchanged WiLoR/HumanEgo midpoint frame',
        fused_skeleton_definition='WiLoR skeleton translated rigidly by final position offset; not per-joint depth replacement',
        grasp_source='unchanged WiLoR/HumanEgo binary grasp',
        no_temporal_smoothing=True, physical_accuracy_ground_truth_available=False,
        actual_robot_commands_sent=False)


def write_episode(ep, data, metadata):
    np.savez_compressed(ep / f'{STEM}.npz', **data, metadata_json=np.asarray(json.dumps(metadata)))
    n = len(data['frame_index'])
    keys = ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s',
            'valid', 'fused_valid', 'position_source', 'depth_support_count',
            'depth_sample_m', 'depth_sample_valid', 'anchor_inlier', 'translation_offset_m',
            'T_camera_gripper', 'T_camera_gripper_wilor', 'action_camera_xyz_rpy_grasp',
            'action_camera_10d', 'grasp_state')
    records = [{k:safe_json(data[k][i]) for k in keys} for i in range(n)]
    (ep / f'{STEM}.json').write_text(json.dumps({'metadata':metadata,'frames':records},indent=2,allow_nan=False)+'\n')
    headers = ['frame_index','zed_image_timestamp_ns','time_s','valid','fused_valid',
               'position_source','depth_support_count','offset_x_m','offset_y_m','offset_z_m',
               'x_m','y_m','z_m','roll_rad','pitch_rad','yaw_rad','grasp',
               'wilor_x_m','wilor_y_m','wilor_z_m','thumb_depth_m','index_depth_m']
    with (ep / f'{STEM}.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(headers)
        for i in range(n):
            row=[data[k][i] for k in headers[:7]]
            row.extend(data['translation_offset_m'][i])
            row.extend(data['action_camera_xyz_rpy_grasp'][i])
            row.extend(data['T_camera_gripper_wilor'][i,:3,3])
            row.extend(data['depth_sample_m'][i,[0,1]])
            writer.writerow([safe_json(v) for v in row])
    with np.load(ep / f'{STEM}.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['T_camera_gripper'],data['T_camera_gripper'])
    assert len(json.loads((ep / f'{STEM}.json').read_text())['frames']) == n
    with (ep / f'{STEM}.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == n


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--episode')
    args=parser.parse_args()
    episodes=([args.data_root/args.episode] if args.episode else
              sorted(p.parent for p in args.data_root.glob('episode_*/wilor_robot_actions.npz')))
    if not episodes:
        parser.error('No WiLoR actions found')
    summaries=[]
    for ep in episodes:
        data,summary=build_episode(ep)
        write_episode(ep,data,summary)
        summaries.append(summary)
        print(json.dumps({k:summary[k] for k in ('episode','frames','depth_fused_frames',
                                                  'tip_depth_frames','palm_depth_frames','wilor_fallback_frames')}),flush=True)
    (args.data_root/f'{STEM}_summary.json').write_text(json.dumps({
        'model':'WiLoR ViT-H/16 rotation + WiLoR 2D projection + aligned ZED depth position',
        'total_frames':sum(s['frames'] for s in summaries),
        'depth_fused_frames':sum(s['depth_fused_frames'] for s in summaries),
        'robot_base_calibrated':False,'actual_robot_commands_sent':False,
        'episodes':summaries},indent=2)+'\n')


if __name__=='__main__':
    main()
