#!/usr/bin/env python3
"""Export thumb/index trajectories from existing full WiLoR ZED results.

No inference, interpolation, temporal filtering, or depth fitting is performed.
Tip rotations are geometric frames defined by the distal bone and a hand normal;
they are not independently measured nail orientations or MANO joint rotations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
THUMB_IDS = [6, 7, 0]  # MPS: MCP, IP, tip; CMC is not in this source ordering.
INDEX_IDS = [8, 9, 10, 1]  # MPS: MCP, PIP, DIP, tip.


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if np.isfinite(norm) and norm > 1e-7 else None


def pose(origin, x, y_hint):
    """Return camera-from-local transform with orthogonalized X/Y axes."""
    out = np.full((4, 4), np.nan, np.float64)
    if not np.isfinite(origin).all():
        return out
    x = unit(x)
    if x is None:
        return out
    y = unit(y_hint - x * np.dot(x, y_hint))
    if y is None:
        return out
    z = unit(np.cross(x, y))
    if z is None:
        return out
    out = np.eye(4)
    out[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    out[:3, 3] = origin
    return out


def tip_pose(tip, previous_joint, normal):
    """X follows the distal bone; Z follows projected hand normal."""
    x = unit(tip - previous_joint)
    if x is None:
        return np.full((4, 4), np.nan)
    z = unit(normal - x * np.dot(normal, x))
    if z is None:
        return np.full((4, 4), np.nan)
    return pose(tip, x, np.cross(z, x))


def quaternions(poses):
    """Convert SO(3) to XYZW and keep quaternion signs continuous."""
    result = np.full((len(poses), 4), np.nan, np.float64)
    previous = None
    for i, transform in enumerate(poses):
        r = transform[:3, :3]
        if not np.isfinite(r).all():
            previous = None
            continue
        trace = float(np.trace(r))
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            q = np.array([(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
                          (r[1, 0] - r[0, 1]) / s, 0.25 * s])
        else:
            j = int(np.argmax(np.diag(r)))
            k, m = (j + 1) % 3, (j + 2) % 3
            s = np.sqrt(max(0.0, 1 + r[j, j] - r[k, k] - r[m, m])) * 2
            q = np.empty(4)
            q[j] = 0.25 * s
            q[k] = (r[j, k] + r[k, j]) / s
            q[m] = (r[j, m] + r[m, j]) / s
            q[3] = (r[m, k] - r[k, m]) / s
        q /= np.linalg.norm(q)
        if previous is not None and np.dot(q, previous) < 0 or previous is None and q[3] < 0:
            q = -q
        result[i], previous = q, q
    return result.astype(np.float32)


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def validate(data, source):
    valid = data['valid']
    np.testing.assert_array_equal(data['thumb_tip_camera_m'], source[:, 0])
    np.testing.assert_array_equal(data['index_tip_camera_m'], source[:, 1])
    np.testing.assert_allclose(data['midpoint_camera_m'][valid],
                               (source[valid, 0] + source[valid, 1]) / 2, atol=1e-7)
    max_orthogonality_error = 0.0
    min_determinant = 1.0
    for name in ('thumb_tip_pose_camera', 'index_tip_pose_camera', 'pinch_pose_camera',
                 'index_pose_in_thumb'):
        transforms = data[name]
        ok = np.isfinite(transforms).all(axis=(1, 2))
        if not np.any(ok):
            continue
        rotations = transforms[ok, :3, :3].astype(np.float64)
        error = float(np.max(np.abs(np.swapaxes(rotations, 1, 2) @ rotations - np.eye(3))))
        determinants = np.linalg.det(rotations)
        assert error < 2e-6 and np.allclose(determinants, 1.0, atol=2e-6)
        np.testing.assert_array_equal(transforms[ok, 3], np.tile([0, 0, 0, 1], (ok.sum(), 1)))
        max_orthogonality_error = max(max_orthogonality_error, error)
        min_determinant = min(min_determinant, float(determinants.min()))
    both = data['thumb_pose_valid'] & data['index_pose_valid']
    if np.any(both):
        np.testing.assert_allclose(data['thumb_tip_pose_camera'][both] @ data['index_pose_in_thumb'][both],
                                   data['index_tip_pose_camera'][both], atol=2e-6)
    assert np.all(np.diff(data['frame_index']) > 0)
    assert np.all(np.diff(data['zed_image_timestamp_ns']) > 0)
    return {'tip_positions_exactly_match_source': True,
            'strictly_increasing_frames_and_timestamps': True,
            'poses_are_right_handed_orthonormal': True,
            'max_rotation_orthogonality_error': max_orthogonality_error,
            'minimum_rotation_determinant': min_determinant,
            'homogeneous_pose_bottom_rows_valid': True,
            'relative_pose_composition_verified': True}


def process_episode(ep: Path, hand: str):
    path = ep / 'hand_pose_wilor_official.npz'
    side = ('left', 'right').index(hand)
    with np.load(path, allow_pickle=False) as src:
        xyz = src['keypoints_camera_m'][:, side].copy()
        uv = src['keypoints_projection_px'][:, side].copy()
        present = src['output_present'][:, side].copy()
        n = len(xyz)
        data = {key: src[key].copy() for key in (
            'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
        data['detection_confidence'] = src['detection_confidence'][:, side].copy()
        data['hand_bbox'] = src['hand_bbox'][:, side].copy()
    if not n:
        raise ValueError(f'No frames: {path}')
    data['time_s'] = (data['zed_image_timestamp_ns'] - data['zed_image_timestamp_ns'][0]) * 1e-9
    valid = present & np.isfinite(xyz[:, [0, 1]]).all(axis=(1, 2)) & (xyz[:, [0, 1], 2] > 0).all(axis=1)
    midpoint = ((xyz[:, 0].astype(np.float64) + xyz[:, 1]) * .5).astype(np.float32)
    pinch_vector = xyz[:, 1] - xyz[:, 0]
    distance = np.linalg.norm(pinch_vector, axis=1)
    direction_valid = valid & (distance > 1e-7)
    direction = np.full((n, 3), np.nan, np.float32)
    direction[direction_valid] = pinch_vector[direction_valid] / distance[direction_valid, None]
    frames = {name: np.full((n, 4, 4), np.nan) for name in (
        'thumb_tip_pose_camera', 'index_tip_pose_camera', 'pinch_pose_camera', 'index_pose_in_thumb')}
    for i in np.flatnonzero(valid):
        p = xyz[i].astype(np.float64)
        pinch = pose(midpoint[i], p[8] - p[6], (p[6] + p[8]) * .5 - p[5])
        frames['pinch_pose_camera'][i] = pinch
        if not np.isfinite(pinch).all():
            continue
        thumb = tip_pose(p[0], p[7], pinch[:3, 2])
        index = tip_pose(p[1], p[10], pinch[:3, 2])
        frames['thumb_tip_pose_camera'][i] = thumb
        frames['index_tip_pose_camera'][i] = index
        if np.isfinite(thumb).all() and np.isfinite(index).all():
            relative = np.eye(4)
            relative[:3, :3] = thumb[:3, :3].T @ index[:3, :3]
            relative[:3, 3] = thumb[:3, :3].T @ (index[:3, 3] - thumb[:3, 3])
            frames['index_pose_in_thumb'][i] = relative
    data.update({key: value.astype(np.float32) for key, value in frames.items()})
    data.update(
        valid=valid, output_present=present, pinch_direction_valid=direction_valid,
        thumb_pose_valid=np.isfinite(frames['thumb_tip_pose_camera']).all(axis=(1, 2)),
        index_pose_valid=np.isfinite(frames['index_tip_pose_camera']).all(axis=(1, 2)),
        pinch_pose_valid=np.isfinite(frames['pinch_pose_camera']).all(axis=(1, 2)),
        thumb_tip_camera_m=xyz[:, 0], index_tip_camera_m=xyz[:, 1],
        thumb_tip_projection_px=uv[:, 0], index_tip_projection_px=uv[:, 1],
        thumb_joints_camera_m=xyz[:, THUMB_IDS], index_joints_camera_m=xyz[:, INDEX_IDS],
        thumb_joints_projection_px=uv[:, THUMB_IDS], index_joints_projection_px=uv[:, INDEX_IDS],
        midpoint_camera_m=midpoint, pinch_vector_camera_m=pinch_vector,
        pinch_distance_m=distance, pinch_direction_camera=direction,
        thumb_tip_quaternion_xyzw=quaternions(frames['thumb_tip_pose_camera']),
        index_tip_quaternion_xyzw=quaternions(frames['index_tip_pose_camera']),
        pinch_quaternion_xyzw=quaternions(frames['pinch_pose_camera']),
        index_in_thumb_quaternion_xyzw=quaternions(frames['index_pose_in_thumb']),
    )
    qa = validate(data, xyz)
    summary_path = ep / 'hand_pose_wilor_official_summary.json'
    source_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    metadata = {
        'episode': ep.name, 'hand': hand, 'frames': n, 'valid_frames': int(valid.sum()),
        'thumb_pose_valid_frames': int(data['thumb_pose_valid'].sum()),
        'index_pose_valid_frames': int(data['index_pose_valid'].sum()),
        'pinch_pose_valid_frames': int(data['pinch_pose_valid'].sum()),
        'model': 'WiLoR official ViT-H/16, 32 blocks, FP32',
        'source_file': str(path.resolve()), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'checkpoint_sha256': source_summary.get('model_checkpoint_sha256'),
        'coordinates': 'ZED left optical frame: X right, Y down, Z forward; metres',
        'camera_name': 'zed_left', 'temporal_smoothing': False, 'interpolation': False,
        'depth_scale': 'Original monocular WiLoR estimate; not calibrated against ZED depth or world frame',
        'time_s': 'Seconds since first ZED image timestamp; original int64 nanosecond timestamps retained',
        'thumb_joint_order': ['MCP', 'IP', 'tip'], 'thumb_source_joint_indices': THUMB_IDS,
        'index_joint_order': ['MCP', 'PIP', 'DIP', 'tip'], 'index_source_joint_indices': INDEX_IDS,
        'thumb_note': 'Source MPS 21 export does not include the thumb CMC joint',
        'pose_matrix_convention': '4x4 camera-from-local transform, column vectors; rotation columns are local axes in camera frame',
        'tip_pose_definition': 'Origin at tip; X is IP-to-tip (thumb) or DIP-to-tip (index); Z is the pinch-frame Z projected perpendicular to X; Y=Z cross X',
        'tip_rotation_note': 'Derived geometric finger frame; roll is assigned using the hand normal, not independently observed; not raw MANO joint rotations',
        'pinch_pose_definition': 'Origin at tip midpoint; X is thumb MCP to index MCP; Y is wrist to MCP midpoint orthogonalized against X; Z=X cross Y',
        'pinch_pose_note': 'Uses MCP axes for stability when fingertips touch; X need not align with the fingertip-to-fingertip vector',
        'pinch_vector_definition': 'Index tip minus thumb tip in camera frame',
        'relative_pose_definition': 'index_pose_in_thumb = inverse(thumb_tip_pose_camera) @ index_tip_pose_camera',
        'quaternion_order': 'x,y,z,w; consecutive valid quaternion signs made continuous',
        'missing_values': 'NaN in NPZ; null in JSON; empty numeric cells in CSV; check validity flags',
        'duration_s': float(data['time_s'][-1]),
        'pinch_distance_m_range': [float(distance[valid].min()), float(distance[valid].max())] if valid.any() else None,
        'qa': qa,
    }
    per_frame_names = list(data)
    per_frame_names.remove('camera_matrix')
    data.update(hand=np.asarray(hand), camera_name=np.asarray('zed_left'),
                coordinate_system=np.asarray(metadata['coordinates']),
                model=np.asarray(metadata['model']),
                thumb_joint_names=np.asarray(metadata['thumb_joint_order']),
                index_joint_names=np.asarray(metadata['index_joint_order']),
                quaternion_order=np.asarray('xyzw'),
                metadata_json=np.asarray(json.dumps(metadata)))
    stem = 'thumb_index_trajectory' if hand == 'right' else 'thumb_index_trajectory_left'
    np.savez_compressed(ep / f'{stem}.npz', **data)
    records = [{key: json_value(data[key][i]) for key in per_frame_names} for i in range(n)]
    (ep / f'{stem}.json').write_text(json.dumps({'metadata': metadata,
        'camera_matrix': data['camera_matrix'].tolist(), 'frames': records}, allow_nan=False, indent=2) + '\n')
    # Compact flat table; full joint positions and matrix transforms are in NPZ/JSON.
    scalar_names = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'valid',
                    'detection_confidence', 'pinch_distance_m', 'thumb_pose_valid', 'index_pose_valid', 'pinch_pose_valid']
    vectors = {'thumb_tip_camera_m': 'xyz', 'index_tip_camera_m': 'xyz', 'midpoint_camera_m': 'xyz',
               'pinch_vector_camera_m': 'xyz', 'pinch_direction_camera': 'xyz',
               'thumb_tip_projection_px': 'uv', 'index_tip_projection_px': 'uv',
               'thumb_tip_quaternion_xyzw': 'xyzw', 'index_tip_quaternion_xyzw': 'xyzw',
               'pinch_quaternion_xyzw': 'xyzw', 'index_in_thumb_quaternion_xyzw': 'xyzw'}
    header = scalar_names + [f'{key}_{axis}' for key, axes in vectors.items() for axis in axes]
    with (ep / f'{stem}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for i in range(n):
            values = [data[key][i] for key in scalar_names]
            values.extend(value for key in vectors for value in data[key][i])
            writer.writerow([json_value(v) for v in values])
    # Reload outputs to check serialization rather than only validating memory.
    with np.load(ep / f'{stem}.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['thumb_tip_camera_m'], xyz[:, 0])
        np.testing.assert_array_equal(saved['frame_index'], data['frame_index'])
    assert len(json.loads((ep / f'{stem}.json').read_text())['frames']) == n
    with (ep / f'{stem}.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == n
    metadata['outputs'] = [f'{stem}.{suffix}' for suffix in ('npz', 'json', 'csv')]
    print(f'{ep.name}: {int(valid.sum())}/{n} valid {hand} thumb/index frames', flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--episode', help='Process just this episode directory name')
    parser.add_argument('--hand', choices=('right', 'left'), default='right')
    args = parser.parse_args()
    episodes = [args.data_root / args.episode] if args.episode else sorted(
        path.parent for path in args.data_root.glob('episode_*/hand_pose_wilor_official.npz'))
    if not episodes:
        parser.error('No official WiLoR results found')
    summaries = [process_episode(ep, args.hand) for ep in episodes]
    run = {'model': 'WiLoR ViT-H/16 full FP32', 'hand': args.hand,
           'total_frames': sum(s['frames'] for s in summaries),
           'valid_frames': sum(s['valid_frames'] for s in summaries), 'episodes': summaries}
    name = 'thumb_index_trajectory_summary' + ('_left' if args.hand == 'left' else '')
    (args.data_root / f'{name}.json').write_text(json.dumps(run, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in run.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
