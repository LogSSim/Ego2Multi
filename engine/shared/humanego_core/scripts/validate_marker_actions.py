#!/usr/bin/env python3
"""Read-only validation of absolute marker-frame grasp action exports."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9, equal_nan=True)


def vector(data, key, count, boolean=False):
    values = np.asarray(data[key])
    if values.shape != (count,):
        raise ValueError(f'{key} must have shape ({count},)')
    if boolean and values.dtype != np.bool_:
        raise ValueError(f'{key} must be a boolean mask')
    return values


def validate_actions(data):
    indices = np.asarray(data['frame_index'])
    if indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('frame_index must be a nonempty integer vector')
    count = len(indices)
    if (np.diff(indices) <= 0).any():
        raise ValueError('Frame IDs must increase strictly')
    timestamps = vector(data, 'head_image_timestamp_ns', count)
    if not np.issubdtype(timestamps.dtype, np.integer) or (np.diff(timestamps) <= 0).any():
        raise ValueError('Image timestamps must increase strictly in nanoseconds')
    times = vector(data, 'time_s', count)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('time_s must increase strictly')
    same(times - times[0], (timestamps - timestamps[0]) * 1e-9)
    valid = vector(data, 'pose_valid', count, True)
    grasp_valid = vector(data, 'grasp_valid', count, True)
    action_valid = vector(data, 'action_valid', count, True)
    np.testing.assert_array_equal(action_valid, valid & grasp_valid)
    states = vector(data, 'grasp_state', count)
    if not np.isin(states[grasp_valid], [0, 1]).all():
        raise ValueError('Valid gripper labels must be 0=open or 1=closed')
    shapes = {'T_marker_grasp': (count, 4, 4), 'position_marker_m': (count, 3),
              'rotation_matrix': (count, 3, 3), 'quaternion_xyzw': (count, 4),
              'rpy_xyz_rad': (count, 3), 'rotation_6d': (count, 6), 'action': (count, 10)}
    for key, shape in shapes.items():
        if np.asarray(data[key]).shape != shape:
            raise ValueError(f'{key} must have shape {shape}')
        if not np.isfinite(data[key][valid]).all():
            raise ValueError(f'{key} contains a nonfinite value marked as a valid pose')
    poses = data['T_marker_grasp']
    matrices = data['rotation_matrix']
    same(data['position_marker_m'], poses[:, :3, 3])
    same(matrices, poses[:, :3, :3])
    same(data['rotation_6d'], poses[:, :3, :2].reshape(count, 6))
    same(data['action'], np.c_[data['position_marker_m'], data['rotation_6d'], states])
    if valid.any():
        rotations = matrices[valid]
        same(rotations.transpose(0, 2, 1) @ rotations, np.broadcast_to(np.eye(3), rotations.shape))
        same(np.linalg.det(rotations), np.ones(valid.sum()))
        same(poses[valid, 3], np.tile([0, 0, 0, 1], (valid.sum(), 1)))
        same(np.linalg.norm(data['quaternion_xyzw'][valid], axis=1), np.ones(valid.sum()))
        same(Rotation.from_quat(data['quaternion_xyzw'][valid]).as_matrix(), rotations)
        same(Rotation.from_euler('xyz', data['rpy_xyz_rad'][valid]).as_matrix(), rotations)
    metadata = json.loads(str(data['metadata_json']))
    if metadata.get('coordinate_frame') != 'desk_marker' or metadata.get('controlled_frame') != 'grasp_center_not_flange':
        raise ValueError('Expected explicit desk-marker grasp-center coordinate contract')
    if metadata.get('position_units') != 'metres' or metadata.get('robot_base_or_flange_calibration_applied') is not False:
        raise ValueError('Marker action units or calibration contract is incompatible')
    return dict(frames=count, valid_poses=int(valid.sum()), valid_actions=int(action_valid.sum()))


def validate_csv(path, data):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(data['frame_index']):
        raise ValueError('CSV frame count differs from NPZ')
    integer_columns = {'frame_index': 'frame_index', 'head_image_timestamp_ns': 'head_image_timestamp_ns',
                       'grasp_state': 'grasp_state'}
    for column, key in integer_columns.items():
        np.testing.assert_array_equal(np.asarray([int(row[column]) for row in rows]), data[key])
    for column in ('pose_valid', 'grasp_valid'):
        if any(row[column] not in ('True', 'False') for row in rows):
            raise ValueError('CSV boolean mask is malformed')
        np.testing.assert_array_equal(np.asarray([row[column] == 'True' for row in rows]), data[column])
    mappings = {'time_s': data['time_s']}
    for columns, key in [(('x_m', 'y_m', 'z_m'), 'position_marker_m'),
                         (('qx', 'qy', 'qz', 'qw'), 'quaternion_xyzw'),
                         (('roll_rad', 'pitch_rad', 'yaw_rad'), 'rpy_xyz_rad')]:
        mappings.update({column: data[key][:, index] for index, column in enumerate(columns)})
    for column, expected in mappings.items():
        same(np.asarray([float(row[column]) for row in rows]), expected)


def validate_episode(directory, geometry_path=None):
    raw = load_npz(directory / 'actions_marker_raw.npz')
    smoothed = load_npz(directory / 'actions_marker_smoothed.npz')
    reports = {label: validate_actions(data) for label, data in [('raw', raw), ('smoothed', smoothed)]}
    for key in ('frame_index', 'head_image_timestamp_ns', 'time_s', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(raw[key], smoothed[key])
    for label, data in [('raw', raw), ('smoothed', smoothed)]:
        validate_csv(directory / f'actions_marker_{label}.csv', data)
    trajectory = load_npz(directory / 'trajectory.npz')
    for key in ('frame_index', 'head_image_timestamp_ns', 'time_s', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(raw[key], trajectory[key])
    np.testing.assert_array_equal(raw['pose_valid'], trajectory['source_pose_valid'])
    np.testing.assert_array_equal(smoothed['pose_valid'], trajectory['pose_valid'])
    np.testing.assert_array_equal(raw['T_marker_grasp'], trajectory['T_marker_grasp_raw'])
    np.testing.assert_array_equal(smoothed['T_marker_grasp'], trajectory['T_marker_grasp'])
    selected = vector(trajectory, 'processing_mask', len(raw['frame_index']), True)
    np.testing.assert_array_equal(smoothed['T_marker_grasp'][~selected], raw['T_marker_grasp'][~selected])
    np.testing.assert_array_equal(smoothed['pose_valid'][~selected], raw['pose_valid'][~selected])
    marker_valid = vector(trajectory, 'head_marker_valid', len(raw['frame_index']), True)
    if (smoothed['pose_valid'] & ~marker_valid).any():
        raise ValueError('A missing marker pose was replaced with a valid action')
    if geometry_path is not None:
        geometry = load_npz(geometry_path)
        for key in ('frame_index', 'head_image_timestamp_ns'):
            np.testing.assert_array_equal(raw[key], geometry[key])
        np.testing.assert_array_equal(marker_valid, geometry['head_marker_valid'])
        metadata = json.loads(str(raw['metadata_json']))['geometry_metadata']
        if int(geometry['reference_marker_id']) != metadata['marker_id']:
            raise ValueError('Marker ID differs between action and geometry')
        same(float(geometry['marker_size_m']), metadata['marker_size_m'])
    objects = load_npz(directory / 'object_positions.npz')
    np.testing.assert_array_equal(objects['frame_index'], raw['frame_index'])
    verification = json.loads((directory / 'verification.json').read_text())
    if verification['status'] != 'passed' or verification['frames'] != len(raw['frame_index']):
        raise ValueError('Processing verification is missing or inconsistent')
    return dict(status='passed', variants=reports, csv_matches_npz=True,
                timestamps_and_gripper_preserved=True, preserved_frames=int((~selected).sum()),
                excluded_poses_exactly_preserved=True, coordinate_frame='desk_marker',
                controlled_frame='grasp_center_not_flange', robot_commands_sent=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode_directory', type=Path)
    parser.add_argument('--geometry', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_episode(args.episode_directory, args.geometry), indent=2))


if __name__ == '__main__':
    main()
