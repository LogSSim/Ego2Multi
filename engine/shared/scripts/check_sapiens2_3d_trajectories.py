#!/usr/bin/env python3
"""Independently audit direct Sapiens2/depth observations and assisted exports.

Does not import the extractor or the fusion implementation. All direct points
are recomputed from original depth arrays and metadata camera intrinsics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
         'index_mcp', 'index_pip', 'index_dip', 'index_tip',
         'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
         'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
         'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip']


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (label, actual.shape, expected.shape)
    if actual.dtype.kind in 'fc' or expected.dtype.kind in 'fc':
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12,
                                   equal_nan=True, err_msg=label)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=label)


def nullable(value):
    if isinstance(value, np.ndarray):
        return nullable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [nullable(x) for x in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def csv_value(actual, expected, label):
    expected = nullable(expected)
    if expected is None:
        assert actual == '', (label, actual, 'expected blank')
    elif isinstance(expected, bool):
        assert actual == str(expected), (label, actual, expected)
    elif isinstance(expected, str):
        assert actual == expected, (label, actual, expected)
    elif isinstance(expected, int):
        assert int(actual) == expected, (label, actual, expected)
    else:
        equal(float(actual), expected, label)


def check_csv(path, rows):
    with path.open(newline='') as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(rows), (path, len(saved), len(rows))
    for i, (actual, expected) in enumerate(zip(saved, rows)):
        assert set(actual) == set(expected), (path, 'column mismatch')
        for key, value in expected.items():
            csv_value(actual[key], value, f'{path.name}:{i}:{key}')


def strict_json(path):
    def reject_constant(text):
        raise AssertionError(f'{path}: non-standard JSON {text}')
    return json.loads(path.read_text(), parse_constant=reject_constant)


def reference_frame(depth, uv, valid, K):
    """Independent implementation using homogeneous rays, without model 3D."""
    h, w = depth.shape
    points = np.full((21, 3), np.nan)
    z_sample = np.full(21, np.nan)
    center = np.full(21, np.nan)
    spread = np.full(21, np.nan)
    mad = np.full(21, np.nan)
    count = np.zeros(21, dtype=np.int16)
    state = np.full(21, 'invalid_2d', dtype='<U24')
    inverse = np.linalg.inv(K)
    for j in range(21):
        if not valid[j] or not np.isfinite(uv[j]).all():
            continue
        x, y = np.round(uv[j]).astype(np.int64)
        if 0 <= x < w and 0 <= y < h:
            z = float(depth[y, x])
            if np.isfinite(z) and 0.2 < z < 3.0:
                center[j] = z
        if min(x, y) < 3 or x + 3 >= w or y + 3 >= h:
            state[j] = 'image_border'
            continue
        values = depth[y - 3:y + 4, x - 3:x + 4].reshape(-1)
        values = values[np.isfinite(values) & (values > 0.2) & (values < 3.0)]
        count[j] = values.size
        if values.size:
            lo, hi = np.quantile(values, [0.1, 0.9])
            spread[j] = hi - lo
            median = np.median(values)
            mad[j] = np.median(abs(values - median))
        if count[j] < 20:
            state[j] = 'insufficient_depth'
        elif spread[j] > 0.04:
            state[j] = 'depth_discontinuity'
        else:
            state[j] = 'local_depth_pass'
            z_sample[j] = float(median)
            ray = inverse @ np.array([*uv[j], 1.0], dtype=np.float64)
            points[j] = ray * z_sample[j] / ray[2]
    return {'keypoints_depth_camera_m': points, 'depth_sample_m': z_sample,
            'depth_center_pixel_m': center, 'depth_sample_valid': state == 'local_depth_pass',
            'depth_sample_status': state, 'depth_patch_count': count,
            'depth_patch_span_m': spread, 'depth_patch_mad_m': mad}


def direct_csv_rows(d):
    rows, joints = [], []
    for i in range(len(d['frame_index'])):
        row = {k: d[k][i] for k in ('frame_index', 'zed_image_timestamp_ns', 'timestamp_unix_ns', 'time_s')}
        for name, j in [('thumb', 4), ('index', 8)]:
            for field, value in zip(('u_px', 'v_px'), d['keypoints_2d_px'][i, j]):
                row[f'{name}_{field}'] = value
            row[f'{name}_score'] = d['keypoint_scores'][i, j]
            row[f'{name}_depth_local_valid'] = d['depth_sample_valid'][i, j]
            row[f'{name}_geometry_valid'] = d[f'{name}_geometry_valid'][i]
            row[f'{name}_depth_status'] = d['depth_sample_status'][i, j]
            for axis, value in zip('xyz', d[f'{name}_tip_camera_m'][i]):
                row[f'{name}_{axis}_m'] = value
        row.update(pair_depth_local_valid=d['pair_valid'][i], pair_geometry_valid=d['pair_geometry_valid'][i],
                   pinch_distance_m=d['pinch_distance_m'][i], palm_valid=d['palm_valid'][i])
        for prefix, field in [('midpoint', 'midpoint_camera_m'), ('palm_midpoint', 'palm_midpoint_camera_m')]:
            for axis, value in zip('xyz', d[field][i]):
                row[f'{prefix}_{axis}_m'] = value
        rows.append(row)
        for j in range(9):
            joint = {k: d[k][i] for k in ('frame_index', 'zed_image_timestamp_ns', 'time_s')}
            joint.update(joint_id=j, joint_name=NAMES[j], u_px=d['keypoints_2d_px'][i, j, 0],
                         v_px=d['keypoints_2d_px'][i, j, 1], score=d['keypoint_scores'][i, j],
                         depth_local_valid=d['depth_sample_valid'][i, j], depth_status=d['depth_sample_status'][i, j])
            joint.update({f'{axis}_m': value for axis, value in zip('xyz', d['keypoints_depth_camera_m'][i, j])})
            joints.append(joint)
    return rows, joints


def assisted_csv_rows(d):
    rows = []
    for i in range(len(d['frame_index'])):
        row = {k: d[k][i] for k in ('frame_index', 'zed_image_timestamp_ns', 'time_s', 'valid', 'position_source')}
        row.update(depth_fused=d['fused_valid'][i], gripper_open_fraction=d['gripper_open_fraction'][i])
        row.update(zip(('x_m', 'y_m', 'z_m', 'roll_rad', 'pitch_rad', 'yaw_rad', 'grasp'), d['action_camera_xyz_rpy_grasp'][i]))
        row.update(zip(('qx', 'qy', 'qz', 'qw'), d['quaternion_xyzw'][i]))
        for name in ('thumb', 'index'):
            row.update({f'{name}_assisted_{axis}_m': value for axis, value in zip('xyz', d[f'{name}_tip_camera_m'][i])})
        rows.append(row)
    return rows


def check_episode(ep, out):
    d = load(out / 'direct_depth_trajectory.npz')
    prediction = load(ep / 'hand_pose_sapiens2.npz')
    manifest = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    capture = strict_json(ep / 'metadata.json')
    K = np.asarray(capture['cameras']['zed']['left']['K'])
    assert capture['cameras']['zed']['left']['rectified']
    assert 'optical Z in meters' in capture['cameras']['zed']['saved_depth']
    n = len(manifest)
    assert d['keypoints_depth_camera_m'].shape == (n, 21, 3)
    for k in ('frame_index', 'zed_image_timestamp_ns', 'timestamp_unix_ns', 'camera_matrix',
              'keypoints_2d_px', 'keypoint_scores', 'keypoint_valid'):
        np.testing.assert_array_equal(d[k], prediction[k], err_msg=k)
    for k, values in [('frame_index', [r['index'] for r in manifest]),
                      ('zed_image_timestamp_ns', [r['zed']['image_timestamp_ns'] for r in manifest]),
                      ('timestamp_unix_ns', [r['zed']['host_unix_ns'] for r in manifest])]:
        assert d[k].dtype.kind in 'iu', k
        equal(d[k], values, k)
    assert (np.diff(d['zed_image_timestamp_ns']) > 0).all()
    equal(d['time_s'], (d['zed_image_timestamp_ns'] - d['zed_image_timestamp_ns'][0]) * 1e-9, 'relative time')
    equal(K, d['camera_matrix'], 'capture K')
    assert str(d['camera_name']) == 'zed_left' and str(d['hand']) == 'right'
    meta = json.loads(str(d['metadata_json']))
    assert meta['joint_names'] == NAMES
    assert not meta['world_or_robot_base_calibrated'] and not meta['temporal_smoothing']
    for filename, sha in meta['source_files_sha256'].items():
        assert digest(ep / filename) == sha, filename
    pmeta = json.loads(str(prediction['metadata_json']))
    uv = d['keypoints_2d_px']; scores = d['keypoint_scores']
    valid_2d = np.isfinite(uv).all(axis=2) & np.isfinite(scores) & (scores >= pmeta['score_threshold'])
    valid_2d &= (uv[..., 0] >= 0) & (uv[..., 0] <= 1279) & (uv[..., 1] >= 0) & (uv[..., 1] <= 719)
    equal(d['keypoint_valid'], valid_2d, '2D score/finite/bounds mask')
    for i, record in enumerate(manifest):
        with np.load(ep / record['file'], allow_pickle=False) as raw:
            depth = raw['zed_depth_m']
            assert depth.dtype == np.float32 and depth.shape == raw['zed_left_rgb'].shape[:2] == (720, 1280)
        ref = reference_frame(depth, uv[i], valid_2d[i], K)
        for key, value in ref.items():
            equal(d[key][i], value, f'frame {i}: {key}')
    xyz = d['keypoints_depth_camera_m']; valid = d['depth_sample_valid']
    assert np.isnan(xyz[~valid]).all() and np.isfinite(xyz[valid]).all()
    assert np.isnan(d['depth_sample_m'][~valid]).all()
    equal(d['thumb_tip_camera_m'], xyz[:, 4], 'thumb 4')
    equal(d['index_tip_camera_m'], xyz[:, 8], 'index 8')
    pair = valid[:, 4] & valid[:, 8]
    palm = valid[:, 2] & valid[:, 5]
    equal(d['pair_valid'], pair, 'tip pair mask')
    equal(d['palm_valid'], palm, 'MCP palm mask')
    equal(d['midpoint_camera_m'][pair], (xyz[pair, 4] + xyz[pair, 8]) * .5, 'tip midpoint')
    equal(d['palm_midpoint_camera_m'][palm], (xyz[palm, 2] + xyz[palm, 5]) * .5, 'palm midpoint')
    equal(d['pinch_distance_m'][pair], np.linalg.norm(xyz[pair, 8] - xyz[pair, 4], axis=1), 'pinch distance')
    assert np.isnan(d['midpoint_camera_m'][~pair]).all() and np.isnan(d['pinch_distance_m'][~pair]).all()
    assert np.isnan(d['palm_midpoint_camera_m'][~palm]).all()
    thumb_geometry = valid[:, 2] & valid[:, 4] & (np.linalg.norm(xyz[:, 4] - xyz[:, 2], axis=1) <= .10)
    index_geometry = valid[:, 5] & valid[:, 8] & (np.linalg.norm(xyz[:, 8] - xyz[:, 5], axis=1) <= .12)
    equal(d['thumb_geometry_valid'], thumb_geometry, 'thumb geometry')
    equal(d['index_geometry_valid'], index_geometry, 'index geometry')
    equal(d['pair_geometry_valid'], thumb_geometry & index_geometry, 'pair geometry')
    projected = xyz[valid] @ K.T
    projected = projected[:, :2] / projected[:, 2:]
    error = float(np.max(np.abs(projected - uv[valid])))
    assert error < 1e-9, error
    rows, joints = direct_csv_rows(d)
    check_csv(out / 'direct_depth_trajectory.csv', rows)
    check_csv(out / 'thumb_index_joints.csv', joints)
    saved_json = strict_json(out / 'direct_depth_trajectory.json')
    assert saved_json['metadata'] == meta and len(saved_json['frames']) == n
    for i, row in enumerate(saved_json['frames']):
        for key, value in row.items():
            assert value == nullable(d[key][i]), (i, key, 'JSON mismatch')
    assisted = load(out / 'robot_trajectory.npz')
    old_assisted = load(ep / 'sapiens2_depth_fused_actions.npz')
    wilor = load(ep / 'wilor_robot_actions.npz')
    assert set(assisted) == set(old_assisted)
    for key in assisted:
        if key != 'metadata_json':
            np.testing.assert_array_equal(assisted[key], old_assisted[key], err_msg=key)
    equal(assisted['T_camera_gripper'][:, :3, :3], wilor['T_camera_gripper'][:, :3, :3], 'WiLoR orientation')
    for key in ('grasp_state', 'gripper_open_fraction', 'quaternion_xyzw'):
        np.testing.assert_array_equal(assisted[key], wilor[key], err_msg=key)
    robot_rows = assisted_csv_rows(assisted)
    check_csv(out / 'robot_trajectory.csv', robot_rows)
    robot_json = strict_json(out / 'robot_trajectory.json')
    assert robot_json['metadata'] == json.loads(str(assisted['metadata_json']))
    assert len(robot_json['frames']) == n
    for actual, expected in zip(robot_json['frames'], robot_rows):
        assert actual == {k: nullable(v) for k, v in expected.items()}
    assert robot_json['metadata']['trajectory_kind'] == 'model_assisted_robot_trajectory'
    assert robot_json['metadata']['exported_source_sha256'] == digest(ep / 'sapiens2_depth_fused_actions.npz')
    return dict(episode=ep.name, frames=n, passed=True, thumb_depth_frames=int(valid[:, 4].sum()),
                index_depth_frames=int(valid[:, 8].sum()), pair_depth_frames=int(pair.sum()),
                pair_geometry_frames=int((thumb_geometry & index_geometry).sum()),
                palm_depth_frames=int(palm.sum()), maximum_reprojection_error_px=error,
                assisted_fields_exactly_equal=len(assisted)-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/sapiens2_3d_trajectories')
    args = parser.parse_args()
    baseline = strict_json(args.data_root / 'hand_2d_comparison_source_baseline.json')
    for name, entry in baseline.items():
        path = args.data_root / name
        stat = path.stat()
        assert digest(path) == entry['sha256'], f'source changed: {name}'
        assert stat.st_size == entry['size'] and stat.st_mtime_ns == entry['mtime_ns'], f'source changed: {name}'
    episodes = sorted(args.output_root.glob('episode_*'))
    assert episodes, 'No exported episodes found'
    reports = [check_episode(args.data_root / out.name, out) for out in episodes]
    report = dict(passed=True, total_frames=sum(r['frames'] for r in reports),
                  independent_raw_depth_recomputation=True, source_baseline_unchanged_files=len(baseline),
                  checks=['21-joint identity and thumb/index mapping', 'raw depth patch statistics and optical-Z backprojection',
                          'image and host timestamps', 'local-depth/geometry/palm masks', 'NaN/CSV blank/JSON null',
                          'projection roundtrip', 'assisted NPZ exact field preservation', 'WiLoR orientation/grasp preservation'],
                  episodes=reports)
    destination = args.output_root / 'qa.json'
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
