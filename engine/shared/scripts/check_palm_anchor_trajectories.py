#!/usr/bin/env python3
"""Independently verify exported camera targets against multi-palm-anchor inputs."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
inputs = root / 'new_data/palm_anchor_fusion'
outputs = root / 'new_data/palm_anchor_trajectories'
checks = []
for ep in sorted(inputs.glob('episode_*')):
    with np.load(ep / 'palm_anchor_fusion.npz', allow_pickle=False) as z:
        src = {k: z[k].copy() for k in z.files}
    for method in ('multi',):
        for stage in ('raw', 'xyz_smoothed'):
            path = outputs / ep.name / f'{method}_{stage}.npz'
            with np.load(path, allow_pickle=False) as z:
                d = {k: z[k].copy() for k in z.files}
            n = len(src['frame_index'])
            for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s'):
                np.testing.assert_array_equal(d[k], src[k])
            for k in ('timestamp_unix_ns', 'zed_image_timestamp_ns'):
                assert d[k].dtype.kind in 'iu'
            xyz = src[f'{method}_xyz_m' if stage == 'raw' else f'{method}_xyz_smoothed_m']
            np.testing.assert_array_equal(d['position_camera_m'], xyz)
            np.testing.assert_array_equal(d['position_valid'], src[f'{method}_valid'])
            np.testing.assert_array_equal(d['rotation_matrix'], src['orientation_matrix'])
            for k in ('rotation_valid', 'aperture_valid', 'gripper_open_fraction', 'gripper_closure_fraction'):
                np.testing.assert_array_equal(d[k], src[k])
            valid = d['position_valid'] & d['rotation_valid']
            action = valid & d['aperture_valid']
            np.testing.assert_array_equal(d['valid'], valid)
            np.testing.assert_array_equal(d['action_valid'], action)
            assert str(d['camera_name']) == 'zed_left'
            assert not bool(d['robot_base_calibrated'])
            assert 'T_base_tcp' not in d
            target = d['T_camera_gripper']
            np.testing.assert_array_equal(target[valid, :3, 3], xyz[valid])
            np.testing.assert_array_equal(target[valid, :3, :3], src['orientation_matrix'][valid])
            np.testing.assert_array_equal(target[valid, 3, :], np.tile([0., 0., 0., 1.], (valid.sum(), 1)))
            assert np.isnan(target[~valid]).all()
            r = target[valid, :3, :3]
            np.testing.assert_allclose(r.transpose(0, 2, 1) @ r, np.tile(np.eye(3), (valid.sum(), 1, 1)), atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-6)
            q = d['quaternion_xyzw']
            np.testing.assert_allclose(Rotation.from_quat(q[valid]).as_matrix(), r, atol=1e-10)
            assert np.isnan(q[~valid]).all()
            for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
                np.testing.assert_allclose(Rotation.from_euler('xyz', d[key][valid]).as_matrix(), r, atol=1e-10)
                assert np.isnan(d[key][~valid]).all()
            consecutive = valid[1:] & valid[:-1] & (np.diff(d['time_s']) <= .2)
            assert np.all(np.sum(q[1:][consecutive] * q[:-1][consecutive], axis=1) >= -1e-12)
            a7 = d['action_camera_xyz_rpy_closure']
            a10 = d['action_camera_10d_closure']
            np.testing.assert_array_equal(a7[action, :3], xyz[action])
            np.testing.assert_array_equal(a7[action, 3:6], d['rpy_xyz_unwrapped_rad'][action])
            np.testing.assert_array_equal(a7[action, 6], d['gripper_closure_fraction'][action])
            np.testing.assert_array_equal(a10[action, :3], xyz[action])
            np.testing.assert_array_equal(a10[action, 3:9], target[action, :3, :2].reshape(-1, 6))
            np.testing.assert_array_equal(a10[action, 9], d['gripper_closure_fraction'][action])
            assert np.isnan(a7[~action]).all() and np.isnan(a10[~action]).all()
            assert np.all(np.asarray(d['invalid_reason'])[~action] != '')
            with path.with_suffix('.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == n
            for i, row in enumerate(rows):
                for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns'):
                    assert int(row[k]) == int(src[k][i])
            payload=json.loads(path.with_suffix('.json').read_text())
            assert len(payload['frames']) == n
            for i, record in enumerate(payload['frames']):
                for k in ('timestamp_unix_ns','zed_image_timestamp_ns'):
                    assert isinstance(record[k],str) and int(record[k])==int(src[k][i])
                if not action[i]:
                    assert all(v is None for v in record['action_camera_xyz_rpy_closure'])
                else:
                    np.testing.assert_array_equal(record['action_camera_xyz_rpy_closure'],a7[i])
                if not valid[i]:
                    assert all(v is None for row in record['T_camera_gripper'] for v in row)
            for k in ('multi_status','multi_translation_m','multi_inlier_count','multi_mcp_inlier_count',
                'multi_support_score','anchor_inlier','anchor_residual_m','anchor_depth_valid',
                'anchor_joint_ids_sapiens','anchor_joint_ids_wilor'):
                if k in src:
                    np.testing.assert_array_equal(d['raw_'+k],src[k])
            checks.append(dict(episode=ep.name, variant=path.stem, frames=n,
                action_valid_frames=int(action.sum()),
                output_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(checks) == 6
report = dict(status='passed', outputs=len(checks),
    checks=['exact source position/rotation/opening and integer timestamps',
            'validity masks and NaN complete targets without interpolation',
            'SO(3), quaternion and Euler round trip; quaternion sign continuity',
            '7D/10D actions and CSV row identities', 'camera frame retained; no invented base calibration'],
    sequences=checks)
(outputs / 'independent_export_qa.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
