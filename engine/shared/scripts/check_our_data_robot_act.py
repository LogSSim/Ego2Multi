#!/usr/bin/env python3
"""Independent, offline audit of saved V6 robot labels and ACT observations.

Reconstructs rigid frame and dynamic tool conversions from rotation/translation
components; does not import the preparation script, mapping code, SDK or robot.
Only one recorded RGB/depth frame is loaded. All other source reads are compact
model/trajectory files, frame indexes and metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
from zipfile import ZipFile

import cv2
import numpy as np
import yaml


ORDER10 = ['x_m', 'y_m', 'z_m', 'R00', 'R01', 'R10', 'R11', 'R20', 'R21', 'grasp_binary']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def metadata(data):
    return json.loads(str(data['metadata_json']))


def close(actual, expected, label, atol=1e-11):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, err_msg=label)


def exact(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def pose_check(pose):
    assert pose.ndim == 3 and pose.shape[1:] == (4, 4)
    assert np.isfinite(pose).all()
    close(pose[:, 3], np.broadcast_to([0., 0., 0., 1.], (len(pose), 4)), 'homogeneous row')
    rotation = pose[:, :3, :3]
    close(rotation.transpose(0, 2, 1) @ rotation, np.broadcast_to(np.eye(3), rotation.shape), 'rotation orthogonality')
    close(np.linalg.det(rotation), np.ones(len(pose)), 'proper rotation')


def independently_convert(camera_pose, base, tool_by_state, states):
    """Component-wise conversion independent of the producer's matrix chain."""
    camera_pose = np.asarray(camera_pose)
    n = len(camera_pose)
    tools = np.stack([tool_by_state[int(g)] for g in states])
    hand = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    hand[:, :3, :3] = base[:3, :3] @ camera_pose[:, :3, :3]
    hand[:, :3, 3] = camera_pose[:, :3, 3] @ base[:3, :3].T + base[:3, 3]
    flange = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    flange[:, :3, :3] = hand[:, :3, :3] @ tools[:, :3, :3].transpose(0, 2, 1)
    flange[:, :3, 3] = hand[:, :3, 3] - np.einsum('nij,nj->ni', flange[:, :3, :3], tools[:, :3, 3])
    return hand, flange, tools


def action10(pose, states):
    result = np.empty((len(pose), 10), np.float32)
    result[:, :3] = pose[:, :3, 3]
    for column, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)], 3):
        result[:, column] = pose[:, i, j]
    result[:, 9] = states
    return result


def npy_header(archive_path, key):
    with ZipFile(archive_path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(stream)
    assert fortran is False
    return shape, dtype


def audit(root, ego, report, *, targets_only=False, prepared_root=None):
    index_path = root / 'input_episode_index.json'
    index = json.loads(index_path.read_text())
    conversion = json.loads((root / 'conversion_report.json').read_text())
    assert conversion['status'] == 'passed'
    assert index['camera_position_unchanged_confirmed'] is True
    assert conversion['camera_position_unchanged_confirmed'] is True
    assert isinstance(index['confirmation_source'], str) and 'User confirmed' in index['confirmation_source']
    assert conversion['confirmation_source'] == index['confirmation_source']
    assert conversion['hardware_connections'] == conversion['hardware_motion_calls'] == 0
    assert conversion['gripper_sdk_open'] == 850 and conversion['gripper_sdk_closed'] == 0
    assert conversion['tool_calibration_measured'] is False
    extrinsics = Path(conversion['camera_extrinsics'])
    assert sha(extrinsics) == conversion['camera_extrinsics_sha256']
    calibration = yaml.safe_load(extrinsics.read_text())
    assert calibration['units'] == 'meters' and calibration['cammount_link'] == 'link_base'
    assert calibration['camera']['stream'] == 'left_rectified_optical'
    base = np.asarray(calibration['T_base_zed'], float)
    pose_check(base[None])
    close(base, conversion['T_base_zed'], 'calibration transform')
    assert calibration['validation_status'] == conversion['calibration_validation_status']
    sys.path.insert(0, str(ego / 'Robot_rw/HumanEgo_replay/scripts'))
    from wilor_gripper_geometry import GripperTipModel
    model = GripperTipModel(ego / 'policy/assets/xarm_gripper/xarm_gripper_isaac_fixed_base.urdf')
    tools = {g: model.transform(g) for g in (0, 1)}
    close(tools[0], conversion['T_flange_pinch_open'], 'open physical tool')
    close(tools[1], conversion['T_flange_pinch_closed'], 'closed physical tool')
    expected_length_change = np.linalg.norm(tools[1][:3, 3] - tools[0][:3, 3])
    close(expected_length_change * 1000, conversion['tool_offset_change_mm'], 'tool change mm')
    assert sha(Path(conversion['robot_arm_urdf'])) == conversion['robot_arm_urdf_sha256']
    summaries = {row['episode']: row for row in conversion['episodes']}
    seen = set()
    total_frames = 0
    sample_done = False
    report.update(camera_confirmation_source=index['confirmation_source'],
        calibration_validation_status=calibration['validation_status'],
        tool_calibration_measured=False, gripper_sdk_mapping='850 * (1 - grasp)',
        stale_tool_metadata_note='SDK820 text in legacy geometry metadata is ignored; actual labels use open850/closed0.',
        action10_order=ORDER10, dynamic_tool_offset_change_mm=float(expected_length_change * 1000),
        targets_only=targets_only,
        checks=['source and compact dependency SHA256', 'independent rotation/translation retargeting',
            'dynamic physical fingertip compensation and roundtrip', 'raw causal observation vs smoothed V6 target',
            '10D row encoding', 'binary grasp and single-frame hold', 'times/units/camera provenance']
            + ([] if targets_only else ['one independent recorded RGB/depth resize', 'all prepared payload shapes']))
    for spec in index['episodes']:
        name = spec['name']
        assert name not in seen
        seen.add(name)
        folder = root / 'inputs' / name
        for relative, digest in spec['input_sha256'].items():
            assert sha(root / relative) == digest, f'input hash {relative}'
        v6 = read(folder / 'wilor_v6_smoothed.npz')
        raw = read(folder / 'wilor_v6_raw.npz')
        v5 = read(folder / 'wilor_v5_raw.npz')
        fused = read(folder / 'sapiens2_depth_fused_actions.npz')
        output_path = root / 'robot_targets' / name / 'robot_targets.npz'
        target = read(output_path)
        assert sha(output_path) == summaries[name]['output_sha256']
        dmeta, smeta, vmeta = metadata(target), metadata(v6), metadata(v5)
        assert dmeta['source_sha256'] == spec['input_sha256']
        assert dmeta['camera_position_unchanged_confirmed'] is True
        assert dmeta['hardware_connections'] == dmeta['hardware_motion_calls'] == 0
        assert dmeta['units'] == 'metres/radians'
        assert smeta['stage'] == 'smoothed' and smeta['sigma_s'] == .1
        assert vmeta['stage'] == 'raw' and vmeta['sigma_s'] == vmeta['support_s'] == 0.
        n = len(v6['frame_index'])
        assert n == spec['frames'] == summaries[name]['frames']
        raw_folder = Path(spec['remote_raw_episode'])
        records = [json.loads(line) for line in (raw_folder / 'frames.jsonl').read_text().splitlines() if line.strip()]
        assert len(records) == n
        assert sha(raw_folder / 'metadata.json') == spec['raw_metadata_sha256']
        assert sha(raw_folder / 'frames.jsonl') == spec['raw_frames_jsonl_sha256']
        capture_meta = json.loads((raw_folder / 'metadata.json').read_text())
        camera = capture_meta['cameras']['zed']
        assert camera['serial'] == calibration['camera']['serial']
        assert camera['left']['image_size'] == [1280, 720] and camera['left']['rectified'] is True
        exact(v6['camera_matrix'], camera['left']['K'], name + ' capture K')
        close(v6['camera_matrix'], calibration['camera']['K'], name + ' calibration K', atol=.1)
        for data in (raw, v5, fused, target):
            exact(data['frame_index'], v6['frame_index'], name + ' source frames')
            exact(data['zed_image_timestamp_ns'], v6['zed_image_timestamp_ns'], name + ' source times')
        exact(v6['frame_index'], [r['index'] for r in records], name + ' index records')
        exact(v6['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records], name + ' record capture ns')
        assert np.all(np.diff(v6['time_s']) > 0) and np.max(np.diff(v6['time_s'])) <= .2
        close(v6['time_s'], (v6['zed_image_timestamp_ns'] - v6['zed_image_timestamp_ns'][0]) * 1e-9, name + ' ns to seconds', atol=1e-8)
        assert v6['action_valid'].dtype.kind == 'b' and v6['action_valid'].all()
        assert set(np.unique(v6['grasp_state'])) <= {0, 1}
        assert set(np.unique(v5['grasp_state_raw'])) <= {0, 1}
        exact(v5['grasp_state_raw'], fused['grasp_state_raw'], name + ' independent raw upstream grasp')
        hand, flange, target_tools = independently_convert(v6['T_camera_gripper'], base, tools, v6['grasp_state'])
        raw_hand, raw_flange, _ = independently_convert(raw['T_camera_gripper'], base, tools, raw['grasp_state'])
        observation_hand, observation_flange, _ = independently_convert(v5['T_camera_gripper'], base, tools, v5['grasp_state_raw'])
        for key, expected in [('T_base_virtual_hand', hand), ('T_base_flange', flange),
                ('T_base_virtual_hand_raw', raw_hand), ('T_base_flange_raw', raw_flange),
                ('T_base_observation_hand', observation_hand), ('T_base_observation_flange', observation_flange),
                ('T_flange_virtual_hand', target_tools)]:
            close(target[key], expected, name + ' ' + key)
            pose_check(target[key])
        close(flange @ target_tools, hand, name + ' physical geometry roundtrip')
        exact(target['grasp_state'], v6['grasp_state'], name + ' final target grasp')
        exact(target['grasp_state_observation'], v5['grasp_state_raw'], name + ' causal raw observation grasp')
        exact(target['gripper_sdk_position'], 850 * (1 - v6['grasp_state'].astype(np.int64)), name + ' SDK850 endpoints')
        exact(target['state_action10'], action10(observation_flange, v5['grasp_state_raw']), name + ' state10')
        exact(target['target_action10'], action10(flange, v6['grasp_state']), name + ' target10')
        close(target['hand_keypoints_base_m'], fused['keypoints_fused_camera_m'] @ base[:3, :3].T + base[:3, 3], name + ' skeleton')
        held = v6['pose_held_for_gripper_switch']
        switches = np.r_[False, np.diff(v6['grasp_state']) != 0]
        exact(held, switches, name + ' valid single-frame holds')
        exact(target['pose_held_for_gripper_switch'], held, name + ' hold field')
        for row in np.flatnonzero(held):
            exact(hand[row], hand[row - 1], name + ' held pinch pose')
            close(flange[row, :3, :3], flange[row - 1, :3, :3], name + ' held flange rotation')
            change = flange[row, :3, 3] - flange[row - 1, :3, 3]
            close(change, flange[row, :3, :3] @ (target_tools[row - 1, :3, 3] - target_tools[row, :3, 3]), name + ' held flange length correction')
            close(np.linalg.norm(change), expected_length_change, name + ' 12.35mm held flange step')
        total_frames += n
        report['episodes'].append(dict(episode=name, frames=n, holds=int(held.sum()),
            state_vs_final_grasp_differing_frames=int(np.count_nonzero(v5['grasp_state_raw'] != v6['grasp_state'])),
            state_vs_target_pose_differing_frames=int(np.count_nonzero(np.max(np.abs(observation_flange - flange), axis=(1, 2)) > 1e-10)),
            status='passed'))
        print(f'QA {len(seen)}/{len(index["episodes"])} {name}', flush=True)
        if targets_only:
            continue
        prepared_path = (prepared_root or root / 'prepared_act') / 'episodes' / (name + '.npz')
        if 'prepared_act_sha256' in summaries[name] and prepared_root is None:
            assert sha(prepared_path) == summaries[name]['prepared_act_sha256']
        assert npy_header(prepared_path, 'rgb') == ((n, 180, 320, 3), np.dtype('uint8'))
        assert npy_header(prepared_path, 'depth') == ((n, 180, 320), np.dtype('float32'))
        with np.load(prepared_path, allow_pickle=False) as prepared:
            pmeta = metadata(prepared)
            assert pmeta['current_state_causal'] is True and pmeta['robot_feedback_available'] is False
            assert pmeta['state_source'] == 'V5 raw + framewise grasp_state_raw'
            assert pmeta['done_supervision'] is False and pmeta['fps'] == 15
            assert pmeta['source_sha256'] == spec['input_sha256']
            assert pmeta['raw_frame_sha256'] == spec['raw_frame_sha256']
            exact(prepared['state_action10'], target['state_action10'], name + ' prepared state10')
            exact(prepared['target_action10'], target['target_action10'], name + ' prepared target10')
            for key in ['time_s', 'frame_index', 'zed_image_timestamp_ns', 'valid']:
                exact(prepared[key], target[key], name + ' prepared ' + key)
            close(prepared['camera_matrix'], np.diag([.25, .25, 1.]) @ v6['camera_matrix'], name + ' resized K')
            camera9 = action10(base[None], [0])[:, :9]
            exact(prepared['camera_state9'], np.repeat(camera9, n, axis=0), name + ' camera9')
            if not sample_done:
                sample_row = min(11, n - 1)
                record = records[sample_row]
                capture_path = raw_folder / record['file']
                assert sha(capture_path) == spec['raw_frame_sha256'][record['file']]
                with np.load(capture_path, allow_pickle=False) as capture:
                    expected_rgb = cv2.resize(capture['zed_left_rgb'], (320, 180), interpolation=cv2.INTER_AREA)
                    depth = cv2.resize(capture['zed_depth_m'], (320, 180), interpolation=cv2.INTER_NEAREST)
                    expected_depth = np.where(np.isfinite(depth) & (depth > .05) & (depth < 5), depth, 0)
                exact(prepared['rgb'][sample_row], expected_rgb, 'independent source RGB AREA resize preserves RGB channel order')
                exact(prepared['depth'][sample_row], expected_depth, 'independent source depth NEAREST resize/range mask')
                report['raw_rgbd_sample'] = dict(episode=name, source_frame_index=int(v6['frame_index'][sample_row]),
                    path=str(capture_path), sha256=sha(capture_path), rgb_and_depth_exact=True)
                sample_done = True
    assert len(seen) == 39 and total_frames == 4924
    assert sum(e['holds'] for e in report['episodes']) == 78
    report.update(status='passed', episodes_count=len(seen), total_frames=total_frames,
        hold_frames=78, raw_rgbd_frames_reloaded=int(sample_done), raw_archive_full_rehash_repeated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/home/operator/Ego/Process_Ego/our_data_v6_20261014'))
    parser.add_argument('--ego-root', type=Path, default=Path('/home/operator/Ego'))
    parser.add_argument('--targets-only', action='store_true', help='Audit only the complete compact robot labels; ignore any stale prepared RGBD.')
    parser.add_argument('--prepared-root', type=Path, help='Optional alternate prepared ACT directory, containing episodes/.')
    args = parser.parse_args()
    root = args.root.resolve()
    report = dict(status='running', independent=True, hardware_connections=0, hardware_motion_calls=0,
        root=str(root), episodes=[])
    try:
        audit(root, args.ego_root.resolve(), report, targets_only=args.targets_only,
              prepared_root=args.prepared_root.resolve() if args.prepared_root else None)
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        (root / 'robot_act_qa.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ['status', 'episodes_count', 'total_frames', 'hold_frames']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
