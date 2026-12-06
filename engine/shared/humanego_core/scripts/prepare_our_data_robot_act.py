#!/usr/bin/env python3
"""Map saved V6 to xArm base/flange using the existing measured ZED extrinsics.

Uses the remote physical gripper model. Reads captured ZED RGB/depth for ACT;
never opens a camera, SDK connection or hardware controller.
"""
from __future__ import annotations
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k].copy() for k in archive.files}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def encode(pose, grasp):
    return np.concatenate((pose[:, :3, 3], pose[:, :3, :2].reshape(-1, 6), np.asarray(grasp)[:, None]), axis=1).astype(np.float32)


def pose_steps(pose):
    translation = np.r_[0., np.linalg.norm(np.diff(pose[:, :3, 3], axis=0), axis=1) * 1000]
    relative = pose[:-1, :3, :3].transpose(0, 2, 1) @ pose[1:, :3, :3]
    angle = np.r_[0., np.degrees(Rotation.from_matrix(relative).magnitude())]
    return translation, angle


def export_csv(path, data):
    target = data['T_base_flange']; quat = Rotation.from_matrix(target[:, :3, :3]).as_quat()
    rpy = Rotation.from_matrix(target[:, :3, :3]).as_euler('xyz')
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_index', 'zed_image_timestamp_ns', 'time_s', 'x_m', 'y_m', 'z_m',
            'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad', 'grasp_state',
            'gripper_sdk_position', 'pose_held_for_gripper_switch', 'position_source'])
        for i in range(len(target)):
            writer.writerow([int(data['frame_index'][i]), int(data['zed_image_timestamp_ns'][i]),
                float(data['time_s'][i]), *target[i, :3, 3], *quat[i], *rpy[i],
                int(data['grasp_state'][i]), int(data['gripper_sdk_position'][i]),
                bool(data['pose_held_for_gripper_switch'][i]), str(data['position_source'][i])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ego-root', type=Path, default=Path('/home/operator/Ego'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--camera-unchanged', action='store_true')
    parser.add_argument('--targets-only', action='store_true')
    args = parser.parse_args()
    if not args.camera_unchanged:
        parser.error('Confirm the recorded ZED pose matches the existing calibration before using base-frame labels')
    root = args.root.resolve(); ego = args.ego_root.resolve()
    sys.path.insert(0, str(ego / 'Robot_rw/HumanEgo_replay/scripts'))
    from wilor_xarm_mapping import map_poses, checked_pose, EXTRINSICS, GRIPPER, ARM
    from wilor_gripper_geometry import GripperTipModel
    calibration = yaml.safe_load(EXTRINSICS.read_text())
    assert calibration['units'] == 'meters' and calibration['cammount_link'] == 'link_base'
    assert calibration['camera']['stream'] == 'left_rectified_optical'
    base = checked_pose(calibration['T_base_zed'])
    index = json.loads((root / 'input_episode_index.json').read_text())
    assert index['camera_position_unchanged_confirmed'] is True
    gripper = GripperTipModel(GRIPPER)
    tools = {g: gripper.transform(g) for g in (0, 1)}
    for t in tools.values(): checked_pose(t)
    report = dict(status='running', hardware_connections=0, hardware_motion_calls=0,
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        coordinate_convention='T_A_B maps B to A; metres; xArm base; radians',
        camera_position_unchanged_confirmed=True, confirmation_source=index['confirmation_source'],
        T_base_zed=base.tolist(), camera_extrinsics=str(EXTRINSICS), camera_extrinsics_sha256=sha(EXTRINSICS),
        calibration_validation_status=calibration['validation_status'],
        tool_calibration_measured=False, gripper_geometry=gripper.metadata(),
        T_flange_pinch_open=tools[0].tolist(), T_flange_pinch_closed=tools[1].tolist(),
        tool_offset_change_mm=float(np.linalg.norm(tools[1][:3, 3]-tools[0][:3, 3])*1000),
        robot_arm_urdf=str(ARM), robot_arm_urdf_sha256=sha(ARM),
        gripper_sdk_open=850, gripper_sdk_closed=0,
        mapping='T_base_flange=T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch(grasp))',
        target='saved V6 smoothed; pose and final binary grasp unchanged before rigid-frame/tool conversion',
        observation_state='V5 raw pose before V6 hold and before time smoothing + per-frame grasp_state_raw; estimated demonstration proxy, not robot feedback',
        prepared_image_hw=[180, 320], prepared_rgb_interpolation='AREA', prepared_depth_interpolation='NEAREST',
        fps=15, episodes=[])
    (root / 'robot_targets').mkdir(exist_ok=True)
    if not args.targets_only: (root / 'prepared_act/episodes').mkdir(parents=True, exist_ok=True)
    for number, spec in enumerate(index['episodes'], 1):
        name = spec['name']; folder = root / 'inputs' / name
        print(f'Preparing {number}/{len(index["episodes"])} {name}', flush=True)
        for rel, digest in spec['input_sha256'].items():
            assert sha(root / rel) == digest, f'Input hash mismatch {rel}'
        smooth = load(folder / 'wilor_v6_smoothed.npz'); raw = load(folder / 'wilor_v6_raw.npz')
        v5 = load(folder / 'wilor_v5_raw.npz'); fused = load(folder / 'sapiens2_depth_fused_actions.npz')
        frames_root = Path(spec['remote_raw_episode'])
        records = [json.loads(s) for s in (frames_root / 'frames.jsonl').read_text().splitlines() if s.strip()]
        n = len(records)
        for d in (smooth, raw, v5, fused):
            np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
            np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
            assert d['camera_matrix'].shape == (3, 3)
            np.testing.assert_allclose(d['camera_matrix'], calibration['camera']['K'], atol=.1, rtol=0)
        metadata_path = frames_root / 'metadata.json'
        assert sha(metadata_path) == spec['raw_metadata_sha256']
        assert sha(frames_root / 'frames.jsonl') == spec['raw_frames_jsonl_sha256']
        assert np.asarray(smooth['action_valid']).all()
        assert np.asarray(v5['action_valid']).all()
        assert set(np.unique(smooth['grasp_state'])) <= {0, 1}
        assert set(np.unique(v5['grasp_state_raw'])) <= {0, 1}
        target_tools = np.stack([tools[int(g)] for g in smooth['grasp_state']])
        raw_tools = np.stack([tools[int(g)] for g in raw['grasp_state']])
        state_tools = np.stack([tools[int(g)] for g in v5['grasp_state_raw']])
        hand, flange = map_poses(smooth['T_camera_gripper'], base, target_tools)
        hand_raw, flange_raw = map_poses(raw['T_camera_gripper'], base, raw_tools)
        state_hand, state_flange = map_poses(v5['T_camera_gripper'], base, state_tools)
        np.testing.assert_allclose(flange @ target_tools, hand, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.linalg.inv(base) @ hand, smooth['T_camera_gripper'], atol=1e-12, rtol=0)
        held = smooth['pose_held_for_gripper_switch']
        for row in np.flatnonzero(held):
            np.testing.assert_array_equal(hand[row], hand[row-1])
        bones = fused['keypoints_fused_camera_m']
        bones_base = bones @ base[:3, :3].T + base[:3, 3]
        data = {key: smooth[key].copy() for key in ('frame_index', 'time_s', 'zed_image_timestamp_ns', 'camera_matrix',
            'position_source', 'pose_held_for_gripper_switch', 'pose_hold_source_index', 'gripper_switch', 'grasp_state')}
        data.update(T_base_zed=base, T_base_virtual_hand=hand, T_base_flange=flange,
            T_flange_virtual_hand=target_tools, T_base_virtual_hand_raw=hand_raw, T_base_flange_raw=flange_raw,
            T_base_observation_hand=state_hand, T_base_observation_flange=state_flange,
            hand_keypoints_base_m=bones_base, grasp_state_observation=v5['grasp_state_raw'],
            gripper_sdk_position=(850*(1-smooth['grasp_state'])).astype(np.int32),
            valid=smooth['action_valid'], state_action10=encode(state_flange, v5['grasp_state_raw']),
            target_action10=encode(flange, smooth['grasp_state']))
        source_hashes = dict(spec['input_sha256'])
        description = dict(episode=name, source_sha256=source_hashes, source_raw_episode=str(frames_root),
            units='metres/radians', target_reference='link_eef flange; dynamic physical fingertip offset compensated',
            state_action10_order='xyz_m, R[:, :2].reshape(6) row-major, binary grasp',
            target_action10_order='xyz_m, R[:, :2].reshape(6) row-major, binary grasp',
            virtual_hand_reference='WiLoR thumb/index tip midpoint, MANO IP/DIP SO(3) midpoint attitude',
            camera_position_unchanged_confirmed=True, hardware_connections=0, hardware_motion_calls=0)
        data['metadata_json'] = np.asarray(json.dumps(description, ensure_ascii=False))
        destination = root / 'robot_targets' / name; destination.mkdir(exist_ok=True)
        np.savez_compressed(destination / 'robot_targets.npz', **data)
        export_csv(destination / 'robot_targets.csv', data)
        position_step, rotation_step = pose_steps(flange)
        pinch_step, pinch_angle = pose_steps(hand)
        summary = dict(episode=name, number=number, frames=n, valid_targets=int(smooth['action_valid'].sum()),
            base_flange_min_xyz_m=flange[:, :3, 3].min(axis=0).tolist(),
            base_flange_max_xyz_m=flange[:, :3, 3].max(axis=0).tolist(),
            max_flange_step_mm=float(position_step.max()), max_flange_rotation_step_deg=float(rotation_step.max()),
            max_pinch_step_mm=float(pinch_step.max()), max_pinch_rotation_step_deg=float(pinch_angle.max()),
            hold_frames=np.flatnonzero(held).tolist(),
            hold_flange_steps_mm=position_step[held].tolist(),
            rgbd_prepared=not args.targets_only, geometry_roundtrip_verified=True,
            output_sha256=sha(destination / 'robot_targets.npz'))
        if not args.targets_only:
            images = np.empty((n, 180, 320, 3), np.uint8)
            depths = np.empty((n, 180, 320), np.float32)
            rendered_hashes = {}
            for i, record in enumerate(records):
                path = frames_root / record['file']
                expected = spec['raw_frame_sha256'][record['file']]
                assert sha(path) == expected, f'Captured source changed: {path}'
                rendered_hashes[record['file']] = expected
                with np.load(path, allow_pickle=False) as capture:
                    rgb, depth = capture['zed_left_rgb'], capture['zed_depth_m']
                    assert rgb.dtype == np.uint8 and rgb.shape == (720, 1280, 3)
                    assert depth.shape == (720, 1280)
                    images[i] = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
                    depth = cv2.resize(depth, (320, 180), interpolation=cv2.INTER_NEAREST)
                    depths[i] = np.where(np.isfinite(depth) & (depth > .05) & (depth < 5), depth, 0)
            camera9 = np.r_[base[:3, 3], base[:3, :2].reshape(6)].astype(np.float32)
            resized_K = np.diag([.25, .25, 1.]) @ smooth['camera_matrix']
            prepared = dict(rgb=images, depth=depths, state_action10=data['state_action10'],
                target_action10=data['target_action10'], camera_state9=np.repeat(camera9[None], n, axis=0),
                frame_index=smooth['frame_index'], time_s=smooth['time_s'], valid=smooth['action_valid'],
                zed_image_timestamp_ns=smooth['zed_image_timestamp_ns'], camera_matrix=resized_K,
                metadata_json=np.asarray(json.dumps(dict(description, raw_frame_sha256=rendered_hashes,
                    image_hw=[180, 320], original_image_hw=[720, 1280], fps=15,
                    current_state_causal=True, state_source='V5 raw + framewise grasp_state_raw',
                    robot_feedback_available=False, done_supervision=False), ensure_ascii=False)))
            dest = root / 'prepared_act/episodes' / (name + '.npz')
            np.savez(dest, **prepared)
            summary.update(prepared_act_bytes=dest.stat().st_size, prepared_act_sha256=sha(dest),
                captured_frame_hashes_verified=n, raw_depth_missing_fraction=float((depths == 0).mean()))
        write_json(destination / 'summary.json', summary)
        report['episodes'].append(summary)
        write_json(root / 'conversion_report.partial.json', report)
    assert len(report['episodes']) == 39
    assert sum(e['frames'] for e in report['episodes']) == 4924
    report.update(status='passed', episodes_count=39, total_frames=4924,
        captured_frames_sha256_verified=0 if args.targets_only else 4924,
        completion_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_json(root / 'conversion_report.json', report)
    print(json.dumps({k: report[k] for k in ('status','episodes_count','total_frames','captured_frames_sha256_verified')}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
