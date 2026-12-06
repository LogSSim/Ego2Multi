#!/usr/bin/env python3
"""Reuse fixed stereo visuals and map marker grasp supervision to base flange."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil

import numpy as np

from lemon_multiview_data import ROOT, OUT, save_archive, sha, write_json

VERSION = 'lemon_close090_robot'
SOURCE = OUT / 'train/fix'
OUTPUT = OUT / 'train/fix_robot'
CALIBRATION = OUT / 'deployment/fix_marker/calibration/deployment.json'
KEEP = ('rgb', 'depth', 'frame_index', 'time_s', 'valid', 'head_image_timestamp_ns',
        'fix_image_timestamp_ns', 'camera_image_timestamp_ns', 'arm_removal_mask',
        'protected_object_mask', 'camera_matrix', 'original_camera_matrix', 'stereo_baseline_m')


def now():
    return datetime.now(timezone.utc).isoformat()


def rigid(matrix):
    value = np.asarray(matrix, np.float64)
    if value.shape[-2:] != (4, 4) or not np.isfinite(value).all():
        raise ValueError('A finite rigid 4x4 transform is required')
    rotation = value[..., :3, :3]
    np.testing.assert_allclose(rotation.swapaxes(-1, -2) @ rotation,
                              np.broadcast_to(np.eye(3), rotation.shape), atol=2e-5, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=2e-5, rtol=0)
    np.testing.assert_allclose(value[..., 3, :], np.broadcast_to([0., 0., 0., 1.], value.shape[:-2] + (4,)), atol=1e-8)
    return value


def poses(actions):
    """Decode interleaved rotation columns, preserving nonfinite invalid poses."""
    actions = np.asarray(actions, np.float64)
    columns = actions[..., 3:9].reshape(*actions.shape[:-1], 3, 2)
    rotation = np.concatenate((columns, np.cross(columns[..., 0], columns[..., 1])[..., None]), axis=-1)
    result = np.broadcast_to(np.eye(4), actions.shape[:-1] + (4, 4)).copy()
    result[..., :3, :3], result[..., :3, 3] = rotation, actions[..., :3]
    return result


def encode(transforms):
    return np.concatenate((transforms[..., :3, 3], transforms[..., :3, :2].reshape(*transforms.shape[:-2], 6)), axis=-1)


def convert_actions(actions, T_base_marker, T_flange_grasp):
    """The old dual RGB-D output contract: absolute robot-base flange poses."""
    source = np.asarray(actions)
    result = source.astype(np.float32, copy=True)
    transformed = T_base_marker @ poses(source) @ np.linalg.inv(T_flange_grasp)
    result[..., :9] = encode(transformed).astype(np.float32)
    # No hold, hysteresis, threshold or smoothing is applied here.
    np.testing.assert_array_equal(result[..., 9], source[..., 9])
    return result


def prepare_one(path, args, calibration, calibration_hash, expected_hash):
    destination = args.output / 'episodes' / path.name
    diagnostic_path = args.output / 'diagnostics' / (path.stem + '.json')
    assert sha(path) == expected_hash, 'Marker dataset changed: ' + str(path)
    if destination.exists():
        previous = json.loads(diagnostic_path.read_text())
        assert previous['source_sha256'] == expected_hash and previous['calibration_sha256'] == calibration_hash
        assert sha(destination) == previous['prepared_npz_sha256']
        return previous
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in KEEP}
        marker_current = archive['state_action10'].copy()
        marker_target = archive['target_action10'].copy()
        marker_cameras = archive['T_marker_camera'].copy()
        metadata = json.loads(str(archive['metadata_json']))
    assert metadata['camera_role'] == 'fix' and metadata['target_version'] == 'lemon_close090_marker'
    assert metadata['close_threshold'] == .90 and metadata['depth_arm_mask_matches_rgb']
    assert metadata['camera_names'] == ['fix_left', 'fix_right']
    assert metadata['renderer_uses_future_target'] is False
    n = len(data['valid'])
    marker_cameras = rigid(marker_cameras)
    assert marker_cameras.shape == (n, 2, 4, 4)
    np.testing.assert_allclose(marker_cameras, np.broadcast_to(marker_cameras[:1], marker_cameras.shape), atol=1e-8, rtol=0)
    base_left = rigid(calibration['T_base_zed'])
    tool = rigid(calibration['T_tcp_gripper'])
    baseline = float(data['stereo_baseline_m'])
    assert abs(baseline - calibration['baseline_m']) < 1e-8
    left_right = np.eye(4)
    left_right[0, 3] = baseline
    base_cameras = np.stack((base_left, base_left @ left_right))
    base_marker = base_left @ np.linalg.inv(marker_cameras[:, 0])
    np.testing.assert_allclose(base_marker[:, None] @ marker_cameras,
                              np.broadcast_to(base_cameras, marker_cameras.shape), atol=1e-8, rtol=0)
    current = convert_actions(marker_current, base_marker, tool)
    target = convert_actions(marker_target, base_marker, tool)
    valid = data['valid']
    errors = []
    for original, converted in [(marker_current, current), (marker_target, target)]:
        rigid(poses(converted[valid]))
        reconstructed = np.linalg.inv(base_marker[valid]) @ poses(converted[valid]) @ tool
        error = float(np.max(np.abs(encode(reconstructed) - original[valid, :9])))
        assert error < 2e-6, error
        errors.append(error)
    # Independent rendering equality: old marker grasp and new base flange
    # place the current virtual gripper at the same pose in BOTH camera eyes.
    before = np.linalg.inv(marker_cameras[valid]) @ poses(marker_current[valid])[:, None]
    after = np.linalg.inv(base_cameras)[None] @ poses(current[valid])[:, None] @ tool
    render_error = float(np.max(np.abs(before - after)))
    assert render_error < 2e-6, render_error
    data.update(state_action10=current, target_action10=target,
                camera_state9=np.broadcast_to(encode(base_cameras).reshape(18), (n, 18)).astype(np.float32).copy(),
                T_base_camera=base_cameras, T_base_marker=base_marker,
                T_flange_grasp=tool, T_marker_camera=marker_cameras)
    metadata.update(target_version=VERSION, coordinate_frame='robot_base', controlled_frame='URDF_flange',
        action_encoding='absolute_base_flange',
        action_conversion='T_base_flange=T_base_fix @ inverse(T_marker_fix) @ T_marker_grasp @ inverse(T_flange_grasp)',
        camera_state_definition='per-camera fixed T_base_camera XYZ + interleaved R[:,:2], left then right',
        camera_pose_equation='T_base_right=T_base_left @ T_left_right',
        renderer_pose_equation='inverse(T_base_camera) @ T_base_flange_current @ T_flange_grasp',
        renderer_geometry_unchanged=True, rgb_depth_masks_timing_and_grasp_unchanged=True,
        source_marker_episode=str(path), source_marker_episode_sha256=expected_hash,
        conversion_calibration_sha256=calibration_hash,
        conversion_calibration_validation_status=calibration.get('validation_status'),
        tool_calibration_measured=calibration['tool_calibration_measured'])
    data['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    digest = save_archive(destination, data)
    row = dict(status='passed', episode=path.stem, frames=n, valid_frames=int(valid.sum()),
        source_sha256=expected_hash, calibration_sha256=calibration_hash,
        prepared_path=str(destination), prepared_npz_sha256=digest,
        rgb_depth_masks_timestamps_validity_and_grasp_bitwise_unchanged=True,
        pose_roundtrip_max_abs=errors, both_camera_renderer_geometry_max_abs=render_error)
    write_json(diagnostic_path, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--calibration', type=Path, default=CALIBRATION)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'preparation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_report = json.loads((args.source / 'preparation_report.json').read_text())
    assert source_report['status'] == 'passed' and len(source_report['episodes']) == 48
    expected = {row['episode']: row['prepared_npz_sha256'] for row in source_report['episodes']}
    previous_run = args.source / 'runs/fix_stereo_rgbd_marker_2000ep'
    assert expected == json.loads((previous_run / 'input_sha256.json').read_text())
    calibration = json.loads(args.calibration.read_text())
    assert calibration['camera_role'] == 'fix' and calibration['zed_serial'] == 19518649
    assert calibration['marker_transform_source'] == 'calibrated_camera'
    calibration_hash = sha(args.calibration)
    (args.output / 'calibration').mkdir(exist_ok=True)
    shutil.copy2(args.calibration, args.output / 'calibration/deployment.json')
    shutil.copy2(args.source / 'split.json', args.output / 'split.json')
    (args.output / 'visual_source').mkdir(exist_ok=True)
    visual_source = previous_run / 'source_snapshot/preprocess/EmbodimentCleanRGB.py'
    provenance = json.loads((previous_run / 'provenance.json').read_text())['source_sha256']
    assert sha(visual_source) == provenance['preprocess/EmbodimentCleanRGB.py']
    shutil.copy2(visual_source, args.output / 'visual_source/EmbodimentCleanRGB.py')
    report = dict(status='preparing', target_version=VERSION, created_utc=now(),
        source=str(args.source), source_preparation_sha256=sha(args.source / 'preparation_report.json'),
        calibration=str(args.output / 'calibration/deployment.json'), calibration_sha256=calibration_hash,
        calibration_validation_status=calibration['validation_status'],
        tool_calibration_measured=calibration['tool_calibration_measured'],
        camera_names=['fix_left', 'fix_right'], state_dim=28, action_dim=10,
        coordinate_frame='robot_base', controlled_frame='URDF_flange', action_encoding='absolute_base_flange',
        close_threshold=.90, reopen_threshold=1., visual_preprocessing_id=source_report['visual_preprocessing_id'],
        visual_preprocessing_contract=source_report['visual_preprocessing_contract'],
        renderer_geometry_invariant=True, grasp_timestamps_and_validity_unchanged=True,
        episodes=[], failures=[], converter_sha256=sha(Path(__file__)))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(prepare_one, args.source/'episodes'/(name+'.npz'), args,
                              calibration, calibration_hash, digest): name for name, digest in expected.items()}
        for future in as_completed(futures):
            try:
                report['episodes'].append(future.result())
            except Exception as error:
                report['failures'].append(dict(episode=futures[future], error=repr(error)))
            write_json(args.output / 'preparation_report.json', report)
            print(json.dumps(dict(prepared=len(report['episodes']), failed=len(report['failures']),
                                  episode=futures[future])), flush=True)
    assert not report['failures'] and len(report['episodes']) == 48, report['failures']
    assert sum(row['frames'] for row in report['episodes']) == 7579
    report.update(status='passed', completed_utc=now(), total_frames=7579,
                  valid_frames=sum(row['valid_frames'] for row in report['episodes']))
    write_json(args.output / 'preparation_report.json', report)


if __name__ == '__main__':
    main()
