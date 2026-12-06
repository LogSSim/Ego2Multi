#!/usr/bin/env python3
"""Prepare Oct19 single-ZED RGB ACT data without deserializing depth arrays.

Current estimated states use only each frame's unfiltered V5 geometry and raw
binary grasp. Labels copy saved n_v2 smoothed robot-base flange actions exactly
apart from the documented float32 cast. No camera or robot connections occur.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from prepare_oct19_robot_trajectories import (
    GEOMETRY_REPORT, checked_transform, load_geometry, map_sparse,
)


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'our_data/20261019'
HEIGHT, WIDTH = 180, 320
STATE_FIELDS = (
    'frame_index', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix',
    'camera_name', 'hand', 'metadata_json', 'T_camera_gripper',
    'T_camera_gripper_raw', 'position_valid', 'rotation_valid', 'valid',
    'grasp_state_raw', 'hand_pinch_ratio', 'hand_pinch_distance_m',
    'hand_palm_length_m',
)
TARGET_FIELDS = (
    'frame_index', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix',
    'camera_name', 'hand', 'metadata_json', 'T_base_zed', 'T_base_flange',
    'grasp_state', 'valid', 'action_base_10d_closure',
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in fields}


def encode(pose, grasp, valid):
    result = np.full((len(pose), 10), np.nan, dtype=np.float32)
    result[valid] = np.c_[pose[valid, :3, 3],
                          pose[valid, :3, :2].reshape(-1, 6), grasp[valid]]
    return result


def window_stats(valid, frame_index, time_s, horizon, stride, max_gap):
    """Same full t+1..t+H segment rule as the trainer; no padding or gaps."""
    connected = np.zeros(len(valid), dtype=bool)
    connected[1:] = (valid[:-1] & valid[1:]
                     & (np.diff(frame_index) == 1)
                     & (np.diff(time_s) > 0) & (np.diff(time_s) <= max_gap))
    segments, starts = [], []
    i = 0
    while i < len(valid):
        if not valid[i]:
            i += 1
            continue
        start, end = i, i + 1
        while end < len(valid) and connected[end]:
            end += 1
        segments.append([start, end])
        starts.extend(range(start, max(start, end - horizon), stride))
        i = end
    return dict(horizon=horizon, stride=stride, max_gap_s=max_gap,
                windows=len(starts), segments=segments,
                window_start_frame_indices=frame_index[starts].astype(int).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--max-gap-s', type=float, default=.10)
    args = parser.parse_args()
    if args.horizon < 1 or args.stride < 1 or args.max_gap_s <= 0:
        parser.error('horizon, stride and max-gap-s must be positive')
    started = time.monotonic()
    cv2.setNumThreads(4)
    root = args.root.resolve()
    output = (args.output or root / 'act_n_v2_zed_rgb').resolve()
    if not output.is_relative_to(root / 'act_n_v2_zed_rgb'):
        parser.error('Output must remain inside root/act_n_v2_zed_rgb')
    destination = output / 'prepared_act/episodes'
    destination.mkdir(parents=True, exist_ok=True)
    calibration_path = root / 'calibration/derived/zed_20261019_23poses/extrinsics_zed.yaml'
    calibration = yaml.safe_load(calibration_path.read_text())
    assert calibration['units'] == 'meters'
    assert calibration['cammount_link'] == 'link_base'
    assert calibration['camera']['serial'] == '19518649'
    assert calibration['camera']['stream'] == 'left_rectified_optical'
    base = checked_transform(calibration['T_base_zed'])
    tools, geometry = load_geometry()
    camera9 = np.r_[base[:3, 3], base[:3, :2].reshape(6)].astype(np.float32)
    episodes = sorted(p for p in (root / 'policy_data').glob('episode_*') if p.is_dir())
    assert len(episodes) == 19, f'Expected the 19-episode Oct19 batch; got {len(episodes)}'
    expected_names = {p.name for p in episodes}
    unexpected = {p.stem for p in destination.glob('episode_*.npz')} - expected_names
    assert not unexpected, f'Unexpected prepared episodes: {unexpected}'
    inputs = []

    def record_input(path, role):
        path = Path(path).resolve()
        record = dict(path=str(path), role=role, sha256=sha(path), bytes=path.stat().st_size)
        inputs.append(record)
        return record['sha256']

    calibration_sha = record_input(calibration_path, 'camera_extrinsics')
    geometry_sha = record_input(GEOMETRY_REPORT, 'URDF-derived_tool_geometry')
    script_sha = record_input(__file__, 'preparation_code')
    helper = Path(__file__).with_name('prepare_oct19_robot_trajectories.py')
    record_input(helper, 'rigid_transform_helper_code')
    report = dict(
        schema_version=1, status='running', created_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(root), output_root=str(output), camera='zed_left_rgb',
        image_hw=[HEIGHT, WIDTH], image_resize='cv2.INTER_AREA',
        raw_image_archive_fields_deserialized=['zed_left_rgb'],
        depth_arrays_deserialized=0, hardware_connections=0, robot_commands_sent=False,
        T_base_zed=base.tolist(), camera_extrinsics=str(calibration_path),
        camera_extrinsics_sha256=calibration_sha,
        calibration_validation_status=calibration['validation_status'],
        calibration_fit_error=calibration['fit_error'],
        calibration_validation_error=calibration['validation_error'],
        T_flange_pinch_open=tools[0].tolist(), T_flange_pinch_closed=tools[1].tolist(),
        geometry_source=str(GEOMETRY_REPORT), geometry_sha256=geometry_sha,
        geometry_asset_sha256=geometry['gripper_geometry']['asset_sha256'],
        tool_calibration_measured=False,
        state_source='Unfiltered same-frame V5 T_camera_gripper + grasp_state_raw; no shifted, smoothed or debounced values',
        state_is_measured_robot_feedback=False, state_uses_future_frames=False,
        target_version='n_v2',
        target_source='Saved n_v2 smoothed action_base_10d_closure cast directly to float32',
        target_uses_offline_future_frames=True,
        action_order='base flange XYZ metres, R[:, :2].reshape(6) row-major, binary grasp 0=open/1=closed',
        valid_policy='state_valid & target_valid; retain all captured rows and independent masks; invalid individual actions remain all-NaN',
        future_label_rule='Trainer takes target_action10[t+1:t+H+1] within contiguous valid segments',
        script_sha256=script_sha, episodes=[],
    )
    for number, episode in enumerate(episodes, 1):
        name = episode.name
        metadata_path, frames_path = episode / 'metadata.json', episode / 'frames.jsonl'
        metadata_sha = record_input(metadata_path, 'raw_episode_metadata')
        frames_sha = record_input(frames_path, 'raw_frame_identity_and_timestamps')
        metadata = json.loads(metadata_path.read_text())
        records = [json.loads(line) for line in frames_path.read_text().splitlines() if line.strip()]
        assert metadata['status'] == 'completed' and metadata['error'] is None
        assert metadata['saved_pairs'] == len(records)
        camera = metadata['cameras']['zed']
        assert camera['serial'] == calibration['camera']['serial'] == '19518649'
        assert camera['left']['rectified'] is True
        assert camera['left']['image_size'] == [1280, 720]
        assert metadata['color_order'] == 'RGB' and camera['fps'] == 15.
        ids = np.asarray([r['index'] for r in records], dtype=np.int64)
        timestamps = np.asarray([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
        n = len(records)
        np.testing.assert_array_equal(ids, np.arange(n))
        assert np.all(np.diff(timestamps) > 0)
        time_s = (timestamps - timestamps[0]) * 1e-9
        K = np.asarray(camera['left']['K'], dtype=np.float64)
        np.testing.assert_allclose(K, calibration['camera']['K'], atol=.1, rtol=0)
        state_path = root / 'processed_v6/v5_reference' / name / 'wilor_v5_raw.npz'
        target_path = root / 'n_v2/robot_trajectories' / name / 'robot_n_v2_smoothed.npz'
        state_sha = record_input(state_path, 'current_state_unfiltered_V5_raw')
        target_sha = record_input(target_path, 'future_labels_n_v2_smoothed_robot_flange')
        state = load_fields(state_path, STATE_FIELDS)
        target = load_fields(target_path, TARGET_FIELDS)
        state_meta = json.loads(str(state['metadata_json']))
        target_meta = json.loads(str(target['metadata_json']))
        assert state_meta['pose_version'] == 5 and state_meta['stage'] == 'raw'
        assert state_meta['offline_future_frames_used'] is False
        assert state_meta['translation_filter'] == state_meta['rotation_filter'] == 'none'
        assert target_meta['input_pose_version'] == 'n_v2'
        assert target_meta['variant'] == 'robot_n_v2_smoothed'
        assert target_meta['camera_extrinsics_sha256'] == calibration_sha
        assert target_meta['physical_gripper_geometry_sha256'] == geometry_sha
        for source in (state, target):
            np.testing.assert_array_equal(source['frame_index'], ids)
            np.testing.assert_array_equal(source['zed_image_timestamp_ns'], timestamps)
            np.testing.assert_array_equal(source['time_s'], time_s)
            np.testing.assert_array_equal(source['camera_matrix'], K)
            assert str(source['camera_name']) == 'zed_left'
            assert str(source['hand']) == 'left'
        np.testing.assert_array_equal(target['T_base_zed'], base)
        np.testing.assert_array_equal(state['T_camera_gripper'], state['T_camera_gripper_raw'])
        pose_valid = (state['position_valid'].astype(bool) & state['rotation_valid'].astype(bool)
                      & np.isfinite(state['T_camera_gripper']).all(axis=(1, 2)))
        np.testing.assert_array_equal(pose_valid, state['valid'])
        grasp = state['grasp_state_raw']
        state_valid = pose_valid & np.isin(grasp, [0, 1])
        # Audit the framewise threshold independently; never access the smoothed grasp signal.
        raw_good = np.isin(grasp, [0, 1])
        palm_good = state['hand_palm_length_m'] > .01
        expected_grasp = np.where(palm_good, state['hand_pinch_ratio'] < 1.,
                                  state['hand_pinch_distance_m'] < .105).astype(np.int8)
        np.testing.assert_array_equal(grasp[raw_good], expected_grasp[raw_good])
        _, state_flange, _ = map_sparse(state['T_camera_gripper'], base, tools,
                                        pose_valid, state_valid, grasp)
        state_action = encode(state_flange, grasp, state_valid)
        target_action = target['action_base_10d_closure'].astype(np.float32)
        target_valid = target['valid'].astype(bool)
        assert target_action.shape == (n, 10)
        assert np.isfinite(target_action[target_valid]).all()
        assert np.isnan(target_action[~target_valid]).all()
        assert np.isnan(state_action[~state_valid]).all()
        np.testing.assert_array_equal(target_action,
                                      encode(target['T_base_flange'], target['grasp_state'], target_valid))
        valid = state_valid & target_valid
        images = np.empty((n, HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame_hashes = {}
        for row, record in enumerate(records):
            frame_path = (episode / record['file']).resolve()
            assert frame_path.is_relative_to(episode.resolve() / 'frames')
            assert frame_path == (episode / 'frames' / f'{row:06d}.npz').resolve()
            frame_hashes[record['file']] = record_input(frame_path, 'raw_capture_archive_RGB_only_deserialized')
            # np.load is lazy. Only this explicitly whitelisted member is accessed.
            # Whole-file hashes include archive bytes; no depth NPY is loaded.
            with np.load(frame_path, allow_pickle=False) as frame:
                rgb = frame['zed_left_rgb']
                assert rgb.dtype == np.uint8 and rgb.shape == (720, 1280, 3)
                images[row] = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        resized_K = np.diag([WIDTH / 1280, HEIGHT / 720, 1.]) @ K
        description = dict(
            schema_version=1, episode=name, camera_serial=camera['serial'], camera='zed_left',
            original_image_hw=[720, 1280], image_hw=[HEIGHT, WIDTH], fps=15.,
            raw_rgb_field='zed_left_rgb', rgb_interpolation='cv2.INTER_AREA',
            depth_arrays_deserialized=0, source_state_npz=str(state_path), source_state_sha256=state_sha,
            source_target_npz=str(target_path), source_target_sha256=target_sha,
            raw_metadata_sha256=metadata_sha, raw_frames_jsonl_sha256=frames_sha,
            raw_frame_sha256=frame_hashes,
            camera_extrinsics_sha256=calibration_sha, geometry_sha256=geometry_sha,
            preparation_script_sha256=script_sha,
            state_source=report['state_source'], current_state_causal=True,
            state_uses_future_frames=False, robot_feedback_available=False,
            target_version='n_v2',
            target_source=report['target_source'], target_uses_offline_future_frames=True,
            state_action10_order=report['action_order'], target_action10_order=report['action_order'],
            camera_state9_order='T_base_zed XYZ metres, R[:, :2].reshape(6) row-major',
            gripper_convention='0=open,1=closed; invalid individual action rows all-NaN',
            valid_policy=report['valid_policy'], done_supervision=False,
            hardware_connections=0, robot_commands_sent=False,
        )
        path = destination / f'{name}.npz'
        temporary = path.with_suffix('.tmp.npz')
        np.savez(temporary, rgb=images, state_action10=state_action,
                 target_action10=target_action, camera_state9=np.repeat(camera9[None], n, axis=0),
                 frame_index=ids, time_s=time_s, valid=valid,
                 state_valid=state_valid, target_valid=target_valid,
                 zed_image_timestamp_ns=timestamps, camera_matrix=resized_K,
                 original_camera_matrix=K, T_base_zed=base,
                 metadata_json=np.asarray(json.dumps(description, ensure_ascii=False)))
        temporary.replace(path)
        # Verify persisted actions/masks/identity, including NaN rows, before accepting this episode.
        with np.load(path, allow_pickle=False) as saved:
            for key, expected in [('state_action10', state_action), ('target_action10', target_action),
                                  ('frame_index', ids), ('time_s', time_s), ('valid', valid),
                                  ('state_valid', state_valid), ('target_valid', target_valid)]:
                np.testing.assert_array_equal(saved[key], expected)
            assert 'depth' not in saved.files
        stats = window_stats(valid, ids, time_s, args.horizon, args.stride, args.max_gap_s)
        summary = dict(episode=name, frames=n, state_valid_frames=int(state_valid.sum()),
                       target_valid_frames=int(target_valid.sum()), valid_frames=int(valid.sum()),
                       invalid_frame_indices=ids[~valid].astype(int).tolist(),
                       window_statistics=stats, prepared_act_path=str(path),
                       prepared_act_sha256=sha(path), prepared_act_bytes=path.stat().st_size,
                       raw_RGB_frames_read=n, state_raw_threshold_verified=True,
                       target_float32_exact_verified=True)
        report['episodes'].append(summary)
        write_json(output / 'preparation_report.partial.json', report)
        print(f'{number:02d}/19 {name}: {n} frames, state={state_valid.sum()}, target={target_valid.sum()}, '
              f'joint={valid.sum()}, windows={stats["windows"]}', flush=True)
    total = sum(r['frames'] for r in report['episodes'])
    assert total == 2114
    report.update(status='passed', episodes_count=len(episodes), frames_total=total,
                  state_valid_frames_total=sum(r['state_valid_frames'] for r in report['episodes']),
                  target_valid_frames_total=sum(r['target_valid_frames'] for r in report['episodes']),
                  valid_frames_total=sum(r['valid_frames'] for r in report['episodes']),
                  windows_total=sum(r['window_statistics']['windows'] for r in report['episodes']),
                  raw_RGB_frames_read=total, input_files_hashed=len(inputs),
                  input_bytes_hashed=sum(row['bytes'] for row in inputs),
                  completed_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.monotonic() - started)
    manifest = output / 'input_sha256_manifest.json'
    write_json(manifest, dict(algorithm='SHA-256', source_files_unchanged=True,
                             arrays_deserialized_from_raw_capture=['zed_left_rgb'],
                             file_count=len(inputs), inputs=inputs))
    report['input_manifest_sha256'] = sha(manifest)
    write_json(output / 'preparation_report.json', report)
    (output / 'README.md').write_text(
        '# Oct19 n_v2 single-ZED RGB ACT preparation\n\n'
        f'{len(episodes)} episodes; all {total} captured rows retained. '
        f'{report["valid_frames_total"]} jointly valid rows and {report["windows_total"]} full '
        f'{args.horizon}-future-frame windows at stride {args.stride}.\n\n'
        'Inputs are one ZED-left RGB image (RGB uint8, 320×180, INTER_AREA), an estimated current '
        'flange XYZ/rotation6D/binary grasp, and calibrated camera XYZ/rotation6D in robot base. '
        'Only `zed_left_rgb` is deserialized from captured NPZ files. Depth and right RGB arrays are '
        'never loaded. Whole-file SHA-256 hashes necessarily cover all archive bytes.\n\n'
        '`state_action10` is an estimated demonstration proxy, **not measured robot feedback**. '
        'It uses only unfiltered V5 raw `T_camera_gripper[i]` and the same frame’s '
        '`grasp_state_raw[i]`, without debounce, temporal smoothing, n_v2 look-ahead, or any frame shift. '
        'The raw threshold is independently checked. The rigid mapping is '
        '`T_base_flange=T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch(raw_grasp))`. '
        'Do not replace state with n_v2, smoothed or final binary signals: that would leak future '
        'demonstration information into the policy input. Calibrated extrinsics and URDF tool geometry '
        'are fixed constants, not fitted to future episode frames.\n\n'
        '`target_action10` directly copies saved `robot_n_v2_smoothed.npz:'
        'action_base_10d_closure`, cast to float32. These offline labels intentionally include '
        'bidirectional smoothing and next-frame replacement at both gripper transition directions. '
        'The trainer takes future t+1…t+8 labels; it must not supply those labels to inference. '
        'Actions are absolute robot-base flange XYZ in metres, row-major `R[:, :2].reshape(6)`, '
        'and grasp 0=open/1=closed. Camera extrinsics use the same rotation6D convention.\n\n'
        '`state_valid` and `target_valid` are retained separately; `valid` is their intersection. '
        'Invalid individual state/target actions are all-NaN. No rows are deleted, interpolated or '
        'resampled. Training windows must remain inside contiguous jointly valid segments with '
        f'consecutive original indices, increasing time, and gaps ≤{args.max_gap_s:g} s; no padding across gaps.\n\n'
        'Prepared files: `prepared_act/episodes/episode_*.npz`. The input manifest hashes all source '
        'capture archives, raw episode metadata/identity records, V5 raw state archives, n_v2 target '
        'archives, calibration, geometry report and preparation code. The preparation report retains '
        'the calibration validation status; tool offsets are URDF-derived rather than physically '
        'measured. No source file is modified and no robot or camera is connected.\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'episodes_count', 'frames_total',
          'state_valid_frames_total', 'target_valid_frames_total', 'valid_frames_total',
          'windows_total', 'elapsed_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
