#!/usr/bin/env python3
"""Independently check local ACT labels and one captured RGB-D resize.

Reads all compact labels and prepared array headers, but only one raw RGB-D
capture. The completed preparation receipt already verified every raw SHA/CRC.
Never imports preparation code or connects to camera/robot hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import traceback
from zipfile import ZipFile

import cv2
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def meta(data):
    return json.loads(str(data['metadata_json']))


def exact(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def close(actual, expected, label, atol=1e-11):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, err_msg=label)


def headers(path, key):
    with ZipFile(path) as archive, archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        fn = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = fn(stream)
    assert not fortran
    return shape, dtype


def independently_encoded(source, states, base, tools):
    """Reconstruct flange R/t, then independently assemble row-interleaved 6D."""
    selected_tools = np.stack([tools[int(state)] for state in states])
    hand_r = base[:3, :3] @ source[:, :3, :3]
    hand_p = source[:, :3, 3] @ base[:3, :3].T + base[:3, 3]
    flange_r = hand_r @ selected_tools[:, :3, :3].transpose(0, 2, 1)
    flange_p = hand_p - np.einsum('nij,nj->ni', flange_r, selected_tools[:, :3, 3])
    action = np.empty((len(source), 10), np.float32)
    action[:, :3] = flange_p
    for column, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)], 3):
        action[:, column] = flange_r[:, i, j]
    action[:, 9] = states
    return action


def audit(root, raw_root, manifest_path, report):
    index = json.loads((root / 'upload/input_episode_index.json').read_text())
    converted = json.loads((root / 'conversion_report.json').read_text())
    preparation = json.loads((root / 'local_act_preparation.json').read_text())
    manifest = json.loads(manifest_path.read_text())
    assert sha(manifest_path) == index['source_transfer_manifest_sha256']
    assert preparation['status'] == converted['status'] == 'passed'
    assert preparation['captured_frame_hashes_verified'] == preparation['rgb_depth_crc_reads_verified'] == 4924
    assert preparation['current_state_causal'] is True and preparation['robot_feedback_available'] is False
    assert preparation['done_supervision'] is False
    assert index['camera_position_unchanged_confirmed'] is True
    assert preparation['camera_position_unchanged_confirmed'] is True
    assert preparation['hardware_connections'] == preparation['hardware_motion_calls'] == 0
    assert preparation['input_index_sha256'] == sha(root / 'upload/input_episode_index.json')
    assert preparation['conversion_report_sha256'] == sha(root / 'conversion_report.json')
    base = np.asarray(converted['T_base_zed'], float)
    tools = {0: np.asarray(converted['T_flange_pinch_open'], float),
             1: np.asarray(converted['T_flange_pinch_closed'], float)}
    receipts = {item['episode']: item for item in preparation['episodes']}
    expected_names = {spec['name'] for spec in index['episodes']}
    assert len(expected_names) == 39
    assert expected_names == set(receipts)
    assert {path.stem for path in (root / 'prepared_act/episodes').glob('episode_*.npz')} == expected_names
    report.update(action10_order=['x_m', 'y_m', 'z_m', 'R00', 'R01', 'R10', 'R11', 'R20', 'R21', 'grasp_binary'],
        raw_source_all_sha_crc_receipt=str(root / 'local_act_preparation.json'),
        upstream_all_raw_sha_crc_frames=4924, raw_frames_reloaded=0,
        raw_archive_full_rehash_repeated=False, preparation_code_imported=False,
        checks=['all episode inventories', 'independent raw-state and V6-smoothed-target reconstruction',
            'all 10D labels/frame/nanosecond/second alignment', 'resized K and static camera9',
            'all prepared RGBD payload shape/dtype headers', 'single exact source RGB-depth resize'])
    frames = 0
    sample_done = False
    for spec in index['episodes']:
        name = spec['name']
        n = spec['frames']
        relative = Path(spec['remote_raw_episode']).relative_to(Path(manifest['root']))
        original = raw_root / relative
        receipt = receipts[name]
        assert Path(receipt['local_raw_episode']).resolve() == original.resolve()
        assert receipt['numerical_labels_copied_without_change'] is True
        assert receipt['frames'] == receipt['captured_frame_hashes_verified'] == receipt['rgb_depth_crc_reads_verified'] == n
        assert sha(original / 'metadata.json') == spec['raw_metadata_sha256']
        assert sha(original / 'frames.jsonl') == spec['raw_frames_jsonl_sha256']
        records = [json.loads(line) for line in (original / 'frames.jsonl').read_text().splitlines() if line.strip()]
        assert len(records) == n
        source_meta = json.loads((original / 'metadata.json').read_text())
        source_K = np.asarray(source_meta['cameras']['zed']['left']['K'], float)
        target_path = root / 'robot_targets' / name / 'robot_targets.npz'
        assert sha(target_path) == receipt['robot_target_sha256']
        prepared_path = root / 'prepared_act/episodes' / (name + '.npz')
        assert headers(prepared_path, 'rgb') == ((n, 180, 320, 3), np.dtype('uint8'))
        assert headers(prepared_path, 'depth') == ((n, 180, 320), np.dtype('float32'))
        assert prepared_path.stat().st_size == receipt['prepared_act_bytes']
        with np.load(target_path, allow_pickle=False) as target, np.load(prepared_path, allow_pickle=False) as prepared:
            pmeta = meta(prepared)
            assert pmeta['episode'] == name and pmeta['source_sha256'] == spec['input_sha256']
            assert pmeta['raw_frame_sha256'] == spec['raw_frame_sha256']
            assert pmeta['current_state_causal'] is True and pmeta['state_source'] == 'V5 raw + framewise grasp_state_raw'
            assert pmeta['robot_feedback_available'] is False and pmeta['done_supervision'] is False
            assert pmeta['image_hw'] == [180, 320] and pmeta['original_image_hw'] == [720, 1280] and pmeta['fps'] == 15
            exact(target['camera_matrix'], source_K, name + ' original K')
            close(target['T_base_zed'], base, name + ' camera extrinsics')
            close(prepared['camera_matrix'], np.diag([.25, .25, 1.]) @ source_K, name + ' resized K')
            expected_camera9 = np.empty((n, 9), np.float32)
            expected_camera9[:, :3] = base[:3, 3]
            for column, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)], 3):
                expected_camera9[:, column] = base[i, j]
            exact(prepared['camera_state9'], expected_camera9, name + ' camera9')
            for key in ['frame_index', 'zed_image_timestamp_ns', 'time_s', 'valid', 'state_action10', 'target_action10']:
                exact(prepared[key], target[key], name + ' prepared ' + key)
            exact(prepared['frame_index'], [row['index'] for row in records], name + ' original frame index')
            timestamps = np.asarray([row['zed']['image_timestamp_ns'] for row in records], np.int64)
            exact(prepared['zed_image_timestamp_ns'], timestamps, name + ' original capture ns')
            close(prepared['time_s'], (timestamps - timestamps[0]) * 1e-9, name + ' capture seconds', atol=1e-8)
            assert prepared['valid'].dtype.kind == 'b' and prepared['valid'].all()
            with np.load(root / 'upload/inputs' / name / 'wilor_v5_raw.npz', allow_pickle=False) as v5:
                v5meta = meta(v5)
                assert v5meta['sigma_s'] == v5meta['support_s'] == 0
                observed_grasp = v5['grasp_state_raw']
                assert set(np.unique(observed_grasp)) <= {0, 1}
                expected_state = independently_encoded(v5['T_camera_gripper'], observed_grasp, base, tools)
                exact(prepared['state_action10'], expected_state, name + ' independent causal current state')
            with np.load(root / 'upload/inputs' / name / 'wilor_v6_smoothed.npz', allow_pickle=False) as v6:
                assert meta(v6)['stage'] == 'smoothed'
                final_grasp = v6['grasp_state']
                assert set(np.unique(final_grasp)) <= {0, 1}
                expected_target = independently_encoded(v6['T_camera_gripper'], final_grasp, base, tools)
                exact(prepared['target_action10'], expected_target, name + ' independent smooth held target')
            if not sample_done:
                row = min(11, n - 1)
                sample_path = original / records[row]['file']
                assert sha(sample_path) == spec['raw_frame_sha256'][records[row]['file']]
                with np.load(sample_path, allow_pickle=False) as source:
                    expected_rgb = cv2.resize(source['zed_left_rgb'], (320, 180), interpolation=cv2.INTER_AREA)
                    reduced_depth = cv2.resize(source['zed_depth_m'], (320, 180), interpolation=cv2.INTER_NEAREST)
                    expected_depth = np.where(np.isfinite(reduced_depth) & (reduced_depth > .05) & (reduced_depth < 5), reduced_depth, 0)
                exact(prepared['rgb'][row], expected_rgb, 'single source RGB exact AREA resize/channel order')
                exact(prepared['depth'][row], expected_depth, 'single source depth exact NEAREST resize/metre mask')
                sample_done = True
                report.update(raw_frames_reloaded=1, sample=dict(episode=name, source_frame_index=int(records[row]['index']),
                    source_path=str(sample_path), rgb_max_abs_error=0, depth_max_abs_error_m=0.,
                    invalid_depth_zeroed=int(np.count_nonzero(expected_depth == 0)),
                    source_sha256=spec['raw_frame_sha256'][records[row]['file']]))
        frames += n
        report['episodes'].append(dict(episode=name, frames=n, status='passed'))
        print(f'Local ACT QA {len(report["episodes"])}/39 {name}', flush=True)
    assert frames == 4924 and sample_done
    report.update(status='passed', episodes_count=39, total_frames=frames,
        hardware_connections=0, hardware_motion_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=WORKSPACE / 'our_data/robot_act_20261014')
    parser.add_argument('--raw-root', type=Path, default=WORKSPACE / 'our_data/raw/policy_data')
    parser.add_argument('--transfer-manifest', type=Path, default=WORKSPACE / 'our_data/transfer_source_manifest.json')
    args = parser.parse_args()
    root = args.root.resolve()
    report = dict(status='running', independent=True, root=str(root), episodes=[])
    try:
        audit(root, args.raw_root.resolve(), args.transfer_manifest.resolve(), report)
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        (root / 'local_act_alignment_qa.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ['status', 'episodes_count', 'total_frames', 'raw_frames_reloaded']}), flush=True)


if __name__ == '__main__':
    main()
