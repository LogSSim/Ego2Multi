#!/usr/bin/env python3
"""Build traceable ACT RGB-D labels from the reviewed first-cycle postprocess.

Reuse current-state-rendered RGB and removal masks. Rebuild both depths from
capture measurements and regenerate the full absolute flange action from the
postprocessed camera grasp transform. Existing datasets are never modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stereo_rgbd_utils import stereo_depth_pair

VERSION = 'nn_v5_post_first_cycle_v2'
BASE = ROOT / 'our_data/policy_data/act_training'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def map_actions(camera, states, valid, base, tool):
    """Map an entire grasp pose, including rotation-dependent tool offset."""
    flange = base @ camera @ np.linalg.inv(tool)
    action = np.full((len(camera), 10), np.nan, np.float32)
    action[valid] = np.concatenate((flange[valid, :3, 3],
        flange[valid, :3, :2].reshape(-1, 6), states[valid, None]), axis=1)
    return flange, action


def check_actions(camera, states, valid, base, tool, flange, action):
    """Independent vector-form transform and explicit rotation-6D encoding."""
    rotation = base[:3, :3] @ camera[valid, :3, :3] @ tool[:3, :3].T
    position = camera[valid, :3, 3] @ base[:3, :3].T + base[:3, 3]
    position -= np.einsum('nij,j->ni', rotation, tool[:3, 3])
    expected = np.empty((int(valid.sum()), 10), np.float32)
    expected[:, :3] = position
    for column, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)), 3):
        expected[:, column] = rotation[:, i, j]
    expected[:, 9] = states[valid]
    np.testing.assert_allclose(action[valid], expected, atol=1e-7, rtol=0)
    np.testing.assert_allclose(flange[valid] @ tool, base @ camera[valid], atol=1e-12, rtol=0)
    np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation,
        np.broadcast_to(np.eye(3), rotation.shape), atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)


def prepare_episode(path, args):
    name = path.parent.name
    original_path = args.source / (name + '.npz')
    original = load(original_path)
    post = load(path)
    meta = json.loads(str(original['metadata_json']))
    post_meta = json.loads(str(post['metadata_json']))
    if post_meta['coordinate_frame'] != 'zed_left_rectified_optical' or post_meta['controlled_frame'] != 'grasp_center_not_flange':
        raise ValueError(f'{name}: wrong postprocess frame or controlled point')
    if not meta['current_state_causal'] or meta['state_uses_future_frames']:
        raise ValueError(f'{name}: current inputs must remain causal')
    n, cameras, h, w, channels = original['rgb'].shape
    assert cameras == 2 and channels == 3 and original['arm_removal_mask'].shape == (n, 2, h, w)
    for key in ('frame_index', 'zed_image_timestamp_ns', 'time_s'):
        np.testing.assert_array_equal(original[key], post[key])
    raw_dir = args.raw_root / name
    records_path = raw_dir / 'frames.jsonl'
    raw_meta_path = raw_dir / 'metadata.json'
    hashes = post_meta['input_sha256']
    audit_path = Path(meta['source_audit_json'])
    assert sha(audit_path) == meta['source_audit_sha256']
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'passed' and audit['episode'] == name
    capture_hashes = {str((args.raw_root / row['path']).resolve()): row['sha256'] for row in audit['files']}
    for p in (records_path, raw_meta_path):
        assert sha(p) == hashes[str(p.resolve())], f'Changed postprocess input: {p}'
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal([row['index'] for row in records], post['frame_index'])
    np.testing.assert_array_equal([row['zed']['image_timestamp_ns'] for row in records], post['zed_image_timestamp_ns'])
    raw_pose_path = args.raw_root.parent / 'nn_v5/episodes' / name / 'grasp_center_camera_nn_v5_raw.npz'
    assert sha(raw_pose_path) == hashes[str(raw_pose_path.resolve())]
    raw_pose = load(raw_pose_path)
    excluded = ~post['processing_mask']
    np.testing.assert_array_equal(post['T_camera_grasp'][excluded], raw_pose['T_reference_grasp_center'][excluded])
    for key in ('grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(post[key], raw_pose[key])
    valid = post['pose_valid'] & post['grasp_valid'] & np.isin(post['grasp_state'], [0, 1])
    camera = post['T_camera_grasp']
    np.testing.assert_allclose(camera[valid, :3, 3], post['position_camera_m'][valid], atol=1e-12, rtol=0)
    np.testing.assert_allclose(camera[valid, :3, :3], post['rotation_matrix'][valid], atol=1e-12, rtol=0)
    base, tool = original['T_base_zed'], original['T_flange_pinch_open']
    flange, action = map_actions(camera, post['grasp_state'], valid, base, tool)
    check_actions(camera, post['grasp_state'], valid, base, tool, flange, action)
    capture = json.loads(raw_meta_path.read_text())['cameras']['zed']
    k_left = np.asarray(capture['left']['K'], float)
    baseline = float(capture['stereo_baseline_m'])
    native_w, native_h = capture['left']['image_size']
    np.testing.assert_allclose(original['camera_matrix'][0],
        np.diag([w/native_w, h/native_h, 1.]) @ k_left, atol=1e-6, rtol=0)
    # Parent right RGB was rendered with the saved right calibration. Keep
    # that same K for its aligned depth instead of silently substituting the
    # slightly different recorder K (about 0.03 native pixel in this batch).
    right_calibration_path = Path(meta['dual_camera']['right_calibration'])
    assert sha(right_calibration_path) == meta['dual_camera']['right_calibration_sha256']
    right_calibration = yaml.safe_load(right_calibration_path.read_text())
    k_right = np.asarray(right_calibration['camera']['K'], float)
    np.testing.assert_allclose(original['camera_matrix'][1],
        np.diag([w/native_w, h/native_h, 1.]) @ k_right, atol=1e-5, rtol=0)
    np.testing.assert_allclose(baseline, meta['dual_camera']['baseline_m'], atol=1e-12, rtol=0)
    depth = np.empty((n, 2, h, w), np.float32)
    for i, row in enumerate(records):
        frame_path = (raw_dir / row['file']).resolve()
        if not frame_path.is_relative_to((raw_dir / 'frames').resolve()):
            raise ValueError('Frame outside capture directory')
        expected_hash = hashes.get(str(frame_path), capture_hashes[str(frame_path)])
        assert sha(frame_path) == expected_hash, f'Changed capture: {frame_path}'
        with np.load(frame_path, allow_pickle=False) as raw:
            left_z = raw['zed_depth_m']
        assert left_z.shape == (native_h, native_w) and left_z.dtype == np.float32
        depth[i] = np.stack(stereo_depth_pair(left_z, k_left, k_right, baseline,
            output_hw=(h, w), left_mask=original['arm_removal_mask'][i, 0],
            right_mask=original['arm_removal_mask'][i, 1]))
    # All left depth pixels must be unchanged; the repaired right projection
    # is independently tested against pinhole geometry in the unit tests.
    np.testing.assert_array_equal(depth[:, 0], original['depth'][:, 0])
    right_changed = int(np.count_nonzero(depth[:, 1] != original['depth'][:, 1]))
    assert (depth[original['arm_removal_mask'] > 0] == 0).all()
    source_hash, post_hash = sha(original_path), sha(path)
    old_target = {key: meta.get(key) for key in ('target_version', 'target_source', 'source_target_npz', 'source_target_sha256', 'target_smoothing')}
    meta.update(target_version=VERSION, source_target_npz=str(path.resolve()), source_target_sha256=post_hash,
        target_source='postprocessed T_camera_grasp mapped as full pose to base flange and encoded as absolute action10',
        target_smoothing='first-cycle bounded sigma=60ms XYZ/SO3 only; reopening/tail copied from raw; no additional smoothing',
        previous_target_provenance=old_target,
        phase_selection=post_meta['phase_selection'], postprocess_filter_config=post_meta['filter_config'],
        prepared_parent_npz=str(original_path.resolve()), prepared_parent_sha256=source_hash,
        target_uses_offline_future_frames=True, current_state_causal=True, state_uses_future_frames=False,
        depth_policy=dict(field='depth', included_in_this_version=True, arrays_deserialized=True,
            units='metres optical Z', invalid=0., right_source='left raw depth calibrated rectified projection with nearest z-buffer at native resolution',
            right_projection='u_right=fx_right*((X_left-baseline_m)/Z_left)+cx_right',
            intrinsics_source='original left capture K and saved right calibration K, matching reused RGB renderer',
            removed_human_pixels_zeroed=True),
        additional_label_smoothing=False, excluded_camera_trajectory_exactly_preserved=True,
        training_episode_policy='all frames retained in the 49 successful postprocess episodes; one missing-first-cycle episode excluded')
    meta['dual_camera']['right_depth_source'] = 'corrected metric stereo projection at native resolution; left Z optical depth, not independent right measurement'
    original.update(target_action10=action, target_valid=valid,
        valid=original['state_valid'] & valid, depth=depth,
        processing_mask=post['processing_mask'], phase=post['phase'],
        metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False)))
    target = args.output / 'episodes' / (name + '.npz')
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **original)
    tmp.replace(target)
    robot_path = args.output / 'robot_targets' / (name + '.npz')
    robot_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(robot_path, T_camera_grasp=camera, T_base_flange=flange,
        T_base_zed=base, T_flange_pinch_open=tool, action_base_10d_closure=action,
        frame_index=post['frame_index'], zed_image_timestamp_ns=post['zed_image_timestamp_ns'],
        time_s=post['time_s'], grasp_state=post['grasp_state'], valid=valid,
        metadata_json=original['metadata_json'])
    with np.load(target, allow_pickle=False) as saved:
        check_actions(camera, post['grasp_state'], valid, base, tool, flange, saved['target_action10'])
        for key in ('state_action10', 'camera_state9', 'rgb', 'frame_index', 'time_s', 'zed_image_timestamp_ns'):
            np.testing.assert_array_equal(saved[key], original[key])
        np.testing.assert_array_equal(saved['depth'], depth)
    delta = np.linalg.norm(post['position_camera_m'] - post['original_position_camera_m'], axis=1)
    return dict(episode=name, frames=n, selected_frames=int(post['processing_mask'].sum()),
        preserved_frames=int(excluded.sum()), valid_frames=int(original['valid'].sum()),
        max_camera_position_change_mm=float(delta.max()*1000),
        right_depth_changed_pixels=right_changed, source_npz_sha256=source_hash,
        postprocess_npz_sha256=post_hash, prepared_npz_sha256=sha(target),
        robot_targets_sha256=sha(robot_path), prepared_path=str(target.resolve()),
        source_frame_sha256_verified=n, current_state_rgb_reused_exactly=True,
        all_action_encodings_independently_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=BASE / 'prepared_humanego_dual_rgbd/episodes')
    parser.add_argument('--post-root', type=Path, default=ROOT / 'best_post_process/results_first_cycle_v2')
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'our_data/policy_data/grasp')
    parser.add_argument('--output', type=Path, default=BASE / 'prepared_post_first_cycle_v2_dual_rgbd')
    parser.add_argument('--reference-split', type=Path, default=BASE / 'nn_v5_humanego_dual_rgbd_2000/split.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    for key in ('source', 'post_root', 'raw_root', 'output', 'reference_split'):
        setattr(args, key, getattr(args, key).resolve())
    if args.output.exists() and not args.resume:
        raise FileExistsError('Use a new output directory or --resume')
    if args.output == args.source.parent or args.output.is_relative_to(args.raw_root) or args.output.is_relative_to(args.post_root):
        raise ValueError('Output must be separate from source data')
    paths = sorted(args.post_root.glob('episode_*/trajectory.npz'))
    if not paths:
        raise ValueError('No postprocessed trajectories')
    selected = {p.parent.name for p in paths}
    reference = json.loads(args.reference_split.read_text())
    split = {key: [name for name in names if name in selected] for key, names in reference.items()}
    assigned = sum(split.values(), [])
    if len(assigned) != len(set(assigned)) or set(assigned) != selected or not all(split.values()):
        raise ValueError('Reference split does not cover the selected episodes')
    report = dict(status='running', target_version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
        source=str(args.source), post_root=str(args.post_root), output=str(args.output),
        split_counts={key: len(value) for key,value in split.items()},
        reference_split_sha256=sha(args.reference_split),
        excluded_episodes=sorted(set(sum(reference.values(), []))-selected),
        right_depth_projection_corrected=True, episodes=[],
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__), Path(__file__).with_name('stereo_rgbd_utils.py'))})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'split.json', split)
    cv2.setNumThreads(1)
    pending = []
    for path in paths:
        receipt = args.output / 'diagnostics' / (path.parent.name + '.json')
        if args.resume and receipt.exists():
            row = json.loads(receipt.read_text())
            assert sha(Path(row['prepared_path'])) == row['prepared_npz_sha256']
            assert sha(path) == row['postprocess_npz_sha256']
            assert sha(args.source / (path.parent.name+'.npz')) == row['source_npz_sha256']
        else:
            pending.append(path)
            continue
        report['episodes'].append(row)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
      futures = {pool.submit(prepare_episode, path, args): path for path in pending}
      for future in as_completed(futures):
        path = futures[future]
        row = future.result()
        write_json(args.output / 'diagnostics' / (path.parent.name + '.json'), row)
        report['episodes'].append(row)
        report['episodes'].sort(key=lambda item: item['episode'])
        report.update(episodes_count=len(report['episodes']),frames_total=sum(x['frames'] for x in report['episodes']))
        write_json(args.output / 'preparation_report.partial.json',report)
        print(f'[{len(report["episodes"])}/{len(paths)}] {path.parent.name}: {row["frames"]} frames; right depth corrected',flush=True)
    report.update(status='passed', completed_utc=datetime.now(timezone.utc).isoformat(),
        episodes_count=len(report['episodes']),frames_total=sum(x['frames'] for x in report['episodes']),
        selected_frames=sum(x['selected_frames'] for x in report['episodes']),
        preserved_frames=sum(x['preserved_frames'] for x in report['episodes']))
    write_json(args.output / 'preparation_report.json',report)
    print(json.dumps({key:report[key] for key in ('status','episodes_count','frames_total','split_counts')},indent=2),flush=True)


if __name__ == '__main__':
    main()
