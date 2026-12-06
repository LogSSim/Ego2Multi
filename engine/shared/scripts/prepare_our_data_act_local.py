#!/usr/bin/env python3
"""Prepare local ACT RGB-D inputs from verified local captures and robot targets.

No robot mapping is recomputed: state/target labels are copied from the audited
remote robot_targets, while every original local frame is SHA256 checked and
strictly read through NumPy's ZIP CRC validation. No remote RGB-D transfer is
needed, and no source file is modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}
    except Exception as exc:
        raise RuntimeError(f'NPZ decode/CRC failed: {path}') from exc


def worker(payload):
    cv2.setNumThreads(1)
    spec, raw_directory, target_path, destination = payload
    raw_directory, target_path, destination = map(Path, (raw_directory, target_path, destination))
    name = spec['name']
    data = load(target_path)
    records = [json.loads(line) for line in (raw_directory / 'frames.jsonl').read_text().splitlines() if line.strip()]
    require(len(records) == spec['frames'], f'{name}: captured frame count changed')
    require(set(spec['raw_frame_sha256']) == {row['file'] for row in records},
            f'{name}: frame index/hash inventory disagreement')
    np.testing.assert_array_equal(data['frame_index'], [record['index'] for record in records])
    timestamps = np.asarray([record['zed']['image_timestamp_ns'] for record in records], np.int64)
    np.testing.assert_array_equal(data['zed_image_timestamp_ns'], timestamps)
    np.testing.assert_allclose(data['time_s'], (timestamps - timestamps[0]) * 1e-9, atol=1e-6, rtol=0)
    n = len(records)
    require(data['valid'].shape == (n,) and data['valid'].dtype == np.bool_, f'{name}: invalid target mask')
    require(data['valid'].all(), f'{name}: this completed batch expected every target valid')
    require(data['state_action10'].shape == data['target_action10'].shape == (n, 10),
            f'{name}: state/target must be [N,10]')
    require(np.isfinite(data['state_action10']).all() and np.isfinite(data['target_action10']).all(),
            f'{name}: nonfinite state/target labels')
    require(np.isin(data['state_action10'][:, -1], [0, 1]).all()
            and np.isin(data['target_action10'][:, -1], [0, 1]).all(), f'{name}: nonbinary grasp')
    metadata = json.loads((raw_directory / 'metadata.json').read_text())
    zed = metadata['cameras']['zed']
    require(zed['left']['rectified'] is True and zed['left']['image_size'] == [1280, 720],
            f'{name}: unexpected ZED image projection')
    require(float(zed['fps']) == 15., f'{name}: unexpected capture fps')
    np.testing.assert_array_equal(data['camera_matrix'], np.asarray(zed['left']['K']))
    description = json.loads(str(data['metadata_json']))
    require(description['episode'] == name and description['source_sha256'] == spec['input_sha256'],
            f'{name}: robot target provenance disagrees with upload index')
    require(description['camera_position_unchanged_confirmed'] is True,
            f'{name}: camera pose confirmation absent')
    require(description['hardware_connections'] == description['hardware_motion_calls'] == 0,
            f'{name}: unexpected hardware-action provenance')
    images = np.empty((n, 180, 320, 3), np.uint8)
    depths = np.empty((n, 180, 320), np.float32)
    frame_hashes = {}
    for i, record in enumerate(records):
        relative = Path(record['file'])
        require(not relative.is_absolute() and '..' not in relative.parts,
                f'{name}: frame path escapes original capture directory')
        path = raw_directory / relative
        expected = spec['raw_frame_sha256'][record['file']]
        captured_bytes = path.read_bytes()
        actual = hashlib.sha256(captured_bytes).hexdigest()
        require(actual == expected, f'Captured source SHA256 changed: {path}')
        try:
            # Reading required arrays strictly validates their member CRCs. Do
            # not repair CRC fields, bypass ZIP checks, or substitute a frame.
            with np.load(io.BytesIO(captured_bytes), allow_pickle=False) as captured:
                rgb, depth = captured['zed_left_rgb'], captured['zed_depth_m']
                require(rgb.dtype == np.uint8 and rgb.shape == (720, 1280, 3),
                        f'{path}: expected original ZED RGB uint8 720x1280')
                require(depth.dtype == np.float32 and depth.shape == (720, 1280),
                        f'{path}: expected original ZED depth float32 720x1280')
                images[i] = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
                reduced = cv2.resize(depth, (320, 180), interpolation=cv2.INTER_NEAREST)
                depths[i] = np.where(np.isfinite(reduced) & (reduced > .05) & (reduced < 5.), reduced, 0.)
        except Exception as exc:
            raise RuntimeError(f'Captured source NPZ decode/CRC or geometry failed: {path}') from exc
        frame_hashes[record['file']] = actual
    camera = data['T_base_zed']
    require(camera.shape == (4, 4) and np.isfinite(camera).all(), f'{name}: invalid T_base_zed')
    camera9 = np.r_[camera[:3, 3], camera[:3, :2].reshape(6)].astype(np.float32)
    resized_K = np.diag([.25, .25, 1.]) @ data['camera_matrix']
    # This is the same array/metadata schema and resizing rule as remote prep.
    prepared = dict(rgb=images, depth=depths, state_action10=data['state_action10'],
                    target_action10=data['target_action10'],
                    camera_state9=np.repeat(camera9[None], n, axis=0),
                    frame_index=data['frame_index'], time_s=data['time_s'], valid=data['valid'],
                    zed_image_timestamp_ns=data['zed_image_timestamp_ns'], camera_matrix=resized_K,
                    metadata_json=np.asarray(json.dumps(dict(description, raw_frame_sha256=frame_hashes,
                        image_hw=[180, 320], original_image_hw=[720, 1280], fps=15,
                        current_state_causal=True, state_source='V5 raw + framewise grasp_state_raw',
                        robot_feedback_available=False, done_supervision=False), ensure_ascii=False)))
    temporary = destination.with_name(destination.stem + '.partial.npz')
    np.savez(temporary, **prepared)
    # Round-trip all written arrays before making an episode available to train.
    with np.load(temporary, allow_pickle=False) as archive:
        for key, expected in prepared.items():
            np.testing.assert_array_equal(archive[key], expected, err_msg=f'{name}: prepared {key} roundtrip')
    temporary.replace(destination)
    return dict(episode=name, frames=n, captured_frame_hashes_verified=n,
                rgb_depth_crc_reads_verified=n, prepared_act_bytes=destination.stat().st_size,
                prepared_act_sha256=sha(destination), robot_target_sha256=sha(target_path),
                local_raw_episode=str(raw_directory), local_prepared_path=str(destination),
                raw_depth_missing_fraction=float((depths == 0).mean()),
                numerical_labels_copied_without_change=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, default=WORKSPACE / 'our_data/robot_act_20261014')
    parser.add_argument('--raw-root', type=Path, default=WORKSPACE / 'our_data/raw/policy_data')
    parser.add_argument('--episode-mapping', type=Path, default=WORKSPACE / 'our_data/work_v6/episode_mapping.json')
    parser.add_argument('--transfer-manifest', type=Path, default=WORKSPACE / 'our_data/transfer_source_manifest.json')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(args.workers > 0, 'workers must be positive')
    root, raw_root = args.root.resolve(), args.raw_root.resolve()
    index_path = root / 'upload/input_episode_index.json'
    report_path = root / 'conversion_report.json'
    index = json.loads(index_path.read_text())
    conversion = json.loads(report_path.read_text())
    manifest = json.loads(args.transfer_manifest.read_text())
    mapping = json.loads(args.episode_mapping.read_text())
    require(index['camera_position_unchanged_confirmed'] is True, 'Camera confirmation required')
    require(sha(args.transfer_manifest) == index['source_transfer_manifest_sha256'],
            'Original transfer manifest differs from the uploaded input index')
    require(conversion['status'] == 'passed' and conversion['episodes_count'] == 39
            and conversion['total_frames'] == 4924, 'Remote target conversion is incomplete')
    specs = index['episodes']
    require(len(specs) == 39 and sum(spec['frames'] for spec in specs) == 4924,
            'Expected 39 captured episodes / 4924 frames')
    require(len({spec['name'] for spec in specs}) == 39, 'Duplicate episode in input index')
    mapped = {row['episode']: row for row in mapping['episodes']}
    converted = {row['episode']: row for row in conversion['episodes']}
    require(set(mapped) == set(converted) == {spec['name'] for spec in specs},
            'Local mapping, remote conversion, and upload index have different episode inventories')
    source_files = {row['path']: row for row in manifest['files']}
    remote_capture_root = Path(manifest['root'])
    mapping_capture_root = Path(mapping['raw_root'])
    destination_root = root / 'prepared_act/episodes'
    jobs = []
    # Validate all labels, mapping files and source metadata before any RGB-D is
    # generated. The per-frame SHA and strict decoding follow inside workers.
    for spec in specs:
        name = spec['name']
        relative = Path(spec['remote_raw_episode']).relative_to(remote_capture_root)
        mapped_relative = Path(mapped[name]['raw_directory']).relative_to(mapping_capture_root)
        require(relative == mapped_relative, f'{name}: remote/local original hierarchy mismatch')
        raw_directory = raw_root / relative
        require(raw_directory.is_dir(), f'Missing local capture: {raw_directory}')
        require(mapped[name]['frames'] == spec['frames'], f'{name}: local mapping frame count differs')
        for filename, digest_field in [('metadata.json', 'raw_metadata_sha256'),
                                       ('frames.jsonl', 'raw_frames_jsonl_sha256')]:
            require(sha(raw_directory / filename) == spec[digest_field],
                    f'{name}: captured {filename} changed')
        for frame_path, digest in spec['raw_frame_sha256'].items():
            manifest_path = (relative / frame_path).as_posix()
            require(source_files[manifest_path]['sha256'] == digest,
                    f'{name}: frame hash disagrees with original transfer manifest: {frame_path}')
        for path, digest in spec['input_sha256'].items():
            require(sha(root / 'upload' / path) == digest, f'Uploaded model/trajectory source changed: {path}')
        target_path = root / 'robot_targets' / name / 'robot_targets.npz'
        require(sha(target_path) == converted[name]['output_sha256'],
                f'Incomplete/changed remote robot target: {target_path}')
        jobs.append((spec, str(raw_directory), str(target_path), str(destination_root / (name + '.npz'))))
    destination_root.mkdir(parents=True, exist_ok=True)
    unexpected = {path.stem for path in destination_root.glob('episode_*.npz')} - set(mapped)
    require(not unexpected, f'Unexpected prepared episodes: {sorted(unexpected)}')
    report = dict(status='running', generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  origin='Local captures + hash-verified remote robot targets; no RGB-D network transfer',
                  root=str(root), raw_root=str(raw_root),
                  input_index_sha256=sha(index_path), conversion_report_sha256=sha(report_path),
                  original_transfer_manifest_sha256=sha(args.transfer_manifest),
                  preparation_code_sha256=sha(Path(__file__)),
                  image_hw=[180, 320], original_image_hw=[720, 1280], fps=15,
                  image_interpolation='AREA', depth_interpolation='NEAREST',
                  depth_valid_rule='finite and .05 < optical Z metres < 5; missing remains 0',
                  current_state_causal=True, done_supervision=False,
                  robot_feedback_available=False, camera_position_unchanged_confirmed=True,
                  source_files_modified=False, hardware_connections=0, hardware_motion_calls=0,
                  episodes=[])
    json_write(root / 'local_act_preparation.partial.json', report)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for number, result in enumerate(pool.map(worker, jobs), 1):
            report['episodes'].append(result)
            json_write(root / 'local_act_preparation.partial.json', report)
            print(f'Prepared {number}/39 {result["episode"]} frames={result["frames"]} SHA+CRC passed', flush=True)
    require(len(report['episodes']) == 39, 'Prepared episode count mismatch')
    require(sum(row['frames'] for row in report['episodes']) == 4924, 'Prepared frame count mismatch')
    report.update(status='passed', episodes_count=39, total_frames=4924,
                  captured_frame_hashes_verified=4924, rgb_depth_crc_reads_verified=4924,
                  prepared_total_bytes=sum(row['prepared_act_bytes'] for row in report['episodes']),
                  completion_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    json_write(root / 'local_act_preparation.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'episodes_count', 'total_frames',
               'captured_frame_hashes_verified', 'rgb_depth_crc_reads_verified', 'prepared_total_bytes')}), flush=True)


if __name__ == '__main__':
    main()
