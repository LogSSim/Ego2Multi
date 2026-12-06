#!/usr/bin/env python3
"""Add same-frame aligned ZED depth to the verified Oct19 n_v2 RGB dataset."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from prepare_oct19_act_rgb import window_stats


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'our_data/20261019'
HEIGHT, WIDTH = 180, 320
MIN_DEPTH_M, MAX_DEPTH_M = .05, 5.


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                         + '\n', encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    cv2.setNumThreads(4)
    root = args.root.resolve()
    rgb_root = root / 'act_n_v2_zed_rgb'
    source = rgb_root / 'prepared_act/episodes'
    output = (args.output or root / 'act_n_v2_zed_rgbd').resolve()
    if not output.is_relative_to(root / 'act_n_v2_zed_rgbd'):
        parser.error('Output must remain inside root/act_n_v2_zed_rgbd')
    destination = output / 'prepared_act/episodes'
    destination.mkdir(parents=True, exist_ok=True)
    prepared_paths = sorted(source.glob('episode_*.npz'))
    assert len(prepared_paths) == 19
    expected_names = {path.stem for path in prepared_paths}
    assert {path.name for path in (root / 'policy_data').glob('episode_*')
            if path.is_dir()} == expected_names
    assert not ({path.stem for path in destination.glob('episode_*.npz')} - expected_names)
    inputs = []

    def record_input(path, role, expected_sha=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected_sha is not None:
            assert digest == expected_sha, f'Source hash changed: {path}'
        inputs.append(dict(path=str(path), role=role, sha256=digest,
                           bytes=path.stat().st_size))
        return digest

    rgb_report_path = rgb_root / 'preparation_report.json'
    rgb_report = json.loads(rgb_report_path.read_text())
    assert rgb_report['status'] == 'passed'
    rgb_report_sha = record_input(rgb_report_path, 'verified_RGB_preparation_report')
    rgb_qa_path = rgb_root / 'contract_qa.json'
    rgb_qa = json.loads(rgb_qa_path.read_text())
    assert rgb_qa['status'] == 'passed'
    rgb_qa_sha = record_input(rgb_qa_path, 'verified_RGB_independent_contract_QA')
    expected_prepared = {row['episode']: row['prepared_act_sha256']
                         for row in rgb_report['episodes']}
    script_sha = record_input(__file__, 'RGBD_preparation_code')
    helper_path = Path(__file__).with_name('prepare_oct19_act_rgb.py')
    helper_sha = record_input(helper_path, 'window_statistics_helper_code')
    depth_policy = dict(
        raw_field='zed_depth_m', units='metres',
        alignment='same archive as RGB; rectified left optical Z',
        raw_hw=[720, 1280], image_hw=[HEIGHT, WIDTH],
        interpolation='cv2.INTER_NEAREST',
        valid_if=f'finite and {MIN_DEPTH_M:g} < depth_m < {MAX_DEPTH_M:g}',
        valid_depth_min_m=MIN_DEPTH_M, valid_depth_max_m=MAX_DEPTH_M,
        invalid_value_m=0., temporal_fill=False, spatial_fill=False,
        normalization='none in prepared arrays; float32 metres',
    )
    report = dict(
        schema_version=1, status='running', created_utc=datetime.now(timezone.utc).isoformat(),
        source_root=str(root), source_rgb_root=str(rgb_root), output_root=str(output),
        camera='zed_left', camera_serial='19518649', target_version='n_v2',
        input_modalities=['zed_left_rgb', 'zed_depth_m'], image_hw=[HEIGHT, WIDTH],
        source_rgb_preparation_report_sha256=rgb_report_sha,
        source_rgb_contract_qa_sha256=rgb_qa_sha,
        script_sha256=script_sha, window_helper_sha256=helper_sha,
        depth_policy=depth_policy, target_source=rgb_report['target_source'],
        state_source=rgb_report['state_source'], current_state_causal=True,
        target_uses_offline_future_frames=True, shared_arrays_preserved_exactly=True,
        valid_policy=rgb_report['valid_policy'], hardware_connections=0,
        robot_commands_sent=False, episodes=[],
    )
    for number, prepared_path in enumerate(prepared_paths, 1):
        name = prepared_path.stem
        rgb_sha = record_input(prepared_path, 'verified_RGB_prepared_episode',
                               expected_prepared[name])
        with np.load(prepared_path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        assert 'depth' not in arrays
        metadata = json.loads(str(arrays['metadata_json']))
        assert metadata['target_version'] == 'n_v2'
        assert metadata['current_state_causal'] is True
        assert metadata['camera_serial'] == '19518649'
        assert metadata['image_hw'] == [HEIGHT, WIDTH]
        episode = root / 'policy_data' / name
        metadata_path, records_path = episode / 'metadata.json', episode / 'frames.jsonl'
        record_input(metadata_path, 'raw_episode_metadata', metadata['raw_metadata_sha256'])
        record_input(records_path, 'raw_frame_identity_and_timestamps',
                     metadata['raw_frames_jsonl_sha256'])
        captured = json.loads(metadata_path.read_text())
        records = [json.loads(line) for line in records_path.read_text().splitlines()
                   if line.strip()]
        camera = captured['cameras']['zed']
        assert captured['status'] == 'completed' and captured['error'] is None
        assert camera['serial'] == metadata['camera_serial']
        assert camera['left']['rectified'] is True
        assert camera['saved_depth'] == (
            'float32 optical Z in meters, aligned to rectified left; NaN/Inf invalid')
        assert captured['color_order'] == 'RGB'
        count = len(records)
        assert count == len(arrays['rgb']) == captured['saved_pairs']
        assert arrays['rgb'].shape == (count, HEIGHT, WIDTH, 3)
        assert arrays['rgb'].dtype == np.uint8
        indices = np.asarray([row['index'] for row in records], dtype=np.int64)
        timestamps = np.asarray([row['zed']['image_timestamp_ns'] for row in records],
                                dtype=np.int64)
        np.testing.assert_array_equal(arrays['frame_index'], indices)
        np.testing.assert_array_equal(arrays['zed_image_timestamp_ns'], timestamps)
        depth = np.empty((count, HEIGHT, WIDTH), dtype=np.float32)
        raw_valid_pixels = 0
        frame_valid_ratios = []
        for row, record in enumerate(records):
            frame_path = (episode / record['file']).resolve()
            assert frame_path == (episode / 'frames' / f'{row:06d}.npz').resolve()
            record_input(frame_path, 'same_frame_raw_capture_archive_depth_deserialized',
                         metadata['raw_frame_sha256'][record['file']])
            with np.load(frame_path, allow_pickle=False) as archive:
                original_depth = archive['zed_depth_m']
            assert original_depth.dtype == np.float32 and original_depth.shape == (720, 1280)
            raw_good = (np.isfinite(original_depth) & (original_depth > MIN_DEPTH_M)
                        & (original_depth < MAX_DEPTH_M))
            raw_valid_pixels += int(raw_good.sum())
            resized = cv2.resize(original_depth, (WIDTH, HEIGHT),
                                 interpolation=cv2.INTER_NEAREST)
            resized_good = (np.isfinite(resized) & (resized > MIN_DEPTH_M)
                            & (resized < MAX_DEPTH_M))
            depth[row] = np.where(resized_good, resized, np.float32(0.))
            frame_valid_ratios.append(float(resized_good.mean()))
        description = dict(metadata)
        description.update(
            input_modalities=['zed_left_rgb', 'zed_depth_m'], raw_depth_field='zed_depth_m',
            depth_arrays_deserialized=count, depth_policy=depth_policy,
            source_rgb_prepared_npz=str(prepared_path), source_rgb_prepared_sha256=rgb_sha,
            rgb_preparation_script_sha256=metadata['preparation_script_sha256'],
            preparation_script_sha256=script_sha,
        )
        path = destination / f'{name}.npz'
        temporary = path.with_suffix('.tmp.npz')
        updated = dict(arrays)
        updated['depth'] = depth
        updated['metadata_json'] = np.asarray(json.dumps(description, ensure_ascii=False))
        np.savez(temporary, **updated)
        temporary.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays) | {'depth'}
            for key, expected in arrays.items():
                if key != 'metadata_json':
                    np.testing.assert_array_equal(saved[key], expected)
                    assert saved[key].dtype == expected.dtype
            np.testing.assert_array_equal(saved['depth'], depth)
        resized_valid_pixels = int(np.count_nonzero(depth))
        stats = window_stats(arrays['valid'], arrays['frame_index'], arrays['time_s'],
                             horizon=8, stride=1, max_gap=.10)
        summary = dict(
            episode=name, frames=count, valid_frames=int(arrays['valid'].sum()),
            state_valid_frames=int(arrays['state_valid'].sum()),
            target_valid_frames=int(arrays['target_valid'].sum()),
            source_rgb_prepared_sha256=rgb_sha,
            prepared_act_path=str(path), prepared_act_sha256=sha(path),
            prepared_act_bytes=path.stat().st_size, window_statistics=stats,
            raw_depth_valid_pixels=raw_valid_pixels,
            raw_depth_total_pixels=count * 720 * 1280,
            raw_depth_valid_ratio=raw_valid_pixels / (count * 720 * 1280),
            resized_depth_valid_pixels=resized_valid_pixels,
            resized_depth_total_pixels=count * HEIGHT * WIDTH,
            resized_depth_valid_ratio=resized_valid_pixels / (count * HEIGHT * WIDTH),
            depth_valid_ratio_min=min(frame_valid_ratios),
            depth_valid_ratio_max=max(frame_valid_ratios),
            depth_valid_ratio_per_frame=frame_valid_ratios,
            all_shared_arrays_equal_to_RGB=True,
        )
        report['episodes'].append(summary)
        write_json(output / 'preparation_report.partial.json', report)
        print(f'{number:02d}/19 {name}: {count} frames; '
              f'depth valid={summary["resized_depth_valid_ratio"]:.3%}', flush=True)
    frames_total = sum(row['frames'] for row in report['episodes'])
    valid_frames_total = sum(row['valid_frames'] for row in report['episodes'])
    assert frames_total == 2114 and valid_frames_total == 2080
    raw_valid = sum(row['raw_depth_valid_pixels'] for row in report['episodes'])
    resized_valid = sum(row['resized_depth_valid_pixels'] for row in report['episodes'])
    report.update(
        status='passed', episodes_count=len(prepared_paths), frames_total=frames_total,
        valid_frames_total=valid_frames_total,
        state_valid_frames_total=sum(row['state_valid_frames'] for row in report['episodes']),
        target_valid_frames_total=sum(row['target_valid_frames'] for row in report['episodes']),
        windows_total=sum(row['window_statistics']['windows'] for row in report['episodes']),
        raw_depth_arrays_deserialized=frames_total,
        raw_depth_valid_ratio=raw_valid / (frames_total * 720 * 1280),
        resized_depth_valid_ratio=resized_valid / (frames_total * HEIGHT * WIDTH),
        depth_valid_ratio_min=min(row['depth_valid_ratio_min'] for row in report['episodes']),
        depth_valid_ratio_max=max(row['depth_valid_ratio_max'] for row in report['episodes']),
        input_files_hashed=len(inputs), input_bytes_hashed=sum(row['bytes'] for row in inputs),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - started,
    )
    manifest = output / 'input_sha256_manifest.json'
    write_json(manifest, dict(algorithm='SHA-256', source_files_unchanged=True,
                             arrays_deserialized_from_raw_capture=['zed_depth_m'],
                             file_count=len(inputs), inputs=inputs))
    report['input_manifest_sha256'] = sha(manifest)
    write_json(output / 'preparation_report.json', report)
    (output / 'preparation_README.md').write_text(
        '# Oct19 n_v2 single-ZED RGB-D ACT preparation\n\n'
        f'{len(prepared_paths)} episodes, all {frames_total} captured rows retained, '
        f'{valid_frames_total} jointly valid rows. Same episode identities as the RGB baseline.\n\n'
        'Every shared array is copied exactly from the verified RGB dataset: RGB, state, labels, '
        'timestamps, identity, intrinsics, extrinsics and masks. Metadata retains RGB provenance and '
        'adds the depth policy and source hashes. Current states use causal same-frame V5 raw geometry '
        'and raw binary grasp; n_v2 smoothed future labels retain the prior semantics.\n\n'
        '`depth` is float32 metres, shape `[frames,180,320]`, obtained from the same capture archive '
        'as each RGB image. Raw `zed_depth_m` is float32 `[720,1280]`, optical Z aligned to the '
        'rectified ZED left image, as specified in capture metadata. Resize uses nearest neighbor; '
        'only finite values strictly between 0.05 and 5 metres survive, and all others become zero. '
        'There is no spatial or temporal filling, interpolation across frames, deletion or resampling. '
        'No input depth normalization is performed in preparation.\n\n'
        f'Overall raw depth valid ratio: {report["raw_depth_valid_ratio"]:.4%}; resized valid ratio: '
        f'{report["resized_depth_valid_ratio"]:.4%}. Invalid depth pixels do not change the previously '
        'verified pose validity masks. Future windows use the same eight-frame horizon, stride one, '
        'consecutive original indices and maximum 0.10 s gap as the RGB baseline.\n\n'
        'The manifest hashes every raw capture archive and checks its hash against the original RGB '
        'preparation. It also records RGB prepared episode hashes, capture metadata, frame identity '
        'records, preparation code and the RGB independent contract report. Original inputs are '
        'unchanged. No camera or robot is connected.\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in (
        'status', 'episodes_count', 'frames_total', 'valid_frames_total',
        'windows_total', 'raw_depth_valid_ratio', 'resized_depth_valid_ratio',
        'elapsed_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
