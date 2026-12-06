#!/usr/bin/env python3
"""Reproduce the selected four-anchor Sapiens2/depth + WiLoR trajectories.

Reads saved depth-fused positions, WiLoR predictions and capture timestamps.
It neither loads another hand model nor accesses a robot. The historical
opening references are fixed so the selected trajectory values stay unchanged.
Raw depth frames are required separately to rerun the upstream depth fusion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from make_model_gripper_comparison import derive_hand, filtered_rotation, save_variant
from make_continuous_gripper_trajectories import load, smooth_scalar, write_json

ROOT = Path(__file__).resolve().parents[1]
OPENING_REFS = np.asarray([0.5298779717505698, 1.4827303699687118])
SIGMA_S = 0.10
MAX_GAP_S = 0.20
SOURCE_FILES = ('sapiens2_depth_fused_actions.npz', 'hand_pose_wilor_official.npz',
                'frames.jsonl')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_episode(episode):
    shared = load(episode / SOURCE_FILES[0])
    prediction = load(episode / SOURCE_FILES[1])
    records = [json.loads(line) for line in (episode / SOURCE_FILES[2]).read_text().splitlines()
               if line.strip()]
    ids = np.asarray([r['index'] for r in records], dtype=np.int64)
    zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
    host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], dtype=np.int64)
    for data in (shared, prediction):
        np.testing.assert_array_equal(data['frame_index'], ids)
        np.testing.assert_array_equal(data['zed_image_timestamp_ns'], zed_ns)
        if str(data['camera_name']) != 'zed_left':
            raise ValueError(f'Expected ZED-left input: {episode}')
    np.testing.assert_array_equal(prediction['camera_matrix'], shared['camera_matrix'])
    np.testing.assert_array_equal(prediction['timestamp_unix_ns'], shared['timestamp_unix_ns'])
    if len(ids) == 0 or not (np.diff(zed_ns) > 0).all():
        raise ValueError(f'Empty or non-increasing image timestamps: {episode}')
    if [r['file'] for r in records] != [f'frames/{int(i):06d}.npz' for i in ids]:
        raise ValueError(f'Capture frame ordering mismatch: {episode}')
    np.testing.assert_allclose(shared['time_s'], (zed_ns-zed_ns[0])*1e-9, rtol=0, atol=1e-14)
    hand = derive_hand(prediction['keypoints_camera_m'][:, 1].astype(float),
                       prediction['output_present'][:, 1].astype(bool),
                       shared['time_s'], MAX_GAP_S)
    hand.update(source_file=SOURCE_FILES[1], source_field='keypoints_camera_m',
                source_sha256=digest(episode / SOURCE_FILES[1]))
    return shared, hand, host_ns


def selected_metadata(stem):
    """Replace historical comparison bookkeeping with the single-method policy."""
    data = load(stem.with_suffix('.npz'))
    metadata = json.loads(str(data['metadata_json']))
    metadata.pop('egoforce_builtin_kalman_used', None)
    metadata.pop('position_shared_across_models', None)
    metadata.update(
        method='Sapiens2 four-anchor depth fusion + WiLoR orientation and continuous aperture',
        position_source='Saved sapiens2_depth_fused_actions.npz position: four palm anchors '
                        '(wrist, thumb MCP, index MCP, middle MCP), with original trusted-tip branch retained',
        opening_reference_policy='Fixed historical references 0.5298779717505698 and 1.4827303699687118; '
                                 'originally pooled over the prior model comparison, preserved without refitting',
        opening_reference_refitted=False,
        validity='position_valid/rotation_valid/aperture_valid independent; valid=position_valid&rotation_valid; '
                 'action_valid=valid&aperture_valid; comparison_valid aliases action_valid for this single method',
        upstream_depth_fusion_recomputed=False,
        reproduction_inputs=list(SOURCE_FILES),
    )
    data['comparison_valid'] = data['action_valid'].copy()
    data['metadata_json'] = np.asarray(json.dumps(metadata))
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    payload = json.loads(stem.with_suffix('.json').read_text())
    payload['metadata'] = metadata
    for i, row in enumerate(payload['frames']):
        row['comparison_valid'] = bool(data['action_valid'][i])
    write_json(stem.with_suffix('.json'), payload)
    with stem.with_suffix('.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for i, row in enumerate(rows):
            row['comparison_valid'] = str(bool(data['action_valid'][i]))
            writer.writerow(row)
    return data


def verify_reference(candidate, reference):
    """Assert every saved array is unchanged except single-method bookkeeping."""
    actual, expected = load(candidate), load(reference)
    if set(actual) != set(expected):
        raise AssertionError(f'NPZ schema differs: {candidate}')
    checked = []
    for key in expected:
        if key in ('metadata_json', 'comparison_valid'):
            continue
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=f'{candidate}: {key}')
        checked.append(key)
    np.testing.assert_array_equal(actual['comparison_valid'], actual['action_valid'])
    expected_meta = json.loads(str(expected['metadata_json']))
    np.testing.assert_array_equal(
        [expected_meta['opening_reference_low'], expected_meta['opening_reference_high']], OPENING_REFS)
    for suffix in ('.csv', '.json'):
        if suffix == '.csv':
            with candidate.with_suffix(suffix).open(newline='') as stream:
                a_rows = list(csv.DictReader(stream))
            with reference.with_suffix(suffix).open(newline='') as stream:
                e_rows = list(csv.DictReader(stream))
        else:
            a_rows = json.loads(candidate.with_suffix(suffix).read_text())['frames']
            e_rows = json.loads(reference.with_suffix(suffix).read_text())['frames']
        if len(a_rows) != len(e_rows):
            raise AssertionError(f'Row count differs: {candidate}{suffix}')
        for i, (a, e) in enumerate(zip(a_rows, e_rows)):
            assert {k: v for k, v in a.items() if k != 'comparison_valid'} == {
                k: v for k, v in e.items() if k != 'comparison_valid'}, (candidate, suffix, i)
    return dict(variant=candidate.stem, reference_sha256=digest(reference),
                candidate_sha256=digest(candidate), identical_arrays=checked,
                permitted_changes=['metadata_json', 'comparison_valid=action_valid'],
                comparison_mask_changes=int(np.sum(actual['comparison_valid'] != expected['comparison_valid'])),
                csv_json_frame_values_unchanged_except_comparison_valid=True)


def reproduce(data_root, output_root, reference_root=None):
    data_root, output_root = Path(data_root).resolve(), Path(output_root).resolve()
    if output_root == data_root or output_root == (ROOT / 'new_data/model_gripper_comparison').resolve():
        raise ValueError('Use a new output directory; original trajectory directories are protected')
    episodes = sorted(p.parent for p in data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    if not episodes:
        raise FileNotFoundError(f'No saved fused-position episodes in {data_root}')
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f'Output directory must be new or empty: {output_root}')
    # Check every input before creating output files.
    inputs = [read_episode(episode) for episode in episodes]
    args = SimpleNamespace(sigma_s=SIGMA_S, max_gap_s=MAX_GAP_S)
    summaries, checks = [], []
    output_root.mkdir(parents=True, exist_ok=True)
    for episode, (shared, hand, host_ns) in zip(episodes, inputs):
        time = shared['time_s']
        position = shared['T_camera_gripper'][:, :3, 3].copy()
        position_valid = shared['valid'] & np.isfinite(position).all(axis=1)
        action_valid = position_valid & hand['rotation_valid'] & hand['aperture_valid']
        smooth_position = np.stack([smooth_scalar(time, position[:, j], position_valid, SIGMA_S, MAX_GAP_S)
                                    for j in range(3)], axis=1)
        opening = np.full(len(time), np.nan)
        good = hand['aperture_valid']
        opening[good] = np.clip((hand['pinch_ratio'][good]-OPENING_REFS[0]) /
                               (OPENING_REFS[1]-OPENING_REFS[0]), 0, 1)
        smooth_opening = smooth_scalar(time, opening, good, SIGMA_S, MAX_GAP_S)
        smooth_rotation = filtered_rotation(time, hand['rotation'], hand['rotation_valid'], SIGMA_S, MAX_GAP_S)
        hashes = {filename: digest(episode / filename) for filename in SOURCE_FILES}
        out = output_root / episode.name
        out.mkdir()
        variants = []
        for stage, xyz, rot, opened in (
            ('raw', position, hand['rotation'], opening),
            ('smoothed', smooth_position, smooth_rotation, smooth_opening),
        ):
            summary = save_variant(episode, out, 'wilor', stage, shared, hand, host_ns,
                                   xyz, position_valid, opened, rot, action_valid,
                                   OPENING_REFS, hashes, args)
            stem = out / f'wilor_{stage}'
            selected_metadata(stem)
            summary['file_sha256'] = digest(stem.with_suffix('.npz'))
            variants.append(summary)
            if reference_root is not None:
                checks.append(dict(episode=episode.name, **verify_reference(
                    stem.with_suffix('.npz'), Path(reference_root) / episode.name / f'wilor_{stage}.npz')))
        report = dict(episode=episode.name, frames=len(time), valid_actions=int(action_valid.sum()),
                      common_valid_frames=int(action_valid.sum()),
                      common_excluded_frame_indices=shared['frame_index'][~action_valid], variants=variants)
        write_json(out / 'summary.json', report)
        summaries.append(report)
        print(f'{episode.name}: {len(time)} frames x 2 variants; action valid {int(action_valid.sum())}', flush=True)
    result = dict(method='four-anchor Sapiens2/depth fusion + WiLoR',
                  variants=['wilor_raw', 'wilor_smoothed'], episodes=summaries,
                  unique_source_frames=sum(ep['frames'] for ep in summaries),
                  total_variant_rows=2*sum(ep['frames'] for ep in summaries),
                  valid_source_frames=sum(ep['valid_actions'] for ep in summaries),
                  opening_reference_ratio=OPENING_REFS, opening_reference_refitted=False,
                  sigma_s=SIGMA_S, support_s=3*SIGMA_S, max_gap_s=MAX_GAP_S,
                  position_policy='Use saved original four-anchor fused positions; retain trusted-tip branch',
                  comparison_mask_policy='Single-method alias of action_valid',
                  upstream_depth_fusion_recomputed=False, actual_robot_commands_sent=False)
    write_json(output_root / 'summary.json', result)
    if reference_root is not None:
        write_json(output_root / 'reproduction_qa.json', dict(
            status='passed', reference_root=str(Path(reference_root).resolve()),
            compared_variants=len(checks), unique_frames=result['unique_source_frames'],
            checks=checks, no_original_inputs_or_trajectories_modified=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_reproduced')
    parser.add_argument('--reference-root', type=Path,
                        help='Optional existing selected trajectories for exact numeric reproduction verification')
    args = parser.parse_args()
    reproduce(args.data_root, args.output_root, args.reference_root)


if __name__ == '__main__':
    main()
