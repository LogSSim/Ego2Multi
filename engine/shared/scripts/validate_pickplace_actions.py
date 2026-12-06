#!/usr/bin/env python3
"""Read-only validation of saved marker-frame pick/place optimization exports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from best_post_process.filtering import first_grasp_cycle, segments
from validate_marker_actions import load_npz, validate_actions, validate_csv


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distance_metrics(points, target, tolerance):
    distance = np.linalg.norm(points - target, axis=1)
    increases = np.diff(distance)
    return dict(start_distance_m=float(distance[0]), end_distance_m=float(distance[-1]),
                increasing_pairs=int((increases > tolerance).sum()),
                max_increase_m=float(max(0., increases.max())) if len(increases) else 0.)


def compare_metrics(recorded, actual):
    for name, value in actual.items():
        if isinstance(value, int):
            require(recorded[name] == value, f'Reported {name} differs from saved positions')
        else:
            np.testing.assert_allclose(recorded[name], value, rtol=0, atol=1e-10)


def validate_export(directory, source_actions, raw_actions, targets_path, geometry_path):
    directory = Path(directory)
    source_actions, raw_actions = Path(source_actions), Path(raw_actions)
    targets_path, geometry_path = Path(targets_path), Path(geometry_path)
    output_path = directory / 'actions_marker_optimized.npz'
    source, raw, output = (load_npz(path) for path in (source_actions, raw_actions, output_path))
    summaries = {name: validate_actions(data) for name, data in
                 [('raw', raw), ('source', source), ('optimized', output)]}
    validate_csv(directory / 'actions_marker_optimized.csv', output)
    details = load_npz(directory / 'optimization_details.npz')
    report = json.loads((directory / 'optimization_report.json').read_text())
    targets = json.loads(targets_path.read_text())
    metadata = json.loads(str(output['metadata_json']))
    source_metadata = json.loads(str(source['metadata_json']))
    saved_hashes = report['source_files_sha256']
    for name, path in [('source_actions', source_actions), ('raw_actions', raw_actions), ('target_file', targets_path)]:
        require(saved_hashes.get(report[name]) == digest(path), f'{name} hash differs from the processed input')
    geometry_sha = digest(geometry_path)
    require(targets['source_geometry_sha256'] == geometry_sha, 'Target geometry hash differs')
    require(geometry_sha in saved_hashes.values(), 'Geometry hash absent from optimization provenance')
    require(geometry_sha in source_metadata['source_files_sha256'].values(), 'Source actions use another geometry')
    require(targets['coordinate_frame'] == report['coordinate_frame'] == 'desk_marker', 'Incompatible target frame')
    with np.load(geometry_path, allow_pickle=False) as geometry:
        marker_id = int(geometry['reference_marker_id'])
    require(marker_id == targets['reference_marker_id'] == source_metadata['geometry_metadata']['marker_id'],
            'Reference marker identities differ')
    for key in ('frame_index', 'time_s', 'head_image_timestamp_ns', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(raw[key], source[key])
        np.testing.assert_array_equal(source[key], output[key])
    for key in ('rotation_matrix', 'rotation_6d', 'quaternion_xyzw', 'rpy_xyz_rad',
                'pose_valid', 'grasp_valid', 'action_valid'):
        np.testing.assert_array_equal(source[key], output[key])
    for key in ('frame_index', 'time_s', 'pose_valid', 'grasp_state', 'grasp_valid', 'T_marker_grasp'):
        np.testing.assert_array_equal(output[key], details[key])
    np.testing.assert_array_equal(source['T_marker_grasp'][:, :3, :3], output['T_marker_grasp'][:, :3, :3])
    np.testing.assert_array_equal(source['T_marker_grasp'][:, 3], output['T_marker_grasp'][:, 3])
    config = report['config']
    bound, gap, tolerance = (float(config[name]) for name in
                             ('max_change_m', 'max_frame_gap_s', 'monotonic_tolerance_m'))
    require(np.isfinite([bound, gap, tolerance]).all() and bound >= 0 and gap > 0 and tolerance >= 0,
            'Invalid saved constraint configuration')
    selected, phase, selection = first_grasp_cycle(source['time_s'], source['frame_index'],
        source['grasp_state'], source['grasp_valid'], gap)
    require(selection['status'] == 'selected_first_cycle', 'Source does not contain the saved complete grasp cycle')
    require(report['phase_selection'] == selection, 'Reported phase boundaries differ')
    np.testing.assert_array_equal(details['processing_mask'], selected)
    np.testing.assert_array_equal(details['phase'], phase)
    frozen = ~selected | ~source['pose_valid'] | ~source['grasp_valid']
    np.testing.assert_array_equal(output['T_marker_grasp'][frozen], source['T_marker_grasp'][frozen])
    changes = np.linalg.norm(output['position_marker_m'] - source['position_marker_m'], axis=1)
    np.testing.assert_allclose(details['position_change_m'], changes, rtol=0, atol=1e-12, equal_nan=True)
    changed = changes > 1e-10
    np.testing.assert_array_equal(details['position_changed'], changed)
    require(report['changed_frames'] == int(changed.sum()), 'Reported changed-frame count differs')
    maximum = float(np.nanmax(changes))
    require(maximum <= bound + 1e-8, 'Position change exceeds the configured bound')
    np.testing.assert_allclose(report['max_position_change_mm'], maximum * 1000, rtol=0, atol=1e-8)
    require(report['exactly_preserved_tail_frames'] == int((~selected).sum()), 'Reported tail count differs')
    expected_blocks, target_track = [], np.full((len(selected), 3), np.nan)
    for kind, name in [('pick', 'approach'), ('place', 'closed_transport')]:
        target = np.asarray(targets[kind]['position_marker_m'], float)
        require(target.shape == (3,) and np.isfinite(target).all(), 'Target must be one finite metric XYZ')
        target_track[selected & (phase == name)] = target
        for block in segments(selected & (phase == name) & source['pose_valid'] & source['grasp_valid'],
                              source['time_s'], source['frame_index'], source['grasp_state'], gap):
            expected_blocks.append((name, target, block))
    np.testing.assert_array_equal(details['target_position_marker_m'], target_track)
    require(len(report['blocks']) == len(expected_blocks), 'Reported continuous blocks differ')
    rejected = 0
    for recorded, (name, target, block) in zip(report['blocks'], expected_blocks):
        require(recorded['phase'] == name, 'Reported block phase differs')
        np.testing.assert_array_equal(recorded['source_array_indices'], block)
        require(recorded['frames'] == len(block), 'Reported block frame count differs')
        require(recorded['start_frame_index'] == int(source['frame_index'][block[0]])
                and recorded['end_frame_index'] == int(source['frame_index'][block[-1]]), 'Block frame IDs differ')
        np.testing.assert_array_equal(recorded['target_marker_m'], target)
        np.testing.assert_array_equal(output['T_marker_grasp'][block[[0, -1]]], source['T_marker_grasp'][block[[0, -1]]])
        before, after = source['position_marker_m'][block], output['position_marker_m'][block]
        compare_metrics(recorded['before'], distance_metrics(before, target, tolerance))
        actual_after = distance_metrics(after, target, tolerance)
        compare_metrics(recorded['after'], actual_after)
        if recorded['accepted']:
            require(actual_after['increasing_pairs'] == 0, 'Accepted block moves away from its target')
            original_radius = np.linalg.norm(before - target, axis=1)
            final_radius = np.linalg.norm(after - target, axis=1)
            radial = target + np.divide(before - target, original_radius[:, None],
                out=np.zeros_like(before), where=original_radius[:, None] > 1e-12) * final_radius[:, None]
            np.testing.assert_allclose(after, radial, rtol=0, atol=1e-9)
        else:
            rejected += 1
            np.testing.assert_array_equal(before, after)
    require(report['rejected_blocks'] == rejected, 'Rejected-block count differs')
    expected_status = 'passed' if not rejected else 'partial_with_infeasible_or_rejected_blocks'
    require(report['status'] == expected_status, 'Report status does not match saved block results')
    provenance = metadata['pickplace_optimization']
    require(provenance['config'] == config, 'Saved action configuration differs from report')
    require(provenance['source_actions_sha256'] == digest(source_actions)
            and provenance['target_file_sha256'] == digest(targets_path), 'Saved action provenance differs')
    for kind in ('pick', 'place'):
        np.testing.assert_array_equal(provenance['targets'][kind], targets[kind]['position_marker_m'])
    historical_code_changes = [name for name, sha in saved_hashes.items()
                               if Path(name).suffix == '.py' and (not Path(name).is_file() or digest(name) != sha)]
    return dict(status='passed', optimization_status=report['status'], variants=summaries,
                changed_frames=int(changed.sum()), max_position_change_mm=maximum * 1000,
                preserved_tail_frames=int((~selected).sum()), rejected_blocks=rejected,
                orientation_gripper_and_events_preserved=True, source_data_hashes_match=True,
                historical_code_paths_changed=historical_code_changes, robot_commands_sent=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optimized_directory', type=Path)
    parser.add_argument('--source-actions', type=Path, required=True)
    parser.add_argument('--raw-actions', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if args.receipt is not None and args.receipt.exists():
        raise FileExistsError('Use a new verification receipt path')
    result = validate_export(args.optimized_directory, args.source_actions, args.raw_actions, args.targets, args.geometry)
    encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.receipt is not None:
        with args.receipt.open('x') as stream:
            stream.write(encoded)
    print(encoded, end='')


if __name__ == '__main__':
    main()
