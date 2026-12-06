#!/usr/bin/env python3
"""Export a separate goal-guided pick/place comparison from marker action files."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pickplace_trajectory_optimization import PickPlaceConfig, acceleration_matrix, optimize_pick_place
from validate_marker_actions import load_npz, validate_actions, validate_csv


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def phase_metrics(position, times, target, selected, *, pose_valid=None, frame_index=None, max_gap_s=.12):
    position, times, target = np.asarray(position, float), np.asarray(times, float), np.asarray(target, float)
    selected = np.asarray(selected, bool)
    count = len(times)
    valid = np.ones(count, bool) if pose_valid is None else np.asarray(pose_valid, bool)
    frames = np.arange(count) if frame_index is None else np.asarray(frame_index)
    if (position.shape != (count, 3) or times.shape != (count,) or selected.shape != (count,)
            or valid.shape != (count,) or frames.shape != (count,) or target.shape != (3,)
            or not np.isfinite(target).all() or not np.isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError('Require aligned phase metrics and a finite target and positive time gap')
    good = selected & valid & np.isfinite(position).all(axis=1) & np.isfinite(times) & np.isfinite(frames)
    indices = np.flatnonzero(good)
    intervals = np.diff(times[indices])
    breaks = ((np.diff(indices) != 1) | (np.diff(frames[indices]) != 1)
              | (intervals <= 0) | (intervals > max_gap_s))
    blocks = np.split(indices, np.flatnonzero(breaks) + 1) if len(indices) else []
    changes, steps, accelerations = [], [], []
    for block in blocks:
        points = position[block]
        if len(block) > 1:
            changes.extend(np.diff(np.linalg.norm(points - target, axis=1)))
            steps.extend(np.linalg.norm(np.diff(points, axis=0), axis=1))
        if len(block) > 2:
            accelerations.append(acceleration_matrix(times[block]) @ points)
    changes = np.asarray(changes)
    distance = np.linalg.norm(position[indices] - target, axis=1)
    acceleration = np.concatenate(accelerations) if accelerations else None
    return dict(valid_frames=int(len(indices)), excluded_selected_frames=int(selected.sum() - len(indices)),
                continuous_blocks=len(blocks), compared_pairs=int(len(changes)),
                acceleration_samples=0 if acceleration is None else int(len(acceleration)),
                increasing_pairs=int((changes > 1e-7).sum()),
                max_distance_increase_mm=float(max(0., changes.max()) * 1000) if len(changes) else 0.,
                start_distance_mm=float(distance[0] * 1000) if len(distance) else None,
                end_distance_mm=float(distance[-1] * 1000) if len(distance) else None,
                acceleration_rms_m_s2=float(np.sqrt(np.mean(acceleration**2))) if acceleration is not None else None,
                max_step_mm=float(max(steps) * 1000) if steps else None)


def write_csv(path, data):
    columns = ['frame_index', 'head_image_timestamp_ns', 'time_s', 'pose_valid', 'grasp_valid',
               'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad', 'grasp_state']
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index in range(len(data['frame_index'])):
            writer.writerow([int(data['frame_index'][index]), int(data['head_image_timestamp_ns'][index]),
                             float(data['time_s'][index]), bool(data['pose_valid'][index]), bool(data['grasp_valid'][index]),
                             *data['position_marker_m'][index], *data['quaternion_xyzw'][index],
                             *data['rpy_xyz_rad'][index], int(data['grasp_state'][index])])


def make_plot(path, raw, previous, optimized, targets, result, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for column, (kind, phase) in enumerate([('pick', 'approach'), ('place', 'closed_transport')]):
        selected = result['phase'] == phase
        target = np.asarray(targets[kind]['position_marker_m'])
        for label, data, color in [('Raw', raw, '#ed962f'), ('Previous smooth', previous, '#21b487'),
                                   ('Goal optimized', optimized, '#9755dd')]:
            position = data['position_marker_m']
            axes[0, column].plot(data['time_s'][selected], np.linalg.norm(position[selected] - target, axis=1) * 1000,
                                 label=label, color=color)
        axes[0, column].set(title=f'{kind}: distance to fixed segmented reference', xlabel='Time (s)', ylabel='Distance (mm)')
        axes[0, column].legend()
        for axis, label in enumerate(['X', 'Y', 'Z']):
            axes[1, column].plot(optimized['time_s'][selected],
                (optimized['position_marker_m'][selected, axis] - previous['position_marker_m'][selected, axis]) * 1000, label=label)
        axes[1, column].set(title='Position change relative to previous smooth', xlabel='Time (s)', ylabel='Change (mm)')
        axes[1, column].legend()
    figure.suptitle('Pick / place | fixed endpoints; orientation and reopening tail unchanged')
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run(args):
    if args.output.exists():
        raise FileExistsError('Use a new optimization output directory')
    raw, source = load_npz(args.raw_actions), load_npz(args.source_actions)
    validate_actions(raw)
    validate_actions(source)
    for key in ('frame_index', 'time_s', 'head_image_timestamp_ns', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(raw[key], source[key])
    targets = json.loads(args.targets.read_text())
    metadata = json.loads(str(source['metadata_json']))
    if (targets['coordinate_frame'] != 'desk_marker'
            or targets['reference_marker_id'] != metadata['geometry_metadata']['marker_id']
            or targets['source_geometry_sha256'] != metadata['source_files_sha256'].get(str(args.geometry.resolve()))):
        raise ValueError('Targets and actions must share the exact source marker geometry')
    if digest(args.geometry) != targets['source_geometry_sha256']:
        raise ValueError('Geometry changed after target estimation')
    config = PickPlaceConfig(max_change_m=args.max_change_m, smoothing_strength=args.smoothing_strength,
                             max_frame_gap_s=args.max_frame_gap_s, position_scale_m=args.position_scale_m,
                             acceleration_scale_m_s2=args.acceleration_scale_m_s2)
    result, report = optimize_pick_place(source['time_s'], source['frame_index'], source['T_marker_grasp'],
        source['pose_valid'], source['grasp_state'], source['grasp_valid'],
        targets['pick']['position_marker_m'], targets['place']['position_marker_m'], config)
    output = dict(source)
    output['T_marker_grasp'] = result['T_marker_grasp']
    output['position_marker_m'] = output['T_marker_grasp'][:, :3, 3]
    output['action'] = np.c_[output['position_marker_m'], output['rotation_6d'], output['grasp_state']]
    report['comparisons'] = {}
    for kind, phase in [('pick', 'approach'), ('place', 'closed_transport')]:
        mask = result['phase'] == phase
        target = np.asarray(targets[kind]['position_marker_m'])
        report['comparisons'][kind] = {label: phase_metrics(data['position_marker_m'], data['time_s'], target, mask,
            pose_valid=data['pose_valid'] & data['grasp_valid'], frame_index=data['frame_index'],
            max_gap_s=config.max_frame_gap_s)
            for label, data in [('raw', raw), ('previous', source), ('optimized', output)]}
    changes = np.linalg.norm(output['position_marker_m'] - source['position_marker_m'], axis=1)
    report.update(version='pickplace_v1', coordinate_frame='desk_marker',
        max_position_change_mm=float(np.nanmax(changes) * 1000),
        source_files_sha256={str(path.resolve()): digest(path) for path in
                             [args.raw_actions, args.source_actions, args.targets, args.geometry, Path(__file__),
                              Path(__file__).with_name('pickplace_trajectory_optimization.py')]},
        source_actions=str(args.source_actions.resolve()), raw_actions=str(args.raw_actions.resolve()),
        target_file=str(args.targets.resolve()),
        target_definitions={kind: targets[kind].get('position_definition', 'user-supplied fixed metric reference')
                            for kind in ('pick', 'place')},
        limitations=['Experimental task prior; monotonic distance is not valid for all pick/place motions.',
                     'Only radial distances are optimized; angular path directions and orientations remain from previous smoothing.',
                     'Target definitions come from the target file; they are not verified object centers or contact poses.',
                     'Terminal distance is not forced to zero; endpoints remain the source hand grasp poses.',
                     'Acceleration RMS can decrease while local acceleration or event-boundary acceleration increases.',
                     'Endpoint errors, calibration errors and wrong semantic detections are not corrected by this optimizer.'],
        robot_commands_sent=False)
    metadata.update(stage='pickplace_optimized', pickplace_optimization=dict(config=asdict(config),
        method='fixed-direction radial convex optimization with fidelity and physical-time acceleration terms',
        targets={kind: targets[kind]['position_marker_m'] for kind in ('pick', 'place')},
        source_actions_sha256=digest(args.source_actions), target_file_sha256=digest(args.targets),
        orientation_unchanged=True, reopening_tail_exactly_preserved=True))
    output['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    validate_actions(output)
    np.testing.assert_array_equal(output['T_marker_grasp'][~result['processing_mask']], source['T_marker_grasp'][~result['processing_mask']])
    for key in ('rotation_matrix', 'rotation_6d', 'quaternion_xyzw', 'rpy_xyz_rad', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(output[key], source[key])
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / 'actions_marker_optimized.npz', **output)
    write_csv(args.output / 'actions_marker_optimized.csv', output)
    validate_csv(args.output / 'actions_marker_optimized.csv', output)
    np.savez_compressed(args.output / 'optimization_details.npz', **result, position_change_m=changes)
    (args.output / 'optimization_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    if not args.skip_plots:
        make_plot(args.output / 'comparison.png', raw, source, output, targets, result, report)
    print(json.dumps({key: report[key] for key in ('status', 'changed_frames', 'max_position_change_mm',
                                                  'exactly_preserved_tail_frames', 'comparisons')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-actions', type=Path, required=True)
    parser.add_argument('--raw-actions', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-change-m', type=float, default=.015)
    parser.add_argument('--smoothing-strength', type=float, default=.3)
    parser.add_argument('--max-frame-gap-s', type=float, default=.12)
    parser.add_argument('--position-scale-m', type=float, default=.01)
    parser.add_argument('--acceleration-scale-m-s2', type=float, default=4.)
    parser.add_argument('--skip-plots', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
