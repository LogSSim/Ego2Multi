"""Process original nn_v5 camera grasp trajectories without changing training labels."""
import argparse
import csv
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from best_post_process.filtering import FilterConfig, first_grasp_cycle, repair_trajectory, rotation_distance, rotation_validity
from best_post_process.objects import ObjectConfig, estimate_object, validate_object_track


ROOT = Path(__file__).resolve().parents[1]


class PhaseSelectionError(ValueError):
    pass


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def configuration(path):
    data = {} if path is None else json.loads(path.read_text())
    if set(data) - {'filter', 'object'}:
        raise ValueError('Configuration accepts only filter and object sections')
    result = []
    for name, factory in [('filter', FilterConfig), ('object', ObjectConfig)]:
        values = data.get(name, {})
        if set(values) - {field.name for field in fields(factory)}:
            raise ValueError(f'Unknown {name} configuration field')
        config = factory(**values)
        config.validate()
        result.append(config)
    return result


def project(point, camera_matrix):
    if not np.isfinite(point).all() or point[2] <= 0:
        return None
    pixel = camera_matrix @ point
    return tuple(np.rint(pixel[:2] / pixel[2]).astype(int))


def save_preview(path, rgb, mask, camera_matrix, original, corrected, observed):
    image = rgb.copy()
    active = mask > 0
    image[active] = (0.6 * image[active] + 0.4 * np.array([255, 240, 0])).astype(np.uint8)
    for point, color, label in [(original, (255, 60, 70), 'raw'),
                                 (corrected, (40, 255, 160), 'filtered'),
                                 (observed, (40, 180, 255), 'object surface')]:
        pixel = project(point, camera_matrix)
        if pixel is not None and 0 <= pixel[0] < image.shape[1] and 0 <= pixel[1] < image.shape[0]:
            cv2.circle(image, pixel, 6, color, 2, cv2.LINE_AA)
            cv2.putText(image, label, (pixel[0] + 8, pixel[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Cannot write {path}')


def save_plot(path, time_s, source, output, objects, object_valid):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for axis_index, axis in enumerate(axes[:3]):
        axis.plot(time_s, source[:, axis_index], color='#e45b65', alpha=.65, label='Original nn_v5')
        axis.plot(time_s, output['position_camera_m'][:, axis_index], color='#139977', label='Filtered')
        axis.plot(time_s, np.where(object_valid, objects[:, axis_index], np.nan),
                  color='#3978d5', linestyle='--', label='Visible object surface')
        changed = output['position_repaired']
        axis.scatter(time_s[changed], source[changed, axis_index], color='#952eaa', marker='x', label='Repaired')
        axis.set_ylabel('XYZ'[axis_index] + ' (m)')
        axis.grid(alpha=.2)
    distance = np.linalg.norm(source - objects, axis=1)
    axes[3].plot(time_s, np.where(object_valid, distance, np.nan), label='Raw distance to surface reference')
    axes[3].scatter(time_s[output['review_required']], np.zeros(output['review_required'].sum()),
                    marker='x', color='red', label='Review required')
    axes[3].set_ylabel('Distance (m)')
    axes[3].set_xlabel('Original ZED time (s)')
    excluded = ~output['processing_mask']
    if excluded.any():
        for axis in axes:
            axis.fill_between(time_s, 0, 1, where=excluded, transform=axis.get_xaxis_transform(),
                              color='gray', alpha=.15, label='Preserved phase')
    axes[0].legend(loc='best', ncol=2)
    axes[3].legend(loc='best')
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def process_episode(batch, name, output_root, filter_config, object_config, mask_root=None):
    raw_episode = batch / 'grasp' / name
    source_path = batch / 'nn_v5/episodes' / name / 'grasp_center_camera_nn_v5_raw.npz'
    metadata_path = raw_episode / 'metadata.json'
    frames_path = raw_episode / 'frames.jsonl'
    source = load_npz(source_path)
    source_metadata = json.loads(str(source['metadata_json']))
    if (source_metadata.get('coordinate_frame') != 'zed_left_rectified_optical'
            or source_metadata.get('controlled_frame') != 'grasp_center_not_flange'
            or source_metadata.get('stage') != 'raw'):
        raise ValueError('Input must be the raw nn_v5 LEFT CAMERA grasp-center trajectory')
    capture = json.loads(metadata_path.read_text())
    records = [json.loads(line) for line in frames_path.read_text().splitlines() if line.strip()]
    if capture.get('status') != 'completed' or capture.get('saved_pairs') != len(records):
        raise ValueError('Incomplete source recording')
    camera = capture['cameras']['zed']['left']
    if not camera.get('rectified') or capture.get('color_order') != 'RGB':
        raise ValueError('Only rectified RGB and aligned optical-Z depth are supported')
    camera_matrix = np.asarray(camera['K'], float)
    np.testing.assert_allclose(source['camera_matrix'], camera_matrix, atol=1e-6, rtol=0)
    frame_index = np.asarray([row['index'] for row in records], np.int64)
    timestamps = np.asarray([row['zed']['image_timestamp_ns'] for row in records], np.int64)
    np.testing.assert_array_equal(source['frame_index'], frame_index)
    np.testing.assert_array_equal(source['zed_image_timestamp_ns'], timestamps)
    if not len(records) or (np.diff(timestamps) <= 0).any():
        raise ValueError('Empty or non-monotonic source timeline')
    time_s = (timestamps - timestamps[0]).astype(float) * 1e-9
    processing_mask, phases, phase_report = first_grasp_cycle(
        time_s, frame_index, source['grasp_state'], source['grasp_valid'], filter_config.max_frame_gap_s)
    if phase_report['status'] != 'selected_first_cycle':
        raise PhaseSelectionError(phase_report['status'])
    destination = output_root / name
    destination.mkdir(parents=True, exist_ok=False)
    input_hashes = {str(path.resolve()): sha256(path) for path in [source_path, metadata_path, frames_path]}
    detections = []
    for row_index, record in enumerate(records):
        if not processing_mask[row_index]:
            detections.append(dict(position_camera_m=np.full(3, np.nan), valid=False, radius_m=np.nan,
                principal_axes=np.full((3, 3), np.nan), eigenvalues=np.full(3, np.nan),
                status='outside_selected_phase', depth_fraction=0., depth_mad_m=np.nan))
            continue
        frame_path = (raw_episode / record['file']).resolve()
        if not frame_path.is_relative_to((raw_episode / 'frames').resolve()):
            raise ValueError('Frame path is outside the source frames directory')
        with np.load(frame_path, allow_pickle=False) as frame:
            rgb, depth = frame['zed_left_rgb'], frame['zed_depth_m']
        if rgb.shape[:2] != tuple(reversed(camera['image_size'])):
            raise ValueError('Image dimensions differ from calibrated grid')
        supplied_mask = None
        if mask_root is not None:
            mask_path = mask_root / name / f'{record["index"]:06d}.png'
            supplied_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if supplied_mask is None:
                raise ValueError(f'Missing object instance mask: {mask_path}')
            input_hashes[str(mask_path.resolve())] = sha256(mask_path)
        detection, _ = estimate_object(rgb, depth, camera_matrix, object_config, supplied_mask)
        detections.append(detection)
        input_hashes[str(frame_path)] = sha256(frame_path)
        if row_index % 25 == 0:
            print(f'{name}: object position {row_index + 1}/{len(records)}', flush=True)
    positions = np.asarray([row['position_camera_m'] for row in detections])
    measured_valid = np.asarray([row['valid'] for row in detections])
    accepted = validate_object_track(time_s, frame_index, positions, measured_valid,
                                     filter_config.object_speed_m_s, filter_config.max_frame_gap_s)
    radii = np.asarray([row['radius_m'] for row in detections])
    states = source['grasp_state'].copy()
    filtering_states = np.where(source['grasp_valid'], states, -1)
    original = source['grasp_center_position_m']
    original_rotation = source['grasp_center_rotation_matrix']
    filtered = repair_trajectory(time_s, frame_index, original, original_rotation,
                                 source['pose_valid'], filtering_states,
                                 positions, accepted, radii, filter_config, processing_mask)
    preserved = ~processing_mask
    for name_key in ('position_valid', 'orientation_valid', 'pose_valid'):
        if name_key in source:
            filtered[name_key][preserved] = source[name_key][preserved]
    if 'T_reference_grasp_center' in source:
        filtered['T_camera_grasp'][preserved] = source['T_reference_grasp_center'][preserved]
    np.testing.assert_array_equal(filtered['position_camera_m'][preserved], original[preserved])
    np.testing.assert_array_equal(filtered['rotation_matrix'][preserved], original_rotation[preserved])
    object_data = dict(frame_index=frame_index, zed_image_timestamp_ns=timestamps,
        position_camera_m=positions, measurement_valid=measured_valid, constraint_valid=accepted,
        radius_m=radii, orientation_valid=np.zeros(len(records), bool),
        principal_axes=np.asarray([row['principal_axes'] for row in detections]),
        eigenvalues=np.asarray([row['eigenvalues'] for row in detections]),
        status=np.asarray([row['status'] for row in detections]),
        depth_fraction=np.asarray([row['depth_fraction'] for row in detections]),
        depth_mad_m=np.asarray([row['depth_mad_m'] for row in detections]))
    metadata = dict(schema_version=1, episode=name, coordinate_frame='zed_left_rectified_optical',
        controlled_frame='grasp_center_not_flange', position_units='metres',
        method='short bounded excursion interpolation plus bounded Gaussian/SO3 smoothing',
        position_reason_bits={'1': 'invalid_input', '2': 'temporal_excursion', '4': 'object_supported_excursion'},
        rotation_reason_bits={'1': 'invalid_input', '2': 'angular_excursion'},
        object_reference='median of visible segmented depth surface; not physical object center or calibrated pose',
        object_orientation='PCA axes are diagnostic only; orientation_valid is always false for this estimator',
        missing_object_policy='disable object constraint; retain independent temporal repair',
        repair_anchor_semantics='original frame_index; -1 means no repair',
        offline_future_frames_used=True, gripper_labels_unchanged=True,
        phase_selection=phase_report, excluded_phase_policy='copy source exactly; do not use as smoothing/repair context',
        filter_config=asdict(filter_config), object_config=asdict(object_config),
        source_metadata=source_metadata, input_sha256=input_hashes,
        code_sha256={path.name: sha256(path) for path in Path(__file__).parent.glob('*.py')},
        created_utc=datetime.now(timezone.utc).isoformat(), robot_commands_sent=False)
    output = dict(filtered, frame_index=frame_index, zed_image_timestamp_ns=timestamps, time_s=time_s,
        phase=phases,
        original_position_camera_m=original, original_rotation_matrix=original_rotation,
        object_positions_camera_m=positions, object_valid=accepted,
        original_pose_valid=source['pose_valid'], grasp_state=states, grasp_valid=source['grasp_valid'],
        camera_matrix=camera_matrix, metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))
    np.savez_compressed(destination / 'trajectory.npz', **output)
    np.savez_compressed(destination / 'object_positions.npz', **object_data)
    columns = ['frame_index', 'zed_image_timestamp_ns', 'time_s', 'grasp_state', 'pose_valid',
               'position_repaired', 'rotation_repaired', 'position_reason', 'rotation_reason',
               'review_required', 'phase', 'processing_mask', 'object_valid', 'raw_x_m', 'raw_y_m', 'raw_z_m',
               'x_m', 'y_m', 'z_m', 'object_x_m', 'object_y_m', 'object_z_m']
    with (destination / 'trajectory.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row_index in range(len(records)):
            row = {key: output[key][row_index].item() for key in columns[:10] + ['review_required']}
            row['object_valid'] = bool(accepted[row_index])
            row['phase'] = str(phases[row_index])
            row['processing_mask'] = bool(processing_mask[row_index])
            row.update(zip(['raw_x_m', 'raw_y_m', 'raw_z_m'], original[row_index]))
            row.update(zip(['x_m', 'y_m', 'z_m'], filtered['position_camera_m'][row_index]))
            row.update(zip(['object_x_m', 'object_y_m', 'object_z_m'], positions[row_index]))
            writer.writerow(row)
    delta = np.linalg.norm(filtered['position_camera_m'] - original, axis=1)
    finite_delta = delta[np.isfinite(delta)]
    paired_rotation = source['pose_valid'] & filtered['pose_valid'] & rotation_validity(original_rotation)
    angle = (rotation_distance(original_rotation[paired_rotation], filtered['rotation_matrix'][paired_rotation])
             if paired_rotation.any() else np.empty(0))
    summary = dict(episode=name, frames=len(records), object_measured_frames=int(measured_valid.sum()),
        object_constraint_frames=int(accepted.sum()), object_missing_frames=int((~accepted & processing_mask).sum()),
        phase_selection=phase_report, excluded_trajectory_exactly_preserved=True,
        object_status_counts={status: sum(row['status'] == status for row in detections)
                              for status in sorted({row['status'] for row in detections})},
        position_repaired_frames=frame_index[filtered['position_repaired']].tolist(),
        rotation_repaired_frames=frame_index[filtered['rotation_repaired']].tolist(),
        object_assisted_repair_frames=frame_index[(filtered['position_reason'] & 4) != 0].tolist(),
        review_frames=frame_index[filtered['review_required']].tolist(),
        unresolved_pose_frames=frame_index[~filtered['pose_valid']].tolist(),
        max_position_change_mm=float(finite_delta.max() * 1000) if len(finite_delta) else None,
        max_orientation_change_deg=float(angle.max()) if len(angle) else None,
        status='completed_requires_visual_review', metadata=metadata)
    save_plot(destination / 'comparison.png', time_s, original, filtered, positions, accepted)
    preview_indices = set(np.linspace(0, len(records) - 1, min(6, len(records)), dtype=int).tolist())
    preview_indices.update(np.flatnonzero(filtered['position_repaired']).tolist())
    preview_indices.update(np.flatnonzero(filtered['review_required'])[:6].tolist())
    preview = destination / 'previews'
    preview.mkdir()
    for row_index in sorted(preview_indices):
        with np.load(raw_episode / records[row_index]['file'], allow_pickle=False) as frame:
            rgb, depth = frame['zed_left_rgb'], frame['zed_depth_m']
        mask = None if mask_root is None or not processing_mask[row_index] else cv2.imread(
            str(mask_root / name / f'{frame_index[row_index]:06d}.png'), cv2.IMREAD_GRAYSCALE)
        if processing_mask[row_index]:
            _, mask = estimate_object(rgb, depth, camera_matrix, object_config, mask)
        else:
            mask = np.zeros(rgb.shape[:2], np.uint8)
        save_preview(preview / f'{frame_index[row_index]:06d}.jpg', rgb, mask, camera_matrix,
                     original[row_index], filtered['position_camera_m'][row_index],
                     positions[row_index] if accepted[row_index] else np.full(3, np.nan))
    reloaded = load_npz(destination / 'trajectory.npz')
    np.testing.assert_array_equal(reloaded['grasp_state'], source['grasp_state'])
    np.testing.assert_array_equal(reloaded['zed_image_timestamp_ns'], timestamps)
    write_json(destination / 'report.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'metadata'}), flush=True)
    return {key: value for key, value in summary.items() if key != 'metadata'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=ROOT / 'our_data/policy_data')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--episode', action='append', help='Episode basename; repeat to process several')
    selection.add_argument('--all-episodes', action='store_true')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--mask-root', type=Path, help='Optional single-object native masks: <root>/<episode>/<frame_index:06d>.png')
    args = parser.parse_args()
    filter_config, object_config = configuration(args.config)
    batch, output_root = args.batch.resolve(), args.output.resolve()
    protected = [batch / 'grasp', batch / 'nn_v5', batch / 'work_v6', batch / 'replay_upload', batch / 'act_training']
    if any(output_root == path or output_root.is_relative_to(path) for path in protected):
        parser.error('Output must be separate from original recordings, trajectories and training data')
    names = args.episode or sorted(path.name for path in (batch / 'grasp').glob('episode_*') if path.is_dir())
    if not names or len(set(names)) != len(names):
        parser.error('Need one or more distinct episodes')
    if any(Path(name).name != name or not name.startswith('episode_') for name in names):
        parser.error('Episode must be a basename beginning with episode_')
    if any((output_root / name).exists() for name in names):
        parser.error('Existing episode output detected; choose a new --output directory')
    output_root.mkdir(parents=True, exist_ok=True)
    skipped_path = output_root / 'selection_skips.json'
    skipped = json.loads(skipped_path.read_text()) if skipped_path.exists() else {}
    for name in names:
        try:
            process_episode(batch, name, output_root, filter_config, object_config, args.mask_root)
            skipped.pop(name, None)
        except PhaseSelectionError as error:
            skipped[name] = dict(status='skipped_no_phase_inference', reason=str(error))
            print(json.dumps(dict(episode=name, **skipped[name])), flush=True)
        write_json(skipped_path, skipped)
    reports = []
    for report_path in sorted(output_root.glob('episode_*/report.json')):
        report = json.loads(report_path.read_text())
        reports.append({key: value for key, value in report.items() if key != 'metadata'})
    write_json(output_root / 'run_summary.json', dict(episodes=reports,
        skipped_episodes=skipped, frames=sum(report['frames'] for report in reports), output=str(output_root)))
    if not reports:
        parser.exit(1, 'No episodes processed; inspect selection_skips.json\n')


if __name__ == '__main__':
    main()
