"""Transform moving-head nn_v5 grasp poses to a desk marker before filtering."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from best_post_process.filtering import first_grasp_cycle, repair_trajectory, rotation_distance, rotation_validity
from best_post_process.objects import estimate_object, validate_object_track
from best_post_process.run import configuration, save_plot


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def transform_trajectory(source, geometry):
    np.testing.assert_array_equal(source['frame_index'], geometry['frame_index'])
    head_poses = source['T_reference_grasp_center']
    marker_poses = np.full_like(head_poses, np.nan, dtype=float)
    valid = np.asarray(source['pose_valid'], bool) & np.asarray(geometry['head_marker_valid'], bool)
    valid &= np.isfinite(head_poses).all(axis=(1, 2))
    valid &= np.isfinite(geometry['T_head_marker']).all(axis=(1, 2))
    marker_poses[valid] = np.linalg.inv(geometry['T_head_marker'][valid]) @ head_poses[valid]
    if not rotation_validity(marker_poses[valid, :3, :3]).all():
        raise ValueError('Marker-frame trajectory has invalid rotations')
    np.testing.assert_allclose(marker_poses[valid, 3], np.tile([0, 0, 0, 1], (valid.sum(), 1)), atol=1e-10)
    return marker_poses, valid


def filter_marker_trajectory(source, geometry, objects, config):
    raw, valid = transform_trajectory(source, geometry)
    selected, phases, selection = first_grasp_cycle(
        source['time_s'], source['frame_index'], source['grasp_state'], source['grasp_valid'],
        config.max_frame_gap_s)
    if selection['status'] != 'selected_first_cycle':
        raise ValueError('Cannot apply the authorized phase filter: ' + selection['status'])
    states = np.where(source['grasp_valid'] & geometry['head_marker_valid'], source['grasp_state'], -1)
    filtered = repair_trajectory(
        source['time_s'], source['frame_index'], raw[:, :3, 3], raw[:, :3, :3], valid, states,
        objects['position_marker_m'], objects['constraint_valid'], objects['radius_m'], config, selected)
    output = {}
    renames = {
        'position_camera_m': 'position_marker_m',
        'repaired_position_camera_m': 'repaired_position_marker_m',
        'T_camera_grasp': 'T_marker_grasp',
    }
    for key, value in filtered.items():
        output[renames.get(key, key)] = value
    output['T_marker_grasp'][~selected] = raw[~selected]
    repaired = np.full_like(raw, np.nan)
    repaired_valid = (filtered['position_valid'] & filtered['orientation_valid'])
    repaired[repaired_valid] = np.eye(4)
    repaired[repaired_valid, :3, :3] = output['repaired_rotation_matrix'][repaired_valid]
    repaired[repaired_valid, :3, 3] = output['repaired_position_marker_m'][repaired_valid]
    output.update(
        T_marker_grasp_raw=raw, T_marker_grasp_repaired=repaired,
        source_pose_valid=valid, phase=phases,
        frame_index=source['frame_index'], time_s=source['time_s'],
        head_image_timestamp_ns=source['zed_image_timestamp_ns'],
        grasp_state=source['grasp_state'], grasp_valid=source['grasp_valid'],
        head_marker_valid=geometry['head_marker_valid'],
        object_position_marker_m=objects['position_marker_m'], object_valid=objects['constraint_valid'])
    return output, selection


def verify_result(result, source, geometry, config):
    raw, valid = transform_trajectory(source, geometry)
    np.testing.assert_array_equal(result['T_marker_grasp_raw'], raw)
    np.testing.assert_array_equal(result['source_pose_valid'], valid)
    for key in ('frame_index', 'time_s', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(result[key], source[key])
    np.testing.assert_array_equal(result['head_image_timestamp_ns'], source['zed_image_timestamp_ns'])
    selected, phases, selection = first_grasp_cycle(
        source['time_s'], source['frame_index'], source['grasp_state'], source['grasp_valid'], config.max_frame_gap_s)
    np.testing.assert_array_equal(result['processing_mask'], selected)
    np.testing.assert_array_equal(result['phase'], phases)
    np.testing.assert_array_equal(result['T_marker_grasp'][~selected], raw[~selected])
    np.testing.assert_array_equal(result['pose_valid'][~selected], valid[~selected])
    if (result['pose_valid'] & ~geometry['head_marker_valid']).any():
        raise ValueError('A missing marker pose was treated as a valid action')
    good = result['pose_valid']
    poses = result['T_marker_grasp'][good]
    if not rotation_validity(poses[:, :3, :3]).all():
        raise ValueError('Output contains non-SO(3) rotations')
    recovered = geometry['T_head_marker'][valid] @ raw[valid]
    np.testing.assert_allclose(recovered, source['T_reference_grasp_center'][valid], atol=1e-10)
    smoothing_mm = np.linalg.norm(result['T_marker_grasp'][good, :3, 3] - result['T_marker_grasp_repaired'][good, :3, 3], axis=1) * 1000
    smoothing_deg = rotation_distance(result['T_marker_grasp_repaired'][good, :3, :3], poses[:, :3, :3])
    if (smoothing_mm > config.max_smooth_change_m * 1000 + 1e-7).any():
        raise ValueError('Exceeded position smoothing bound')
    if (smoothing_deg > config.max_smooth_change_deg + 1e-7).any():
        raise ValueError('Exceeded rotation smoothing bound')
    for edge in (selection['close_frame_index'] - 1, selection['close_frame_index'], selection['reopen_frame_index']):
        indices = np.flatnonzero(result['frame_index'] == edge)
        if len(indices):
            index = indices[0]
            np.testing.assert_array_equal(result['T_marker_grasp'][index], result['T_marker_grasp_repaired'][index])
    return dict(status='passed', frames=len(good), valid_actions=int(good.sum()),
                selected_frames=int(selected.sum()), exactly_preserved_tail_frames=int((~selected).sum()),
                position_repairs=int(result['position_repaired'].sum()), rotation_repairs=int(result['rotation_repaired'].sum()),
                max_smoothing_mm=float(smoothing_mm.max()) if len(smoothing_mm) else 0.,
                max_smoothing_deg=float(smoothing_deg.max()) if len(smoothing_deg) else 0.,
                marker_transform_roundtrip_verified=True, timestamps_and_gripper_preserved=True)


def object_observations(episode, records, geometry, time_s, frame_index, selected,
                        object_config, filter_config, camera_role='fix', mode='fix-color'):
    if mode == 'none':
        count = len(records)
        return dict(position_marker_m=np.full((count, 3), np.nan), measurement_valid=np.zeros(count, bool),
                    constraint_valid=np.zeros(count, bool), radius_m=np.full(count, np.nan),
                    status=np.full(count, 'disabled'), depth_fraction=np.zeros(count))
    if mode != 'fix-color':
        raise ValueError('Unknown object reference mode: ' + mode)
    if 'K_fix' not in geometry or 'T_fix_marker' not in geometry:
        raise ValueError('fix-color object reference requires fixed-camera marker geometry')
    camera_matrix = np.asarray(geometry['K_fix'], float)
    inverse = np.linalg.inv(geometry['T_fix_marker'])
    points, measured, radii, statuses, fractions = [], [], [], [], []
    for index, record in enumerate(records):
        if selected[index]:
            with np.load(episode / record['file'], allow_pickle=False) as frame:
                observation, _ = estimate_object(frame[f'{camera_role}_left_rgb'], frame[f'{camera_role}_depth_m'], camera_matrix, object_config)
            point = observation['position_camera_m'] @ inverse[:3, :3].T + inverse[:3, 3]
        else:
            observation = dict(valid=False, radius_m=np.nan, status='outside_selected_phase', depth_fraction=0.)
            point = np.full(3, np.nan)
        points.append(point)
        measured.append(observation['valid'])
        radii.append(observation['radius_m'])
        statuses.append(observation['status'])
        fractions.append(observation['depth_fraction'])
    points, measured = np.asarray(points), np.asarray(measured, bool)
    accepted = validate_object_track(time_s, frame_index, points, measured,
                                     filter_config.object_speed_m_s, filter_config.max_frame_gap_s)
    return dict(position_marker_m=points, measurement_valid=measured, constraint_valid=accepted,
                radius_m=np.asarray(radii), status=np.asarray(statuses), depth_fraction=np.asarray(fractions))


def validate_alignment(source, geometry, records, hand_role='head', object_role='fix', object_mode='fix-color'):
    geometry_metadata = json.loads(str(geometry.get('metadata_json', '{}')))
    mapping = geometry_metadata.get('camera_role_mapping', {'head': 'head', 'fix': 'fix'})
    if mapping.get('head') != hand_role:
        raise ValueError('Hand camera role differs from marker geometry')
    if object_mode == 'fix-color' and mapping.get('fix') != object_role:
        raise ValueError('Object camera role differs from marker geometry')
    frame_index = np.asarray([record['index'] for record in records])
    if not len(records) or (np.diff(frame_index) <= 0).any():
        raise ValueError('Require nonempty, strictly increasing frame indices')
    head_times = np.asarray([record[hand_role]['image_timestamp_ns'] for record in records], np.int64)
    if (np.diff(head_times) <= 0).any():
        raise ValueError('Selected-camera image timestamps must increase strictly')
    np.testing.assert_array_equal(source['frame_index'], frame_index)
    np.testing.assert_array_equal(source['zed_image_timestamp_ns'], head_times)
    np.testing.assert_array_equal(geometry['frame_index'], frame_index)
    np.testing.assert_array_equal(geometry['head_image_timestamp_ns'], head_times)
    if object_mode == 'fix-color':
        object_times = np.asarray([record[object_role]['image_timestamp_ns'] for record in records], np.int64)
        if (np.diff(object_times) <= 0).any():
            raise ValueError('Fixed-camera image timestamps must increase strictly')
        np.testing.assert_array_equal(geometry['fix_image_timestamp_ns'], object_times)
    return frame_index, geometry_metadata


def export_actions(destination, result, metadata):
    labels = ['raw', 'smoothed']
    for label in labels:
        poses = result['T_marker_grasp_raw' if label == 'raw' else 'T_marker_grasp']
        valid = result['source_pose_valid' if label == 'raw' else 'pose_valid']
        quaternion = np.full((len(valid), 4), np.nan)
        rpy = np.full((len(valid), 3), np.nan)
        quaternion[valid] = Rotation.from_matrix(poses[valid, :3, :3]).as_quat()
        rpy[valid] = Rotation.from_matrix(poses[valid, :3, :3]).as_euler('xyz')
        rot6 = poses[:, :3, :2].reshape(-1, 6)
        action = np.c_[poses[:, :3, 3], rot6, result['grasp_state']]
        data = dict(frame_index=result['frame_index'], time_s=result['time_s'],
                    head_image_timestamp_ns=result['head_image_timestamp_ns'],
                    T_marker_grasp=poses, position_marker_m=poses[:, :3, 3],
                    rotation_matrix=poses[:, :3, :3], quaternion_xyzw=quaternion,
                    rpy_xyz_rad=rpy, rotation_6d=rot6, action=action, pose_valid=valid,
                    action_valid=valid & result['grasp_valid'], grasp_state=result['grasp_state'],
                    grasp_valid=result['grasp_valid'], metadata_json=np.asarray(json.dumps(dict(metadata, stage=label))))
        np.savez_compressed(destination / f'actions_marker_{label}.npz', **data)
        columns = ['frame_index', 'head_image_timestamp_ns', 'time_s', 'pose_valid', 'grasp_valid',
                   'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad', 'grasp_state']
        with (destination / f'actions_marker_{label}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for index in range(len(valid)):
                writer.writerow([int(result['frame_index'][index]), int(result['head_image_timestamp_ns'][index]),
                                 float(result['time_s'][index]), bool(valid[index]), bool(result['grasp_valid'][index]),
                                 *poses[index, :3, 3], *quaternion[index], *rpy[index], int(result['grasp_state'][index])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-episode', type=Path, required=True)
    parser.add_argument('--camera-trajectory', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'best_post_process/example_config.json')
    parser.add_argument('--hand-camera-role', default='head')
    parser.add_argument('--object-camera-role', default='fix')
    parser.add_argument('--object-mode', choices=('fix-color', 'none'), default='fix-color')
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    source, geometry = load_npz(args.camera_trajectory), load_npz(args.geometry)
    records = [json.loads(line) for line in (args.raw_episode / 'frames.jsonl').read_text().splitlines() if line.strip()]
    frame_index, geometry_metadata = validate_alignment(source, geometry, records,
        args.hand_camera_role, args.object_camera_role, args.object_mode)
    filter_config, object_config = configuration(args.config)
    selected, _, selection = first_grasp_cycle(source['time_s'], frame_index, source['grasp_state'], source['grasp_valid'], filter_config.max_frame_gap_s)
    if selection['status'] != 'selected_first_cycle':
        raise ValueError('Phase selection failed: ' + selection['status'])
    if args.output.exists():
        raise FileExistsError('Choose a new output directory: ' + str(args.output))
    args.output.mkdir(parents=True)
    objects = object_observations(args.raw_episode, records, geometry, source['time_s'], frame_index,
                                  selected, object_config, filter_config, args.object_camera_role, args.object_mode)
    result, selection = filter_marker_trajectory(source, geometry, objects, filter_config)
    metadata = dict(
        version='ego_head_nn_v5_marker_first_cycle_v1', episode=args.raw_episode.name,
        coordinate_frame='desk_marker', controlled_frame='grasp_center_not_flange', position_units='metres',
        transform_equation='T_marker_grasp[i] = inverse(T_head_marker[i]) @ T_head_grasp[i]',
        geometry_metadata=geometry_metadata,
        camera_roles=dict(hand_inference=args.hand_camera_role,
                          object_surface=args.object_camera_role if args.object_mode != 'none' else None),
        object_mode=args.object_mode,
        filter_config=asdict(filter_config), object_config=asdict(object_config), phase_selection=selection,
        gripper_definition='unchanged HumanEgo binary intent: 0=open, 1=closed; not measured contact or force',
        action_encoding='XYZ3 + interleaved first two rotation columns6 + grasp_state1; absolute marker grasp pose',
        camera_motion_compensated_before_filtering=True,
        geometry_gaps_not_filled_by_hand_filter=True, robot_base_or_flange_calibration_applied=False,
        offline_future_frames_used=True, gripper_changes_pose=False, robot_commands_sent=False,
        object_reference='configured color surface median from paired fixed RGB-D; not object center' if args.object_mode == 'fix-color' else 'disabled; no object-distance constraints',
        pairing_note=json.loads((args.raw_episode / 'metadata.json').read_text()).get('pairing', 'unspecified pairing; inspect source metadata'),
        image_time_warping_applied=False,
        max_pair_received_skew_ms=max((record['pair_received_skew_ms'] for record in records if 'pair_received_skew_ms' in record), default=None),
        source_files_sha256={str(path.resolve()): sha256(path) for path in
                             [args.camera_trajectory, args.geometry, args.config, args.raw_episode / 'metadata.json', args.raw_episode / 'frames.jsonl']},
        code_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
                     [Path(__file__), ROOT / 'best_post_process/filtering.py', ROOT / 'best_post_process/objects.py']})
    result['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(args.output / 'trajectory.npz', **result)
    np.savez_compressed(args.output / 'object_positions.npz', frame_index=frame_index, **objects)
    export_actions(args.output, result, metadata)
    if not args.skip_plots:
        save_plot(args.output / 'comparison_marker.png', result['time_s'], result['T_marker_grasp_raw'][:, :3, 3],
                  dict(result, position_camera_m=result['position_marker_m']), objects['position_marker_m'], objects['constraint_valid'])
    verified = verify_result(load_npz(args.output / 'trajectory.npz'), source, geometry, filter_config)
    write_json(args.output / 'verification.json', verified)
    good = result['source_pose_valid'] & result['pose_valid']
    total_position_change = np.linalg.norm(result['T_marker_grasp'][good, :3, 3]
                                          - result['T_marker_grasp_raw'][good, :3, 3], axis=1) * 1000
    total_rotation_change = rotation_distance(result['T_marker_grasp_raw'][good, :3, :3],
                                              result['T_marker_grasp'][good, :3, :3])
    report = dict(metadata=metadata, verification=verified,
                  max_total_position_change_mm=float(total_position_change.max()) if len(total_position_change) else 0.,
                  max_total_rotation_change_deg=float(total_rotation_change.max()) if len(total_rotation_change) else 0.,
                  position_repaired_frames=frame_index[result['position_repaired']].tolist(),
                  rotation_repaired_frames=frame_index[result['rotation_repaired']].tolist(),
                  review_frames=frame_index[result['review_required']].tolist(),
                  unresolved_pose_frames=frame_index[~result['pose_valid']].tolist(),
                  object_measured_frames=int(objects['measurement_valid'].sum()),
                  object_constraint_frames=int(objects['constraint_valid'].sum()),
                  object_status_counts={str(status): int((objects['status'] == status).sum()) for status in np.unique(objects['status'])})
    write_json(args.output / 'report.json', report)
    print(json.dumps(verified, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
