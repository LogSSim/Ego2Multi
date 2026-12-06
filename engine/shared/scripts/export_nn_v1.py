#!/usr/bin/env python3
"""Export the Oct23 nn_v1 HumanEgo geometric-pose flange trajectories.

Reads audited captures and cached WiLoR/Sapiens2 depth fusion. This exporter
does not run models, connect to hardware, package videos, or upload anything.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from extract_oct22_n_v3_n_v4 import load, signals, source_weights, write_points
from extract_oct22_n_v5 import geometry_rotations
from make_continuous_gripper_trajectories import smooth_pose
from package_oct22_n_v3_n_v4_replay import LOADER, ROBOT_COLUMNS, XARM_COLUMNS
from prepare_oct19_robot_trajectories import (
    checked_transform, encodings, load_geometry, plain, pose_steps, sha, write_json,
)

REPO = Path(__file__).resolve().parents[1]
VERSION = 'nn_v1'
SIGMA, GAP = .1, .2
CALIBRATION = REPO / 'our_data/20261022/calibration/zed_20261022_113447_416957/extrinsics_zed.yaml'
GEOMETRY = REPO / 'our_data/robot_act_20261014/conversion_report.json'
ORIENTATION = ('Exact HumanEgo MidpointFrameBuilder: X=normalize(index_MCP-thumb_MCP); '
               'Y=orthogonalized MCP_midpoint-wrist; Z=X cross Y; prev_R sign consistency')
POSITION = ('Existing Sapiens2-1B 2D + ZED-depth-assisted WiLoR ViT-H/16 fusion; '
            'thumb/index fingertip midpoint; original tip_depth, palm_depth and wilor_fallback policy')


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def inventory(root, raw):
    manifest = json.loads((root / 'source_manifest.json').read_text())
    assert manifest['status'] == 'passed', 'Source audit must pass first'
    episodes = sorted(manifest['episodes'], key=lambda row: row['session_id'])
    assert len(episodes) == manifest['episode_count']
    assert sum(row['manifest_rows'] for row in episodes) == manifest['frame_count']
    assert {p.name for p in raw.glob('episode_*') if p.is_dir()} == {r['session_id'] for r in episodes}
    result = []
    for row in episodes:
        ep = raw / row['episode_relative_path']
        capture = json.loads((ep / 'metadata.json').read_text())
        records = [json.loads(s) for s in (ep / 'frames.jsonl').read_text().splitlines() if s.strip()]
        n = row['manifest_rows']
        assert capture['session_id'] == ep.name == row['session_id']
        assert capture['status'] == 'completed' and capture.get('error') is None
        assert capture['saved_pairs'] == len(records) == n
        assert [r['index'] for r in records] == list(range(n))
        assert [r['file'] for r in records] == [f'frames/{i:06d}.npz' for i in range(n)]
        assert len(list((ep / 'frames').glob('*.npz'))) == n
        result.append((ep, capture, records))
    return manifest, result


def export_centers(root, out, ep, capture, records, base_camera, calibration, calibration_doc):
    cache = root / 'work_v6/episodes' / ep.name
    inputs = [cache / name for name in ('sapiens2_depth_fused_actions.npz',
              'hand_pose_wilor_official.npz', 'hand_pose_sapiens2.npz')]
    inputs += [ep / 'metadata.json', ep / 'frames.jsonl', root / 'source_manifest.json', calibration,
               Path(__file__), REPO / 'preprocess/AriaHandsTypes.py']
    hashes = {str(p.resolve()): sha(p) for p in inputs}
    fused, wilor, sapiens = map(load, inputs[:3])
    n = len(records)
    ids = np.asarray([r['index'] for r in records], np.int32)
    zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
    time = (zed_ns - zed_ns[0]) * 1e-9
    assert (np.diff(zed_ns) > 0).all()
    for data in (fused, wilor, sapiens):
        np.testing.assert_array_equal(data['frame_index'], ids)
        np.testing.assert_array_equal(data['zed_image_timestamp_ns'], zed_ns)
        np.testing.assert_array_equal(data['camera_matrix'], capture['cameras']['zed']['left']['K'])
    np.testing.assert_array_equal(fused['timestamp_unix_ns'], host_ns)
    np.testing.assert_array_equal(fused['time_s'], time)
    assert str(wilor['operation_hand']) == str(sapiens['hand']) == str(fused['hand']) == 'left'
    assert str(capture['cameras']['zed']['serial']) == str(calibration_doc['camera']['serial'])
    assert capture['cameras']['zed']['left']['rectified']
    assert 'optical Z in meters' in capture['cameras']['zed']['saved_depth']
    np.testing.assert_array_equal(wilor['keypoints_camera_m'][:, 0], fused['keypoints_wilor_camera_m'])
    np.testing.assert_array_equal(fused['keypoints_wilor_camera_m'] + fused['translation_offset_m'][:, None],
                                  fused['keypoints_fused_camera_m'])
    points = fused['keypoints_fused_camera_m']
    center = points[:, :2].mean(axis=1)
    pos_valid = fused['valid'].astype(bool) & np.isfinite(center).all(axis=1) & (center[:, 2] > 0)
    rotation, rotation_valid, fallback, flipped = geometry_rotations(points, time, fused['output_present'])
    pose_valid = pos_valid & rotation_valid
    grasp_valid = fused['grasp_valid'].astype(bool) & np.isin(fused['grasp_state'], [0, 1])
    assert (pose_valid & grasp_valid).all(), 'Release retains every frame; invalid predictions require inspection'
    np.testing.assert_allclose(center, fused['T_camera_gripper'][:, :3, 3], atol=1e-12, rtol=0)
    historical_angle = np.degrees(Rotation.from_matrix(
        rotation.transpose(0, 2, 1) @ fused['T_camera_gripper'][:, :3, :3]).magnitude())
    np.testing.assert_allclose(historical_angle, 0, atol=1e-10, rtol=0)
    raw_pose = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    raw_pose[:, :3, :3], raw_pose[:, :3, 3] = rotation, center
    poses = dict(raw=raw_pose, smoothed=smooth_pose(time, raw_pose, pose_valid, SIGMA, GAP))
    target = out / 'episodes' / ep.name
    target.mkdir(parents=True)
    signal_source = dict(fused, aperture_valid=grasp_valid)
    events = signals(target, signal_source)
    source = fused['position_source']
    np.savez_compressed(target / 'raw_position_provenance.npz',
        frame_index=ids, zed_image_timestamp_ns=zed_ns, time_s=time,
        position_source_raw=source, position_valid=pos_valid,
        depth_anchor_count_raw=fused['depth_support_count'],
        depth_anchor_indices_mps=np.asarray([5, 6, 8, 11]),
        depth_anchor_names=np.asarray(['wrist', 'thumb_MCP', 'index_MCP', 'middle_MCP']),
        source_keypoints_wilor_camera_m=fused['keypoints_wilor_camera_m'],
        raw_model_tip_midpoint_camera_m=fused['keypoints_wilor_camera_m'][:, :2].mean(axis=1),
        raw_output_tip_midpoint_camera_m=center,
        model_to_output_translation_m=fused['translation_offset_m'], model_depth_used=np.asarray(True),
        supplied_depth_sample_m=fused['depth_sample_m'],
        supplied_depth_sample_valid=fused['depth_sample_valid'], supplied_depth_anchor_inlier=fused['anchor_inlier'],
        supplied_depth_arrays_usage=np.asarray('Saved original fusion; no new depth sampling'))
    np.savez_compressed(target / 'raw_orientation_provenance.npz',
        frame_index=ids, zed_image_timestamp_ns=zed_ns, time_s=time,
        keypoint_indices_mps=np.asarray([5, 6, 8]), keypoint_names=np.asarray(['wrist', 'thumb_MCP', 'index_MCP']),
        keypoints_camera_m=points[:, [5, 6, 8]], raw_rotation_matrix=rotation,
        orientation_valid=rotation_valid, orientation_previous_frame_fallback=fallback,
        orientation_sign_consistency_flip=flipped,
        builder_source_sha256=np.asarray(sha(REPO / 'preprocess/AriaHandsTypes.py')))
    variants = []
    for stage, camera_pose in poses.items():
        classes, weights = source_weights(time, pos_valid, source, stage)
        for frame, transform in (('camera', camera_pose), ('base', base_camera @ camera_pose)):
            checked_transform(transform)
            quat, rpy, unwrapped = encodings(transform, pose_valid, time)
            pair, distance, angle = pose_steps(transform, pose_valid, time)
            meta = dict(schema_version=1, trajectory_version=VERSION, stage=stage, episode=ep.name,
                coordinate_frame='zed_left_rectified_optical' if frame == 'camera' else 'robot_base',
                controlled_point='virtual_thumb_index_fingertip_midpoint', controlled_frame='grasp_center_not_flange',
                position_definition=POSITION, orientation_definition=ORIENTATION,
                orientation_builder='preprocess.AriaHandsTypes.MidpointFrameBuilder.build',
                orientation_keypoint_indices_mps=[5, 6, 8], position_source_version='n_v3 method',
                orientation_source_version='n_v5 method',
                position_smoothing='none' if stage == 'raw' else 'Normalized Gaussian sigma=.1s, support=+/-.3s, gap=.2s; one pass on raw XYZ',
                orientation_smoothing='none' if stage == 'raw' else 'Gaussian-weighted SO(3) Rotation.mean; sigma=.1s, support=+/-.3s, gap=.2s; one pass',
                offline_future_frames_used=stage == 'smoothed',
                gripper_signal_file='gripper_signals.csv', gripper_event_file='gripper_events.json',
                gripper_changes_pose=False, switch_pose_replacement=False, binary_state_tool_compensation=False,
                pose_source_index_definition='Current frame identity; smoothing independent of binary gripper state',
                orientation_geometry_origin='thumb/index fingertip midpoint; directions use wrist and MCP bases',
                wrist_to_tip_axis_used=False, extra_mano_to_gripper_rotation_applied=False,
                orientation_previous_frame_fallback_count=int(fallback.sum()),
                orientation_sign_consistency_flip_count=int(flipped.sum()),
                camera_axis_convention='X right, Y down, Z forward; optical Z metres',
                calibration_file=str(calibration), calibration_sha256=sha(calibration),
                camera_serial=str(capture['cameras']['zed']['serial']), camera_extrinsics_applied=frame == 'base',
                calibration_validation_status='insufficient_independent_poses',
                calibration_reuse_assumption='Reused Oct22 extrinsics for Oct23; unchanged camera mounting is assumed, not independently verified for this batch',
                units=dict(position='metres', rpy='radians', quaternion_order='xyzw', euler='extrinsic xyz'),
                source_sha256=hashes, flange_targets_exported=False,
                position_source_count_scope='Raw frame origins; smoothed weights record neighboring Gaussian contributions',
                method_limit='Depth supports global translation; relative hand geometry and orientation remain model estimates',
                hardware_connections=0, robot_commands_sent=False)
            data = dict(frame_index=ids, timestamp_unix_ns=host_ns, zed_image_timestamp_ns=zed_ns,
                time_s=time, camera_matrix=fused['camera_matrix'], grasp_center_position_m=transform[:, :3, 3].copy(),
                grasp_center_rotation_matrix=transform[:, :3, :3].copy(), T_reference_grasp_center=transform,
                position_valid=pos_valid, orientation_valid=rotation_valid, pose_valid=pose_valid,
                quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
                position_source_raw=source, position_source_weight_classes=classes, position_source_weights=weights,
                depth_anchor_count_raw=fused['depth_support_count'], pose_source_index=np.arange(n, dtype=np.int32),
                gripper_pose_replaced=np.zeros(n, bool), step_valid=pair, translation_step_mm=distance,
                rotation_step_deg=angle, T_base_camera=base_camera,
                coordinate_frame=np.asarray(meta['coordinate_frame']), controlled_frame=np.asarray('grasp_center_not_flange'),
                orientation_previous_frame_fallback=fallback, orientation_sign_consistency_flip=flipped,
                metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)))
            write_points(target / f'grasp_center_{frame}_{VERSION}_{stage}', data)
            variants.append(dict(stage=stage, coordinate_frame=frame, frames=n, valid_frames=int(pose_valid.sum()),
                max_step_mm=float(np.nanmax(distance)), max_rotation_step_deg=float(np.nanmax(angle))))
    counts = {str(k): int(v) for k, v in zip(*np.unique(source, return_counts=True))}
    report = dict(episode=ep.name, frames=n, valid_frames=int(pose_valid.sum()), position_sources_raw=counts,
        depth_supported_frames=int(np.isin(source, ['tip_depth', 'palm_depth']).sum()),
        model_only_frames=int((source == 'wilor_fallback').sum()), events=events,
        previous_frame_fallback_count=int(fallback.sum()), sign_consistency_flip_count=int(flipped.sum()),
        historical_humanego_geometry_match_max_deg=float(historical_angle.max()), variants=variants)
    write_json(target / 'summary.json', report)
    return report, hashes


def export_robot(centers, target, ep, records, stage, fixed_tool, geometry):
    source_dir = centers / 'episodes' / ep.name
    paths = [source_dir / f'grasp_center_{frame}_{VERSION}_{stage}.npz' for frame in ('base', 'camera')]
    base, camera = map(load, paths)
    with (source_dir / 'gripper_signals.csv').open() as stream:
        signal = list(csv.DictReader(stream))
    n, time = len(records), base['time_s']
    ids = base['frame_index']
    grasp = np.asarray([int(s['grasp_state']) for s in signal], np.int64)
    grasp_valid = np.asarray([s['grasp_valid'] == 'True' for s in signal], bool)
    valid = base['pose_valid'] & grasp_valid
    assert valid.all() and np.isin(grasp, [0, 1]).all()
    center = checked_transform(base['T_reference_grasp_center'])
    camera_pose = checked_transform(camera['T_reference_grasp_center'])
    np.testing.assert_allclose(base['T_base_camera'] @ camera_pose, center, atol=1e-12, rtol=0)
    flange = checked_transform(center @ np.linalg.inv(fixed_tool))
    tool = np.broadcast_to(fixed_tool, (n, 4, 4)).copy()
    np.testing.assert_allclose(flange @ tool, center, atol=1e-12, rtol=0)
    np.testing.assert_allclose(flange[:, :3, 3], center[:, :3, 3] -
        np.einsum('nij,j->ni', flange[:, :3, :3], fixed_tool[:3, 3]), atol=1e-12, rtol=0)
    quat, rpy, unwrapped = encodings(flange, valid, time)
    pair, distance, angle = pose_steps(flange, valid, time)
    pinch_pair, pinch_distance, pinch_angle = pose_steps(center, base['pose_valid'], time)
    switches = np.r_[False, grasp[1:] != grasp[:-1]]
    command = 850 * (1 - grasp)
    np.testing.assert_array_equal(command, [int(s['gripper_sdk_position']) for s in signal])
    source_meta = json.loads(str(base['metadata_json']))
    source_digests = {str(p): sha(p) for p in paths + [source_dir / 'gripper_signals.csv']}
    metadata = dict(schema_version=1, episode=ep.name, variant=f'robot_{VERSION}_{stage}',
        trajectory_version=VERSION, stage=stage, coordinate_frame='robot_base',
        target_reference='xArm7 link_eef flange', operation_hand='left',
        mapping='T_base_flange = T_base_grasp_center @ inverse(T_flange_pinch_open)',
        tool_mapping_mode='fixed_open_nominal_URDF', fixed_tool_state='open',
        fixed_tool_length_m=float(fixed_tool[2, 3]), tool_calibration_measured=False,
        physical_gripper_asset_sha256=geometry['gripper_geometry']['asset_sha256'],
        physical_gripper_geometry_sha256=sha(GEOMETRY), gripper_changes_pose=False,
        switch_pose_replacement=False, binary_state_tool_compensation=False, pose_source_side='current',
        translation_unit='m', angle_unit='rad', quaternion_order='xyzw',
        rpy_convention='scipy lowercase xyz / extrinsic fixed-axis XYZ',
        action7_order='base_flange_xyz_m, unwrapped_rpy_xyz_rad, binary_grasp',
        action10_order='base_flange_xyz_m, R[:, :2].reshape(6) row-major, binary_grasp',
        gripper_convention='0=open,1=closed; SDK850open,0closed',
        source_sha256=source_digests, source_raw_frames_sha256=sha(ep / 'frames.jsonl'),
        camera_extrinsics_sha256=source_meta['calibration_sha256'],
        calibration_validation_status=source_meta['calibration_validation_status'],
        calibration_reuse_assumption=source_meta['calibration_reuse_assumption'],
        source_grasp_center_metadata=source_meta, orientation_source=ORIENTATION,
        source_position_count_scope='Raw origins before smoothing; position_source_weights track smoothing contributions',
        processing_script_sha256=sha(__file__), additional_smoothing=False,
        old_replay_version_selector_supported=False,
        execution_note='Already robot-base flange targets. Do not apply camera extrinsics or tool compensation again. Explicitly load robot_nn_v1_raw/smoothed.',
        limitation='Fixed open reference is nominal URDF geometry, not measured TCP/contact; contact center can change during closure',
        offline_only=True, new_ik=False, collision_checked=False, robot_commands_sent=False)
    data = {k: base[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix')}
    data.update(
        zed_host_timestamp_unix_ns=np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64),
        grasp_state=grasp, grasp_valid=grasp_valid, position_source=base['position_source_raw'],
        position_source_raw=base['position_source_raw'], position_source_weight_classes=base['position_source_weight_classes'],
        position_source_weights=base['position_source_weights'], depth_anchor_count_raw=base['depth_anchor_count_raw'],
        invalid_reason=np.full(n, '', dtype='<U1'), gripper_switch=switches,
        pose_held_for_gripper_switch=np.zeros(n, bool), pose_hold_source_index=np.arange(n, dtype=np.int64),
        pose_replaced_with_next_frame=np.zeros(n, bool), gripper_pose_replaced=np.zeros(n, bool),
        pose_source_side=np.full(n, 'current', dtype='<U7'), pose_source_index=np.arange(n, dtype=np.int64),
        source_pose_valid=base['pose_valid'], source_action_valid=valid, valid=valid,
        T_camera_gripper=camera_pose, T_base_zed=base['T_base_camera'], T_base_virtual_hand=center,
        T_base_flange=flange, T_flange_pinch=tool, T_flange_pinch_open=fixed_tool,
        position_base_m=flange[:, :3, 3], rotation_base_matrix=flange[:, :3, :3],
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
        gripper_sdk_position=command, gripper_closure_fraction=grasp.astype(float), gripper_open_fraction=(1 - grasp).astype(float),
        action_base_xyz_rpy_closure=np.c_[flange[:, :3, 3], unwrapped, grasp],
        action_base_10d_closure=np.c_[flange[:, :3, 3], flange[:, :3, :2].reshape(n, 6), grasp],
        step_valid=pair, translation_step_mm=distance, rotation_step_deg=angle,
        pinch_step_valid=pinch_pair, pinch_translation_step_mm=pinch_distance, pinch_rotation_step_deg=pinch_angle,
        camera_name=np.asarray('zed_left'), hand=np.asarray('left'), robot_base_calibrated=np.asarray(True),
        tool_mapping_mode=np.asarray('fixed_open_nominal_URDF'),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False)))
    stem = target / f'robot_{VERSION}_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    rows = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=ROBOT_COLUMNS)
        writer.writeheader()
        for i in range(n):
            row = {key: plain(data[key][i]) for key in ROBOT_COLUMNS if key in data}
            for names, values in ((('x_m', 'y_m', 'z_m'), flange[i, :3, 3]),
                (('qx', 'qy', 'qz', 'qw'), quat[i]), (('roll_rad', 'pitch_rad', 'yaw_rad'), rpy[i]),
                (('roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad'), unwrapped[i])):
                row.update(zip(names, plain(values)))
            writer.writerow(row)
            row['zed_image_timestamp_ns'] = str(int(base['zed_image_timestamp_ns'][i]))
            row.update(T_base_flange=plain(flange[i]), T_base_virtual_hand=plain(center[i]),
                T_flange_pinch=plain(tool[i]), quaternion_xyzw=plain(quat[i]), rpy_xyz_unwrapped_rad=plain(unwrapped[i]))
            rows.append(row)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=rows))
    with stem.with_name(stem.name + '_xarm_mm_rad.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(XARM_COLUMNS)
        for i in range(n):
            writer.writerow([int(ids[i]), float(time[i]), bool(valid[i]), *list(flange[i, :3, 3] * 1000),
                *list(unwrapped[i]), int(grasp[i]), int(command[i])])
    reloaded = load(stem.with_suffix('.npz'))
    assert set(reloaded) == set(data)
    for key in data:
        np.testing.assert_array_equal(reloaded[key], data[key])
    np.testing.assert_allclose(Rotation.from_quat(quat).as_matrix(), flange[:, :3, :3], atol=1e-12, rtol=0)
    np.testing.assert_allclose(Rotation.from_euler('xyz', unwrapped).as_matrix(), flange[:, :3, :3], atol=1e-12, rtol=0)
    for suffix in ('.csv', '_xarm_mm_rad.csv'):
        with stem.with_name(stem.name + suffix).open() as stream:
            assert len(list(csv.DictReader(stream))) == n
    assert len(json.loads(stem.with_suffix('.json').read_text())['frames']) == n
    events = [dict(frame_index=int(ids[i]), source_frame_index=int(ids[i]), time_s=float(time[i]),
        from_state=int(grasp[i - 1]), to_state=int(grasp[i])) for i in np.flatnonzero(switches)]
    summary = dict(episode=ep.name, version=VERSION, stage=stage, frames=n, valid_frames=int(valid.sum()),
        switch_frames=[e['frame_index'] for e in events], events=events,
        max_flange_step_mm=float(np.nanmax(distance)), max_flange_rotation_step_deg=float(np.nanmax(angle)),
        max_grasp_center_step_mm=float(np.nanmax(pinch_distance)),
        flange_step_gt50mm=int((distance > 50).sum()), flange_angle_gt30deg=int((angle > 30).sum()),
        pose_replaced_frames=0, fixed_tool_transform=True, transform_roundtrip_verified=True,
        quaternion_and_unwrapped_rpy_roundtrip_verified=True, serialization_roundtrip_verified=True,
        source_files_unchanged=True)
    write_json(stem.with_name(stem.name + '_summary.json'), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=REPO / 'our_data/20261023')
    parser.add_argument('--raw-root', type=Path)
    parser.add_argument('--calibration', type=Path, default=CALIBRATION)
    parser.add_argument('--grasp-output', type=Path)
    parser.add_argument('--release-output', type=Path)
    args = parser.parse_args()
    root = args.data_root.resolve()
    raw = (args.raw_root or root / 'raw/policy_data').resolve()
    center_out = (args.grasp_output or root / VERSION).resolve()
    release = (args.release_output or root / 'replay_upload' / VERSION).resolve()
    calibration = args.calibration.resolve()
    for output in (center_out, release):
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    manifest, episodes = inventory(root, raw)
    calibration_doc = yaml.safe_load(calibration.read_text())
    base_camera = checked_transform(np.asarray(calibration_doc['T_base_zed'], float))
    tools, geometry = load_geometry()
    fixed_tool = checked_transform(tools[0])
    center_out.mkdir(parents=True)
    release.mkdir(parents=True)
    reports, variants, rows, hashes = [], [], [], {}
    for number, (ep, capture, records) in enumerate(episodes, 1):
        report, source_hashes = export_centers(root, center_out, ep, capture, records,
                                              base_camera, calibration, calibration_doc)
        reports.append(report)
        hashes.update(source_hashes)
        target = release / f'trajectory_{number:02d}_{ep.name}'
        target.mkdir()
        for stage in ('raw', 'smoothed'):
            variants.append(export_robot(center_out, target, ep, records, stage, fixed_tool, geometry))
        for path in (center_out / 'episodes' / ep.name).iterdir():
            if path.is_file():
                copy(path, target / 'source_grasp_center' / path.name)
        rows.append(dict(number=number, episode=ep.name, directory=target.name, frames=len(records),
            valid_frames=report['valid_frames'], switch_frames=variants[-1]['switch_frames'],
            smoothed_flange_step_max_mm=variants[-1]['max_flange_step_mm'],
            smoothed_flange_rotation_max_deg=variants[-1]['max_flange_rotation_step_deg']))
    total = sum(r['frames'] for r in reports)
    sources = {}
    for report in reports:
        for key, count in report['position_sources_raw'].items():
            sources[key] = sources.get(key, 0) + count
    report = dict(status='complete', version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
        data_batch=root.name, episode_count=len(episodes), total_frames=total, unique_frames=total,
        position_definition=POSITION, orientation_definition=ORIENTATION,
        position_sources_raw=sources, source_percentages_raw={key: 100 * value / total for key, value in sources.items()},
        depth_supported_frames=sum(r['depth_supported_frames'] for r in reports),
        model_only_frames=sum(r['model_only_frames'] for r in reports),
        calibration_sha256=sha(calibration), calibration_validation_status='insufficient_independent_poses',
        calibration_reuse_assumption='Reused Oct22 extrinsics; unchanged Oct23 camera mounting assumed, not independently verified',
        fixed_tool_transform=plain(fixed_tool), tool_mapping_mode='fixed_open_nominal_URDF',
        binary_gripper_signals_exactly_preserved=True, no_switch_pose_lock=True, no_binary_state_tool_mapping=True,
        humanego_builder_exactly_reused=True, position_and_orientation_smoothing_passes=1,
        old_robot_file_fields_preserved=True, source_files_unchanged=True,
        hardware_connections=0, robot_commands_sent=False, episodes=reports, variants=variants)
    write_json(center_out / 'processing_report.json', report)
    write_json(release / 'processing_report.json', report)
    write_json(release / 'source_validation.json', dict(status='passed', version=VERSION,
        total_frames=total, source_files_unchanged=True, raw_audit_status=manifest['status'],
        no_switch_pose_replacement=True, fixed_tool_roundtrip_verified=True,
        timestamp_and_serialization_roundtrips_verified=True, variants=variants))
    copy(calibration, center_out / 'calibration/extrinsics_zed.yaml')
    copy(calibration, release / 'calibration/extrinsics_zed.yaml')
    copy(GEOMETRY, release / 'calibration/tool_geometry_source.json')
    copy(root / 'source_manifest.json', release / 'provenance/source_manifest.json')
    copy(root / 'source_audit.json', release / 'provenance/source_audit.json')
    code = [Path(__file__), REPO / 'scripts/extract_oct22_n_v5.py', REPO / 'scripts/extract_oct22_n_v3_n_v4.py',
        REPO / 'scripts/make_continuous_gripper_trajectories.py', REPO / 'scripts/prepare_oct19_robot_trajectories.py',
        REPO / 'scripts/package_oct22_n_v3_n_v4_replay.py', REPO / 'scripts/process_our_data_models.py',
        REPO / 'scripts/fuse_external_hand_2d_depth.py', REPO / 'scripts/fuse_wilor_zed_depth_actions.py',
        REPO / 'scripts/convert_wilor_to_robot_actions.py', REPO / 'scripts/hand_selection.py',
        REPO / 'preprocess/AriaHandsTypes.py']
    for path in code:
        copy(path, release / 'processing_code' / path.relative_to(REPO))
    (release / 'read_trajectories.py').write_text(LOADER)
    text = f'''# {root.name} nn_v1 机器人法兰轨迹

共{len(episodes)}段、{total}帧，使用与n_v5相同的方法。位置：Sapiens2-1B二维点与ZED深度辅助WiLoR全局平移，取拇指/食指指尖中点；姿态直接调用HumanEgo MidpointFrameBuilder，X为拇指MCP→食指MCP，Y为腕部→两MCP中点的正交投影，Z=X×Y。
raw为原始几何位姿；smoothed仅做一次100ms高斯XYZ与SO(3)平均，支持±300ms，不跨无效帧或>200ms间隔，使用离线前后帧。默认smoothed。
位置原始来源：{json.dumps(sources, ensure_ascii=False)}。深度支持的是整体位置，手型和姿态仍来自模型，并非每个关节都由深度独立测量。

输出为机器人base下xArm7 link_eef法兰：T_base_flange=T_base_zed@T_camera_grasp@inverse(T_flange_pinch_open)。全部帧固定使用原URDF打开参考工具变换（约162.140204435mm，含原安装旋转），不是新增实测TCP。
夹爪0开/1关，SDK850开/0关；开合独立，不复制前后帧位姿、不锁定位姿、不按开合切换工具长度。
NPZ/普通CSV XYZ为米、RPY为extrinsic xyz弧度、四元数xyzw；*_xarm_mm_rad.csv XYZ为毫米，RPY为展开弧度。
已经是法兰目标，执行端不得再次叠加相机外参或工具补偿。source_grasp_center保存抓取中心，不能当法兰指令。

只读检查：python read_trajectories.py；python read_trajectories.py --raw。
load_trajectory(number=1,smoothed=True)返回原有核心字段。旧replay版本枚举不一定包含nn_v1，须显式读取本包robot_nn_v1_smoothed.npz。
外参复用20261022文件，SHA256={sha(calibration)}；本批相机安装不变属于沿用假设，未独立验证。标定记录验证状态为insufficient_independent_poses。
本包仅离线生成与验证，没有执行机器人运动、IK或碰撞检查。视频和最终ZIP由发布步骤补入。
'''
    (release / 'README.md').write_text(text)
    for path, digest in hashes.items():
        assert sha(path) == digest, f'Source file changed: {path}'
    files = {p.relative_to(release).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(release.rglob('*')) if p.is_file()}
    write_json(release / 'manifest.json', dict(schema_version=2, release=VERSION, version=VERSION,
        data_batch=root.name, trajectory_count=len(episodes), frames=total, hand='left',
        coordinate_frame='robot_base', target_reference='xArm7 link_eef flange', default_stage='smoothed',
        source_fps=15, orientation_source='HumanEgo MidpointFrameBuilder',
        position_source='Sapiens2 + ZED-depth-assisted WiLoR fusion',
        tool_mapping_mode='fixed_open_nominal_URDF', gripper_changes_pose=False,
        old_replay_version_selector_supported=False, trajectories=rows, files=files))
    paths = sorted(p for p in release.rglob('*') if p.is_file())
    (release / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(release).as_posix()}\n' for p in paths))
    for flag in ([], ['--raw']):
        subprocess.run([sys.executable, str(release / 'read_trajectories.py'), *flag], check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=release, check=True)
    print(json.dumps(dict(status='complete', version=VERSION, grasp_output=str(center_out),
        release_output=str(release), frames=total, position_sources=sources, trajectories=rows), indent=2))


if __name__ == '__main__':
    main()
