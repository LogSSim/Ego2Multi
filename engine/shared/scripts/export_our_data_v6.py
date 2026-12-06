#!/usr/bin/env python3
"""Export the established binary V5/V6 method directly from cached inference.

No EgoForce inference or historical V1--V4 files are required.  The V5 reference
uses the same fingertip center, fixed MANO joint-frame midpoint, Gaussian
filters and saved HumanEgo binary labels as the reviewed historical release.
The existing V6 exporter then applies its exact single-switch-frame pose hold.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_wilor_four_anchor_v3 import (
    angle_difference, compose_joint_frames, make_transform, rotation_steps,
    smooth_rotations,
)
from extract_wilor_four_anchor_v5 import position_steps, stats
from extract_wilor_four_anchor_v6 import episode as export_v6_episode
from make_continuous_gripper_trajectories import load, plain, rotation_encodings, smooth_scalar, write_json
from make_model_gripper_comparison import derive_hand, filtered_rotation
from reprocess_wilor_binary_gripper import FILTER as GRASP_FILTER, RULE as GRASP_RULE
from hand_selection import operation_hand, reflected_gripper_basis

ROOT = Path(__file__).resolve().parents[1]
SIGMA, SUPPORT, GAP = .1, .3, .2
STAGES = ('raw', 'smoothed')
SELECTED = np.asarray([0, 1], np.int32)
SELECTED_NAMES = np.asarray(['thumb_tip', 'index_tip'])
REFERENCE = np.asarray([0, 7, 1, 10], np.int32)
REFERENCE_NAMES = np.asarray(['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP'])
INPUT_NAMES = ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz', 'metadata.json', 'frames.jsonl')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def hashes(paths):
    # Existing V6 provenance and its independent checker use workspace-relative paths.
    return {Path(p).resolve().relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths))}


def smooth_xyz(time, xyz, valid):
    return np.stack([smooth_scalar(time, xyz[:, j], valid, SIGMA, GAP) for j in range(3)], axis=1)


def encodings(rotation, valid, time):
    return rotation_encodings(make_transform(np.zeros((len(time), 3)), rotation, valid), valid, time, GAP)


def write_variant(out, stage, data):
    stem = out / f'wilor_v5_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    scalars = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'grasp_state', 'grasp_state_binary', 'grasp_valid', 'grasp_state_raw',
        'grasp_state_smoothed_pass1', 'gripper_open_fraction', 'gripper_closure_fraction',
        'position_source', 'invalid_reason', 'joint_pair_geodesic_angle_deg', 'orientation_midpoint_ambiguous',
        'orientation_change_from_v2_deg', 'position_change_from_v4_m', 'smoothing_translation_change_m']
    vectors = [('position_camera_m', ['x_m', 'y_m', 'z_m']),
        ('quaternion_xyzw', ['qx', 'qy', 'qz', 'qw']),
        ('rpy_xyz_rad', ['roll_rad', 'pitch_rad', 'yaw_rad']),
        ('rpy_xyz_unwrapped_rad', ['roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad'])]
    columns = scalars[:11] + [name for _, names in vectors for name in names] + scalars[11:]
    records = []
    with stem.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for i in range(len(data['time_s'])):
            row = {key: plain(data[key][i]) for key in scalars}
            for key, names in vectors:
                row.update(zip(names, plain(data[key][i])))
            writer.writerow(row)
            for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
                row[key] = str(int(data[key][i]))
            for key in ('T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
                row[key] = plain(data[key][i])
            records.append(row)
    write_json(stem.with_suffix('.json'), dict(metadata=json.loads(str(data['metadata_json'])), frames=records))


def metadata(ep, stage, source_hashes, basis_payload, hand='right'):
    return dict(schema_version=6, pose_version=5, version='v5_fingertip_center_binary_gripper',
        episode=ep.name, model='wilor', variant=f'wilor_v5_{stage}', stage=stage,
        camera_name='zed_left', hand=hand, coordinate_frame='ZED-left optical: X right, Y down, Z forward',
        translation_unit='m', angle_unit='rad', robot_base_calibrated=False, actual_robot_commands_sent=False,
        export_implementation='Direct cached-inference reconstruction of the established V5 equations; no EgoForce or historical V1-V4 trajectory inputs',
        source_sha256=source_hashes, model_source_file='hand_pose_wilor_official.npz',
        model_source_field=f'keypoints_camera_m, mano_global_orient and mano_hand_pose, {hand}-hand slot {int(hand == "right")}',
        selected_joint_order=f'WiLoR MPS21, {hand}-hand slot {int(hand == "right")}, zero-based',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=SELECTED_NAMES.tolist(),
        reference_joint_ids=REFERENCE.tolist(), reference_joint_names=REFERENCE_NAMES.tolist(),
        position_source='WiLoR thumb/index fingertip midpoint plus saved final four-anchor depth-fuse translation',
        position_definition='mean(raw WiLoR thumb_tip[0],index_tip[1]) + translation_offset_m; independently filter XYZ for smoothed stage',
        geometry_policy='One saved rigid translation applied to all joints; retain original WiLoR relative shape and scale',
        fusion_policy='Reuse cached sapiens2_depth_fused_actions, including palm_depth, trusted tip_depth and original wilor_fallback branches; no new depth sampling',
        orientation_definition='Camera-frame shortest SO(3) midpoint of MANO thumb-IP/index-DIP global rotations, followed by the original fixed neutral MANO-to-gripper basis',
        orientation_fk='thumb_IP=G@H[12]@H[13]@H[14]; index_DIP=G@H[0]@H[1]@H[2]; zero-based MANO hand-pose indices',
        fingertip_orientation_policy='Terminal fingertip landmarks inherit the distal-link rotation; no independent fingertip rotation parameter',
        orientation_basis='orientation_basis.json stores canonical right MANO; left uses C_left=S@C_right@diag(1,1,-1), S=diag(-1,1,1); never fitted to episodes',
        orientation_basis_derivation=basis_payload['basis_derivation'],
        orientation_basis_matrix=basis_payload['C_mano_to_gripper'],
        orientation_validity='Operating hand present, finite FK matrices with orthogonality/determinant error <1e-4; pair angle <179 degrees',
        aperture_definition='Saved original final HumanEgo binary grasp_state from sapiens2_depth_fused_actions.npz; no continuous aperture mapping',
        gripper_mode='binary', grasp_convention='1=closed,0=open,-1=invalid',
        grasp_rule=GRASP_RULE, grasp_filter=GRASP_FILTER, grasp_source_field='sapiens2_depth_fused_actions.npz:grasp_state',
        opening_mapping='gripper_open_fraction=1-grasp_state; gripper_closure_fraction=grasp_state',
        gripper_stage_policy='Both stages use the same saved final binary labels; no additional gripper filtering',
        gripper_filter='none added; retain saved original HumanEgo debouncing',
        temporal_filter='none added to raw geometry or saved binary labels' if stage == 'raw' else 'Independent normalized time-domain Gaussian XYZ and Gaussian weighted chordal SO(3) mean; binary labels unchanged',
        translation_filter='none' if stage == 'raw' else 'Normalized time-domain Gaussian average of V5 raw XYZ',
        rotation_filter='none' if stage == 'raw' else 'Normalized Gaussian weighted scipy Rotation.mean of raw MANO midpoint rotations',
        position_smoothing='none' if stage == 'raw' else 'Independent V5 raw XYZ Gaussian; sigma=.1s, support=+/- .3s, gap=.2s',
        sigma_s=0. if stage == 'raw' else SIGMA, support_s=0. if stage == 'raw' else SUPPORT,
        max_gap_s=GAP, offline_future_frames_used=stage == 'smoothed',
        endpoint_policy='Truncate and renormalize; no crossing invalid samples or >200ms gaps; no resampling or interpolation',
        validity='position_valid uses original valid WiLoR action position and finite selected joints; rotation_valid independent MANO FK; aperture_valid requires finite palm ratio and saved valid binary grasp; action_valid requires all three',
        timestamp_definition='time_s from ZED SDK image_timestamp_ns; host Unix receipt time preserved separately; no cross-camera timestamp subtraction',
        action_7d_order=['x_m', 'y_m', 'z_m', 'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad', 'grasp_binary'],
        action_10d_order=['x_m', 'y_m', 'z_m', 'R00', 'R01', 'R10', 'R11', 'R20', 'R21', 'grasp_binary'],
        diagnostic_compatibility='position_change_from_v4_m is independently recomputed versus thumb-IP/index-DIP midpoint with the same stage filter; orientation_change_from_v2_deg is independently recomputed versus the HumanEgo MCP/wrist geometric frame with the same stage filter. These names preserve schema; no V2/V4 files are inputs or outputs.',
        diagnostic_joint_frames='All joints, source MANO parameters and FK diagnostics are raw source geometry in both stages',
        raw_definition='Unfiltered fingertip midpoint plus saved fusion translation and unfiltered MANO distal-link midpoint attitude, with saved final binary grasp',
        quaternion_sign_policy='Sign-continuous xyzw within independently valid rotation segments',
        relative_transform_definition='T_first_gripper=inverse(first valid stage T_camera_gripper)@T_camera_gripper',
        invalid_policy='Retain every captured frame; invalid full poses/actions are NaN; retain independently valid components',
        serialization='Integer nanosecond NPZ/CSV timestamps and string JSON nanosecond timestamps; invalid JSON floats null',
        accuracy_note='Camera-frame virtual gripper proxy; no camera motion compensation, robot-base or TCP calibration is inferred')


def build_v5(ep, out, basis_path, basis_payload):
    source_paths = [ep / name for name in INPUT_NAMES] + [basis_path, Path(__file__).resolve()]
    source_paths += [ROOT / 'scripts' / name for name in (
        'hand_selection.py', 'extract_wilor_four_anchor_v3.py',
        'extract_wilor_four_anchor_v6.py', 'make_continuous_gripper_trajectories.py',
        'convert_wilor_to_robot_actions.py', 'fuse_external_hand_2d_depth.py',
        'fuse_wilor_zed_depth_actions.py', 'estimate_hand_pose_wilor_official.py',
        'estimate_hand_pose_sapiens2.py')]

    before = hashes(source_paths)
    official = load(ep / INPUT_NAMES[0])
    operation, slot = operation_hand(official)
    basis_payload = dict(basis_payload)
    basis = np.asarray(basis_payload['C_mano_to_gripper'], float)
    if operation == 'left':
        basis = reflected_gripper_basis(basis)
        basis_payload['C_mano_to_gripper'] = basis.tolist()
        basis_payload['basis_derivation'] += '; left: reflect rest joints with S=diag(-1,1,1), rebuild cross-product Z, equivalent to S@C_right@diag(1,1,-1)'
    fused = load(ep / INPUT_NAMES[1])
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    n = len(records)
    if not n:
        raise ValueError(f'Empty episode: {ep}')
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
        np.testing.assert_array_equal(official[key], fused[key], err_msg=f'{ep.name}: {key}')
    ids = np.asarray([r['index'] for r in records], np.int32)
    host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
    zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    np.testing.assert_array_equal(ids, official['frame_index'])
    np.testing.assert_array_equal(host_ns, official['timestamp_unix_ns'])
    np.testing.assert_array_equal(zed_ns, official['zed_image_timestamp_ns'])
    if not (np.diff(ids) > 0).all() or not (np.diff(zed_ns) > 0).all():
        raise ValueError(f'Non-increasing frame identity/time: {ep}')
    capture = json.loads((ep / 'metadata.json').read_text())
    np.testing.assert_array_equal(capture['cameras']['zed']['left']['K'], official['camera_matrix'])
    assert str(official['camera_name']) == str(fused['camera_name']) == 'zed_left'
    assert str(fused['hand']) == operation and not bool(fused['robot_base_calibrated'])
    time = (zed_ns - zed_ns[0]) * 1e-9
    np.testing.assert_array_equal(time, fused['time_s'])
    joints = official['keypoints_camera_m'][:, slot].astype(float)
    np.testing.assert_array_equal(joints, fused['keypoints_wilor_camera_m'])
    translation = fused['translation_offset_m'].copy()
    fused_joints = joints + translation[:, None, :]
    np.testing.assert_array_equal(fused_joints, fused['keypoints_fused_camera_m'])
    hand = derive_hand(joints, official['output_present'][:, slot].astype(bool), time, GAP)
    pos_valid = (fused['valid'].astype(bool) & np.isfinite(fused['T_camera_gripper'][:, :3, 3]).all(axis=1)
        & official['output_present'][:, slot] & np.isfinite(fused_joints[:, REFERENCE]).all(axis=(1, 2)))
    binary_ok = fused['grasp_valid'].astype(bool) & np.isin(fused['grasp_state'], (0, 1))
    aperture_valid = hand['aperture_valid'] & binary_ok
    grasp = np.where(aperture_valid, fused['grasp_state'], -1).astype(np.int8)
    # The same finite ratio criterion underlies the reviewed V5 aperture mask.
    # Never create a valid control from a missing upstream binary observation.
    raw_grasp = np.where(aperture_valid & np.isin(fused['grasp_state_raw'], (0, 1)), fused['grasp_state_raw'], -1).astype(np.int8)
    pass1 = np.where(aperture_valid & np.isin(fused['grasp_state_smoothed_pass1'], (0, 1)), fused['grasp_state_smoothed_pass1'], -1).astype(np.int8)
    closure = np.where(aperture_valid, grasp, np.nan).astype(float)
    opening = np.where(aperture_valid, 1 - grasp, np.nan).astype(float)
    raw_xyz = joints[:, SELECTED].mean(axis=1) + translation
    raw_xyz[~pos_valid] = np.nan
    xyz_by_stage = dict(raw=raw_xyz, smoothed=smooth_xyz(time, raw_xyz, pos_valid))
    joint_center = joints[:, [7, 10]].mean(axis=1) + translation
    joint_center[~pos_valid] = np.nan
    joint_center_by_stage = dict(raw=joint_center, smoothed=smooth_xyz(time, joint_center, pos_valid))
    raw_r, rotation_valid, diagnostics = compose_joint_frames(official, np.asarray(basis_payload['C_mano_to_gripper'], float))
    rotations = dict(raw=raw_r, smoothed=smooth_rotations(time, raw_r, rotation_valid))
    geometric_rotations = dict(raw=hand['rotation'], smoothed=filtered_rotation(time, hand['rotation'], hand['rotation_valid'], SIGMA, GAP))
    raw_q, raw_rpy, raw_unwrapped = encodings(raw_r, rotation_valid, time)
    valid = pos_valid & rotation_valid
    action_valid = valid & aperture_valid
    raw_t = make_transform(raw_xyz, raw_r, valid)
    raw_pstep, raw_pspeed, _ = position_steps(time, raw_xyz, pos_valid)
    raw_rstep, raw_rspeed, _ = rotation_steps(time, raw_r, valid)
    invalid = np.full(n, '', dtype='<U200')
    for i in range(n):
        reasons = []
        if not pos_valid[i]: reasons.append('invalid_fused_fingertip_position')
        if not diagnostics['mano_source_rotation_valid'][i]: reasons.append('invalid_MANO_rotation_source')
        if diagnostics['orientation_midpoint_ambiguous'][i]: reasons.append('near_pi_joint_midpoint_ambiguous')
        if not aperture_valid[i]: reasons.append('invalid_binary_aperture')
        invalid[i] = ';'.join(reasons)
    out.mkdir(parents=True, exist_ok=False)
    results, reports = {}, []
    for stage in STAGES:
        xyz, rotation = xyz_by_stage[stage], rotations[stage]
        transform = make_transform(xyz, rotation, valid)
        q, rpy, unwrapped = encodings(rotation, rotation_valid, time)
        relative = np.full_like(transform, np.nan)
        if valid.any(): relative[valid] = np.linalg.inv(transform[np.flatnonzero(valid)[0]]) @ transform[valid]
        a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
        a7[action_valid] = np.c_[xyz[action_valid], unwrapped[action_valid], closure[action_valid]]
        a10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
        pstep, pspeed, pstep_valid = position_steps(time, xyz, pos_valid)
        rstep, rspeed, step_valid = rotation_steps(time, rotation, valid)
        md = metadata(ep, stage, before, basis_payload, operation)
        md['left_rotation_reflection'] = 'Q_camera_left=S@Q_canonical_right@S; R_left=S@Q_mid@C_right@diag(1,1,-1)' if operation == 'left' else 'none'
        md['frames'] = n
        data = {k: official[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
        data.update(time_s=time.copy(), zed_host_timestamp_unix_ns=host_ns.copy(),
            T_camera_gripper=transform, position_camera_m=xyz.copy(), position_valid=pos_valid.copy(),
            rotation_valid=rotation_valid.copy(), aperture_valid=aperture_valid.copy(), valid=valid.copy(),
            action_valid=action_valid.copy(), comparison_valid=action_valid.copy(), invalid_reason=invalid.copy(),
            source_hand_front_of_camera=hand['front'].copy(), source_hand_present=hand['present'].copy(),
            source_keypoints_camera_m=joints.copy(), hand_pinch_ratio=hand['pinch_ratio'].copy(),
            hand_pinch_distance_m=hand['pinch_distance_m'].copy(), hand_palm_length_m=hand['palm_length_m'].copy(),
            gripper_open_fraction=opening.copy(), gripper_closure_fraction=closure.copy(),
            quaternion_xyzw=q, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
            action_camera_xyz_rpy_closure=a7, action_camera_10d_closure=a10,
            delta_time_s=np.r_[np.nan, np.diff(time)], step_valid=step_valid, position_step_valid=pstep_valid,
            translation_step_m=pstep, rotation_step_deg=rstep, translation_speed_m_s=pspeed, angular_speed_deg_s=rspeed,
            camera_name=np.asarray('zed_left'), hand=np.asarray(operation), robot_base_calibrated=np.asarray(False),
            metadata_json=np.asarray(json.dumps(md, ensure_ascii=False)), rotation_matrix=rotation.copy(),
            translation_offset_m=translation.copy(), position_source=fused['position_source'].copy(),
            selected_joint_ids=SELECTED.copy(), selected_joint_names=SELECTED_NAMES.copy(),
            fused_selected_joints_camera_m=fused_joints[:, SELECTED].copy(),
            T_camera_gripper_raw=raw_t.copy(), T_first_gripper=relative,
            quaternion_raw_xyzw=raw_q.copy(), rpy_raw_xyz_rad=raw_rpy.copy(), rpy_raw_xyz_unwrapped_rad=raw_unwrapped.copy(),
            rotation_step_raw_deg=raw_rstep.copy(), angular_speed_raw_deg_s=raw_rspeed.copy(),
            source_rotation_step_unchecked_deg=raw_rstep.copy(),
            smoothing_rotation_change_deg=angle_difference(raw_r, rotation, rotation_valid),
            orientation_change_from_v2_deg=angle_difference(geometric_rotations[stage], rotation, rotation_valid & hand['rotation_valid']),
            raw_position_camera_m=raw_xyz.copy(), source_joint_center_camera_m=joints[:, SELECTED].mean(axis=1),
            translation_step_raw_m=raw_pstep.copy(), translation_speed_raw_m_s=raw_pspeed.copy(),
            smoothing_translation_change_m=np.linalg.norm(xyz - raw_xyz, axis=1),
            reference_joint_ids=REFERENCE.copy(), reference_joint_names=REFERENCE_NAMES.copy(),
            fused_reference_joints_camera_m=fused_joints[:, REFERENCE].copy(),
            grasp_state_raw=raw_grasp.copy(), grasp_state_smoothed_pass1=pass1.copy(), grasp_state=grasp.copy(),
            grasp_state_binary=grasp.copy(), grasp_valid=aperture_valid.copy(),
            position_change_from_v4_m=np.linalg.norm(xyz - joint_center_by_stage[stage], axis=1),
            **{k: v.copy() for k, v in diagnostics.items()})
        assert len(data) == 90, f'V5 compatible schema changed: {len(data)} arrays'
        write_variant(out, stage, data)
        results[stage] = data
        reports.append(dict(variant=f'wilor_v5_{stage}', frames=n, valid_actions=int(action_valid.sum()),
            array_count=len(data), translation_step_mm=stats(pstep * 1000), rotation_step_deg=stats(rstep)))
    raw = results['raw']
    comparison_keys = ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'camera_matrix', 'position_valid', 'selected_joint_ids', 'selected_joint_names',
        'fused_selected_joints_camera_m', 'reference_joint_ids', 'reference_joint_names',
        'fused_reference_joints_camera_m', 'source_joint_center_camera_m', 'translation_offset_m', 'position_source', 'grasp_valid')
    comp = {key: raw[key].copy() for key in comparison_keys}
    comp.update(thumb_tip_camera_m=fused_joints[:, 0], thumb_ip_camera_m=fused_joints[:, 7],
        index_tip_camera_m=fused_joints[:, 1], index_dip_camera_m=fused_joints[:, 10], raw_position_camera_m=raw_xyz)
    for stage in STAGES:
        comp.update({f'v5_{stage}_xyz_m': results[stage]['position_camera_m'],
            f'{stage}_rotation_matrix': results[stage]['rotation_matrix'],
            f'gripper_open_{stage}': opening.copy(), f'grasp_state_{stage}': grasp.copy(),
            f'{stage}_action_valid': action_valid.copy(), f'{stage}_rotation_valid': rotation_valid.copy()})
    comp['metadata_json'] = np.asarray(json.dumps(dict(episode=ep.name, pose_version=5, source_sha256=before,
        method='Direct V5 reconstruction without historical intermediate exports', gripper_mode='binary'), ensure_ascii=False))
    np.savez_compressed(out / 'center_comparison.npz', **comp)
    assert before == hashes(source_paths), 'Cached inference inputs changed during export'
    report = dict(episode=ep.name, frames=n, source_sha256=before, variants=reports,
        operation_hand=operation, operating_hand_present=int(official['output_present'][:, slot].sum()), valid_actions=int(action_valid.sum()),
        position_sources={str(k): int(v) for k, v in zip(*np.unique(fused['position_source'], return_counts=True))},
        output_sha256=hashes([p for p in out.iterdir() if p.is_file()]))
    write_json(out / 'summary.json', report)
    return report


def historical_parity(v5_root, reference_root, episodes, output_path):
    reports = []
    for ep in episodes:
        for stage in STAGES:
            actual_path = v5_root / ep.name / f'wilor_v5_{stage}.npz'
            reference_path = reference_root / ep.name / actual_path.name
            actual, reference = load(actual_path), load(reference_path)
            assert set(actual) == set(reference), f'Historical schema mismatch: {ep.name}/{stage}'
            fields = []
            for key in sorted(set(actual) - {'metadata_json', 'invalid_reason'}):
                a, b = actual[key], reference[key]
                assert a.shape == b.shape and a.dtype == b.dtype, key
                np.testing.assert_allclose(a, b, rtol=0, atol=2e-12, equal_nan=True, err_msg=key) if a.dtype.kind in 'fc' else np.testing.assert_array_equal(a, b, err_msg=key)
                fields.append(dict(field=key, byte_equal=a.tobytes() == b.tobytes(),
                    maximum_absolute_error=float(np.max(np.abs(a[np.isfinite(a)] - b[np.isfinite(b)]))) if a.dtype.kind in 'fc' and np.isfinite(a).any() else 0.))
            reports.append(dict(episode=ep.name, stage=stage, frames=len(actual['time_s']),
                reference_sha256=sha(reference_path), reconstructed_sha256=sha(actual_path),
                checked_arrays=len(fields), byte_equal_arrays=sum(row['byte_equal'] for row in fields), fields=fields))
    result = dict(status='passed', comparison='Historical reviewed V5 versus direct cached-inference V5',
        floating_absolute_tolerance=2e-12, excluded_fields={'metadata_json': 'Truthful direct-input provenance differs',
            'invalid_reason': 'Direct pipeline names invalid components without referring to absent historical versions'}, variants=reports)
    write_json(output_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'our_data/work_v6/episodes')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'our_data/processed_v6')
    parser.add_argument('--basis-json', type=Path, default=ROOT / 'scripts/wilor_v3_orientation_basis.json')
    parser.add_argument('--episode', action='append', help='Restrict to one episode; repeat for several')
    parser.add_argument('--resume', action='store_true', help='Reuse completed outputs only after source/output SHA verification')
    parser.add_argument('--parity-reference', type=Path, help='Compare every direct V5 numeric/source array against a historical V5 root')
    args = parser.parse_args()
    for path in (args.data_root, args.output_root, args.basis_json): path.resolve().relative_to(ROOT)
    episodes = [args.data_root / name for name in args.episode] if args.episode else sorted(p.parent for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    if not episodes: parser.error('No completed cached WiLoR/Sapiens2-fusion episodes')
    for ep in episodes:
        for name in INPUT_NAMES:
            if not (ep / name).is_file(): parser.error(f'Missing input: {ep / name}')
    basis_payload = json.loads(args.basis_json.read_text())
    basis = np.asarray(basis_payload['C_mano_to_gripper'], float)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(basis), 1, rtol=0, atol=1e-12)
    v5_root, v6_root = args.output_root / 'v5_reference', args.output_root / 'trajectories'
    v5_root.mkdir(parents=True, exist_ok=True)
    v6_root.mkdir(parents=True, exist_ok=True)
    basis_target = v5_root / 'orientation_basis.json'
    if basis_target.exists(): assert basis_target.read_bytes() == args.basis_json.read_bytes()
    else: basis_target.write_bytes(args.basis_json.read_bytes())
    reports = []
    for ep in episodes:
        out5, out6 = v5_root / ep.name, v6_root / ep.name
        if out5.exists():
            if not args.resume: parser.error(f'Output exists; use --resume to verify completed output: {out5}')
            previous = json.loads((out5 / 'summary.json').read_text())
            for rel, value in previous['source_sha256'].items(): assert sha(ROOT / rel) == value, f'Changed source: {rel}'
            for rel, value in previous['output_sha256'].items(): assert sha(ROOT / rel) == value, f'Changed V5 export: {rel}'
            report5 = previous
        else: report5 = build_v5(ep, out5, args.basis_json, basis_payload)
        if out6.exists():
            if not args.resume: parser.error(f'Output exists; use --resume: {out6}')
            report6 = json.loads((out6 / 'summary.json').read_text())
            for rel, value in report6['source_sha256'].items(): assert sha(ROOT / rel) == value, f'Changed V6 input: {rel}'
            for row in report6['variants']:
                for ext, value in row['output_sha256'].items(): assert sha(out6 / (row['variant'] + ext)) == value
            assert sha(out6 / 'comparison.npz') == report6['comparison_sha256']
        else: report6 = export_v6_episode(out5, v5_root, v6_root, args.data_root)
        reports.append(dict(episode=ep.name, frames=report5['frames'], v5=report5, v6=report6))
        print(f'{ep.name}: {report5["frames"]} frames; valid {report5["valid_actions"]}; held {len(report6["held_frames"])}', flush=True)
    if args.parity_reference:
        historical_parity(v5_root, args.parity_reference, episodes, args.output_root / 'historical_parity.json')
    summary = dict(status='processed', episodes=reports, episode_count=len(reports),
        unique_frames=sum(row['frames'] for row in reports), trajectory_variants=2 * len(reports),
        trajectory_files=6 * len(reports), binary_gripper=True, hold_duration_frames=1,
        source_root=str(args.data_root.resolve()), v5_reference=str(v5_root.resolve()), trajectories=str(v6_root.resolve()),
        fixed_orientation_basis_sha256=sha(args.basis_json), robot_base_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root / 'summary.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'episodes'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
