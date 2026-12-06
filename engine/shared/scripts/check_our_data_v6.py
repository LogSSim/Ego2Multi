#!/usr/bin/env python3
"""Independent dynamic batch QA for the captured policy_data V6 export.

The exporter is never imported. V5 positions, Gaussian filtering, MANO FK,
quaternion midpoint and Markley rotation filtering are recalculated from saved
inference. V6 is then checked against exact stage-matched V5 row selection.
Missing/invalid model observations are retained and reported, not filled.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import check_wilor_four_anchor_v3 as qa3
import check_wilor_four_anchor_v5 as qa5
import check_wilor_four_anchor_v6 as qa6
from hand_selection import operation_hand, reflected_gripper_basis

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('raw', 'smoothed')
GAP = .2


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def same(a, b, label):
    np.testing.assert_array_equal(a, b, err_msg=label)


def close(a, b, label, tolerance=2e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance, err_msg=label)


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def runs(mask, ids):
    result, current = [], []
    for index, good in zip(ids, mask):
        if good:
            current.append(int(index))
        elif current:
            result.append(dict(first=current[0], last=current[-1], count=len(current)))
            current = []
    if current:
        result.append(dict(first=current[0], last=current[-1], count=len(current)))
    return result


def provenance(arrays, cache):
    md = json.loads(str(arrays['metadata_json']))
    for rel, expected in md['source_sha256'].items():
        path = ROOT / rel
        actual = cache.setdefault(str(path), sha(path))
        assert actual == expected, 'Metadata provenance digest ' + rel
    return md['source_sha256']


def independent_orientation(official, basis):
    hand, slot = operation_hand(official)
    local = np.concatenate((official['mano_global_orient'][:, slot], official['mano_hand_pose'][:, slot]), axis=1).astype(float)
    n = len(local)
    finite = np.isfinite(local).all(axis=(1, 2, 3))
    fk = qa3.global_fk(local)
    selected = fk[:, [15, 3]]
    if hand == 'left':
        reflection = np.diag([-1., 1., 1.])
        selected = reflection @ selected @ reflection
        basis = reflected_gripper_basis(basis)
    ortho, det = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    ids = np.flatnonzero(finite)
    if len(ids):
        ortho[ids] = np.max(np.abs(selected[ids].transpose(0, 1, 3, 2) @ selected[ids] - np.eye(3)), axis=(2, 3))
        det[ids] = np.linalg.det(selected[ids])
    source_valid = official['output_present'][:, slot].astype(bool) & finite
    source_valid &= (ortho < 1e-4).all(axis=1) & (np.abs(det - 1) < 1e-4).all(axis=1)
    projected = np.full_like(selected, np.nan)
    ids = np.flatnonzero(source_valid)
    if len(ids):
        projected[ids] = qa3.proper_projection(selected[ids].reshape(-1, 3, 3)).reshape(-1, 2, 3, 3)
    angle = np.full(n, np.nan)
    ambiguous = np.zeros(n, bool)
    midpoint = np.full((n, 3, 3), np.nan)
    if len(ids):
        a, b = projected[ids, 0], projected[ids, 1]
        angle[ids] = np.degrees(Rotation.from_matrix(a.transpose(0, 2, 1) @ b).magnitude())
        ambiguous[ids] = angle[ids] >= 179.
        good = ids[~ambiguous[ids]]
        if len(good):
            midpoint[good] = qa3.independent_midpoint(projected[good, 0], projected[good, 1])
    return midpoint @ basis, source_valid & ~ambiguous, {
        'mano_joint_global_rotation_camera_unprojected': selected,
        'mano_joint_global_rotation_camera': projected,
        'thumb_ip_global_rotation_camera': projected[:, 0],
        'index_dip_global_rotation_camera': projected[:, 1],
        'thumb_ip_common_gripper_rotation_camera': projected[:, 0] @ basis,
        'index_dip_common_gripper_rotation_camera': projected[:, 1] @ basis,
        'raw_joint_geodesic_midpoint_rotation_camera': midpoint,
        'mano_rest_to_gripper_rotation': basis,
        'mano_source_rotation_valid': source_valid,
        'mano_fk_orthogonality_error': ortho,
        'mano_fk_determinant': det,
        'mano_so3_projection_frobenius_change': np.linalg.norm(projected - selected, axis=(2, 3)),
        'joint_pair_geodesic_angle_deg': angle,
        'orientation_midpoint_ambiguous': ambiguous,
    }


def sparse_orientation_boundaries(basis):
    official = dict(mano_global_orient=np.broadcast_to(np.eye(3), (4, 2, 1, 3, 3)).copy(),
                    mano_hand_pose=np.broadcast_to(np.eye(3), (4, 2, 15, 3, 3)).copy(),
                    output_present=np.ones((4, 2), bool))
    official['output_present'][1, 1] = False
    official['mano_hand_pose'][2, 1, 0] = Rotation.from_rotvec([0., 0., np.pi]).as_matrix()
    r, valid, _ = independent_orientation(official, basis)
    same(valid, [True, False, False, True], 'Sparse source and near-pi midpoint invalidity')
    filtered = qa3.independent_smoothing(r, valid, np.array([0., .05, .4, .45]))
    assert np.isnan(filtered[~valid]).all()
    close(filtered[valid], r[valid], 'Sparse/gap segments never bridge invalid observations')
    official['output_present'][:] = False
    r, valid, _ = independent_orientation(official, basis)
    assert not valid.any() and np.isnan(r).all()
    filtered = qa3.independent_smoothing(r, valid, np.array([0., .05, .4, .45]))
    assert np.isnan(filtered).all()
    return dict(missing_source_and_near_pi_invalidity='passed',
                invalid_and_gap_filter_boundaries='passed', all_invalid_rotation_mask='passed')


def check_pose_fields(data, raw):
    pv, rv, av = data['position_valid'], data['rotation_valid'], data['aperture_valid']
    valid, action_valid = pv & rv, pv & rv & av
    same(data['valid'], valid, 'Pose validity composition')
    same(data['action_valid'], action_valid, 'Action validity composition')
    same(data['comparison_valid'], action_valid, 'Comparison validity composition')
    xyz, rotation = data['position_camera_m'], data['rotation_matrix']
    assert np.isnan(xyz[~pv]).all() and np.isfinite(xyz[pv]).all()
    assert np.isnan(rotation[~rv]).all()
    close(data['T_camera_gripper'], qa6.transform(xyz, rotation, valid), 'Pose transform')
    close(data['T_camera_gripper_raw'], qa6.transform(raw['position_camera_m'], raw['rotation_matrix'], raw['valid']), 'Raw pose transform')
    relative = np.full_like(data['T_camera_gripper'], np.nan)
    if valid.any():
        relative[valid] = np.linalg.inv(data['T_camera_gripper'][np.flatnonzero(valid)[0]]) @ data['T_camera_gripper'][valid]
    close(data['T_first_gripper'], relative, 'First valid relative transform')
    if rv.any():
        r = rotation[rv]
        close(r.transpose(0, 2, 1) @ r, np.broadcast_to(np.eye(3), r.shape), 'R orthogonality')
        close(np.linalg.det(r), np.ones(rv.sum()), 'R determinant')
        close(Rotation.from_quat(data['quaternion_xyzw'][rv]).as_matrix(), r, 'Quaternion roundtrip')
        close(np.linalg.norm(data['quaternion_xyzw'][rv], axis=1), np.ones(rv.sum()), 'Unit quaternion')
        for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
            close(Rotation.from_euler('xyz', data[key][rv]).as_matrix(), r, key + ' roundtrip')
    for key in ('quaternion_xyzw', 'rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
        assert np.isnan(data[key][~rv]).all()
    for target, source in (('raw_position_camera_m', 'position_camera_m'),
                           ('quaternion_raw_xyzw', 'quaternion_xyzw'),
                           ('rpy_raw_xyz_rad', 'rpy_xyz_rad'),
                           ('rpy_raw_xyz_unwrapped_rad', 'rpy_xyz_unwrapped_rad')):
        same(data[target], raw[source], 'Current raw diagnostic ' + target)
    step = qa6.independently_recomputed_steps(data['time_s'], xyz, rotation, pv, valid)
    raw_step = qa6.independently_recomputed_steps(raw['time_s'], raw['position_camera_m'], raw['rotation_matrix'], raw['position_valid'], raw['valid'])
    for key, expected in step.items():
        close(data[key], expected, 'Independent ' + key, 2e-8 if 'speed_deg' in key else 2e-10)
    for key in ('translation_step_m', 'translation_speed_m_s', 'rotation_step_deg', 'angular_speed_deg_s'):
        target = key.replace('_m', '_raw_m', 1) if key.startswith('translation') else key.replace('_deg', '_raw_deg', 1)
        close(data[target], raw_step[key], 'Independent raw ' + target, 2e-8 if 'speed_deg' in key else 2e-10)
    close(data['smoothing_translation_change_m'], np.linalg.norm(xyz - raw['position_camera_m'], axis=1), 'Smoothing displacement')
    close(data['smoothing_rotation_change_deg'], qa6.angle(raw['rotation_matrix'], rotation, rv & raw['rotation_valid']), 'Smoothing rotation change', 2e-10)
    n = len(xyz)
    a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[xyz[action_valid], data['rpy_xyz_unwrapped_rad'][action_valid], data['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), data['gripper_closure_fraction'][action_valid]]
    close(data['action_camera_xyz_rpy_closure'], a7, '7D action')
    close(data['action_camera_10d_closure'], a10, '10D action')
    same(data['grasp_state'][av], data['gripper_closure_fraction'][av], 'Binary closure')
    same(1 - data['grasp_state'][av], data['gripper_open_fraction'][av], 'Binary opening complement')
    assert np.isin(data['grasp_state'][av], (0, 1)).all()
    assert not bool(data['robot_base_calibrated'])
    assert str(data['camera_name']) == 'zed_left' and str(data['hand']) in ('left', 'right')


def check_v5(ep, refs, records, basis, cache):
    official = qa6.load(ep / 'hand_pose_wilor_official.npz')
    fused = qa6.load(ep / 'sapiens2_depth_fused_actions.npz')
    hand, slot = operation_hand(official)
    assert str(fused['hand']) == hand
    for reference in refs.values():
        assert str(reference['hand']) == hand
    n = len(records)
    ids = np.asarray([row['index'] for row in records], np.int32)
    zed = np.asarray([row['zed']['image_timestamp_ns'] for row in records], np.int64)
    host = np.asarray([row['zed']['host_unix_ns'] for row in records], np.int64)
    time = (zed - zed[0]) * 1e-9
    same(ids, np.arange(n), 'Capture frame order')
    assert np.all(np.diff(zed) > 0)
    intrinsic = json.loads((ep / 'metadata.json').read_text())['cameras']['zed']['left']['K']
    for d in (official, fused, *refs.values()):
        same(d['frame_index'], ids, 'Captured frame indices')
        same(d['zed_image_timestamp_ns'], zed, 'Captured ZED exposure timestamps')
        same(d['timestamp_unix_ns'], host, 'Captured host Unix timestamps')
        same(d['camera_matrix'], intrinsic, 'Captured ZED intrinsics')
    for d in refs.values():
        same(d['time_s'], time, 'ZED-derived time_s')
        same(d['zed_host_timestamp_unix_ns'], host, 'Captured host timestamps explicit alias')
    joints = official['keypoints_camera_m'][:, slot].astype(float)
    delta = fused['translation_offset_m']
    fused_joints = joints + delta[:, None, :]
    same(fused['keypoints_wilor_camera_m'], joints, 'Fusion source WiLoR joints')
    same(fused['keypoints_fused_camera_m'], fused_joints, 'Rigid-translation depth fusion')
    pv = fused['valid'].astype(bool) & np.isfinite(fused['T_camera_gripper'][:, :3, 3]).all(axis=1)
    pv &= official['output_present'][:, slot] & np.isfinite(fused_joints[:, [0, 7, 1, 10]]).all(axis=(1, 2))
    xyz = joints[:, [0, 1]].mean(axis=1) + delta
    xyz[~pv] = np.nan
    xyz_expected = {'raw': xyz, 'smoothed': qa5.independent_gaussian(time, xyz, pv)}
    previous_joint_center = joints[:, [7, 10]].mean(axis=1) + delta
    previous_joint_center[~pv] = np.nan
    previous_centers = {'raw': previous_joint_center, 'smoothed': qa5.independent_gaussian(time, previous_joint_center, pv)}
    raw_r, rv, diagnostics = independent_orientation(official, basis)
    rotation_expected = {'raw': raw_r, 'smoothed': qa3.independent_smoothing(raw_r, rv, time)}
    needed = joints[:, [0, 1, 5, 6, 8, 11]]
    finite = official['output_present'][:, slot] & np.isfinite(needed).all(axis=(1, 2))
    palm = np.linalg.norm(joints[:, 11] - joints[:, 5], axis=1)
    pinch = np.linalg.norm(joints[:, 0] - joints[:, 1], axis=1)
    geometry_av = finite & (palm > .01) & np.isfinite(pinch)
    av = geometry_av & fused['grasp_valid'].astype(bool) & np.isin(fused['grasp_state'], (0, 1))
    ratio = np.full(n, np.nan)
    ratio[geometry_av] = pinch[geometry_av] / palm[geometry_av]
    for stage, data in refs.items():
        assert len(data) == 90
        same(data['position_valid'], pv, 'V5 position mask')
        same(data['rotation_valid'], rv, 'Independent MANO rotation mask')
        same(data['aperture_valid'], av, 'Independent binary aperture mask')
        close(data['position_camera_m'], xyz_expected[stage], 'Independent fingertip/fusion position', 2e-14)
        close(data['rotation_matrix'], rotation_expected[stage], 'Independent FK/midpoint/Markley orientation')
        close(data['position_change_from_v4_m'], np.linalg.norm(xyz_expected[stage] - previous_centers[stage], axis=1), 'IP/DIP previous-center difference', 2e-14)
        same(data['source_keypoints_camera_m'], joints, 'Raw source joints')
        same(data['fused_selected_joints_camera_m'], fused_joints[:, [0, 1]], 'Raw fused tips')
        same(data['fused_reference_joints_camera_m'], fused_joints[:, [0, 7, 1, 10]], 'Raw fused diagnostic joints')
        same(data['translation_offset_m'], delta, 'Saved fusion translation')
        same(data['position_source'], fused['position_source'], 'Saved fusion branch')
        same(data['selected_joint_ids'], [0, 1], 'Tip anatomical IDs')
        same(data['selected_joint_names'], ['thumb_tip', 'index_tip'], 'Tip anatomical names')
        same(data['reference_joint_ids'], [0, 7, 1, 10], 'Tip/distal anatomical IDs')
        same(data['reference_joint_names'], ['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP'], 'Diagnostic joint names')
        same(data['source_joint_center_camera_m'], joints[:, [0, 1]].mean(axis=1), 'Unfused fingertip center diagnostic')
        same(data['mano_global_orient_source'], official['mano_global_orient'][:, slot, 0], 'Raw MANO root parameters')
        same(data['mano_hand_pose_source'], official['mano_hand_pose'][:, slot], 'Raw MANO finger parameters')
        same(data['mano_orientation_joint_ids'], [15, 3], 'MANO distal joints')
        same(data['mano_orientation_joint_names'], ['thumb_IP', 'index_DIP'], 'MANO distal joint names')
        same(data['mano_orientation_local_chain_ids'], [[12, 13, 14], [0, 1, 2]], 'MANO distal FK chains')
        assert float(data['orientation_midpoint_ambiguity_threshold_deg']) == 179.
        close(data['source_rotation_unchecked'], raw_r, 'Unfiltered source midpoint orientation')
        close(data['source_rotation_step_unchecked_deg'], refs['raw']['rotation_step_deg'], 'Unfiltered source orientation steps', 2e-10)
        for key, expected in diagnostics.items():
            if np.asarray(expected).dtype.kind == 'b':
                same(data[key], expected, 'Independent ' + key)
            else:
                close(data[key], expected, 'Independent ' + key, 2e-10 if 'angle' in key else 2e-12)
        same(data['source_hand_present'], official['output_present'][:, slot], 'Presence mask')
        same(data['source_hand_front_of_camera'], finite & (needed[..., 2] > 0).all(axis=1), 'Front-of-camera diagnostic')
        close(data['hand_palm_length_m'], palm, 'Palm-length diagnostic')
        close(data['hand_pinch_distance_m'], pinch, 'Pinch-distance diagnostic')
        close(data['hand_pinch_ratio'], ratio, 'Pinch ratio diagnostic')
        for target, source in (('grasp_state', 'grasp_state'), ('grasp_state_binary', 'grasp_state'),
                               ('grasp_state_raw', 'grasp_state_raw'), ('grasp_state_smoothed_pass1', 'grasp_state_smoothed_pass1')):
            good = av & np.isin(fused[source], (0, 1))
            expected = np.where(good, fused[source], -1).astype(np.int8)
            same(data[target], expected, 'Saved binary observation ' + target)
        same(data['grasp_valid'], av, 'Grasp validity')
        check_pose_fields(data, refs['raw'])
        provenance(data, cache)
    return official, fused


def robust_v6_check(path, reference, raw_reference, cache):
    data = qa6.load(path)
    assert set(reference) - set(data) == qa6.REMOVED
    assert set(data) - set(reference) == qa6.ADDED
    for key in set(reference) - qa6.MUTABLE:
        qa6.bitwise(data[key], reference[key], 'Preserved V5 ' + key)
    for key in qa6.REMOVED:
        qa6.bitwise(data['source_v5_' + key], reference[key], 'Renamed source diagnostic ' + key)
    switch, hold, source = qa6.independent_hold(reference)
    _, raw_hold, raw_source = qa6.independent_hold(raw_reference)
    same(hold, raw_hold, 'Raw/smoothed hold decisions')
    for key, expected in (('gripper_switch', switch), ('pose_held_for_gripper_switch', hold), ('pose_hold_source_index', source)):
        same(data[key], expected, 'Independent ' + key)
    for key in qa6.POSE_FIELDS:
        qa6.bitwise(data[key], reference[key][source], 'Exact V5 pose row indexing ' + key)
        qa6.bitwise(data[key][~hold], reference[key][~hold], 'Nonheld pose unchanged ' + key)
        qa6.bitwise(data[key][np.flatnonzero(hold)], data[key][np.flatnonzero(hold) - 1], 'Hold previous output ' + key)
    raw = {key: raw_reference[key].copy() for key in raw_reference}
    for key in qa6.POSE_FIELDS:
        raw[key] = raw_reference[key][raw_source]
    check_pose_fields(data, raw)
    close(data['position_change_from_v5_m'], np.linalg.norm(data['position_camera_m'] - reference['position_camera_m'], axis=1), 'V5 displacement diagnostic')
    close(data['orientation_change_from_v5_deg'], qa6.angle(reference['rotation_matrix'], data['rotation_matrix'], data['rotation_valid']), 'V5 angular change diagnostic', 2e-10)
    md = json.loads(str(data['metadata_json']))
    assert md['source_v5_metadata'] == json.loads(str(reference['metadata_json']))
    assert md['hold_duration_frames'] == 1 and md['gripper_mode'] == 'binary'
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    provenance(data, cache)
    qa6.audit_exports(path, data)
    warnings = []
    if data['rotation_valid'].any():
        try:
            _, legacy_report = qa6.audit_variant(path, reference, raw_reference)
            old_check = 'passed'
        except AssertionError as exc:
            known = ('No quaternion sign flip after hold/resume', 'No artificial 2pi Euler jump after hold/resume')
            if str(exc) not in known:
                raise
            warnings.append(str(exc) + '; exact V5 representation copying and rotation roundtrip verified independently')
            old_check = 'representation_quality_warning; robust full audit passed'
    else:
        old_check = 'empty rotation mask handled by robust full audit'
    events = []
    for i in np.flatnonzero(hold):
        assert data['translation_step_m'][i] == 0.
        close(data['rotation_step_deg'][i], 0., 'Held rotation step', 2e-12)
        next_row = i + 1 if i + 1 < len(hold) else None
        if next_row is not None and not hold[next_row]:
            for key in qa6.POSE_FIELDS:
                qa6.bitwise(data[key][next_row], reference[key][next_row], 'Next non-switch row resumes V5 ' + key)
        events.append(dict(row_index=int(i), frame_index=int(data['frame_index'][i]),
            time_s=float(data['time_s'][i]), source_row_index=int(source[i]),
            previous_grasp=int(data['grasp_state'][i-1]), current_grasp=int(data['grasp_state'][i]),
            switch_translation_mm=float(data['translation_step_m'][i]*1000), switch_rotation_deg=float(data['rotation_step_deg'][i]),
            recovery_row_index=int(next_row) if next_row is not None else None,
            recovery_translation_mm=float(data['translation_step_m'][next_row]*1000) if next_row is not None else None,
            recovery_rotation_deg=float(data['rotation_step_deg'][next_row]) if next_row is not None else None))
    return data, dict(variant=path.stem, frames=len(hold), valid_actions=int(data['action_valid'].sum()),
        binary_switches=int(switch.sum()), held_frames=int(hold.sum()), events=events, legacy_generic_check=old_check,
        warnings=warnings, translation_step_mm=qa6.statistics(data['translation_step_m']*1000),
        rotation_step_deg=qa6.statistics(data['rotation_step_deg']))


def audit_episode(entry, args, source_inventory, cache, basis):
    name = entry['session_id']
    ep = args.data_root / name
    raw_ep = args.raw_root / entry['episode_relative_path']
    ref = args.v5_root / name
    out = args.v6_root / name
    input_paths = [ep / filename for filename in ('metadata.json', 'frames.jsonl', 'hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz')]
    before = {str(path.resolve().relative_to(ROOT)): sha(path) for path in input_paths}
    records = [json.loads(line) for line in (raw_ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    assert len(records) == entry['frame_files']
    for filename in ('metadata.json', 'frames.jsonl'):
        relative = entry['episode_relative_path'] + '/' + filename
        assert sha(raw_ep / filename) == source_inventory[relative]['sha256'], 'Captured source differs from remote manifest'
        assert sha(ep / filename) == sha(raw_ep / filename), 'Work copy capture metadata differs'
    refs = {stage: qa6.load(ref / f'wilor_v5_{stage}.npz') for stage in STAGES}
    official, fused = check_v5(ep, refs, records, basis, cache)
    hand, slot = operation_hand(official)
    variants, outputs = [], {}
    for stage in STAGES:
        qa5.audit_exports(ref / f'wilor_v5_{stage}.npz', refs[stage])
        outputs[stage], report = robust_v6_check(out / f'wilor_v6_{stage}.npz', refs[stage], refs['raw'], cache)
        variants.append(report)
    qa6.audit_comparison(out / 'comparison.npz', ref / 'center_comparison.npz', refs, outputs)
    after = {str(path.resolve().relative_to(ROOT)): sha(path) for path in input_paths}
    assert before == after, 'Inference/capture source modified during independent QA'
    raw = refs['raw']
    source_counts = {str(k): int(v) for k, v in zip(*np.unique(fused['position_source'], return_counts=True))}
    timestamps = raw['time_s']
    gap_rows = np.flatnonzero(np.r_[False, np.diff(timestamps) > GAP])
    files = [out / f'wilor_v6_{stage}{extension}' for stage in STAGES for extension in ('.npz', '.csv', '.json')]
    files += [out / 'comparison.npz', out / 'summary.json']
    return dict(status='passed', episode=name, source_relative_path=entry['episode_relative_path'],
        frames=len(records), source_sha256=before, output_sha256={path.name: sha(path) for path in files},
        operating_hand_present=int(official['output_present'][:, slot].sum()), position_valid=int(raw['position_valid'].sum()),
        rotation_valid=int(raw['rotation_valid'].sum()), aperture_valid=int(raw['aperture_valid'].sum()),
        ambiguous_orientation_frames=int(raw['orientation_midpoint_ambiguous'].sum()),
        valid_actions=int(raw['action_valid'].sum()), invalid_action_runs=runs(~raw['action_valid'], raw['frame_index']),
        missing_operating_hand_runs=runs(~official['output_present'][:, slot], raw['frame_index']),
        gaps_over_200ms=[{'row_index':int(i),'dt_s':float(timestamps[i]-timestamps[i-1])} for i in gap_rows],
        position_sources=source_counts, variants=variants,
        v5_step_metrics={stage: dict(translation_step_mm=qa6.statistics(data['translation_step_m']*1000),
                                    rotation_step_deg=qa6.statistics(data['rotation_step_deg'])) for stage, data in refs.items()})


def aggregate_quality(episodes):
    def maximum(values):
        values = [float(value) for value in values if value is not None and np.isfinite(value)]
        return max(values) if values else None
    sources = {}
    for episode in episodes:
        for name, count in episode['position_sources'].items():
            sources[name] = sources.get(name, 0) + count
    frames = sum(episode['frames'] for episode in episodes)
    result = dict(missing_hand_frames=frames-sum(ep['operating_hand_present'] for ep in episodes),
                  invalid_position_frames=frames-sum(ep['position_valid'] for ep in episodes),
                  invalid_orientation_frames=frames-sum(ep['rotation_valid'] for ep in episodes),
                  ambiguous_orientation_frames=sum(ep['ambiguous_orientation_frames'] for ep in episodes),
                  invalid_aperture_frames=frames-sum(ep['aperture_valid'] for ep in episodes),
                  position_sources=sources, gaps_over_200ms=sum(len(ep['gaps_over_200ms']) for ep in episodes),
                  warnings=[dict(episode=ep['episode'], variant=var['variant'], warning=warning)
                            for ep in episodes for var in ep['variants'] for warning in var['warnings']],
                  maximum_steps={})
    for stage in STAGES:
        variants = [var for ep in episodes for var in ep['variants'] if var['variant'] == 'wilor_v6_' + stage]
        events = [event for var in variants for event in var['events']]
        result['maximum_steps'][stage] = dict(
            v5_translation_mm=maximum(ep['v5_step_metrics'][stage]['translation_step_mm'].get('maximum') for ep in episodes),
            v6_translation_mm=maximum(var['translation_step_mm'].get('maximum') for var in variants),
            v5_rotation_deg=maximum(ep['v5_step_metrics'][stage]['rotation_step_deg'].get('maximum') for ep in episodes),
            v6_rotation_deg=maximum(var['rotation_step_deg'].get('maximum') for var in variants),
            held_switch_translation_mm=maximum(event['switch_translation_mm'] for event in events),
            held_switch_rotation_deg=maximum(event['switch_rotation_deg'] for event in events),
            recovery_translation_mm=maximum(event['recovery_translation_mm'] for event in events),
            recovery_rotation_deg=maximum(event['recovery_rotation_deg'] for event in events))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'our_data/work_v6/episodes')
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'our_data/raw/policy_data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'our_data/processed_v6')
    parser.add_argument('--v5-root', type=Path)
    parser.add_argument('--v6-root', type=Path)
    parser.add_argument('--source-manifest', type=Path, default=ROOT / 'our_data/transfer_source_manifest.json')
    parser.add_argument('--transfer-verification', type=Path, default=ROOT / 'our_data/transfer_verification.json')
    parser.add_argument('--source-audit', type=Path, help='Full-file SHA256 and raw NPZ CRC audit for a local source batch')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--partial', action='store_true', help='Audit finished exports now and explicitly list unfinished episodes')
    args = parser.parse_args()
    args.v5_root = args.v5_root or args.output_root / 'v5_reference'
    args.v6_root = args.v6_root or args.output_root / 'trajectories'
    args.report = args.report or args.output_root / ('independent_qa.partial.json' if args.partial else 'independent_qa.json')
    manifest = json.loads(args.source_manifest.read_text())
    assert manifest['status'] == 'passed'
    entries = manifest['episodes']
    names = [entry['session_id'] for entry in entries]
    assert len(names) == len(set(names)), 'Duplicate session IDs cannot be flattened'
    inventory = {row['path']: row for row in manifest['files']}
    _, basis, _, basis_report = qa3.audit_basis(args.v5_root / 'orientation_basis.json')
    boundary_checks = dict(position_filter=qa5.audit_filter_boundaries(), midpoint=qa3.audit_midpoint_properties(),
                           sparse_orientation=sparse_orientation_boundaries(basis), v6_hold=qa6.audit_hold_boundaries())
    completed, pending, failures, cache = [], [], [], {}
    transfer_evidence = {'status': 'not_applicable_to_fixture_manifest'}
    if args.source_audit:
        if args.source_audit.is_file():
            verification = json.loads(args.source_audit.read_text())
            good = (verification.get('status') == 'passed' and
                    verification.get('source_manifest_sha256') == sha(args.source_manifest) and
                    verification.get('file_count') == manifest['file_count'] and
                    verification.get('frame_count') == manifest['frame_count'] and
                    verification.get('all_files_sha256_checked') == manifest['file_count'] and
                    verification.get('all_frames_npz_crc_checked') == manifest['frame_count'] and
                    not verification.get('archive_failures') and
                    not verification.get('source_changes') and
                    Path(verification.get('raw_root', '')).resolve() == args.raw_root.resolve())
            transfer_evidence = dict(status='passed' if good else 'failed',
                evidence_type='full local capture SHA256 and NPZ CRC audit',
                path=str(args.source_audit.resolve()), sha256=sha(args.source_audit),
                all_file_bytes_checked_against_source_sha256=good)
            if not good:
                failures.append(dict(error='Source audit does not prove this manifest and complete raw capture bytes/CRC'))
        else:
            transfer_evidence = dict(status='pending', path=str(args.source_audit))
            if not args.partial:
                failures.append(dict(error='Final batch QA requires the supplied raw source audit'))
    elif args.source_manifest.resolve() == ROOT / 'our_data/transfer_source_manifest.json':
        if args.transfer_verification.is_file():
            verification = json.loads(args.transfer_verification.read_text())
            good = (verification['status'] == 'passed' and
                    verification['source_manifest_sha256'] == sha(args.source_manifest) and
                    verification['file_count'] == manifest['file_count'] and
                    verification['all_file_bytes_checked_against_remote_sha256'])
            transfer_evidence = dict(status='passed' if good else 'failed',
                                     path=str(args.transfer_verification), sha256=sha(args.transfer_verification))
            if not good:
                failures.append(dict(error='Transfer verification does not prove exact source-manifest bytes'))
        else:
            transfer_evidence = dict(status='pending', path=str(args.transfer_verification))
            if not args.partial:
                failures.append(dict(error='Final batch QA requires full raw-capture SHA256 transfer verification'))
    for entry in entries:
        name = entry['session_id']
        ready = (args.v5_root / name / 'summary.json').is_file() and (args.v6_root / name / 'summary.json').is_file()
        if not ready:
            pending.append(name)
            continue
        try:
            report = audit_episode(entry, args, inventory, cache, basis)
            completed.append(report)
            print(f"QA passed {name}: {report['frames']} frames, valid actions {report['valid_actions']}", flush=True)
        except Exception as exc:
            failures.append(dict(episode=name, error=str(exc), traceback=traceback.format_exc()))
            print(f'QA failed {name}: {exc}', flush=True)
    unexpected = sorted({path.name for path in args.v6_root.glob('episode_*') if path.is_dir()} - set(names))
    frame_count = sum(ep['frames'] for ep in completed)
    export_count = sum(len(list((args.v6_root / ep['episode']).glob('wilor_v6_*.*'))) for ep in completed)
    if export_count != len(completed) * 6:
        failures.append(dict(error='Expected exactly NPZ/CSV/JSON per raw and smoothed V6 variant'))
    status = 'failed' if failures or unexpected or (pending and not args.partial) else ('partial_passed' if pending else 'passed')
    result = dict(schema_version=1, status=status, generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        partial_mode=args.partial, expected_episodes=len(entries), expected_unique_frames=manifest['frame_count'],
        checked_episodes=len(completed), unique_frames=frame_count, variants=2*len(completed),
        total_variant_rows=frame_count*2, trajectory_export_files=export_count, pending_episodes=pending,
        failures=failures, unexpected_episodes=unexpected, orientation_basis=basis_report, boundary_checks=boundary_checks,
        source_manifest_sha256=sha(args.source_manifest), source_files_unchanged_during_qa=not failures,
        independent_v5_reconstruction=True, exact_v6_stage_pose_row_selection=True,
        raw_capture_full_sha256_report=str((args.source_audit or args.transfer_verification).resolve()),
        raw_capture_transfer_evidence=transfer_evidence,
        valid_actions=sum(ep['valid_actions'] for ep in completed),
        operating_hand_present=sum(ep['operating_hand_present'] for ep in completed),
        switch_count=sum(ep['variants'][0]['binary_switches'] for ep in completed),
        held_frame_count=sum(ep['variants'][0]['held_frames'] for ep in completed),
        quality=aggregate_quality(completed),
        episodes=completed, robot_base_calibrated=False, actual_robot_commands_sent=False,
        limitation='Independent consistency checks do not measure 3D/rotation accuracy or establish robot-base/TCP calibration. Single-frame V6 holds may increase the following reconnection step. Invalid observations remain invalid.')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(plain(result), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ('status','checked_episodes','unique_frames','variants','trajectory_export_files','valid_actions','switch_count','held_frame_count')}))
    return 0 if status in ('passed', 'partial_passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
