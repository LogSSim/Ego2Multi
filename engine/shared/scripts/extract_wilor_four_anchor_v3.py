#!/usr/bin/env python3
"""Keep v2 XYZ/opening and average thumb-IP/index-DIP MANO orientations.

The two local joint rotations are first composed through their MANO parent
chains into the same ZED camera frame.  Their shortest SO(3) geodesic midpoint
is expressed in one fixed neutral MANO-to-HumanEgo gripper basis.  No measured
frame or v2 motion is used to fit that constant basis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_continuous_gripper_trajectories import load, plain, rotation_encodings, valid_segments, write_json

ROOT = Path(__file__).resolve().parents[1]
SIGMA = .1
SUPPORT = .3
MAX_GAP = .2
AMBIGUITY_DEG = 179.
MANO_JOINT_IDS = np.asarray([15, 3], dtype=np.int32)
MANO_JOINT_NAMES = np.asarray(['thumb_IP', 'index_DIP'])
MANO_LOCAL_CHAINS = np.asarray([[12, 13, 14], [0, 1, 2]], dtype=np.int32)
PRESERVED_FIELDS = (
    'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
    'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix',
    'position_camera_m', 'position_valid', 'aperture_valid',
    'gripper_open_fraction', 'gripper_closure_fraction',
    'translation_offset_m', 'position_source',
    'selected_joint_ids', 'selected_joint_names', 'fused_selected_joints_camera_m',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(count=int(len(a)), minimum=float(a.min()), p50=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max())) if len(a) else dict(count=0)


def angle_difference(a, b, valid):
    angle = np.full(len(a), np.nan)
    ids = np.flatnonzero(valid & np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=(1, 2)))
    if len(ids):
        angle[ids] = np.rad2deg(Rotation.from_matrix(a[ids].transpose(0, 2, 1) @ b[ids]).magnitude())
    return angle


def rotation_steps(time, rotation, valid):
    dt = np.r_[np.nan, np.diff(time)]
    step_valid = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= MAX_GAP)
    angle = np.full(len(time), np.nan)
    ids = np.flatnonzero(step_valid)
    if len(ids):
        angle[ids] = np.rad2deg(Rotation.from_matrix(rotation[ids-1].transpose(0, 2, 1) @ rotation[ids]).magnitude())
    speed = np.full(len(time), np.nan)
    speed[step_valid] = angle[step_valid] / dt[step_valid]
    return angle, speed, step_valid


def smooth_rotations(time, rotation, valid):
    result = np.full_like(rotation, np.nan, dtype=float)
    for segment in valid_segments(valid, time, MAX_GAP):
        for i in segment:
            ids = segment[np.abs(time[segment] - time[i]) <= SUPPORT + 1e-12]
            weights = np.exp(-.5 * ((time[ids] - time[i]) / SIGMA)**2)
            result[i] = Rotation.from_matrix(rotation[ids]).mean(weights=weights).as_matrix()
    return result


def project_so3(matrices):
    u, _, vt = np.linalg.svd(matrices)
    correction = np.tile(np.eye(3), (len(matrices), 1, 1))
    correction[:, 2, 2] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def compose_joint_frames(official, basis):
    from hand_selection import operation_hand
    hand, slot = operation_hand(official)
    global_source = official['mano_global_orient'][:, slot, 0].copy()
    pose_source = official['mano_hand_pose'][:, slot].copy()
    global_rotation = global_source.astype(float)
    pose = pose_source.astype(float)
    n = len(global_rotation)
    source_finite = np.isfinite(global_rotation).all(axis=(1, 2)) & np.isfinite(pose).all(axis=(1, 2, 3))
    source_valid = official['output_present'][:, slot] & source_finite
    unprojected = np.full((n, 2, 3, 3), np.nan)
    for k, chain in enumerate(MANO_LOCAL_CHAINS):
        r = global_rotation.copy()
        for j in chain:
            r = r @ pose[:, j]
        if hand == 'left':
            # Saved MANO parameters describe the horizontally flipped crop.
            # Conjugation maps local and camera axes into the reflected hand.
            reflection = np.diag([-1., 1., 1.])
            r = reflection @ r @ reflection
        unprojected[:, k] = r
    orthogonality_error = np.full((n, 2), np.nan)
    determinants = np.full((n, 2), np.nan)
    ids = np.flatnonzero(source_finite)
    if len(ids):
        check = unprojected[ids]
        orthogonality_error[ids] = np.max(np.abs(check.transpose(0, 1, 3, 2) @ check - np.eye(3)), axis=(2, 3))
        determinants[ids] = np.linalg.det(check)
    source_valid &= (orthogonality_error < 1e-4).all(axis=1) & (np.abs(determinants - 1) < 1e-4).all(axis=1)
    projected = np.full_like(unprojected, np.nan)
    ids = np.flatnonzero(source_valid)
    if len(ids):
        projected[ids] = project_so3(unprojected[ids].reshape(-1, 3, 3)).reshape(-1, 2, 3, 3)
    projection_change = np.linalg.norm(projected - unprojected, axis=(2, 3))
    pair_angle = np.full(n, np.nan)
    midpoint = np.full((n, 3, 3), np.nan)
    ambiguous = np.zeros(n, bool)
    if len(ids):
        a, b = projected[ids, 0], projected[ids, 1]
        relative = Rotation.from_matrix(a.transpose(0, 2, 1) @ b)
        pair_angle[ids] = np.rad2deg(relative.magnitude())
        ambiguous[ids] = pair_angle[ids] >= AMBIGUITY_DEG
        good = ~ambiguous[ids]
        midpoint[ids[good]] = a[good] @ Rotation.from_rotvec(.5 * relative.as_rotvec()[good]).as_matrix()
    rotation_valid = source_valid & ~ambiguous
    result = midpoint @ basis
    common = projected @ basis
    diagnostics = dict(
        mano_global_orient_source=global_source,
        mano_hand_pose_source=pose_source,
        mano_orientation_joint_ids=MANO_JOINT_IDS,
        mano_orientation_joint_names=MANO_JOINT_NAMES,
        mano_orientation_local_chain_ids=MANO_LOCAL_CHAINS,
        mano_joint_global_rotation_camera_unprojected=unprojected,
        mano_joint_global_rotation_camera=projected,
        thumb_ip_global_rotation_camera=projected[:, 0],
        index_dip_global_rotation_camera=projected[:, 1],
        thumb_ip_common_gripper_rotation_camera=common[:, 0],
        index_dip_common_gripper_rotation_camera=common[:, 1],
        raw_joint_geodesic_midpoint_rotation_camera=midpoint,
        mano_rest_to_gripper_rotation=basis,
        mano_source_rotation_valid=source_valid,
        mano_fk_orthogonality_error=orthogonality_error,
        mano_fk_determinant=determinants,
        mano_so3_projection_frobenius_change=projection_change,
        joint_pair_geodesic_angle_deg=pair_angle,
        orientation_midpoint_ambiguous=ambiguous,
        orientation_midpoint_ambiguity_threshold_deg=np.asarray(AMBIGUITY_DEG),
        source_rotation_unchecked=result.copy(),
    )
    return result, rotation_valid, diagnostics


def make_transform(position, rotation, valid):
    t = np.full((len(position), 4, 4), np.nan)
    t[valid] = np.eye(4)
    t[valid, :3, :3] = rotation[valid]
    t[valid, :3, 3] = position[valid]
    return t


def export_variant(out, ep, stage, baseline, raw_baseline, rotation, raw_rotation,
                   rotation_valid, diagnostics, source_hashes, basis_payload):
    data = {k: v.copy() for k, v in baseline.items()}
    # The old fields described geometric MCP/wrist axes and physical sign
    # changes.  They must not be inherited as provenance of a MANO midpoint.
    for k in ('source_rotation_unchecked', 'source_rotation_step_unchecked_deg',
              'frame_sign_corrected', 'frame_geometry_degenerate'):
        data.pop(k, None)
    xyz = data['position_camera_m']
    time = data['time_s']
    n = len(time)
    pvalid, av = data['position_valid'], data['aperture_valid']
    valid = pvalid & rotation_valid
    action_valid = valid & av
    transform = make_transform(xyz, rotation, valid)
    raw_valid = raw_baseline['position_valid'] & rotation_valid
    raw_transform = make_transform(raw_baseline['position_camera_m'], raw_rotation, raw_valid)
    rotation_t = make_transform(np.zeros((n, 3)), rotation, rotation_valid)
    raw_rotation_t = make_transform(np.zeros((n, 3)), raw_rotation, rotation_valid)
    quat, rpy, unwrapped = rotation_encodings(rotation_t, rotation_valid, time, MAX_GAP)
    raw_quat, raw_rpy, raw_unwrapped = rotation_encodings(raw_rotation_t, rotation_valid, time, MAX_GAP)
    relative = np.full_like(transform, np.nan)
    if valid.any():
        relative[valid] = np.linalg.inv(transform[np.flatnonzero(valid)[0]]) @ transform[valid]
    action7 = np.full((n, 7), np.nan)
    action10 = np.full((n, 10), np.nan)
    closure = data['gripper_closure_fraction']
    action7[action_valid] = np.c_[xyz[action_valid], unwrapped[action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    dt = np.r_[np.nan, np.diff(time)]
    position_step_valid = pvalid & np.r_[False, pvalid[:-1]] & (dt > 0) & (dt <= MAX_GAP)
    pstep = np.full(n, np.nan)
    ids = np.flatnonzero(position_step_valid)
    pstep[ids] = np.linalg.norm(xyz[ids] - xyz[ids-1], axis=1)
    pspeed = np.full(n, np.nan)
    pspeed[position_step_valid] = pstep[position_step_valid] / dt[position_step_valid]
    rstep, rspeed, step_valid = rotation_steps(time, rotation, valid)
    raw_rstep, raw_rspeed, _ = rotation_steps(time, raw_rotation, raw_valid)
    invalid = np.full(n, '', dtype='<U200')
    for i in range(n):
        reasons = []
        if not pvalid[i]: reasons.append('invalid_v2_position')
        if not diagnostics['mano_source_rotation_valid'][i]: reasons.append('invalid_MANO_rotation_source')
        if diagnostics['orientation_midpoint_ambiguous'][i]: reasons.append('near_pi_joint_midpoint_ambiguous')
        if not av[i]: reasons.append('invalid_v2_aperture')
        invalid[i] = ';'.join(reasons)
    change_v2 = angle_difference(baseline['rotation_matrix'], rotation, rotation_valid & baseline['rotation_valid'])
    smoothing_change = angle_difference(raw_rotation, rotation, rotation_valid)
    metadata = json.loads(str(baseline['metadata_json']))
    metadata.update(
        schema_version=3, version='v3_distal_segment_center_and_joint_orientation_midpoint',
        variant=f'wilor_v3_{stage}', stage=stage,
        v2_source_variant=f'wilor_v2_{stage}', source_sha256=source_hashes,
        model_source_field='mano_global_orient and mano_hand_pose, right-hand slot 1',
        position_source='Exact saved v2 stage XYZ; no additional depth fusion or position smoothing',
        position_definition='Exact corresponding v2 position_camera_m: distal-segment four-point center plus saved four-anchor depth-fuse translation',
        position_smoothing='Already performed by v2 for smoothed stage; copied byte-for-byte, not rerun',
        aperture_definition='Exact corresponding v2 continuous opening/closure; copied byte-for-byte, not rerun',
        orientation_definition='Camera-frame geodesic midpoint of global MANO thumb-IP (15) and index-DIP (3), followed by one fixed neutral MANO-to-HumanEgo gripper basis on the right',
        orientation_fk='thumb_IP=G@H[12]@H[13]@H[14]; index_DIP=G@H[0]@H[1]@H[2]; H indices zero-based mano_hand_pose; right hand, no reflection or additional hands_mean',
        orientation_midpoint='Qthumb@Exp(0.5*Log(Qthumb.T@Qindex)); shortest SO(3) geodesic; never average Euler angles or parent-relative rotations',
        orientation_basis='orientation_basis.json: fixed beta=0, zero-pose right MANO rest MCP/wrist frame; not fitted to any observed frame or v2 trajectory',
        orientation_basis_derivation=basis_payload['basis_derivation'],
        orientation_basis_matrix=diagnostics['mano_rest_to_gripper_rotation'].tolist(),
        orientation_validity='Official right-hand present; source matrices finite and FK orthogonality/determinant errors <1e-4; joint pair angle <179deg',
        orientation_midpoint_ambiguity_threshold_deg=AMBIGUITY_DEG,
        orientation_source_projection='Small float32 FK roundoff projected to nearest proper SO(3) with SVD determinant correction after complete FK composition; unprojected matrices and correction norms retained',
        orientation_aperture_policy='XYZ and opening/closure exactly match corresponding v2 stage; all rotation-derived fields recomputed from v3; no physical rotation sign flips or aperture-dependent frame switch',
        rotation_filter='none' if stage == 'raw' else 'Normalized time-domain Gaussian weighted quaternion chordal mean on SO(3), scipy Rotation.mean; no Euler smoothing',
        temporal_filter='No added filter on raw MANO midpoint' if stage == 'raw' else 'V3 raw rotations filtered independently; XYZ/opening copied from v2 smoothed',
        sigma_s=0. if stage == 'raw' else SIGMA, support_s=0. if stage == 'raw' else SUPPORT,
        max_gap_s=MAX_GAP, offline_future_frames_used=stage != 'raw',
        endpoint_policy='Truncated, renormalized Gaussian; no crossing invalid samples or >200ms gaps; no frame dropping or interpolation',
        validity='valid=position_valid&rotation_valid; action_valid=valid&aperture_valid; comparison_valid=action_valid; rotation encodings remain available for independently valid rotation components',
        quaternion_sign_policy='Adjacent quaternion representations may change sign for numerical continuity; no physical rotation is flipped or aligned to v2',
        relative_transform_definition='T_first_gripper=inverse(first valid T_camera_gripper)@T_camera_gripper within this stage; no world/base calibration',
        diagnostic_joint_frames='Saved joint frames, MANO parameters, and pair angles are raw source diagnostics in both stages; they are not individually smoothed',
        invalid_policy='Every captured frame retained; invalid full transform/action NaN; independent XYZ/opening retained exactly from v2',
        accuracy_note='This is a different virtual orientation proxy, not physical fingertip contact, gripper thickness, TCP or robot-base calibration. Smaller temporal steps do not establish pose accuracy.')
    data.update(
        rotation_matrix=rotation, rotation_valid=rotation_valid.copy(),
        T_camera_gripper=transform, T_camera_gripper_raw=raw_transform,
        T_first_gripper=relative, valid=valid, action_valid=action_valid,
        comparison_valid=action_valid.copy(), invalid_reason=invalid,
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
        quaternion_raw_xyzw=raw_quat, rpy_raw_xyz_rad=raw_rpy, rpy_raw_xyz_unwrapped_rad=raw_unwrapped,
        action_camera_xyz_rpy_closure=action7, action_camera_10d_closure=action10,
        delta_time_s=dt, step_valid=step_valid, position_step_valid=position_step_valid,
        translation_step_m=pstep, translation_speed_m_s=pspeed,
        rotation_step_deg=rstep, angular_speed_deg_s=rspeed,
        rotation_step_raw_deg=raw_rstep, angular_speed_raw_deg_s=raw_rspeed,
        source_rotation_step_unchecked_deg=raw_rstep,
        smoothing_rotation_change_deg=smoothing_change,
        orientation_change_from_v2_deg=change_v2,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)), **diagnostics)
    for k in PRESERVED_FIELDS:
        np.testing.assert_array_equal(data[k], baseline[k])
        assert data[k].dtype == baseline[k].dtype and data[k].tobytes() == baseline[k].tobytes(), k
    stem = out / f'wilor_v3_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad',
        'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad',
        'gripper_open_fraction', 'gripper_closure_fraction', 'position_source', 'invalid_reason',
        'joint_pair_geodesic_angle_deg', 'orientation_midpoint_ambiguous', 'orientation_change_from_v2_deg']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i in range(n):
            row = plain([data['frame_index'][i], data['timestamp_unix_ns'][i], data['zed_image_timestamp_ns'][i],
                data['zed_host_timestamp_unix_ns'][i], time[i], pvalid[i], rotation_valid[i], av[i], valid[i],
                action_valid[i], action_valid[i], *xyz[i], *quat[i], *rpy[i], *unwrapped[i],
                data['gripper_open_fraction'][i], closure[i], data['position_source'][i], invalid[i],
                data['joint_pair_geodesic_angle_deg'][i], data['orientation_midpoint_ambiguous'][i], change_v2[i]])
            writer.writerow(row)
            record = dict(zip(columns, row))
            for k in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
                record[k] = str(int(data[k][i]))
            record['T_camera_gripper'] = plain(transform[i])
            record['action_camera_xyz_rpy_closure'] = plain(action7[i])
            record['action_camera_10d_closure'] = plain(action10[i])
            records.append(record)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=records))
    return data, dict(variant=stem.name, frames=n, valid_positions=int(pvalid.sum()),
        valid_rotations=int(rotation_valid.sum()), valid_actions=int(action_valid.sum()),
        invalid_frame_indices=data['frame_index'][~action_valid],
        v2_xyz_opening='bitwise_equal', orientation_change_from_v2_deg=stats(change_v2),
        rotation_step_deg=stats(rstep), angular_speed_deg_s=stats(rspeed),
        smoothing_rotation_change_deg=stats(smoothing_change),
        output_sha256={ext: sha(stem.with_suffix(ext)) for ext in ('.npz', '.csv', '.json')})


def extract_episode(ep, v2_root, out_root, basis_path, basis_payload, basis):
    v2ep = v2_root / ep.name
    paths = [ep / 'hand_pose_wilor_official.npz', v2ep / 'center_comparison.npz']
    paths.extend(v2ep / f'wilor_v2_{stage}{ext}' for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json'))
    paths.append(basis_path)
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    official = load(paths[0])
    old_comparison = load(paths[1])
    baselines = {stage: load(v2ep / f'wilor_v2_{stage}.npz') for stage in ('raw', 'smoothed')}
    raw = baselines['raw']
    for b in baselines.values():
        for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
            np.testing.assert_array_equal(b[k], official[k])
        np.testing.assert_array_equal(b['time_s'], raw['time_s'])
        assert str(b['camera_name']) == 'zed_left' and str(b['hand']) == 'right'
        assert not bool(b['robot_base_calibrated'])
    rotation, rotation_valid, diagnostics = compose_joint_frames(official, basis)
    smoothed_rotation = smooth_rotations(raw['time_s'], rotation, rotation_valid)
    out = out_root / ep.name
    out.mkdir(parents=True, exist_ok=False)
    outputs, variants = {}, []
    for stage, r in (('raw', rotation), ('smoothed', smoothed_rotation)):
        data, report = export_variant(out, ep, stage, baselines[stage], raw, r, rotation,
            rotation_valid, diagnostics, source_hashes, basis_payload)
        outputs[stage] = data
        variants.append(report)
    comp = {k: raw[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
        'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix', 'selected_joint_ids', 'selected_joint_names',
        'fused_selected_joints_camera_m', 'translation_offset_m', 'position_source', 'position_valid')}
    for k in ('thumb_segment_midpoint_camera_m', 'index_segment_midpoint_camera_m'):
        comp[k] = old_comparison[k].copy()
    for stage in ('raw', 'smoothed'):
        comp[f'v2_{stage}_xyz_m'] = baselines[stage]['position_camera_m']
        comp[f'v3_{stage}_xyz_m'] = outputs[stage]['position_camera_m']
        comp[f'v2_{stage}_rotation_matrix'] = baselines[stage]['rotation_matrix']
        comp[f'v3_{stage}_rotation_matrix'] = outputs[stage]['rotation_matrix']
        comp[f'v2_{stage}_action_valid'] = baselines[stage]['action_valid']
        comp[f'v3_{stage}_action_valid'] = outputs[stage]['action_valid']
        comp[f'gripper_open_{stage}'] = baselines[stage]['gripper_open_fraction']
        comp[f'{stage}_rotation_valid'] = outputs[stage]['rotation_valid']
        comp[f'{stage}_orientation_change_from_v2_deg'] = outputs[stage]['orientation_change_from_v2_deg']
        comp[f'v2_{stage}_rotation_step_deg'] = baselines[stage]['rotation_step_deg']
        comp[f'v3_{stage}_rotation_step_deg'] = outputs[stage]['rotation_step_deg']
    comparison_metadata = dict(schema_version=3, episode=ep.name, source_sha256=source_hashes,
        position_and_opening='V2 and V3 corresponding stages are bitwise identical',
        orientation='V2 MCP/wrist frame versus V3 thumb-IP/index-DIP MANO global rotation geodesic midpoint in fixed neutral gripper basis',
        diagnostic_joint_frames='All joint frames/MANO parameters are RAW source diagnostics, including when shown beside smoothed output',
        sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=MAX_GAP,
        robot_base_calibrated=False, actual_robot_commands_sent=False)
    comp.update(diagnostics)
    comp['metadata_json'] = np.asarray(json.dumps(comparison_metadata, ensure_ascii=False))
    comparison_path = out / 'orientation_comparison.npz'
    np.savez_compressed(comparison_path, **comp)
    summary = dict(episode=ep.name, frames=len(rotation), variants=variants,
        source_sha256=source_hashes, comparison_sha256=sha(comparison_path),
        joint_pair_geodesic_angle_deg=stats(diagnostics['joint_pair_geodesic_angle_deg']),
        ambiguous_frames=int(diagnostics['orientation_midpoint_ambiguous'].sum()),
        source_invalid_frames=int((~diagnostics['mano_source_rotation_valid']).sum()),
        so3_projection_frobenius_change=stats(diagnostics['mano_so3_projection_frobenius_change']))
    write_json(out / 'summary.json', summary)
    for p in paths:
        assert sha(p) == source_hashes[str(p.relative_to(ROOT))], f'Source changed: {p}'
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--v2-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v2')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v3')
    parser.add_argument('--basis-json', type=Path, default=ROOT / 'scripts/wilor_v3_orientation_basis.json')
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Output already exists; choose a new output root to preserve previous results')
    basis_payload = json.loads(args.basis_json.read_text())
    basis = np.asarray(basis_payload['C_mano_to_gripper'], dtype=float)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(basis), 1, rtol=0, atol=1e-12)
    episodes = sorted(p.parent for p in args.data_root.glob('episode_*/hand_pose_wilor_official.npz')
                      if (args.v2_root / p.parent.name / 'wilor_v2_raw.npz').is_file())
    if not episodes:
        parser.error('No matching saved official/v2 episodes')
    args.output_root.mkdir(parents=True, exist_ok=False)
    (args.output_root / 'orientation_basis.json').write_bytes(args.basis_json.read_bytes())
    reports = []
    for ep in episodes:
        report = extract_episode(ep, args.v2_root, args.output_root, args.basis_json, basis_payload, basis)
        reports.append(report)
        print(json.dumps(plain(report), ensure_ascii=False), flush=True)
    summary = dict(method='WiLoR V3: exact V2 XYZ/opening + MANO thumb-IP/index-DIP global orientation midpoint',
        episodes=reports, unique_frames=sum(r['frames'] for r in reports),
        valid_actions_by_variant={f'wilor_v3_{s}': sum(next(v for v in r['variants'] if v['variant']==f'wilor_v3_{s}')['valid_actions'] for r in reports) for s in ('raw', 'smoothed')},
        ambiguous_frames=sum(r['ambiguous_frames'] for r in reports),
        basis_sha256=sha(args.basis_json),
        robot_base_calibrated=False, physical_gripper_thickness_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root / 'summary.json', summary)
    (args.output_root / 'README.md').write_text('''# WiLoR 四锚点深度融合 V3：末节中心＋关节姿态中点

V3与V2严格对应：每段raw/smoothed的XYZ、连续open/closure及位置有效性逐字节复制对应V2；只替换姿态，重新计算所有姿态编码、变换、动作和角速度。没有重新运行深度融合、没有重采样或删帧。

这里的“倒数第二关节”是拇指IP（MANO15）与食指DIP（MANO3）。WiLoR保存的是父关节相对旋转，不能直接平均。右手第1槽中，先做FK：Qthumb=G H12 H13 H14；Qindex=G H0 H1 H2（H为mano_hand_pose零基索引）。两者均在ZED左目相机系，再取最短SO(3)测地线中点Qmid=Qthumb Exp(0.5 Log(Qthumb^T Qindex))。不对欧拉角求均值。

输出R=Qmid C，C是一次性固定的MANO零形状零姿态MCP/腕部基准，轴定义与V2一致。orientation_basis.json保存全部16个中立关节及常数，可独立重建；该常数没有按第一帧或任何实测轨迹拟合，也没有逐帧拉回V2。两个关节使用同一个C；原始/转换后的关节坐标系均保存在NPZ供检查。浮点FK的小误差投影到SO(3)，原矩阵及修正量保留。若两关节差角≥179°，中点方向不唯一或不稳，该帧姿态判无效；没有人工翻转物理姿态维持连续。

raw不额外平滑旋转；smoothed从V3 raw旋转独立计算σ100ms、前后300ms的高斯加权四元数弦均值，不平滑欧拉角，不跨无效或>200ms间隔。XYZ和开合直接复用V2各stage，不再滤一次。关节诊断数组始终是raw源输出，不代表独立关节已平滑。

每段wilor_v3_raw、wilor_v3_smoothed两套NPZ/CSV/JSON；orientation_comparison.npz包含V2/V3 raw/smoothed R和共享XYZ/open，及原始关节姿态诊断。NPZ整数ns；CSV整数文本；JSON纳秒时间戳为字符串、非有限值为null。

XYZ：ZED左目光学相机系（X右、Y下、Z前），米。四元数xyzw；RPY外旋xyz弧度；矩阵或四元数适合控制接口，unwrapped RPY仅为导出/检查。T_camera_gripper映射虚拟夹爪坐标到相机。7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure]；10D=[x,y,z,R00,R01,R10,R11,R20,R21,closure]。open=0闭合/1张开，closure=1-open；开合仍是未标定物理量程的相对几何代理。

V3是不同的虚拟姿态定义，尚无真值能证明比V2更准确；手指弯曲也会改变此姿态。真实夹爪厚度、TCP与相机到机器人基座尚未标定；没有发送机器人控制指令。v1/v2及原始源文件均保留。
''', encoding='utf-8')


if __name__ == '__main__':
    main()
