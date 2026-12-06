#!/usr/bin/env python3
"""V5: fused thumb/index fingertip center and inherited distal-link attitude.

Read the current binary-gripper V4 baseline.  XYZ alone is redefined, while
corresponding-stage attitude, binary grasp labels and their diagnostics remain
byte-identical.  No model inference, depth sampling or hardware action occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from make_continuous_gripper_trajectories import load, plain, smooth_scalar, write_json

ROOT = Path(__file__).resolve().parents[1]
SIGMA, SUPPORT, MAX_GAP = .1, .3, .2
SELECTED = np.asarray([0, 1], dtype=np.int32)
NAMES = np.asarray(['thumb_tip', 'index_tip'])
REFERENCE = np.asarray([0, 7, 1, 10], dtype=np.int32)
REFERENCE_NAMES = np.asarray(['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP'])
POSITION_FIELDS = {
    'position_camera_m', 'raw_position_camera_m', 'source_joint_center_camera_m',
    'T_camera_gripper', 'T_camera_gripper_raw', 'T_first_gripper',
    'action_camera_xyz_rpy_closure', 'action_camera_10d_closure',
    'translation_step_m', 'translation_speed_m_s', 'translation_step_raw_m',
    'translation_speed_raw_m_s', 'smoothing_translation_change_m',
    'position_change_from_v3_m', 'selected_joint_ids', 'selected_joint_names',
    'fused_selected_joints_camera_m', 'metadata_json',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keyed_hashes(paths):
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(count=int(len(a)), p50=float(np.median(a)), p95=float(np.percentile(a, 95)),
                maximum=float(a.max())) if len(a) else dict(count=0)


def make_transform(position, rotation, valid):
    result = np.full((len(position), 4, 4), np.nan)
    result[valid] = np.eye(4)
    result[valid, :3, :3] = rotation[valid]
    result[valid, :3, 3] = position[valid]
    return result


def position_steps(time, xyz, valid):
    dt = np.r_[np.nan, np.diff(time)]
    mask = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= MAX_GAP)
    step = np.full(len(time), np.nan)
    ids = np.flatnonzero(mask)
    step[ids] = np.linalg.norm(xyz[ids] - xyz[ids - 1], axis=1)
    speed = np.full(len(time), np.nan)
    speed[mask] = step[mask] / dt[mask]
    return step, speed, mask


def save_variant(out, stage, baseline, raw_baseline, xyz, raw_xyz, source_center,
                 selected, references, translation, position_source, source_hashes):
    data = {k: v.copy() for k, v in baseline.items() if k != 'position_change_from_v3_m'}
    time = data['time_s']
    n = len(time)
    position_valid = data['position_valid']
    rotation_valid = data['rotation_valid']
    aperture_valid = data['aperture_valid']
    valid = position_valid & rotation_valid
    action_valid = valid & aperture_valid
    for key, expected in (('valid', valid), ('action_valid', action_valid), ('comparison_valid', action_valid)):
        np.testing.assert_array_equal(data[key], expected)
    rotation = data['rotation_matrix']
    transform = make_transform(xyz, rotation, valid)
    raw_transform = make_transform(raw_xyz, raw_baseline['rotation_matrix'], raw_baseline['valid'])
    relative = np.full_like(transform, np.nan)
    if valid.any():
        relative[valid] = np.linalg.inv(transform[np.flatnonzero(valid)[0]]) @ transform[valid]
    action7 = np.full((n, 7), np.nan)
    action10 = np.full((n, 10), np.nan)
    closure = data['gripper_closure_fraction']
    action7[action_valid] = np.c_[xyz[action_valid], data['rpy_xyz_unwrapped_rad'][action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    for key in ('gripper_open_fraction', 'gripper_closure_fraction'):
        assert set(np.unique(data[key][aperture_valid])).issubset({0., 1.}), key
    np.testing.assert_array_equal(closure[aperture_valid], data['grasp_state'][aperture_valid])
    step, speed, step_valid = position_steps(time, xyz, position_valid)
    raw_step, raw_speed, raw_step_valid = position_steps(time, raw_xyz, position_valid)
    np.testing.assert_array_equal(step_valid, baseline['position_step_valid'])
    np.testing.assert_array_equal(step_valid, raw_step_valid)
    metadata = json.loads(str(baseline['metadata_json']))
    for key in ('v1_source_variant', 'v2_source_variant', 'v3_source_variant',
                'source_pose_variant', 'pose_source_metadata_json'):
        metadata.pop(key, None)
    metadata.update(
        schema_version=6, pose_version=5, version='v5_fingertip_center_binary_gripper',
        variant=f'wilor_v5_{stage}', stage=stage,
        v4_source_variant=f'wilor_v4_{stage}_binary', source_sha256=source_hashes,
        position_source='WiLoR thumb/index fingertip geometric midpoint plus exact saved final four-anchor depth-fuse translation',
        position_definition='(WiLoR right thumb_tip[0] + index_tip[1])/2 + saved translation_offset_m, then independent V5 XYZ-only smoothing for smoothed stage',
        selected_joint_order='WiLoR MPS21, right-hand slot 1, zero-based',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=NAMES.tolist(),
        reference_joint_ids=REFERENCE.tolist(), reference_joint_names=REFERENCE_NAMES.tolist(),
        reference_joints_scope='Four raw fused joints for distal-bone visualization only; not the V5 position averaging set',
        reference_center='Current binary V4 corresponding-stage center uses thumb_IP[7],index_DIP[10] mean before its own XYZ smoothing',
        center_scope='Geometric midpoint of thumb/index fingertip skeleton landmarks; not measured contact, physical gripper thickness or TCP',
        geometry_policy='One exact saved rigid translation for every joint; original WiLoR relative shape/scale retained',
        fusion_policy='Reuse exact saved sapiens2_depth_fused_actions final translation, including palm_depth and trusted tip_depth branches; no depth sampling or fusion threshold changes',
        position_smoothing='none' if stage == 'raw' else 'Independent normalized time-domain Gaussian of V5 raw XYZ; sigma=.1s,support=+/- .3s,gap=.2s; no addition of raw offsets to V4 smoothed XYZ',
        orientation_definition='Fingertip/distal-link orientation proxy: thumb fingertip inherits global MANO thumb-IP (15), index fingertip inherits global MANO index-DIP (3); shortest camera-frame SO(3) midpoint followed by the same fixed neutral MANO-to-HumanEgo gripper basis; exactly corresponding-stage V4 orientation',
        fingertip_orientation_policy='MANO fingertips are terminal landmarks with no independent rotation parameter; distal-link rotations are inherited, not separately estimated fingertip-joint rotations',
        orientation_aperture_policy='All corresponding-stage current binary V4 rotation, quaternion, RPY, binary grasp/open/closure and rotation diagnostics copied byte-for-byte; no recomputation or second temporal filter',
        aperture_definition='Saved original HumanEgo/WiLoR final binary grasp_state; exact current V4 control sequence',
        temporal_filter='No additional filtering of V5 raw XYZ or copied V4 raw attitude/binary grasp' if stage == 'raw' else 'V5 raw XYZ independently Gaussian-filtered; V4 smoothed attitude and original binary grasp copied without another filter',
        translation_filter='none' if stage == 'raw' else 'Normalized time-domain Gaussian average of V5 raw XYZ',
        sigma_s=0. if stage == 'raw' else SIGMA, support_s=0. if stage == 'raw' else SUPPORT,
        max_gap_s=MAX_GAP, offline_future_frames_used=stage != 'raw',
        raw_definition='Fingertip midpoint + saved upstream fusion translation, no new XYZ temporal filter; V4 raw distal-link attitude and final HumanEgo binary grasp retained',
        endpoint_policy='Truncated and renormalized weights; no crossing invalid samples or >200ms gaps; no frame dropping or interpolation',
        diagnostic_joint_frames='All selected/reference joint positions and MANO orientation diagnostics are raw fused/source geometry in both stages; not individually smoothed',
        relative_transform_definition='T_first_gripper=inverse(first valid V5 T_camera_gripper)@V5 T_camera_gripper within this stage; no world/base calibration',
        invalid_policy='Every captured frame retained; invalid full transform/action NaN; valid individual components retained; masks identical to corresponding current binary V4',
        gripper_switch_policy='Binary action last column/open/closure preserved from V4; center geometry and orientation do not depend on the 0/1 control label',
        accuracy_note='This changes the virtual center to fingertip midpoint. Fingertips and inherited distal-link attitudes are geometric proxies; no physical contact, TCP or robot-base calibration is established; smoothness does not prove pose accuracy.')
    data.update(
        position_camera_m=xyz, raw_position_camera_m=raw_xyz,
        source_joint_center_camera_m=source_center,
        T_camera_gripper=transform, T_camera_gripper_raw=raw_transform,
        T_first_gripper=relative,
        action_camera_xyz_rpy_closure=action7, action_camera_10d_closure=action10,
        translation_step_m=step, translation_speed_m_s=speed,
        translation_step_raw_m=raw_step, translation_speed_raw_m_s=raw_speed,
        smoothing_translation_change_m=np.linalg.norm(xyz - raw_xyz, axis=1),
        position_change_from_v4_m=np.linalg.norm(xyz - baseline['position_camera_m'], axis=1),
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        fused_selected_joints_camera_m=selected,
        reference_joint_ids=REFERENCE, reference_joint_names=REFERENCE_NAMES,
        fused_reference_joints_camera_m=references,
        translation_offset_m=translation, position_source=position_source,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    preserved = sorted(set(baseline) - POSITION_FIELDS)
    for key in preserved:
        np.testing.assert_array_equal(data[key], baseline[key])
        assert data[key].dtype == baseline[key].dtype and data[key].tobytes() == baseline[key].tobytes(), key
    for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
        assert data[key][:, 3:].tobytes() == baseline[key][:, 3:].tobytes(), key
    stem = out / f'wilor_v5_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad',
        'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad',
        'grasp_state', 'grasp_state_binary', 'grasp_valid', 'grasp_state_raw', 'grasp_state_smoothed_pass1',
        'gripper_open_fraction', 'gripper_closure_fraction', 'position_source', 'invalid_reason',
        'joint_pair_geodesic_angle_deg', 'orientation_midpoint_ambiguous', 'orientation_change_from_v2_deg',
        'position_change_from_v4_m', 'smoothing_translation_change_m']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i in range(n):
            row = plain([data['frame_index'][i], data['timestamp_unix_ns'][i], data['zed_image_timestamp_ns'][i],
                data['zed_host_timestamp_unix_ns'][i], time[i], position_valid[i], rotation_valid[i], aperture_valid[i],
                valid[i], action_valid[i], data['comparison_valid'][i], *xyz[i], *data['quaternion_xyzw'][i],
                *data['rpy_xyz_rad'][i], *data['rpy_xyz_unwrapped_rad'][i],
                data['grasp_state'][i], data['grasp_state_binary'][i], data['grasp_valid'][i],
                data['grasp_state_raw'][i], data['grasp_state_smoothed_pass1'][i],
                data['gripper_open_fraction'][i], closure[i], position_source[i], data['invalid_reason'][i],
                data['joint_pair_geodesic_angle_deg'][i], data['orientation_midpoint_ambiguous'][i],
                data['orientation_change_from_v2_deg'][i], data['position_change_from_v4_m'][i],
                data['smoothing_translation_change_m'][i]])
            writer.writerow(row)
            record = dict(zip(columns, row))
            for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
                record[key] = str(int(data[key][i]))
            record['T_camera_gripper'] = plain(transform[i])
            record['action_camera_xyz_rpy_closure'] = plain(action7[i])
            record['action_camera_10d_closure'] = plain(action10[i])
            records.append(record)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=records))
    return data, dict(variant=stem.name, frames=n, valid_positions=int(position_valid.sum()),
        valid_rotations=int(rotation_valid.sum()), valid_actions=int(action_valid.sum()),
        invalid_frame_indices=data['frame_index'][~action_valid],
        preserved_from_v4_fields=preserved, v4_attitude_binary_grasp='bitwise_equal',
        center_shift_from_v4_mm=stats(data['position_change_from_v4_m'] * 1000),
        translation_step_mm=stats(step * 1000), translation_speed_m_s=stats(speed),
        smoothing_translation_change_mm=stats(data['smoothing_translation_change_m'] * 1000),
        binary_grasp_counts={str(k): int(v) for k, v in zip(*np.unique(data['grasp_state'], return_counts=True))},
        output_sha256={ext: sha(stem.with_suffix(ext)) for ext in ('.npz', '.csv', '.json')})


def extract_episode(ep, v4_root, output_root):
    source_paths = [ep / 'sapiens2_depth_fused_actions.npz', ep / 'hand_pose_wilor_official.npz']
    v4ep = v4_root / ep.name
    source_paths.extend(v4ep / f'wilor_v4_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json'))
    source_hashes = keyed_hashes(source_paths)
    fused, official = [load(path) for path in source_paths[:2]]
    baselines = {stage: load(v4ep / f'wilor_v4_{stage}.npz') for stage in ('raw', 'smoothed')}
    raw = baselines['raw']
    for baseline in baselines.values():
        for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
            np.testing.assert_array_equal(baseline[key], fused[key])
            np.testing.assert_array_equal(baseline[key], official[key])
        np.testing.assert_array_equal(baseline['time_s'], raw['time_s'])
        assert str(baseline['camera_name']) == str(fused['camera_name']) == str(official['camera_name']) == 'zed_left'
        assert str(baseline['hand']) == str(fused['hand']) == 'right'
        assert not bool(baseline['robot_base_calibrated']) and not bool(fused['robot_base_calibrated'])
        assert json.loads(str(baseline['metadata_json']))['gripper_mode'] == 'binary'
        for key in ('grasp_state', 'grasp_state_binary', 'grasp_valid', 'grasp_state_raw', 'grasp_state_smoothed_pass1',
                    'gripper_open_fraction', 'gripper_closure_fraction'):
            assert baseline[key].tobytes() == raw[key].tobytes(), key
        np.testing.assert_array_equal(baseline['grasp_state'], fused['grasp_state'])
    joints = official['keypoints_camera_m'][:, 1].astype(float)
    np.testing.assert_array_equal(joints, fused['keypoints_wilor_camera_m'])
    translation = fused['translation_offset_m'].copy()
    fused_joints = joints + translation[:, None, :]
    np.testing.assert_array_equal(fused_joints, fused['keypoints_fused_camera_m'])
    for baseline in baselines.values():
        np.testing.assert_array_equal(baseline['translation_offset_m'], translation)
        np.testing.assert_array_equal(baseline['position_source'], fused['position_source'])
    selected, references = fused_joints[:, SELECTED], fused_joints[:, REFERENCE]
    np.testing.assert_array_equal(raw['selected_joint_ids'], np.asarray([7, 10]))
    np.testing.assert_array_equal(raw['fused_selected_joints_camera_m'], fused_joints[:, [7, 10]])
    np.testing.assert_allclose(fused_joints[:, [7, 10]].mean(axis=1), raw['position_camera_m'], rtol=0, atol=1e-14)
    source_center = joints[:, SELECTED].mean(axis=1)
    xyz = source_center + translation
    position_valid = raw['position_valid'] & official['output_present'][:, 1] & np.isfinite(selected).all(axis=(1, 2))
    np.testing.assert_array_equal(position_valid, raw['position_valid'])
    np.testing.assert_array_equal(position_valid, baselines['smoothed']['position_valid'])
    xyz[~position_valid] = np.nan
    xyz_smooth = np.stack([smooth_scalar(raw['time_s'], xyz[:, j], position_valid, SIGMA, MAX_GAP) for j in range(3)], axis=1)
    expected_v4_smooth = np.stack([smooth_scalar(raw['time_s'], raw['position_camera_m'][:, j], position_valid, SIGMA, MAX_GAP) for j in range(3)], axis=1)
    np.testing.assert_array_equal(expected_v4_smooth, baselines['smoothed']['position_camera_m'])
    out = output_root / ep.name
    out.mkdir(parents=True, exist_ok=False)
    outputs, variants = {}, []
    for stage, position in (('raw', xyz), ('smoothed', xyz_smooth)):
        data, report = save_variant(out, stage, baselines[stage], raw, position, xyz, source_center,
            selected, references, translation, fused['position_source'], source_hashes)
        outputs[stage] = data
        variants.append(report)
    comp = {key: raw[key].copy() for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
        'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix', 'position_valid')}
    for stage in ('raw', 'smoothed'):
        comp[f'v4_{stage}_xyz_m'] = baselines[stage]['position_camera_m']
        comp[f'v5_{stage}_xyz_m'] = outputs[stage]['position_camera_m']
        comp[f'{stage}_rotation_matrix'] = outputs[stage]['rotation_matrix']
        comp[f'gripper_open_{stage}'] = outputs[stage]['gripper_open_fraction']
        comp[f'grasp_state_{stage}'] = outputs[stage]['grasp_state']
        comp[f'{stage}_action_valid'] = outputs[stage]['action_valid']
        comp[f'v4_{stage}_action_valid'] = baselines[stage]['action_valid']
        comp[f'{stage}_rotation_valid'] = outputs[stage]['rotation_valid']
        comp[f'{stage}_center_shift_m'] = outputs[stage]['position_camera_m'] - baselines[stage]['position_camera_m']
    comp.update(selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        fused_selected_joints_camera_m=selected,
        reference_joint_ids=REFERENCE, reference_joint_names=REFERENCE_NAMES,
        fused_reference_joints_camera_m=references,
        thumb_tip_camera_m=references[:, 0], thumb_ip_camera_m=references[:, 1],
        index_tip_camera_m=references[:, 2], index_dip_camera_m=references[:, 3],
        source_joint_center_camera_m=source_center, raw_position_camera_m=xyz,
        translation_offset_m=translation, position_source=fused['position_source'], grasp_valid=raw['grasp_valid'])
    comp_meta = dict(schema_version=6, episode=ep.name, source_sha256=source_hashes,
        selected_joint_order='WiLoR MPS21, right-hand slot 1, zero-based',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=NAMES.tolist(),
        reference_joint_ids=REFERENCE.tolist(), reference_joint_names=REFERENCE_NAMES.tolist(),
        center_v4='mean thumb_IP[7],index_DIP[10] + saved translation, independently filtered in smoothed stage',
        center_v5='mean thumb_tip[0],index_tip[1] + exact saved translation, independently filtered in smoothed stage',
        stage_policy='V4/V5 corresponding-stage R and original final HumanEgo binary grasp are byte-identical; V5 smoothed XYZ filtered from V5 raw, never offsetting V4 smoothed XYZ',
        orientation_policy='Fingertips lack independent MANO rotations and inherit thumb-IP/index-DIP distal-link rotations; midpoint proxy therefore equals corresponding-stage V4 orientation',
        selected_joints_scope='Raw fused fingertip geometry shared as reference; not temporally filtered',
        reference_joints_scope='Four distal-bone endpoints for visualization only, not V5 position averaging set',
        translation='Exact saved final four-anchor depth-fuse translation; retains palm_depth and trusted tip_depth branches',
        gripper_mode='binary', grasp_convention='1=closed,0=open,-1=invalid',
        sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=MAX_GAP,
        robot_base_calibrated=False, actual_robot_commands_sent=False)
    comp['metadata_json'] = np.asarray(json.dumps(comp_meta, ensure_ascii=False))
    comparison_path = out / 'center_comparison.npz'
    np.savez_compressed(comparison_path, **comp)
    summary = dict(episode=ep.name, frames=len(xyz), variants=variants,
        source_sha256=source_hashes, comparison_sha256=sha(comparison_path),
        raw_center_shift_mm=variants[0]['center_shift_from_v4_mm'],
        smoothed_center_shift_mm=variants[1]['center_shift_from_v4_mm'],
        position_sources={str(key): int(value) for key, value in zip(*np.unique(fused['position_source'], return_counts=True))})
    write_json(out / 'summary.json', summary)
    assert keyed_hashes(source_paths) == source_hashes, 'An original or binary V4 source changed'
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--v4-root', type=Path, default=ROOT / 'new_data/wilor_binary_gripper_v2_v3_v4/v4')
    parser.add_argument('--orientation-basis', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v4/orientation_basis.json')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v5')
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Output already exists; choose an independent output directory to preserve previous results')
    episodes = sorted(path.parent for path in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz')
        if (args.v4_root / path.parent.name / 'wilor_v4_raw.npz').is_file())
    if not episodes:
        parser.error('No matching saved fused and current binary V4 episodes')
    preserved_paths = []
    for ep in episodes:
        preserved_paths.extend([ep / 'sapiens2_depth_fused_actions.npz', ep / 'hand_pose_wilor_official.npz'])
        preserved_paths.extend(args.v4_root / ep.name / f'wilor_v4_{stage}{ext}' for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json'))
    if args.orientation_basis.is_file():
        preserved_paths.append(args.orientation_basis)
    before = keyed_hashes(preserved_paths)
    args.output_root.mkdir(parents=True, exist_ok=False)
    write_json(args.output_root / 'source_preservation_before.json', before)
    if args.orientation_basis.is_file():
        (args.output_root / 'orientation_basis.json').write_bytes(args.orientation_basis.read_bytes())
    reports = [extract_episode(ep, args.v4_root, args.output_root) for ep in episodes]
    after = keyed_hashes(preserved_paths)
    assert before == after, 'A preserved source or binary V4 file changed during V5 extraction'
    write_json(args.output_root / 'source_preservation.json', dict(status='passed', files=len(before),
        before_sha256=before, after_sha256=after, original_and_v4_files_unchanged=True))
    summary = dict(method='WiLoR V5: thumb/index fingertip center + V4 inherited distal-link orientation and binary grasp',
        episodes=reports, unique_frames=sum(report['frames'] for report in reports),
        valid_actions_by_variant={f'wilor_v5_{stage}': sum(next(variant for variant in report['variants'] if variant['variant']==f'wilor_v5_{stage}')['valid_actions'] for report in reports) for stage in ('raw', 'smoothed')},
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        source_preservation_files=len(before), source_preservation_status='passed',
        orientation_equivalence_to_v4='Exact same-stage copied rotation; terminal fingertip landmarks inherit their distal-link rotation',
        gripper_mode='binary', grasp_convention='1=closed,0=open,-1=invalid',
        robot_base_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root / 'summary.json', summary)
    (args.output_root / 'README.md').write_text('''# WiLoR 四锚点深度融合 V5：指尖中心位姿＋HumanEgo 二值开合

V5位置改为右手拇指、食指指尖的3D中点：对官方WiLoR MPS21右手槽1的点0与1求均值，再加旧sapiens2_depth_fused_actions.npz保存的最终translation_offset_m。所有21融合点均逐元素核对。原四掌部锚点最终融合的355帧palm_depth、7帧可信tip_depth分支保持原样，不重新采深度或改变融合阈值。

MANO指尖是末端标志点，没有独立旋转参数；拇指指尖继承拇指IP末节旋转，食指指尖继承食指DIP末节旋转。因此V5的指尖位姿采用这两个末节的旋转测地线中点，姿态与当前二值V4对应stage完全相同，并非额外估计一个指尖关节旋转。MANO旋转仍是thumbIP15=G@H[12]@H[13]@H[14]与indexDIP3=G@H[0]@H[1]@H[2]在相机系的最短SO(3)中点，再右乘原固定中立MANO→夹爪基准。所有R、quaternion、RPY和旋转诊断逐字节复制V4。

开合继续使用HumanEgo原始最终二值grasp_state：1闭合、0张开；open=1-grasp_state；closure=grasp_state。raw与smoothed共享完全相同的最终二值序列，不再平滑开合，不重新阈值化。原始和第一遍滤波标签只是诊断。有效二值只含0/1，invalid标签-1、无效浮点NaN/JSON null。7D和10D动作末列是grasp_state。

raw XYZ不新增滤波。smoothed XYZ从V5 raw独立做σ100ms、±300ms的归一化时间域高斯平滑，不跨无效或>200ms间隔，不在V4 smooth上添加raw偏移。姿态保留对应V4 raw/smoothed，不再二次平滑。仅重算位置、T_camera_gripper/T_camera_gripper_raw/T_first_gripper、7D/10D动作的前三列、平移步长/速度与位置平滑差。移除过时position_change_from_v3_m，改存position_change_from_v4_m。有效掩码不变。

三段共362源帧，每段wilor_v5_raw与wilor_v5_smoothed各NPZ/CSV/JSON，共6套18文件。center_comparison.npz给出V4/V5各stage XYZ、共享姿态及二值开合、原始融合指尖和IP/DIP骨段参考点、内参与平移。selected_joint_ids=[0,1]仅两个指尖；reference_joint_ids=[0,7,1,10]仅绘骨段，不参与位置平均。骨架编号不等于MANO旋转编号。所有独立骨架与MANO诊断为raw参考，即使在smoothed文件中也未逐点滤波。

source_joint_center_camera_m是未加平移的模型指尖中点；raw_position_camera_m是加原平移后的V5 raw中心。XYZ为ZED左目光学相机系X右/Y下/Z前、单位米；quaternion为xyzw；RPY为外旋xyz弧度。7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,grasp_binary]；10D=[x,y,z,R00,R01,R10,R11,R20,R21,grasp_binary]。NPZ纳秒时间戳是整数、CSV整数文本、JSON纳秒时间戳字符串；非有限值null。每个捕获帧保留。

source_preservation_before.json和source_preservation.json记录提取前后原始官方/fused输入、当前二值V4十八文件与orientation_basis.json的SHA256，校验未变。V5独立输出，历史版本未修改。此中心和末节姿态是几何代理，尚未标定真实夹爪TCP、夹爪厚度或机器人基座；无真值证明更准确，未发送机器人控制指令。

复现：preours/.egoforce_env/bin/python scripts/extract_wilor_four_anchor_v5.py --output-root 新独立目录
只需numpy/scipy、scripts/make_continuous_gripper_trajectories.py及保存的官方WiLoR、四锚点融合、当前二值V4结果；无需模型推理。
''', encoding='utf-8')
    print(json.dumps(plain(summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
