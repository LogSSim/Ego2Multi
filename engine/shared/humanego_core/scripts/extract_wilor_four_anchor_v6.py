#!/usr/bin/env python3
"""V6: hold the preceding V5 pose for one binary gripper-switch frame.

Apply the hold independently after each saved V5 raw/smoothed stage. Preserve
all other poses, binary controls, timestamps, validity and model/depth geometry.
No inference, additional smoothing, depth sampling or hardware action occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_continuous_gripper_trajectories import load, plain, write_json

ROOT = Path(__file__).resolve().parents[1]
GAP = .2
POSE_FIELDS = ('position_camera_m', 'rotation_matrix', 'quaternion_xyzw',
               'rpy_xyz_rad', 'rpy_xyz_unwrapped_rad', 'T_camera_gripper')
OLD_DIAGNOSTICS = ('position_change_from_v4_m', 'orientation_change_from_v2_deg')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(paths):
    return {p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths))}


def switch_indices(source):
    n = len(source['time_s'])
    dt = source['delta_time_s']
    grasp_ok = source['grasp_valid'] & source['aperture_valid']
    switch = np.zeros(n, bool)
    switch[1:] = (grasp_ok[1:] & grasp_ok[:-1] &
                  (source['grasp_state'][1:] != source['grasp_state'][:-1]))
    hold = switch & source['valid'] & np.r_[False, source['valid'][:-1]] & (dt > 0) & (dt <= GAP)
    indices = np.arange(n, dtype=np.int32)
    # Copy the preceding OUTPUT pose even if two switch frames are adjacent.
    for i in np.flatnonzero(hold):
        indices[i] = indices[i - 1]
    return switch, hold, indices


def angles(first, second, valid):
    out = np.full(len(first), np.nan)
    out[valid] = np.rad2deg(Rotation.from_matrix(
        first[valid].transpose(0, 2, 1) @ second[valid]).magnitude())
    return out


def steps(data):
    time, xyz, rotation = data['time_s'], data['position_camera_m'], data['rotation_matrix']
    dt = np.r_[np.nan, np.diff(time)]
    pos_mask = data['position_valid'] & np.r_[False, data['position_valid'][:-1]] & (dt > 0) & (dt <= GAP)
    pose_mask = data['valid'] & np.r_[False, data['valid'][:-1]] & (dt > 0) & (dt <= GAP)
    step, angle = np.full(len(time), np.nan), np.full(len(time), np.nan)
    ids = np.flatnonzero(pos_mask)
    step[ids] = np.linalg.norm(xyz[ids] - xyz[ids - 1], axis=1)
    ids = np.flatnonzero(pose_mask)
    angle[ids] = np.rad2deg(Rotation.from_matrix(
        rotation[ids - 1].transpose(0, 2, 1) @ rotation[ids]).magnitude())
    speed, angular = np.full(len(time), np.nan), np.full(len(time), np.nan)
    speed[pos_mask] = step[pos_mask] / dt[pos_mask]
    angular[pose_mask] = angle[pose_mask] / dt[pose_mask]
    return dict(delta_time_s=dt, position_step_valid=pos_mask, step_valid=pose_mask,
                translation_step_m=step, translation_speed_m_s=speed,
                rotation_step_deg=angle, angular_speed_deg_s=angular)


def held_pose(source, indices):
    data = {k: v.copy() for k, v in source.items() if k not in OLD_DIAGNOSTICS}
    for key in POSE_FIELDS:
        data[key] = source[key][indices].copy()
    for key in OLD_DIAGNOSTICS:
        data['source_v5_' + key] = source[key].copy()
    # Keep the exact source action encoding except its pose rows; gripper is
    # commanded at the CURRENT frame and never copied from the preceding frame.
    for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
        data[key] = source[key].copy()
        data[key][:, :-1] = source[key][indices, :-1]
    relative = np.full_like(data['T_camera_gripper'], np.nan)
    valid = data['valid']
    if valid.any():
        relative[valid] = np.linalg.inv(data['T_camera_gripper'][np.flatnonzero(valid)[0]]) @ data['T_camera_gripper'][valid]
    data['T_first_gripper'] = relative
    data.update(steps(data))
    return data


def export(out, stage, data, source, raw, switch, hold, indices, source_hashes):
    for key, raw_key in (
            ('raw_position_camera_m', 'position_camera_m'),
            ('T_camera_gripper_raw', 'T_camera_gripper'),
            ('quaternion_raw_xyzw', 'quaternion_xyzw'),
            ('rpy_raw_xyz_rad', 'rpy_xyz_rad'),
            ('rpy_raw_xyz_unwrapped_rad', 'rpy_xyz_unwrapped_rad'),
            ('translation_step_raw_m', 'translation_step_m'),
            ('translation_speed_raw_m_s', 'translation_speed_m_s'),
            ('rotation_step_raw_deg', 'rotation_step_deg'),
            ('angular_speed_raw_deg_s', 'angular_speed_deg_s')):
        data[key] = raw[raw_key].copy()
    data.update(
        smoothing_translation_change_m=np.linalg.norm(data['position_camera_m'] - raw['position_camera_m'], axis=1),
        smoothing_rotation_change_deg=angles(raw['rotation_matrix'], data['rotation_matrix'], data['rotation_valid']),
        position_change_from_v5_m=np.linalg.norm(data['position_camera_m'] - source['position_camera_m'], axis=1),
        orientation_change_from_v5_deg=angles(source['rotation_matrix'], data['rotation_matrix'], data['rotation_valid']),
        gripper_switch=switch.copy(), pose_held_for_gripper_switch=hold.copy(),
        pose_hold_source_index=indices.copy())
    source_meta = json.loads(str(source['metadata_json']))
    metadata = dict(source_meta)
    for key in ('v4_source_variant', 'reference_center', 'orientation_aperture_policy'):
        metadata.pop(key, None)
    metadata.update(
        schema_version=7, pose_version=6, version='v6_single_switch_frame_hold_binary_gripper',
        variant=f'wilor_v6_{stage}', v5_source_variant=f'wilor_v5_{stage}',
        source_sha256=source_hashes, source_v5_metadata=source_meta,
        position_definition='Corresponding saved V5 fingertip-center position; only binary switch frames copy the preceding output XYZ',
        orientation_definition='Corresponding saved V5 distal-link SO(3) midpoint attitude; only binary switch frames copy the preceding output rotation',
        position_smoothing='No new V6 filter; copy V5 corresponding stage and apply single-frame hold AFTER upstream smoothing',
        temporal_filter='No additional filtering; V5 raw/smoothed corresponding stage held only on a binary switching frame',
        translation_filter='No new V6 filter; inherited V5 stage',
        rotation_filter='No new V6 filter; inherited V5 stage',
        raw_definition='V5 raw poses with one-frame switch hold; gripper binary control sequence unchanged',
        hold_duration_frames=1,
        hold_policy='When final valid binary grasp changes 0->1 or 1->0, copy preceding V6 output full pose at that frame only; next non-switch frame resumes exact V5 pose',
        hold_validity='Apply only when current and preceding full pose valid and 0<delta_time_s<=.2; never bridge invalid frames or long gaps',
        gripper_switch_policy='Current binary grasp command remains unchanged at switch frame; only pose is held',
        hold_stage_policy='Apply independently to corresponding V5 raw and smoothed AFTER upstream filters; no second smoothing',
        representation_policy='XYZ, R, T, quaternion, RPY and unwrapped RPY copy source indexed pose bytewise; non-held core pose rows unchanged',
        relative_transform_definition='T_first_gripper=inverse(first valid V6 T_camera_gripper)@V6 T_camera_gripper per stage',
        raw_diagnostic_definition='raw_position/Traw/quaternion_raw/RPYraw/step_raw refer to V6 raw, including its switch hold',
        source_diagnostic_definition='source_v5_position_change_from_v4_m and source_v5_orientation_change_from_v2_deg are unchanged historical V5 diagnostics, not V6 output changes; skeleton/MANO diagnostics remain raw source geometry',
        diagnostic_joint_frames='All selected/reference joints and MANO diagnostics retained at current source frame, not held or filtered; actual V6 output pose stored separately',
        invalid_policy='V5 validity masks unchanged; skip holds across invalid poses or >.2s gaps; retain every source frame',
        restoration_note='One-frame hold guarantees zero switch-frame pose step only; resuming V5 on the next frame can increase its step and does not eliminate the whole transition jump')
    data['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False))
    stem = out / f'wilor_v6_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    scalar_columns = [
        'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'grasp_state', 'grasp_state_binary', 'grasp_valid', 'grasp_state_raw',
        'grasp_state_smoothed_pass1', 'gripper_open_fraction', 'gripper_closure_fraction',
        'position_source', 'invalid_reason', 'joint_pair_geodesic_angle_deg', 'orientation_midpoint_ambiguous',
        'source_v5_orientation_change_from_v2_deg', 'source_v5_position_change_from_v4_m',
        'position_change_from_v5_m', 'orientation_change_from_v5_deg',
        'smoothing_translation_change_m', 'smoothing_rotation_change_deg',
        'gripper_switch', 'pose_held_for_gripper_switch', 'pose_hold_source_index',
        'translation_step_m', 'rotation_step_deg', 'translation_speed_m_s', 'angular_speed_deg_s']
    vector_columns = [('position_camera_m', ['x_m', 'y_m', 'z_m']),
        ('quaternion_xyzw', ['qx', 'qy', 'qz', 'qw']),
        ('rpy_xyz_rad', ['roll_rad', 'pitch_rad', 'yaw_rad']),
        ('rpy_xyz_unwrapped_rad', ['roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad'])]
    columns = scalar_columns[:11] + [col for _, names in vector_columns for col in names] + scalar_columns[11:]
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for i in range(len(indices)):
            record = {key: plain(data[key][i]) for key in scalar_columns}
            for key, names in vector_columns:
                record.update(zip(names, plain(data[key][i])))
            writer.writerow(record)
            for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
                record[key] = str(int(data[key][i]))
            for key in ('T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
                record[key] = plain(data[key][i])
            records.append(record)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=records))
    events = []
    for i in np.flatnonzero(switch):
        row = dict(frame_index=int(data['frame_index'][i]), time_s=float(data['time_s'][i]),
            from_state=int(source['grasp_state'][i-1]), to_state=int(source['grasp_state'][i]),
            pose_held=bool(hold[i]), source_index=int(indices[i]),
            v5_switch_translation_mm=float(source['translation_step_m'][i]*1000),
            v6_switch_translation_mm=float(data['translation_step_m'][i]*1000),
            v5_switch_rotation_deg=float(source['rotation_step_deg'][i]),
            v6_switch_rotation_deg=float(data['rotation_step_deg'][i]))
        if i+1 < len(indices):
            row.update(resume_frame=int(data['frame_index'][i+1]),
                v5_resume_translation_mm=float(source['translation_step_m'][i+1]*1000),
                v6_resume_translation_mm=float(data['translation_step_m'][i+1]*1000),
                v5_resume_rotation_deg=float(source['rotation_step_deg'][i+1]),
                v6_resume_rotation_deg=float(data['rotation_step_deg'][i+1]))
        events.append(row)
    return dict(variant=stem.name, frames=len(indices), valid_actions=int(data['action_valid'].sum()),
                held_frames=int(hold.sum()), events=events,
                output_sha256={ext: sha(stem.with_suffix(ext)) for ext in ('.npz', '.csv', '.json')})


def episode(ep, v5_root, output_root, data_root):
    paths = [ep / f'wilor_v5_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
    paths += [ep / 'center_comparison.npz', data_root / ep.name / 'frames.jsonl']
    source_hashes = hashes(paths)
    source = {s: load(ep / f'wilor_v5_{s}.npz') for s in ('raw', 'smoothed')}
    switch, hold, indices = switch_indices(source['raw'])
    for s, d in source.items():
        switches, holds, sources = switch_indices(d)
        for a, b in zip((switch, hold, indices), (switches, holds, sources)):
            np.testing.assert_array_equal(a, b)
        for key in ('frame_index', 'time_s', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
                    'zed_host_timestamp_unix_ns', 'grasp_state', 'valid', 'action_valid'):
            np.testing.assert_array_equal(d[key], source['raw'][key])
        assert json.loads(str(d['metadata_json']))['gripper_mode'] == 'binary'
    results = {s: held_pose(d, indices) for s, d in source.items()}
    out = output_root / ep.name
    out.mkdir(exist_ok=False)
    reports = [export(out, s, results[s], source[s], results['raw'], switch, hold, indices, source_hashes)
               for s in ('raw', 'smoothed')]
    # Visualization geometry remains at current source time; each method has
    # its own output rotation, so held axes are rendered at the correct attitude.
    source_comp = load(ep / 'center_comparison.npz')
    shared_keys = ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
                  'time_s', 'camera_matrix', 'position_valid', 'selected_joint_ids', 'selected_joint_names',
                  'fused_selected_joints_camera_m', 'reference_joint_ids', 'reference_joint_names',
                  'fused_reference_joints_camera_m', 'thumb_tip_camera_m', 'thumb_ip_camera_m',
                  'index_tip_camera_m', 'index_dip_camera_m', 'source_joint_center_camera_m',
                  'translation_offset_m', 'position_source', 'grasp_valid')
    comp = {k: source_comp[k].copy() for k in shared_keys}
    comp.update(gripper_switch=switch, pose_held_for_gripper_switch=hold,
                pose_hold_source_index=indices, grasp_state=source['raw']['grasp_state'])
    for s in ('raw', 'smoothed'):
        for version, d in (('v5', source[s]), ('v6', results[s])):
            prefix = f'{version}_{s}'
            for suffix, key in (('xyz_m', 'position_camera_m'), ('rotation_matrix', 'rotation_matrix'),
                                ('action_valid', 'action_valid')):
                comp[f'{prefix}_{suffix}'] = d[key]
        comp[f'gripper_open_{s}'] = source[s]['gripper_open_fraction']
        comp[f'grasp_state_{s}'] = source[s]['grasp_state']
    comp['metadata_json'] = np.asarray(json.dumps(dict(episode=ep.name, version=6,
        source_sha256=source_hashes, hold_duration_frames=1, gripper_mode='binary',
        note='V6 single switch frame hold after V5 stage; following frame resumes V5 exactly; raw source joints shared, output rotations per method'), ensure_ascii=False))
    np.savez_compressed(out / 'comparison.npz', **comp)
    report = dict(episode=ep.name, frames=len(indices), switch_frames=np.flatnonzero(switch),
        held_frames=np.flatnonzero(hold), source_sha256=source_hashes, variants=reports,
        comparison_sha256=sha(out / 'comparison.npz'))
    write_json(out / 'summary.json', report)
    assert hashes(paths) == source_hashes
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v5-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v5')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v6')
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Output exists; choose an independent directory to preserve prior versions')
    episodes = sorted(p.parent for p in args.v5_root.glob('episode_*/wilor_v5_raw.npz'))
    if not episodes:
        parser.error('No saved V5 trajectories found')
    paths = [p for ep in episodes for p in (
        *[ep / f'wilor_v5_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')],
        ep / 'center_comparison.npz', args.data_root / ep.name / 'frames.jsonl')]
    before = hashes(paths)
    args.output_root.mkdir(parents=True, exist_ok=False)
    write_json(args.output_root / 'source_preservation_before.json', before)
    reports = [episode(ep, args.v5_root, args.output_root, args.data_root) for ep in episodes]
    after = hashes(paths)
    assert before == after, 'V5 input modified'
    write_json(args.output_root / 'source_preservation.json', dict(status='passed', files=len(before),
        before_sha256=before, after_sha256=after, v5_inputs_unchanged=True))
    summary = dict(method='V6 V5 single binary-switch-frame pose hold', episodes=reports,
        unique_frames=sum(r['frames'] for r in reports), trajectory_variants=2*len(reports),
        trajectory_files=6*len(reports), unique_switch_events=sum(len(r['switch_frames']) for r in reports),
        hold_duration_frames=1, gripper_mode='binary', grasp_convention='1=closed,0=open,-1=invalid',
        robot_base_calibrated=False, actual_robot_commands_sent=False,
        note='Switch pose held only one captured frame; next frame resumes exact V5, possibly increasing its step')
    write_json(args.output_root / 'summary.json', summary)
    (args.output_root / 'README.md').write_text('''# WiLoR 四锚点深度融合 V6：开合切换单帧保持位姿

V6逐stage读取V5，只在最终HumanEgo二值grasp由0→1或1→0的切换帧，
复制上一输出帧的XYZ、旋转矩阵、四元数、RPY、unwrapped RPY及完整T。
夹爪指令仍使用当前帧的0/1，下一非切换帧恢复同一V5 stage的原位姿。
raw、smoothed分别在对应V5结果上执行；不再做平滑，不重估模型或深度。
当前三段每段2个切换，共6事件；362帧，6套raw/smoothed，18份NPZ/CSV/JSON。
grasp_state/closure/动作末列：1闭合、0张开。open_fraction=1-grasp。

非保持帧核心位姿及全部二值开合、帧号、时间戳、有效掩码、骨架/MANO/
depth-fuse源诊断保持原V5；source_joint_center等骨架字段始终为当前源帧，
不会因输出hold而一起保持。只在相邻位姿有效且0<dt≤.2s时允许保持。
gripper_switch标出二值切换；pose_held_for_gripper_switch标出实际保持；
pose_hold_source_index是对应V5帧的数组索引（连续切换时沿用前一输出索引）。

完整更新T_first_gripper、7D/10D动作、步长/速度、V6 raw参考与平滑差。
旧V5跨版本差异改名source_v5_position_change_from_v4_m及
source_v5_orientation_change_from_v2_deg，只作历史源诊断。
position_change_from_v5_m/orientation_change_from_v5_deg衡量本stage V6变化。

轨迹：episode_*/wilor_v6_{raw,smoothed}.{npz,csv,json}。
XYZ单位米，ZED左光学相机系X右/Y下/Z前；四元数xyzw，RPY外旋xyz弧度。
7D=[XYZ,unwrapped RPY,grasp]；10D=[XYZ,R00,R01,R10,R11,R20,R21,grasp]。
纳秒时间戳NPZ/CSV整数、JSON字符串；用action_valid筛选。
comparison.npz提供V5/V6原始和平滑逐method位姿与共用源骨架。

单帧保持使切换帧位移/转角为0，但下一帧恢复V5可能跳得更大；
它不消除整个开合过程的跃变，也不代表真机执行期间始终保持。
预览与统计明确显示切换和恢复帧。保持沿用未标定基座/TCP的相机位姿。

复现：python3 scripts/extract_wilor_four_anchor_v6.py --output-root 新目录
只需numpy/scipy、make_continuous_gripper_trajectories.py、保存的V5及frames.jsonl。
''', encoding='utf-8')
    print(json.dumps(plain(summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
