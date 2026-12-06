#!/usr/bin/env python3
"""V4: thumb-IP/index-DIP 3D midpoint with exact same-stage V3 attitude/opening.

Use the saved final four-anchor depth-fuse translation.  Only XYZ and fields
derived from XYZ change; no model, depth, attitude or aperture is re-estimated.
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
SIGMA = .1
SUPPORT = .3
MAX_GAP = .2
SELECTED = np.asarray([7, 10], dtype=np.int32)
NAMES = np.asarray(['thumb_IP', 'index_DIP'])
REFERENCE = np.asarray([0, 7, 1, 10], dtype=np.int32)
REFERENCE_NAMES = np.asarray(['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP'])
POSITION_FIELDS = {
    'position_camera_m', 'T_camera_gripper', 'T_camera_gripper_raw', 'T_first_gripper',
    'action_camera_xyz_rpy_closure', 'action_camera_10d_closure',
    'translation_step_m', 'translation_speed_m_s', 'invalid_reason',
    'selected_joint_ids', 'selected_joint_names', 'fused_selected_joints_camera_m',
    'metadata_json',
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
    data = {k: v.copy() for k, v in baseline.items()}
    time = data['time_s']
    n = len(time)
    position_valid = data['position_valid']
    rotation_valid = data['rotation_valid']
    aperture_valid = data['aperture_valid']
    valid = position_valid & rotation_valid
    action_valid = valid & aperture_valid
    np.testing.assert_array_equal(valid, baseline['valid'])
    np.testing.assert_array_equal(action_valid, baseline['action_valid'])
    np.testing.assert_array_equal(action_valid, baseline['comparison_valid'])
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
    step, speed, step_valid = position_steps(time, xyz, position_valid)
    raw_step, raw_speed, raw_step_valid = position_steps(time, raw_xyz, position_valid)
    np.testing.assert_array_equal(step_valid, baseline['position_step_valid'])
    np.testing.assert_array_equal(step_valid, raw_step_valid)
    invalid = np.full(n, '', dtype='<U200')
    for i in range(n):
        reasons = []
        if not position_valid[i]: reasons.append('invalid_v4_joint_center_position')
        if not data['mano_source_rotation_valid'][i]: reasons.append('invalid_MANO_rotation_source')
        if data['orientation_midpoint_ambiguous'][i]: reasons.append('near_pi_joint_midpoint_ambiguous')
        if not aperture_valid[i]: reasons.append('invalid_v3_aperture')
        invalid[i] = ';'.join(reasons)
    metadata = json.loads(str(baseline['metadata_json']))
    # Replace inherited V2/V3 position provenance, while retaining the explicit
    # V3 orientation and calibrated-basis provenance and historical aperture refs.
    for k in ('v1_source_variant', 'v2_source_variant'):
        metadata.pop(k, None)
    metadata.update(
        schema_version=4, version='v4_joint_center_and_joint_orientation_midpoint',
        variant=f'wilor_v4_{stage}', stage=stage,
        v3_source_variant=f'wilor_v3_{stage}', source_sha256=source_hashes,
        position_source='WiLoR thumb-IP/index-DIP geometric center plus exact saved final four-anchor depth-fuse translation',
        position_definition='(WiLoR right thumb_IP[7] + index_DIP[10])/2 + saved translation_offset_m, then V4 XYZ-only smoothing for smoothed stage',
        selected_joint_order='WiLoR MPS21, right-hand slot 1, zero-based',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=NAMES.tolist(),
        reference_joint_ids=REFERENCE.tolist(), reference_joint_names=REFERENCE_NAMES.tolist(),
        reference_joints_scope='Four raw fused joints for distal-bone visualization only; not the V4 position averaging set',
        reference_center='V3 corresponding-stage center uses thumb_tip,thumb_IP,index_tip,index_DIP four-point mean before its own XYZ smoothing',
        center_scope='Geometric midpoint of thumb-IP and index-DIP skeleton joints; not measured contact, physical gripper thickness or TCP',
        geometry_policy='One saved rigid translation for all joints; original WiLoR relative shape/scale retained',
        fusion_policy='Reuse exact saved sapiens2_depth_fused_actions final translation, including palm_depth and trusted tip_depth branches; no depth sampling or fusion threshold changes',
        position_smoothing='none' if stage == 'raw' else 'Independent normalized time-domain Gaussian of V4 raw XYZ; sigma=.1s,support=+/- .3s,gap=.2s; no addition of raw offsets to V3 smoothed XYZ',
        orientation_aperture_policy='All corresponding-stage V3 rotation, quaternion, RPY, continuous opening/closure and attitude diagnostics copied byte-for-byte; no recomputation or second temporal filtering',
        aperture_definition='Exact corresponding V3 continuous opening/closure, with original historical fixed references; no change to aperture geometry or mapping',
        temporal_filter='No additional filtering of V4 raw XYZ or copied V3 raw attitude/opening' if stage == 'raw' else 'V4 raw XYZ independently Gaussian-filtered; V3 smoothed attitude/opening copied without another filter',
        translation_filter='none' if stage == 'raw' else 'Normalized time-domain Gaussian average of V4 raw XYZ',
        sigma_s=0. if stage == 'raw' else SIGMA, support_s=0. if stage == 'raw' else SUPPORT,
        max_gap_s=MAX_GAP, offline_future_frames_used=stage != 'raw',
        raw_definition='Joint midpoint + saved upstream fusion translation, no new XYZ temporal filter; V3 raw attitude/opening retained',
        endpoint_policy='Truncated and renormalized weights; no crossing invalid samples or >200ms gaps; no frame dropping or interpolation',
        diagnostic_joint_frames='All selected/reference joint positions and MANO orientation diagnostics are raw fused/source geometry in both stages; not individually smoothed',
        relative_transform_definition='T_first_gripper=inverse(first valid V4 T_camera_gripper)@V4 T_camera_gripper within this stage; no world/base calibration',
        invalid_policy='Every captured frame retained; invalid full transform/action NaN; valid individual components retained; masks identical to corresponding V3',
        accuracy_note='This changes the virtual center only. Joint centers are geometric proxies; no physical contact, gripper thickness, TCP or robot-base calibration is established, and smoother motion does not prove better pose accuracy.')
    data.update(
        position_camera_m=xyz, raw_position_camera_m=raw_xyz,
        source_joint_center_camera_m=source_center,
        T_camera_gripper=transform, T_camera_gripper_raw=raw_transform,
        T_first_gripper=relative,
        action_camera_xyz_rpy_closure=action7, action_camera_10d_closure=action10,
        translation_step_m=step, translation_speed_m_s=speed,
        translation_step_raw_m=raw_step, translation_speed_raw_m_s=raw_speed,
        smoothing_translation_change_m=np.linalg.norm(xyz - raw_xyz, axis=1),
        position_change_from_v3_m=np.linalg.norm(xyz - baseline['position_camera_m'], axis=1),
        invalid_reason=invalid,
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        fused_selected_joints_camera_m=selected,
        reference_joint_ids=REFERENCE, reference_joint_names=REFERENCE_NAMES,
        fused_reference_joints_camera_m=references,
        translation_offset_m=translation, position_source=position_source,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    preserved = sorted(set(baseline) - POSITION_FIELDS)
    for k in preserved:
        np.testing.assert_array_equal(data[k], baseline[k])
        assert data[k].dtype == baseline[k].dtype and data[k].tobytes() == baseline[k].tobytes(), k
    stem = out / f'wilor_v4_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad',
        'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad',
        'gripper_open_fraction', 'gripper_closure_fraction', 'position_source', 'invalid_reason',
        'joint_pair_geodesic_angle_deg', 'orientation_midpoint_ambiguous', 'orientation_change_from_v2_deg',
        'position_change_from_v3_m', 'smoothing_translation_change_m']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i in range(n):
            row = plain([data['frame_index'][i], data['timestamp_unix_ns'][i], data['zed_image_timestamp_ns'][i],
                data['zed_host_timestamp_unix_ns'][i], time[i], position_valid[i], rotation_valid[i], aperture_valid[i],
                valid[i], action_valid[i], data['comparison_valid'][i], *xyz[i], *data['quaternion_xyzw'][i],
                *data['rpy_xyz_rad'][i], *data['rpy_xyz_unwrapped_rad'][i], data['gripper_open_fraction'][i],
                closure[i], position_source[i], invalid[i], data['joint_pair_geodesic_angle_deg'][i],
                data['orientation_midpoint_ambiguous'][i], data['orientation_change_from_v2_deg'][i],
                data['position_change_from_v3_m'][i], data['smoothing_translation_change_m'][i]])
            writer.writerow(row)
            record = dict(zip(columns, row))
            for k in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
                record[k] = str(int(data[k][i]))
            record['T_camera_gripper'] = plain(transform[i])
            record['action_camera_xyz_rpy_closure'] = plain(action7[i])
            record['action_camera_10d_closure'] = plain(action10[i])
            records.append(record)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=records))
    return data, dict(variant=stem.name, frames=n, valid_positions=int(position_valid.sum()),
        valid_rotations=int(rotation_valid.sum()), valid_actions=int(action_valid.sum()),
        invalid_frame_indices=data['frame_index'][~action_valid],
        preserved_from_v3_fields=preserved, v3_attitude_opening='bitwise_equal',
        center_shift_from_v3_mm=stats(data['position_change_from_v3_m'] * 1000),
        translation_step_mm=stats(step * 1000), translation_speed_m_s=stats(speed),
        smoothing_translation_change_mm=stats(data['smoothing_translation_change_m'] * 1000),
        output_sha256={ext: sha(stem.with_suffix(ext)) for ext in ('.npz', '.csv', '.json')})


def extract_episode(ep, v3_root, output_root):
    source_paths = [ep / 'sapiens2_depth_fused_actions.npz', ep / 'hand_pose_wilor_official.npz']
    v3ep = v3_root / ep.name
    source_paths.extend(v3ep / f'wilor_v3_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json'))
    source_hashes = keyed_hashes(source_paths)
    fused, official = [load(p) for p in source_paths[:2]]
    baselines = {stage: load(v3ep / f'wilor_v3_{stage}.npz') for stage in ('raw', 'smoothed')}
    raw = baselines['raw']
    for baseline in baselines.values():
        for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
            np.testing.assert_array_equal(baseline[k], fused[k])
            np.testing.assert_array_equal(baseline[k], official[k])
        np.testing.assert_array_equal(baseline['time_s'], raw['time_s'])
        assert str(baseline['camera_name']) == str(fused['camera_name']) == str(official['camera_name']) == 'zed_left'
        assert str(baseline['hand']) == str(fused['hand']) == 'right'
        assert not bool(baseline['robot_base_calibrated']) and not bool(fused['robot_base_calibrated'])
    joints = official['keypoints_camera_m'][:, 1].astype(float)
    np.testing.assert_array_equal(joints, fused['keypoints_wilor_camera_m'])
    translation = fused['translation_offset_m'].copy()
    fused_joints = joints + translation[:, None, :]
    np.testing.assert_array_equal(fused_joints, fused['keypoints_fused_camera_m'])
    for baseline in baselines.values():
        np.testing.assert_array_equal(baseline['translation_offset_m'], translation)
        np.testing.assert_array_equal(baseline['position_source'], fused['position_source'])
    selected = fused_joints[:, SELECTED]
    references = fused_joints[:, REFERENCE]
    np.testing.assert_array_equal(raw['fused_selected_joints_camera_m'], references)
    np.testing.assert_allclose(references.mean(axis=1), raw['position_camera_m'], rtol=0, atol=1e-14)
    source_center = joints[:, SELECTED].mean(axis=1)
    xyz = source_center + translation
    position_valid = raw['position_valid'] & official['output_present'][:, 1] & np.isfinite(selected).all(axis=(1, 2))
    np.testing.assert_array_equal(position_valid, raw['position_valid'])
    np.testing.assert_array_equal(position_valid, baselines['smoothed']['position_valid'])
    xyz[~position_valid] = np.nan
    xyz_smooth = np.stack([smooth_scalar(raw['time_s'], xyz[:, j], position_valid, SIGMA, MAX_GAP) for j in range(3)], axis=1)
    # Saved V3 positions are V2 positions filtered identically.  This guards
    # the filter/time convention without copying the old center's results.
    expected_v3_smooth = np.stack([smooth_scalar(raw['time_s'], raw['position_camera_m'][:, j], position_valid, SIGMA, MAX_GAP) for j in range(3)], axis=1)
    np.testing.assert_array_equal(expected_v3_smooth, baselines['smoothed']['position_camera_m'])
    out = output_root / ep.name
    out.mkdir(parents=True, exist_ok=False)
    outputs, variants = {}, []
    for stage, position in (('raw', xyz), ('smoothed', xyz_smooth)):
        data, report = save_variant(out, stage, baselines[stage], raw, position, xyz, source_center,
            selected, references, translation, fused['position_source'], source_hashes)
        outputs[stage] = data
        variants.append(report)
    comp = {k: raw[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
        'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix', 'position_valid')}
    for stage in ('raw', 'smoothed'):
        comp[f'v3_{stage}_xyz_m'] = baselines[stage]['position_camera_m']
        comp[f'v4_{stage}_xyz_m'] = outputs[stage]['position_camera_m']
        comp[f'{stage}_rotation_matrix'] = outputs[stage]['rotation_matrix']
        comp[f'gripper_open_{stage}'] = outputs[stage]['gripper_open_fraction']
        comp[f'{stage}_action_valid'] = outputs[stage]['action_valid']
        comp[f'v3_{stage}_action_valid'] = baselines[stage]['action_valid']
        comp[f'{stage}_rotation_valid'] = outputs[stage]['rotation_valid']
        comp[f'{stage}_center_shift_m'] = outputs[stage]['position_camera_m'] - baselines[stage]['position_camera_m']
    comp.update(selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        fused_selected_joints_camera_m=selected,
        reference_joint_ids=REFERENCE, reference_joint_names=REFERENCE_NAMES,
        fused_reference_joints_camera_m=references,
        thumb_ip_camera_m=selected[:, 0], index_dip_camera_m=selected[:, 1],
        source_joint_center_camera_m=source_center, raw_position_camera_m=xyz,
        translation_offset_m=translation, position_source=fused['position_source'])
    comp_meta = dict(schema_version=4, episode=ep.name, source_sha256=source_hashes,
        selected_joint_order='WiLoR MPS21, right-hand slot 1, zero-based',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=NAMES.tolist(),
        reference_joint_ids=REFERENCE.tolist(), reference_joint_names=REFERENCE_NAMES.tolist(),
        center_v3='mean thumb_tip,thumb_IP,index_tip,index_DIP + saved translation, independently filtered in smoothed stage',
        center_v4='mean thumb_IP[7],index_DIP[10] + exact saved translation, independently filtered in smoothed stage',
        stage_policy='V3/V4 corresponding-stage R/opening are byte-identical; V4 smoothed XYZ filtered from V4 raw, never offsetting V3 smoothed XYZ',
        selected_joints_scope='Raw fused joint geometry shared as reference; not temporally filtered',
        reference_joints_scope='Four distal-bone endpoints for visualization only, not V4 position averaging set',
        translation='Exact saved final four-anchor depth-fuse translation; retains palm_depth and trusted tip_depth branches',
        sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=MAX_GAP,
        robot_base_calibrated=False, physical_gripper_thickness_calibrated=False,
        actual_robot_commands_sent=False)
    comp['metadata_json'] = np.asarray(json.dumps(comp_meta, ensure_ascii=False))
    comparison_path = out / 'center_comparison.npz'
    np.savez_compressed(comparison_path, **comp)
    summary = dict(episode=ep.name, frames=len(xyz), variants=variants,
        source_sha256=source_hashes, comparison_sha256=sha(comparison_path),
        raw_center_shift_mm=variants[0]['center_shift_from_v3_mm'],
        smoothed_center_shift_mm=variants[1]['center_shift_from_v3_mm'],
        position_sources={str(k): int(v) for k, v in zip(*np.unique(fused['position_source'], return_counts=True))})
    write_json(out / 'summary.json', summary)
    assert keyed_hashes(source_paths) == source_hashes, 'An original or V3 source changed'
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--v3-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v3')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v4')
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Output already exists; choose an independent output directory to preserve previous results')
    episodes = sorted(p.parent for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz')
        if (args.v3_root / p.parent.name / 'wilor_v3_raw.npz').is_file())
    if not episodes:
        parser.error('No matching saved fused and V3 episodes')
    preserved_paths = []
    for ep in episodes:
        preserved_paths.extend([ep / 'sapiens2_depth_fused_actions.npz', ep / 'hand_pose_wilor_official.npz'])
        preserved_paths.extend(p for p in (args.v3_root / ep.name).glob('*') if p.is_file())
    preserved_paths.extend(p for p in args.v3_root.glob('*') if p.is_file())
    before = keyed_hashes(preserved_paths)
    args.output_root.mkdir(parents=True, exist_ok=False)
    write_json(args.output_root / 'source_preservation_before.json', before)
    if (args.v3_root / 'orientation_basis.json').is_file():
        (args.output_root / 'orientation_basis.json').write_bytes((args.v3_root / 'orientation_basis.json').read_bytes())
    reports = [extract_episode(ep, args.v3_root, args.output_root) for ep in episodes]
    after = keyed_hashes(preserved_paths)
    assert before == after, 'A preserved source or V3 file changed during V4 extraction'
    write_json(args.output_root / 'source_preservation.json', dict(status='passed', files=len(before),
        before_sha256=before, after_sha256=after, original_and_v3_files_unchanged=True))
    summary = dict(method='WiLoR V4: thumb-IP/index-DIP joint center + exact V3 corresponding-stage orientation/opening',
        episodes=reports, unique_frames=sum(r['frames'] for r in reports),
        valid_actions_by_variant={f'wilor_v4_{s}': sum(next(v for v in r['variants'] if v['variant']==f'wilor_v4_{s}')['valid_actions'] for r in reports) for s in ('raw', 'smoothed')},
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        source_preservation_files=len(before), source_preservation_status='passed',
        robot_base_calibrated=False, physical_gripper_thickness_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root / 'summary.json', summary)
    (args.output_root / 'README.md').write_text('''# WiLoR 四锚点深度融合 V4：两关节中心＋V3关节姿态中点

V4位置改为右手拇指IP与食指DIP两骨架点的3D中点：先对WiLoR MPS21第1手槽的点7与10求均值，再加旧sapiens2_depth_fused_actions.npz保存的最终translation_offset_m。所有21融合点已逐元素核对。原四锚点融合的355帧palm_depth、7帧可信tip_depth分支照原样保留，不重新采深度、不改阈值、不新增单目回退。

这两个点在标准21骨架分别是拇指IP=3、食指DIP=7；当前WiLoR MPS21是7与10。位置骨架编号不是MANO旋转关节编号。V3姿态仍是MANO拇指IP15与食指DIP3的相机系全局旋转测地线中点加同一固定中立夹爪基准；V4每stage所有R、quaternion、RPY、旋转诊断和连续open/closure逐字节复制对应V3，不重新计算或再平滑。

raw XYZ不新增滤波。smoothed XYZ由V4 raw独立进行σ100ms、前后300ms的归一化时间域高斯平滑，不跨无效或>200ms间隔，不在V3 smooth上添加raw偏移。V4仅重算位置、T_camera_gripper/T_camera_gripper_raw/T_first_gripper、7D/10D动作、平移步长/速度和位置平滑差。原V3的所有有效掩码保持一致。

三个episode各有wilor_v4_raw与wilor_v4_smoothed的NPZ/CSV/JSON，共6套、362源帧。center_comparison.npz提供V3/V4原始和平滑XYZ、共享各stage姿态/open、两IP/DIP关节原始融合点、以及单独命名的四末节骨段参考点。selected_joint_ids仅[7,10]；reference_joint_ids=[0,7,1,10]仅用于骨段可视化，不参与V4中心平均。所保存关节位置和MANO关节姿态均是raw参考，不能误认为独立关节已平滑。

source_joint_center_camera_m为未加平移的原模型两关节中点；raw_position_camera_m是加原平移后的V4 raw中心。NPZ纳秒时间戳为整数；CSV整数文本；JSON纳秒时间戳为字符串，非有限值null。每个捕获帧保留，完整无效动作/变换为NaN。source_preservation_before.json保存提取前SHA，source_preservation.json核对提取前后原始输入和V3导出未改变。

XYZ：ZED左目光学相机系，X右/Y下/Z前，米；quaternion为xyzw；RPY为外旋xyz弧度。7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure]；10D=[x,y,z,R00,R01,R10,R11,R20,R21,closure]。open=0闭合/1张开，closure=1-open；仍是未标定真实夹爪宽度的连续几何代理。

此中心是两关节骨架中心的几何代理，不是实测接触点、夹爪厚度补偿或TCP标定。尚无真值证明V4比V3更准确；机器人基座和TCP尚未标定，未发送机器人控制指令。V1/V2/V3及源数据均保持原样。

复现：preours/.egoforce_env/bin/python scripts/extract_wilor_four_anchor_v4.py --output-root 新独立目录
运行仅需numpy/scipy、scripts/make_continuous_gripper_trajectories.py及保存的官方WiLoR、旧融合、V3各stage结果，无需模型重新推理。
''', encoding='utf-8')
    print(json.dumps(plain(summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
