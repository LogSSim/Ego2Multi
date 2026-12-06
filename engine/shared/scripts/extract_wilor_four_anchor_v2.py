#!/usr/bin/env python3
"""Change the virtual pinch center while retaining saved four-anchor fusion.

The new center is the mean of thumb tip/IP and index tip/DIP.  Saved final
translation, stage-specific rotation/aperture, and every frame are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_continuous_gripper_trajectories import load, plain, smooth_scalar, write_json

ROOT = Path(__file__).resolve().parents[1]
SELECTED = np.asarray([0, 7, 1, 10], dtype=np.int32)
NAMES = np.asarray(['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP'])
ENCODINGS = ('quaternion_xyzw', 'rpy_xyz_rad', 'rpy_xyz_unwrapped_rad',
             'gripper_open_fraction', 'gripper_closure_fraction')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distance_stats(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return dict(count=int(len(v)), p50=float(np.median(v)),
                p95=float(np.percentile(v, 95)), maximum=float(v.max())) if len(v) else None


def check_identity(source, official, baseline):
    for field in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
        np.testing.assert_array_equal(source[field], official[field])
        np.testing.assert_array_equal(source[field], baseline[field])
    np.testing.assert_array_equal(source['time_s'], baseline['time_s'])
    assert str(official['camera_name']) == str(source['camera_name']) == str(baseline['camera_name']) == 'zed_left'
    assert str(source['hand']) == str(baseline['hand']) == 'right'
    assert not bool(source['robot_base_calibrated']) and not bool(baseline['robot_base_calibrated'])


def save_variant(out, ep, stage, baseline, xyz, position_valid, source_hashes,
                 translation, position_source, fused_selected, sigma, gap):
    data = {k: v.copy() for k, v in baseline.items()}
    n = len(xyz)
    time = data['time_s']
    # No new orientation or aperture estimate: these arrays are copied verbatim.
    r = baseline['T_camera_gripper'][:, :3, :3].copy()
    rv = baseline['rotation_valid'].copy()
    av = baseline['aperture_valid'].copy()
    valid = position_valid & rv
    action_valid = valid & av
    # Present data have the same position validity as v1; refuse silent changes
    # to the valid segments on which v1 rotation encodings were computed.
    np.testing.assert_array_equal(position_valid, baseline['position_valid'])
    np.testing.assert_array_equal(valid, baseline['valid'])
    transform = np.full((n, 4, 4), np.nan)
    transform[valid] = np.eye(4)
    transform[valid, :3, :3] = r[valid]
    transform[valid, :3, 3] = xyz[valid]
    action7 = np.full((n, 7), np.nan)
    action10 = np.full((n, 10), np.nan)
    closure = data['gripper_closure_fraction']
    action7[action_valid] = np.c_[xyz[action_valid], data['rpy_xyz_unwrapped_rad'][action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[xyz[action_valid], r[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    dt = np.r_[np.nan, np.diff(time)]
    position_step_valid = position_valid & np.r_[False, position_valid[:-1]] & (dt > 0) & (dt <= gap)
    step_valid = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= gap)
    pstep = np.full(n, np.nan)
    pstep[position_step_valid] = np.linalg.norm(xyz[position_step_valid] - xyz[np.flatnonzero(position_step_valid)-1], axis=1)
    rstep = np.full(n, np.nan)
    ids = np.flatnonzero(step_valid)
    if len(ids):
        rstep[ids] = np.rad2deg(Rotation.from_matrix(r[ids-1].transpose(0, 2, 1) @ r[ids]).magnitude())
    pspeed = np.full(n, np.nan)
    rspeed = np.full(n, np.nan)
    pspeed[position_step_valid] = pstep[position_step_valid] / dt[position_step_valid]
    rspeed[step_valid] = rstep[step_valid] / dt[step_valid]
    metadata = json.loads(str(baseline['metadata_json']))
    metadata.update(
        schema_version=2, version='v2_distal_segment_center', variant=f'wilor_v2_{stage}',
        stage=stage, source_sha256=source_hashes,
        v1_source_variant=f'wilor_{stage}', position_shared_across_models=False,
        selected_joint_order='WiLoR MPS21, right-hand index 1',
        selected_joint_ids=SELECTED.tolist(), selected_joint_names=NAMES.tolist(),
        position_source='Saved final four-anchor depth-fusion translation plus WiLoR distal-segment center',
        position_definition='(thumb_tip + thumb_IP + index_tip + index_DIP)/4 + saved translation_offset_m',
        geometry_policy='One saved rigid translation for all joints; original model scale/shape retained',
        fusion_policy='Reuse exact saved sapiens2_depth_fused_actions final translation, including palm_depth and trusted tip_depth branches; do not rerun depth or alter anchor thresholds',
        reference_center='v1=(thumb_tip + index_tip)/2 + same saved translation',
        center_scope='Geometric proxy for fingertip-pad contact center, not physical robot gripper-thickness or TCP calibration',
        orientation_aperture_policy='Exact copy of corresponding v1 stage R, quaternion, RPY, opening and closure; no recomputation or second filtering',
        position_smoothing='none' if stage == 'raw' else 'Filter v2 raw XYZ directly with normalized time-domain Gaussian; do not add raw center offsets to v1 smoothed XYZ',
        sigma_s=0.0 if stage == 'raw' else sigma,
        support_s=0.0 if stage == 'raw' else 3*sigma,
        max_gap_s=gap, offline_future_frames_used=stage != 'raw',
        interpolation_or_depth_fallback=False,
        validity='valid=position_valid&rotation_valid; action_valid=valid&aperture_valid; comparison_valid=action_valid for this WiLoR-only experiment, independent of historical EgoForce masks',
        invalid_policy='No frame dropping; entire invalid transform/action NaN; independent components retained',
        serialization='NPZ integer timestamp arrays; CSV decimal integer timestamps; JSON nanosecond timestamps are strings and nonfinite values are null',
        accuracy_note='Changing a geometric center does not establish accuracy. Offset varies with finger bending; gripper thickness and robot base/TCP calibration remain unmeasured.')
    data.update(position_camera_m=xyz, position_valid=position_valid, rotation_matrix=r,
        T_camera_gripper=transform, valid=valid, action_valid=action_valid,
        comparison_valid=action_valid.copy(), action_camera_xyz_rpy_closure=action7,
        action_camera_10d_closure=action10, delta_time_s=dt, step_valid=step_valid,
        position_step_valid=position_step_valid, translation_step_m=pstep,
        rotation_step_deg=rstep, translation_speed_m_s=pspeed, angular_speed_deg_s=rspeed,
        translation_offset_m=translation, position_source=position_source,
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        fused_selected_joints_camera_m=fused_selected,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    for key in ENCODINGS:
        np.testing.assert_array_equal(data[key], baseline[key])
    np.testing.assert_array_equal(data['rotation_matrix'], baseline['T_camera_gripper'][:, :3, :3])
    stem = out / f'wilor_v2_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns = ['frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
        'time_s', 'position_valid', 'rotation_valid', 'aperture_valid', 'valid', 'action_valid',
        'comparison_valid', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad',
        'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad',
        'gripper_open_fraction', 'gripper_closure_fraction', 'position_source', 'invalid_reason']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i in range(n):
            row = plain([data['frame_index'][i], data['timestamp_unix_ns'][i], data['zed_image_timestamp_ns'][i],
                data['zed_host_timestamp_unix_ns'][i], time[i], position_valid[i], rv[i], av[i], valid[i],
                action_valid[i], action_valid[i], *xyz[i], *data['quaternion_xyzw'][i], *data['rpy_xyz_rad'][i],
                *data['rpy_xyz_unwrapped_rad'][i], data['gripper_open_fraction'][i], closure[i],
                position_source[i], data['invalid_reason'][i]])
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
        valid_actions=int(action_valid.sum()), invalid_frame_indices=data['frame_index'][~action_valid],
        center_shift_mm=distance_stats(np.linalg.norm(xyz-baseline['position_camera_m'], axis=1)*1000),
        translation_step_mm=distance_stats(pstep*1000), translation_speed_m_s=distance_stats(pspeed),
        source_sha256=source_hashes, output_sha256={ext: sha(stem.with_suffix(ext)) for ext in ('.npz', '.csv', '.json')})


def extract_episode(ep, input_root, output_root):
    fused_path = ep / 'sapiens2_depth_fused_actions.npz'
    official_path = ep / 'hand_pose_wilor_official.npz'
    raw_path = input_root / ep.name / 'wilor_raw.npz'
    smoothed_path = input_root / ep.name / 'wilor_smoothed.npz'
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in (fused_path, official_path, raw_path, smoothed_path)}
    fused, official, raw, smoothed = (load(p) for p in (fused_path, official_path, raw_path, smoothed_path))
    for baseline in (raw, smoothed):
        check_identity(fused, official, baseline)
    joints = official['keypoints_camera_m'][:, 1].astype(float)
    np.testing.assert_array_equal(joints, fused['keypoints_wilor_camera_m'])
    translation = fused['translation_offset_m'].copy()
    fused_joints = joints + translation[:, None, :]
    np.testing.assert_array_equal(fused_joints, fused['keypoints_fused_camera_m'])
    np.testing.assert_allclose(fused_joints[:, [0, 1]].mean(axis=1), raw['position_camera_m'], rtol=0, atol=1e-14)
    selected = fused_joints[:, SELECTED]
    thumb_mid = selected[:, :2].mean(axis=1)
    index_mid = selected[:, 2:].mean(axis=1)
    xyz = (thumb_mid + index_mid) / 2
    position_valid = raw['position_valid'] & official['output_present'][:, 1] & np.isfinite(selected).all(axis=(1, 2))
    xyz[~position_valid] = np.nan
    meta = json.loads(str(smoothed['metadata_json']))
    sigma, support, gap = float(meta['sigma_s']), float(meta['support_s']), float(meta['max_gap_s'])
    assert sigma == .1 and abs(support-.3) < 1e-12 and gap == .2
    # Verify that the known v1 position filter is the same operation used here.
    v1_smooth = np.stack([smooth_scalar(raw['time_s'], raw['position_camera_m'][:, j], raw['position_valid'], sigma, gap) for j in range(3)], axis=1)
    np.testing.assert_array_equal(v1_smooth, smoothed['position_camera_m'])
    xyz_smooth = np.stack([smooth_scalar(raw['time_s'], xyz[:, j], position_valid, sigma, gap) for j in range(3)], axis=1)
    out = output_root / ep.name
    out.mkdir(parents=True, exist_ok=False)
    variants = []
    outputs = {}
    for stage, baseline, position in (('raw', raw, xyz), ('smoothed', smoothed, xyz_smooth)):
        data, summary = save_variant(out, ep, stage, baseline, position, position_valid,
            source_hashes, translation, fused['position_source'], selected, sigma, gap)
        variants.append(summary)
        outputs[stage] = data
    comparison_meta = dict(schema_version=2, episode=ep.name, source_sha256=source_hashes,
        selected_joint_order='WiLoR MPS21', selected_joint_ids=SELECTED.tolist(),
        center_v1='mean thumb/index tips', center_v2='mean thumb_tip, thumb_IP, index_tip, index_DIP',
        translation='Exact saved final four-anchor depth-fuse translation; retains trusted tip-depth branches',
        sigma_s=sigma, support_s=support, max_gap_s=gap,
        stage_policy='Raw/smoothed R and opening are exact corresponding v1 arrays; v2 smooth XYZ is independently filtered from v2 raw',
        selected_joints_scope='Raw fused model joints shared as geometric reference; not temporally filtered',
        robot_base_calibrated=False, physical_gripper_thickness_calibrated=False,
        actual_robot_commands_sent=False)
    comparison = {k: raw[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix')}
    comparison.update(v1_raw_xyz_m=raw['position_camera_m'], v1_smoothed_xyz_m=smoothed['position_camera_m'],
        v2_raw_xyz_m=xyz, v2_smoothed_xyz_m=xyz_smooth,
        raw_rotation_matrix=outputs['raw']['rotation_matrix'], smoothed_rotation_matrix=outputs['smoothed']['rotation_matrix'],
        gripper_open_raw=raw['gripper_open_fraction'], gripper_open_smoothed=smoothed['gripper_open_fraction'],
        raw_action_valid=outputs['raw']['action_valid'], smoothed_action_valid=outputs['smoothed']['action_valid'],
        v1_raw_action_valid=raw['action_valid'], v1_smoothed_action_valid=smoothed['action_valid'],
        position_valid=position_valid, raw_rotation_valid=raw['rotation_valid'], smoothed_rotation_valid=smoothed['rotation_valid'],
        selected_joint_ids=SELECTED, selected_joint_names=NAMES, fused_selected_joints_camera_m=selected,
        thumb_segment_midpoint_camera_m=thumb_mid, index_segment_midpoint_camera_m=index_mid,
        translation_offset_m=translation, position_source=fused['position_source'],
        raw_center_shift_m=xyz-raw['position_camera_m'], smoothed_center_shift_m=xyz_smooth-smoothed['position_camera_m'],
        metadata_json=np.asarray(json.dumps(comparison_meta, ensure_ascii=False)))
    comparison_path = out / 'center_comparison.npz'
    np.savez_compressed(comparison_path, **comparison)
    summary = dict(episode=ep.name, frames=len(xyz), position_sources={str(k): int(v) for k, v in zip(*np.unique(fused['position_source'], return_counts=True))},
        variants=variants, comparison_sha256=sha(comparison_path), source_sha256=source_hashes,
        raw_center_shift_mm=variants[0]['center_shift_mm'], smoothed_center_shift_mm=variants[1]['center_shift_mm'])
    write_json(out/'summary.json', summary)
    for p in (fused_path, official_path, raw_path, smoothed_path):
        assert sha(p) == source_hashes[str(p.relative_to(ROOT))]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'new_data')
    parser.add_argument('--v1-root', type=Path, default=ROOT/'new_data/model_gripper_comparison')
    parser.add_argument('--output-root', type=Path, default=ROOT/'new_data/wilor_four_anchor_v2')
    args = parser.parse_args()
    assert args.output_root.resolve() != args.v1_root.resolve()
    if args.output_root.exists():
        parser.error('Output already exists; choose a new output root to preserve previous results')
    episodes = sorted(p.parent for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    if not episodes:
        parser.error('No saved fused episodes found')
    args.output_root.mkdir(parents=True, exist_ok=False)
    results = [extract_episode(ep, args.v1_root, args.output_root) for ep in episodes]
    summary = dict(method='Saved four-anchor depth fuse + WiLoR distal-segment center v2', episodes=results,
        unique_frames=sum(ep['frames'] for ep in results),
        valid_actions_by_variant={name: sum(next(v for v in ep['variants'] if v['variant']==name)['valid_actions'] for ep in results)
            for name in ('wilor_v2_raw', 'wilor_v2_smoothed')},
        selected_joint_ids=SELECTED, selected_joint_names=NAMES,
        robot_base_calibrated=False, physical_gripper_thickness_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root/'summary.json', summary)
    (args.output_root/'README.md').write_text('''# WiLoR四锚点深度融合 v2：末节中心

本实验只改虚拟夹持中心：WiLoR MPS21右手第1槽的拇指尖0、拇指IP7、食指尖1、食指DIP10，先得到两根手指末节中点，再取两者中点，等价于四点3D平均。
每个模型点都使用旧sapiens2_depth_fused_actions.npz已保存的同一translation_offset_m平移。因此沿用旧腕部＋三个指根融合的最终结果，包括355帧palm_depth与7帧可信tip_depth分支；不重新采深度、不改融合阈值。
已核对官方WiLoR右手全21关节＋原平移逐元素等于原keypoints_fused_camera_m；原两指尖均值与v1 raw位置一致。

每段wilor_v2_raw、wilor_v2_smoothed两套NPZ/CSV/JSON，三段共六套。
raw的R、四元数、RPY、连续开合逐元素复用wilor_raw；smoothed逐元素复用wilor_smoothed相应字段。
v2 smoothed XYZ由v2 raw独立进行σ100ms、前后300ms离线高斯平滑，不跨无效或>200ms间隔，不在v1 smooth上叠加raw偏移。
comparison_valid=本套action_valid，未沿用过去EgoForce共同有效掩码。
center_comparison.npz同时包含v1/v2 raw/smoothed位置、共享各stage R/open、4关节点与末节中点、平移及源哈希，供可视化和独立核验。其中关节点是raw融合几何参考，不代表平滑骨架。

NPZ保留所有帧、整数纳秒时间戳和原主要轨迹schema；JSON纳秒时间戳字符串、非有限值null；CSV整数文本及空缺值。
XYZ为ZED左目光学相机系（X右/Y下/Z前），米；四元数xyzw；RPY外旋xyz、弧度。
T_camera_gripper映射虚拟夹爪坐标到相机；7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure]；10D=[x,y,z,R00,R01,R10,R11,R20,R21,closure]。
open为0闭合/1张开；closure=1-open，均为数据集相对连续几何代理，未标定真实夹爪量程。
无效完整位姿/动作NaN，不删帧、不插值、不补深度。旧v1源数据保持原样。

末节中心仅近似指腹接触中心。其偏移会随手指弯曲变化，不是机器人夹爪厚度补偿或固定TCP变换；未做机器人基座/TCP标定，未发送机器人命令。旧融合仍依赖WiLoR手型/尺度，并存在表面深度与骨架中心偏差；无3D真值，中心改变和变平滑都不等于更准确。

复现：preours/.egoforce_env/bin/python scripts/extract_wilor_four_anchor_v2.py --output-root 新独立目录
依赖numpy/scipy及scripts/make_continuous_gripper_trajectories.py，读取保存的官方WiLoR、depth-fuse和v1 raw/smoothed NPZ；不需要重新模型推理或完整原帧深度。
''', encoding='utf-8')
    print(json.dumps(plain(summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
