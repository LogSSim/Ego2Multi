#!/usr/bin/env python3
"""Offline V6 camera-pinch -> robot-base flange conversion; no hardware."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / 'our_data/20261019'
GEOMETRY_REPORT = REPO / 'our_data/robot_act_20261014/conversion_report.json'
STAGES = ('raw', 'smoothed')
MAX_GAP_S = .2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def capture_inventory(root, manifest_path=None):
    """Require the complete dated capture to match its audited manifest."""
    root = Path(root).resolve()
    manifest_path = Path(manifest_path or root/'source_manifest.json').resolve()
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'passed', 'Source audit must pass before conversion'
    rows = manifest['episodes']
    expected = {row['session_id']: int(row['manifest_rows']) for row in rows}
    assert expected and len(expected) == len(rows) == manifest['episode_count']
    assert all(count > 0 for count in expected.values())
    assert sum(expected.values()) == manifest['frame_count']
    actual = {p.name for p in (root/'policy_data').glob('episode_*') if p.is_dir()}
    assert actual == set(expected), 'Raw episode set differs from audited source manifest'
    for row in rows:
        name = row['session_id']
        # These converters consume the flat dated policy_data layout.
        assert Path(row['episode_relative_path']) == Path(name)
        directory = root/'policy_data'/name
        metadata = json.loads((directory/'metadata.json').read_text())
        records = [json.loads(line) for line in (directory/'frames.jsonl').read_text().splitlines() if line.strip()]
        assert metadata['session_id'] == name
        assert metadata['saved_pairs'] == len(records) == expected[name]
        assert len(list((directory/'frames').glob('*.npz'))) == expected[name]
    return expected, manifest_path


def checked_transform(poses):
    poses = np.asarray(poses, float)
    assert poses.shape[-2:] == (4, 4) and np.isfinite(poses).all()
    np.testing.assert_allclose(poses[..., 3, :], np.broadcast_to([0, 0, 0, 1], poses[..., 3, :].shape), atol=1e-10, rtol=0)
    r = poses[..., :3, :3]
    np.testing.assert_allclose(np.swapaxes(r, -2, -1) @ r, np.broadcast_to(np.eye(3), r.shape), atol=2e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=2e-6, rtol=0)
    return poses


def load_geometry(path=GEOMETRY_REPORT):
    source = json.loads(Path(path).read_text())
    axes = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    tools = np.stack([source['T_flange_pinch_open'], source['T_flange_pinch_closed']])
    checked_transform(tools)
    np.testing.assert_array_equal(tools[:, :3, :3], np.broadcast_to(axes, (2, 3, 3)))
    np.testing.assert_allclose(tools[:, :3, 3], [[0., 0., .1621402044351101], [0., 0., .17449039547326933]], atol=1e-14, rtol=0)
    assert source['gripper_sdk_open'] == 850 and source['gripper_sdk_closed'] == 0
    for i, state in enumerate(('open', 'closed')):
        np.testing.assert_array_equal(tools[i], source['gripper_geometry'][f'T_flange_virtual_hand_{state}'])
    return tools, source


def map_sparse(camera_poses, base_camera, tools, pose_valid, action_valid, grasp):
    """Preserve rows, derive the flange only with a valid pose AND binary grasp."""
    camera_poses = np.asarray(camera_poses, float)
    n = len(camera_poses)
    checked_transform(base_camera)
    checked_transform(tools)
    checked_transform(camera_poses[pose_valid])
    assert np.all(action_valid <= pose_valid)
    assert np.isin(grasp[action_valid], [0, 1]).all()
    pinch, flange, selected_tool = [np.full((n, 4, 4), np.nan) for _ in range(3)]
    pinch[pose_valid] = base_camera @ camera_poses[pose_valid]
    selected_tool[action_valid] = tools[grasp[action_valid].astype(int)]
    flange[action_valid] = pinch[action_valid] @ np.linalg.inv(selected_tool[action_valid])
    checked_transform(pinch[pose_valid])
    checked_transform(flange[action_valid])
    assert np.isnan(flange[~action_valid]).all()
    # Separate rotation/vector formula verifies multiplication order and one mounting rotation.
    r = (base_camera[:3, :3] @ camera_poses[action_valid, :3, :3]
         @ selected_tool[action_valid, :3, :3].transpose(0, 2, 1))
    p = (camera_poses[action_valid, :3, 3] @ base_camera[:3, :3].T + base_camera[:3, 3]
         - np.einsum('nij,nj->ni', r, selected_tool[action_valid, :3, 3]))
    np.testing.assert_allclose(flange[action_valid, :3, :3], r, atol=2e-12, rtol=0)
    np.testing.assert_allclose(flange[action_valid, :3, 3], p, atol=2e-12, rtol=0)
    np.testing.assert_allclose(flange[action_valid] @ selected_tool[action_valid], pinch[action_valid], atol=2e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.inv(base_camera) @ pinch[pose_valid], camera_poses[pose_valid], atol=2e-6, rtol=0)
    # Gripper flange +Y is the pinch opening axis; flange +Z is its forward axis.
    np.testing.assert_allclose(flange[action_valid, :3, 1], pinch[action_valid, :3, 0], atol=2e-6, rtol=0)
    np.testing.assert_allclose(flange[action_valid, :3, 2], pinch[action_valid, :3, 1], atol=2e-6, rtol=0)
    return pinch, flange, selected_tool


def encodings(pose, valid, time):
    n = len(pose)
    quat = np.full((n, 4), np.nan)
    rpy = np.full((n, 3), np.nan)
    unwrapped = np.full((n, 3), np.nan)
    if valid.any():
        rotation = Rotation.from_matrix(pose[valid, :3, :3])
        quat[valid] = rotation.as_quat()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected')
            rpy[valid] = rotation.as_euler('xyz')
        ids = np.flatnonzero(valid)
        breaks = np.flatnonzero((np.diff(ids) != 1) | (np.diff(time[ids]) > MAX_GAP_S)) + 1
        for segment in np.split(ids, breaks):
            unwrapped[segment] = np.unwrap(rpy[segment], axis=0)
            for i, j in zip(segment[:-1], segment[1:]):
                if np.dot(quat[i], quat[j]) < 0:
                    quat[j] *= -1
        np.testing.assert_allclose(Rotation.from_quat(quat[valid]).as_matrix(), pose[valid, :3, :3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(Rotation.from_euler('xyz', rpy[valid]).as_matrix(), pose[valid, :3, :3], atol=2e-6, rtol=0)
    return quat, rpy, unwrapped


def pose_steps(pose, valid, time):
    dt = np.r_[np.nan, np.diff(time)]
    pair = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= MAX_GAP_S)
    distance, angle = np.full(len(pose), np.nan), np.full(len(pose), np.nan)
    rows = np.flatnonzero(pair)
    distance[rows] = np.linalg.norm(pose[rows, :3, 3] - pose[rows-1, :3, 3], axis=1) * 1000
    relative = pose[rows-1, :3, :3].transpose(0, 2, 1) @ pose[rows, :3, :3]
    if len(rows):
        angle[rows] = np.degrees(Rotation.from_matrix(relative).magnitude())
    return pair, distance, angle


def self_check(tools):
    base, pose = np.eye(4), np.repeat(np.eye(4)[None], 7, axis=0)
    base[:3, :3] = Rotation.from_rotvec([.5, -.8, .3]).as_matrix()
    base[:3, 3] = [.4, -.2, .5]
    pose[:, :3, :3] = Rotation.from_rotvec(np.arange(21).reshape(7, 3)*.03).as_matrix()
    pose[:, :3, 3] = np.arange(21).reshape(7, 3)*.01
    pose[2] = pose[1]
    good = np.array([True, True, True, False, True, True, True])
    pose[~good] = np.nan
    grasp = np.array([0, 0, 1, -1, -1, 1, 1])
    valid = good & np.isin(grasp, [0, 1])
    pinch, flange, selected = map_sparse(pose, base, tools, good, valid, grasp)
    np.testing.assert_array_equal(pinch[2], pinch[1])
    np.testing.assert_allclose(flange[2, :3, :3], flange[1, :3, :3], atol=1e-12, rtol=0)
    step = np.linalg.norm(flange[2, :3, 3] - flange[1, :3, 3])*1000
    np.testing.assert_allclose(step, 12.350191038159236, atol=1e-9, rtol=0)
    time = np.arange(7)/15
    time[6] += .3
    pair, distance, angle = pose_steps(flange, valid, time)
    assert not pair[3] and not pair[4] and not pair[5] and not pair[6]
    encodings(flange, valid, time)
    return dict(status='passed', noncommuting_frame_and_tool_composition=True,
                independent_rotation_vector_formula=True, transform_roundtrip=True,
                invalid_frames_remain_nan=True, invalid_or_long_gaps_not_bridged=True,
                switch_pinch_pose_held=True, switch_flange_offset_mm=step,
                mounting_rotation_applied_once=True)


def export_variant(path, raw_episode, output, calibration, calibration_path, tools, geometry, geometry_path):
    input_sha = sha(path)
    with np.load(path, allow_pickle=False) as z:
        source = {k: z[k].copy() for k in z.files}
    meta = json.loads(str(source['metadata_json']))
    capture = json.loads((raw_episode/'metadata.json').read_text())
    records = [json.loads(x) for x in (raw_episode/'frames.jsonl').read_text().splitlines() if x.strip()]
    ids = np.asarray([r['index'] for r in records], np.int64)
    timestamps = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    np.testing.assert_array_equal(source['frame_index'], ids)
    np.testing.assert_array_equal(source['zed_image_timestamp_ns'], timestamps)
    np.testing.assert_array_equal(source['camera_matrix'], capture['cameras']['zed']['left']['K'])
    np.testing.assert_allclose(source['camera_matrix'], calibration['camera']['K'], atol=.1, rtol=0)
    assert str(capture['cameras']['zed']['serial']) == str(calibration['camera']['serial'])
    assert str(source['camera_name']) == 'zed_left' and str(source['hand']) == 'left'
    assert meta['pose_version'] == 6 and meta['hold_duration_frames'] == 1
    assert meta['gripper_mode'] == 'binary'
    n = len(ids)
    assert n > 0 and len(source['T_camera_gripper']) == n
    time = source['time_s'].astype(float)
    assert np.isfinite(time).all() and np.all(np.diff(time) > 0)
    np.testing.assert_array_equal(time, (timestamps-timestamps[0])*1e-9)
    pose_valid, valid = source['valid'].astype(bool), source['action_valid'].astype(bool)
    grasp_valid = source['grasp_valid'].astype(bool)
    grasp = source['grasp_state'].copy()
    np.testing.assert_array_equal(valid, pose_valid & grasp_valid)
    assert np.isin(grasp[grasp_valid], [0, 1]).all()
    assert (grasp[~grasp_valid] == -1).all()
    base = np.asarray(calibration['T_base_zed'], float)
    pinch, flange, selected = map_sparse(source['T_camera_gripper'], base, tools, pose_valid, valid, grasp)
    quat, rpy, unwrap = encodings(flange, valid, time)
    pair, distance, angle = pose_steps(flange, valid, time)
    pinch_pair, pinch_distance, pinch_angle = pose_steps(pinch, pose_valid, time)
    held = source['pose_held_for_gripper_switch'].astype(bool)
    holds_checked = []
    offset = float(np.linalg.norm(tools[1, :3, 3]-tools[0, :3, 3])*1000)
    for i in np.flatnonzero(held):
        assert i > 0 and source['gripper_switch'][i]
        np.testing.assert_array_equal(source['T_camera_gripper'][i], source['T_camera_gripper'][i-1])
        np.testing.assert_array_equal(pinch[i], pinch[i-1])
        if pair[i]:
            np.testing.assert_allclose(distance[i], offset, atol=1e-8, rtol=0)
            np.testing.assert_allclose(angle[i], 0., atol=1e-8, rtol=0)
            holds_checked.append(int(ids[i]))
    command = np.where(grasp_valid, 850*(1-grasp), np.nan)
    action7, action10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    action7[valid] = np.c_[flange[valid, :3, 3], unwrap[valid], grasp[valid]]
    action10[valid] = np.c_[flange[valid, :3, 3], flange[valid, :3, :2].reshape(-1, 6), grasp[valid]]
    metadata = dict(schema_version=1, episode=raw_episode.name, variant=path.stem,
        source_v6_npz=str(path.resolve()), source_v6_sha256=input_sha,
        source_raw_metadata_sha256=sha(raw_episode/'metadata.json'),
        source_raw_frames_jsonl_sha256=sha(raw_episode/'frames.jsonl'),
        converter=str(Path(__file__).resolve()), converter_sha256=sha(__file__),
        camera_extrinsics=str(calibration_path.resolve()), camera_extrinsics_sha256=sha(calibration_path),
        calibration_validation_status=calibration['validation_status'], calibration_fit_error=calibration['fit_error'],
        calibration_validation_error=calibration['validation_error'],
        physical_gripper_geometry_source=str(geometry_path.resolve()), physical_gripper_geometry_sha256=sha(geometry_path),
        physical_gripper_asset_sha256=geometry['gripper_geometry']['asset_sha256'],
        tool_calibration_measured=False, tool_reference=geometry['gripper_geometry']['reference'],
        flange_reference='xArm7 link_eef; gripper base attaches with identity transform',
        mapping='T_base_flange = T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch(grasp_state))',
        mounting_rotation='Included once in T_flange_pinch; pinch X=flangeY, pinchY=flangeZ, pinchZ=flangeX',
        coordinate_convention='T_A_B maps B coordinates into A; right-handed robot base',
        translation_unit='m', angle_unit='rad', quaternion_order='xyzw', rpy_convention='scipy lowercase xyz / extrinsic fixed-axis XYZ',
        action7_order='base_flange_xyz_m, unwrapped_rpy_xyz_rad, binary_grasp',
        action10_order='base_flange_xyz_m, R[:, :2].reshape(6) row-major, binary_grasp',
        gripper_convention='0=open,1=closed,-1=invalid; SDK850open,0closed; invalid SDK=NaN',
        invalid_policy='All captured frames retained. Invalid full actions have all-NaN flange pose and action vectors; no interpolation or deletion.',
        T_base_virtual_hand_validity='source_pose_valid; may be available when binary grasp is invalid',
        valid='source_action_valid = source_pose_valid & grasp_valid',
        step_policy='Only adjacent captured valid actions with 0<dt<=0.2 seconds; never bridge gaps',
        input_pose_version=6, operation_hand='left',
        v6_hold_semantics='Pinch pose held only at binary switch frame; flange translates by 12.350191mm because physical tool length changes. The following frame resumes the corresponding V5 trajectory.',
        additional_smoothing=False, new_ik=False, collision_checked=False,
        offline_only=True, hardware_connections=0, robot_commands_sent=False,
        camera_pose_assumption='Selected matching-serial calibration; no camera-motion compensation.',
        source_v6_metadata=meta)
    data = {k: source[k].copy() for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns',
        'zed_host_timestamp_unix_ns','time_s','camera_matrix','grasp_state','grasp_valid','position_source',
        'invalid_reason','gripper_switch','pose_held_for_gripper_switch','pose_hold_source_index')}
    data.update(source_pose_valid=pose_valid, source_action_valid=valid, valid=valid.copy(),
        T_camera_gripper=source['T_camera_gripper'].copy(), T_base_zed=base.copy(),
        T_base_virtual_hand=pinch, T_base_flange=flange, T_flange_pinch=selected,
        position_base_m=flange[:, :3, 3].copy(), rotation_base_matrix=flange[:, :3, :3].copy(),
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrap,
        gripper_sdk_position=command, gripper_closure_fraction=np.where(grasp_valid, grasp, np.nan),
        gripper_open_fraction=np.where(grasp_valid, 1-grasp, np.nan),
        action_base_xyz_rpy_closure=action7, action_base_10d_closure=action10,
        step_valid=pair, translation_step_mm=distance, rotation_step_deg=angle,
        pinch_step_valid=pinch_pair, pinch_translation_step_mm=pinch_distance, pinch_rotation_step_deg=pinch_angle,
        camera_name=np.asarray('zed_left'), hand=np.asarray('left'), robot_base_calibrated=np.asarray(True),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False)))
    destination = output/raw_episode.name
    destination.mkdir(parents=True, exist_ok=True)
    stem = destination/path.stem.replace('wilor_v6_', 'robot_v6_')
    tmp = stem.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(stem.with_suffix('.npz'))
    columns = ['frame_index','zed_image_timestamp_ns','time_s','valid','source_pose_valid','grasp_valid',
               'x_m','y_m','z_m','qx','qy','qz','qw','roll_rad','pitch_rad','yaw_rad',
               'grasp_state','gripper_sdk_position','pose_held_for_gripper_switch','position_source',
               'translation_step_mm','rotation_step_deg','invalid_reason']
    json_rows = []
    tmp = stem.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for i in range(n):
            row = {k: plain(data[k][i]) for k in columns if k in data}
            row.update(zip(['x_m','y_m','z_m'], plain(data['position_base_m'][i])))
            row.update(zip(['qx','qy','qz','qw'], plain(quat[i])))
            row.update(zip(['roll_rad','pitch_rad','yaw_rad'], plain(rpy[i])))
            writer.writerow(row)
            # String timestamps prevent nanosecond precision loss in JavaScript readers.
            row['zed_image_timestamp_ns'] = str(int(timestamps[i]))
            row.update(T_base_flange=plain(flange[i]), T_base_virtual_hand=plain(pinch[i]),
                       T_flange_pinch=plain(selected[i]), quaternion_xyzw=plain(quat[i]),
                       rpy_xyz_unwrapped_rad=plain(unwrap[i]))
            json_rows.append(row)
    tmp.replace(stem.with_suffix('.csv'))
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=json_rows))
    assert sha(path) == input_sha
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as check:
        np.testing.assert_array_equal(check['frame_index'], ids)
        np.testing.assert_array_equal(check['T_base_flange'], flange)
        assert np.isnan(check['T_base_flange'][~valid]).all()
    jump = pair & ((distance > 50.) | (angle > 30.))
    def maximum(a):
        return float(np.nanmax(a)) if np.isfinite(a).any() else None
    summary = dict(episode=raw_episode.name, stage=meta['variant'], frames=n,
        valid_actions=int(valid.sum()), invalid_actions=int((~valid).sum()), source_valid_poses=int(pose_valid.sum()),
        hold_frames=int(held.sum()), held_flange_offset_checked_frames=holds_checked,
        adjacent_valid_pairs=int(pair.sum()), flange_step_gt50mm=int((pair & (distance>50.)).sum()),
        flange_angle_gt30deg=int((pair & (angle>30.)).sum()), flange_either_threshold_count=int(jump.sum()),
        max_flange_step_mm=maximum(distance), max_flange_rotation_step_deg=maximum(angle),
        max_pinch_step_mm=maximum(pinch_distance), max_pinch_rotation_step_deg=maximum(pinch_angle),
        jump_frames=[dict(frame_index=int(ids[i]), time_s=float(time[i]), translation_mm=float(distance[i]),
                          rotation_deg=float(angle[i]), gripper_switch=bool(data['gripper_switch'][i]),
                          pose_held=bool(held[i])) for i in np.flatnonzero(jump)],
        transform_roundtrip_verified=True, independent_vector_formula_verified=True,
        source_sha256=input_sha, output_sha256={ext:sha(stem.with_suffix(ext)) for ext in ('.npz','.csv','.json')})
    write_json(stem.with_name(stem.name+'_summary.json'), summary)
    return summary


def write_readme(output, report):
    lines = [f"# {report['data_batch']} V6 机器人基座／法兰轨迹", '',
        f"状态：`{report['status']}`。已转换 {report['episode_count']} 条、{report['total_unique_frames']} 个采集帧，每条保留 raw 和 smoothed 两版。", '',
        '每个 episode 下的 `robot_v6_raw` / `robot_v6_smoothed` 包含 NPZ、CSV、JSON。XYZ 单位米，姿态为旋转矩阵／xyzw 四元数／XYZ RPY 弧度。夹爪保持 0=开、1=关，SDK 开850／关0。', '',
        f"`T_base_flange = T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch(grasp))`。ZED {report['camera_serial']} 外参使用 {report['calibration_fit_poses']} 个拟合姿态，另有 {report['calibration_validation_poses']} 个独立验证姿态，标记 `{report['calibration_validation_status']}`。", '',
        '精确复用既有物理 URDF 二值工具矩阵（开162.140204mm、关174.490395mm），安装旋转只计一次，目标参考为 xArm7 `link_eef` 法兰。工具几何来自已归档 URDF，未新增实测 TCP 标定。', '',
        'V6 只在开合切换帧保持指尖中点位姿。因为工具长度随开合改变，同一帧法兰位置仍会移动12.350191mm；法兰转角保持不变，下一帧继续原V5轨迹。', '',
        '所有采集帧保留。无效完整动作的法兰矩阵、XYZ、姿态和动作向量为NaN，`valid=False`；无效夹爪状态为-1，SDK为NaN。CSV为空单元格，JSON用null。没有插值、删帧、额外平滑或重新估计姿态。', '',
        '相邻点统计只比较连续且有效、时间间隔不超过0.2秒的采集帧；不跨无效帧或长时间缺口。', '',
        '| 版本 | 有效动作／全部帧 | 位移>50mm | 转角>30° | 两者任一 | 最大位移 | 最大转角 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for stage in STAGES:
        rows = [x for x in report['episodes'] if x['stage'].endswith('_'+stage)]
        if not rows:
            continue
        def mx(key):
            values=[x[key] for x in rows if x[key] is not None]
            return max(values) if values else float('nan')
        lines.append(f"| {stage} | {sum(x['valid_actions'] for x in rows)}／{sum(x['frames'] for x in rows)} | "
                     f"{sum(x['flange_step_gt50mm'] for x in rows)} | {sum(x['flange_angle_gt30deg'] for x in rows)} | "
                     f"{sum(x['flange_either_threshold_count'] for x in rows)} | {mx('max_flange_step_mm'):.3f}mm | {mx('max_flange_rotation_step_deg'):.3f}° |")
    lines += ['', '逐段跳变帧及输出SHA-256见 `conversion_report.json` 和每版 `_summary.json`。已独立检查矩阵往返、旋转／平移向量展开、工具安装轴、二值夹爪和切换帧工具补偿。', '',
              '这些是离线标签转换，未进行IK可达性、碰撞或真机验证，没有训练、上传或发送机械臂命令。', '',
              '复现：', '', '```bash',
              f"preours/.egoforce_env/bin/python scripts/prepare_oct19_robot_trajectories.py --data-root '{report['data_root']}' --calibration '{report['camera_extrinsics']}'", '```', '']
    (output/'README.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--input-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--source-manifest', type=Path, help='Audited manifest; default DATA_ROOT/source_manifest.json')
    parser.add_argument('--geometry-report', type=Path, default=GEOMETRY_REPORT)
    parser.add_argument('--episode', action='append', help='Optional exact episode name for a partial smoke run')
    parser.add_argument('--self-check-only', action='store_true')
    args = parser.parse_args()
    tools, geometry = load_geometry(args.geometry_report)
    synthetic = self_check(tools)
    if args.self_check_only:
        print(json.dumps(synthetic, indent=2)); return
    root = args.data_root.resolve()
    inputs = (args.input_root or root/'processed_v6/trajectories').resolve()
    output = (args.output_root or root/'robot_trajectories').resolve()
    calibration_path = (args.calibration or root/'calibration/derived/zed_20261019_23poses/extrinsics_zed.yaml').resolve()
    calibration = yaml.safe_load(calibration_path.read_text())
    assert calibration['units'] == 'meters' and calibration['cammount_link'] == 'link_base'
    assert calibration['camera']['stream'] == 'left_rectified_optical'
    checked_transform(calibration['T_base_zed'])
    inventory, manifest_path = capture_inventory(root, args.source_manifest)
    expected = sorted(inventory)
    selected = args.episode or expected
    assert set(selected) <= set(expected) and len(set(selected)) == len(selected)
    paths = [(ep,stage,inputs/ep/f'wilor_v6_{stage}.npz') for ep in selected for stage in STAGES]
    missing = [str(path) for ep,stage,path in paths if not path.is_file()]
    if missing:
        parser.error('V6 outputs are not ready: '+', '.join(missing))
    provenance_before = {str(p):sha(p) for p in [manifest_path,calibration_path,args.geometry_report,Path(__file__),
        *[p for ep,stage,p in paths], *[root/'policy_data'/ep/name for ep in selected for name in ['metadata.json','frames.jsonl']]]}
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for ep, stage, path in paths:
        report = export_variant(path,root/'policy_data'/ep,output,calibration,calibration_path,tools,geometry,args.geometry_report)
        reports.append(report)
        print(f"{ep} {stage}: {report['valid_actions']}/{report['frames']} valid", flush=True)
    assert provenance_before == {p:sha(p) for p in provenance_before}
    total = sum(x['frames'] for x in reports if x['stage'].endswith('_raw'))
    for ep in selected:
        rows=[r for r in reports if r['episode']==ep]
        assert len(rows)==2 and rows[0]['frames']==rows[1]['frames']==inventory[ep]
    full = set(selected) == set(expected)
    if full:
        assert total == sum(inventory.values())
    result = dict(status='complete' if full else 'partial_selected_episodes',
        created_utc=datetime.now(timezone.utc).isoformat(), expected_episode_count=len(expected),
        expected_frame_count=sum(inventory.values()), data_batch=root.name, data_root=str(root),
        source_manifest=str(manifest_path), source_manifest_sha256=sha(manifest_path),
        camera_extrinsics=str(calibration_path), camera_serial=str(calibration['camera']['serial']),
        calibration_fit_poses=calibration.get('num_samples', calibration['fit_error'].get('count')),
        calibration_validation_poses=calibration['validation_error'].get('count'),
        episode_count=len(selected), total_unique_frames=total, trajectory_variants=len(reports),
        npz_csv_json_file_count=3*len(reports), hardware_connections=0, robot_commands_sent=False,
        source_preservation_passed=True, source_sha256=provenance_before, synthetic_checks=synthetic,
        extrinsics_sha256=sha(calibration_path), calibration_validation_status=calibration['validation_status'],
        T_base_zed=calibration['T_base_zed'], T_flange_pinch_open=tools[0], T_flange_pinch_closed=tools[1],
        tool_offset_change_mm=float(np.linalg.norm(tools[1,:3,3]-tools[0,:3,3])*1000), episodes=reports)
    write_json(output/'conversion_report.json', result)
    write_readme(output, result)
    print(json.dumps({k:result[k] for k in ('status','episode_count','total_unique_frames','trajectory_variants')},indent=2))


if __name__ == '__main__':
    main()
