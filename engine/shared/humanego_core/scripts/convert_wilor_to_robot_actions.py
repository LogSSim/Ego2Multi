#!/usr/bin/env python3
"""Convert saved official WiLoR poses to HumanEgo virtual gripper actions.

This is an offline data conversion. It never imports a robot SDK, connects to
hardware, or sends motion commands. Robot TCP coordinates are exported only
when an explicit, validated calibration file is supplied.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.AriaHandsTypes import MidpointFrameBuilder
from hand_selection import operation_hand

STEM = 'wilor_robot_actions'


def safe_json(value):
    if isinstance(value, np.ndarray):
        return safe_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, dict):
        return {k: safe_json(v) for k, v in value.items()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def smooth_grasp_like_wilor(states, present, size=5, flicker_max=5):
    """Exact WiLoRHands._smooth_grasp_detection logic, including its edges.

    Missing hands enter the filter as zero, as in WiLoRHands; they are marked
    -1 again in the returned array. The upstream process calls this twice.
    """
    g = np.where(present, states, 0).astype(np.float32)
    g = (uniform_filter1d(g, size=size) > 0.5).astype(np.int8)
    for flip_val in (0, 1):
        count = 0
        for i in range(len(g)):
            if g[i] == flip_val:
                count += 1
            else:
                if 0 < count <= flicker_max:
                    for j in range(i - count, i):
                        g[j] = 1 - flip_val
                count = 0
    return np.where(present, g, -1).astype(np.int8)


def reference_grasp_smoothing(states, present, passes):
    """QA against the actual upstream method without importing its model stack."""
    source = ROOT / 'preprocess/WiLoRHands.py'
    tree = ast.parse(source.read_text())
    methods = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == '_smooth_grasp_detection']
    if len(methods) != 1:
        raise ValueError('Cannot uniquely locate upstream WiLoR grasp smoothing for QA')
    namespace = {'np': np, 'AriaHands': object}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), namespace)
    sequence = SimpleNamespace(hands=[SimpleNamespace(
        hand_l=None, hand_r=SimpleNamespace(grasp_state=int(s)) if ok else None)
        for s, ok in zip(states, present)])
    self = SimpleNamespace(cfg=SimpleNamespace(grasp_flicker_max_len=5))
    for _ in range(passes):
        namespace['_smooth_grasp_detection'](self, sequence, size=5)
    return np.asarray([frame.hand_r.grasp_state if frame.hand_r else -1
                       for frame in sequence.hands], np.int8)


def validate_transform(value, name):
    if value is None:
        raise ValueError(f'{name} is null; supply a measured calibration transform')
    try:
        t = np.asarray(value, np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a numeric 4x4 transform') from exc
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError(f'{name} must be a finite 4x4 transform')
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError(f'{name} must have bottom row [0,0,0,1]')
    r = t[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0) or not np.isclose(np.linalg.det(r), 1, atol=1e-5, rtol=0):
        raise ValueError(f'{name} must contain a right-handed orthonormal rotation')
    return t.copy()


def calibration_for_episode(config, episode, frame_index, timestamps):
    """Validate static or explicitly aligned per-frame base-from-camera poses."""
    if config is None:
        return None
    values = {k: v for k, v in config.items() if k != 'episodes'}
    if 'episodes' in config:
        episodes = config['episodes']
        if not isinstance(episodes, dict) or episode not in episodes or not isinstance(episodes[episode], dict):
            raise ValueError(f'Calibration has no episode entry for {episode}')
        values.update(episodes[episode])
    if values.get('camera_name') != 'zed_left':
        raise ValueError('Calibration camera_name must equal zed_left')
    if values.get('translation_unit') != 'm':
        raise ValueError('Calibration translation_unit must equal m')
    if values.get('episode') is not None and values['episode'] != episode:
        raise ValueError(f'Calibration episode does not match {episode}')
    tcp = validate_transform(values.get('T_tcp_gripper'), 'T_tcp_gripper')
    base_value = values.get('T_base_camera')
    if base_value is None:
        raise ValueError('T_base_camera is null; calibration is required for robot-base export')
    base = np.asarray(base_value, np.float64)
    if base.shape == (4, 4):
        base = np.repeat(validate_transform(base, 'T_base_camera')[None], len(frame_index), axis=0)
        mode = 'static'
    elif base.shape == (len(frame_index), 4, 4):
        supplied_frames = np.asarray(values.get('frame_index'))
        supplied_times = np.asarray(values.get('zed_image_timestamp_ns'))
        # Float timestamps lose nanoseconds at Unix-epoch magnitudes. Require
        # JSON integers and compare integer arrays before accepting alignment.
        if supplied_frames.dtype.kind not in 'iu' or not np.array_equal(supplied_frames, frame_index):
            raise ValueError('Per-frame T_base_camera requires exactly matching frame_index')
        if supplied_times.dtype.kind not in 'iu' or not np.array_equal(supplied_times, timestamps):
            raise ValueError('Per-frame T_base_camera requires exactly matching zed_image_timestamp_ns')
        base = np.stack([validate_transform(t, f'T_base_camera[{i}]') for i, t in enumerate(base)])
        mode = 'per_frame'
    else:
        raise ValueError('T_base_camera must be [4,4] or [N,4,4] aligned to this episode')
    limits = []
    for key in ('gripper_open_position', 'gripper_closed_position'):
        value = values.get(key)
        if value is None or isinstance(value, (bool, str)):
            raise ValueError(f'{key} must be an explicit finite numeric endpoint')
        a = np.asarray(value, np.float64)
        if a.shape != () or not np.isfinite(a):
            raise ValueError(f'{key} must be an explicit finite numeric endpoint')
        limits.append(float(a))
    if limits[0] == limits[1]:
        raise ValueError('Gripper open and closed positions must differ')
    if not isinstance(values.get('gripper_position_unit'), str) or not values['gripper_position_unit'].strip():
        raise ValueError('Supply gripper_position_unit, for example xarm_sdk_native')
    return dict(T_base_camera=base, T_tcp_gripper=tcp, mode=mode,
                gripper_open_position=limits[0], gripper_closed_position=limits[1],
                gripper_position_unit=values['gripper_position_unit'])


def continuous_quaternions(transforms, valid):
    out = np.full((len(valid), 4), np.nan)
    previous = None
    for i in range(len(valid)):
        if not valid[i]:
            previous = None
            continue
        q = Rotation.from_matrix(transforms[i, :3, :3]).as_quat()
        if (previous is None and q[3] < 0) or (previous is not None and np.dot(previous, q) < 0):
            q = -q
        out[i], previous = q, q
    return out


def actions(transforms, grasp, valid):
    action10 = np.full((len(valid), 10), np.nan)
    action7 = np.full((len(valid), 7), np.nan)
    if valid.any():
        action10[valid, :3] = transforms[valid, :3, 3]
        action10[valid, 3:9] = transforms[valid, :3, :2].reshape(-1, 6)
        action10[valid, 9] = grasp[valid]
        action7[valid, :3] = transforms[valid, :3, 3]
        action7[valid, 3:6] = Rotation.from_matrix(transforms[valid, :3, :3]).as_euler('xyz')
        action7[valid, 6] = grasp[valid]
    return action10, action7


def grasp_intervals(states, indices, times):
    intervals = []
    i = 0
    while i < len(states):
        if states[i] != 1:
            i += 1
            continue
        end = i + 1
        while end < len(states) and states[end] == 1:
            end += 1
        intervals.append(dict(start_frame=int(indices[i]), end_frame=int(indices[end - 1]),
            start_time_s=float(times[i]), end_time_s=float(times[end - 1]),
            frames=end - i, endpoints='inclusive'))
        i = end
    return intervals


def build_episode(ep, config):
    path = ep / 'hand_pose_wilor_official.npz'
    with np.load(path, allow_pickle=False) as source:
        if str(source['camera_name']) != 'zed_left':
            raise ValueError(f'Expected zed_left source: {path}')
        hand, slot = operation_hand(source)
        p = source['keypoints_camera_m'][:, slot].astype(np.float64)
        present = source['output_present'][:, slot].copy()
        data = {k: source[k].copy() for k in (
            'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
        data['detection_confidence'] = source['detection_confidence'][:, slot].copy()
    n = len(p)
    if not n:
        raise ValueError(f'Empty source: {path}')
    if not (np.diff(data['frame_index']) > 0).all() or not (np.diff(data['zed_image_timestamp_ns']) > 0).all():
        raise ValueError(f'Frames and ZED timestamps must strictly increase: {path}')
    data['time_s'] = (data['zed_image_timestamp_ns'] - data['zed_image_timestamp_ns'][0]) * 1e-9
    needed = p[:, [0, 1, 5, 6, 8, 11]]
    hand_valid = present & np.isfinite(needed).all(axis=(1, 2)) & (needed[..., 2] > 0).all(axis=1)
    pose = np.full((n, 4, 4), np.nan)
    valid = np.zeros(n, bool)
    fallback = np.zeros(n, bool)
    sign_flipped = np.zeros(n, bool)
    builder = MidpointFrameBuilder(use_sign_consistency=True)
    previous = None
    for i in range(n):
        if not hand_valid[i]:
            previous = None
            continue
        midpoint = (p[i, 0] + p[i, 1]) / 2
        kwargs = dict(thumb_w=p[i, 0], index_w=p[i, 1], thumb_base_w=p[i, 6],
                      index_base_w=p[i, 8], wrist_w=p[i, 5], midpoint_w=midpoint)
        raw_r = builder.build(**kwargs, prev_R=None)
        r = builder.build(**kwargs, prev_R=previous)
        if r is None or not np.isfinite(r).all():
            previous = None
            continue
        pose[i] = builder._make_pose(r, midpoint)
        valid[i] = True
        fallback[i] = raw_r is None
        sign_flipped[i] = raw_r is not None and np.dot(raw_r[:, 0], r[:, 0]) < 0
        previous = r
    gap = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    palm = np.linalg.norm(p[:, 11] - p[:, 5], axis=1)
    ratio = np.full(n, np.nan)
    good_palm = hand_valid & (palm > .01)
    ratio[good_palm] = gap[good_palm] / palm[good_palm]
    raw = np.full(n, -1, np.int8)
    raw[good_palm] = (ratio[good_palm] < 1.0).astype(np.int8)
    raw[hand_valid & ~good_palm] = (gap[hand_valid & ~good_palm] < .105).astype(np.int8)
    pass1 = smooth_grasp_like_wilor(raw, hand_valid)
    final = smooth_grasp_like_wilor(pass1, hand_valid)
    valid &= final >= 0
    relative = np.full_like(pose, np.nan)
    first = int(np.flatnonzero(valid)[0]) if valid.any() else None
    if first is not None:
        relative[valid] = np.linalg.inv(pose[first]) @ pose[valid]
    a10, a7 = actions(pose, final, valid)
    rel10, rel7 = actions(relative, final, valid)
    data.update(T_camera_gripper=pose, action_camera_10d=a10,
        action_camera_xyz_rpy_grasp=a7, quaternion_xyzw=continuous_quaternions(pose, valid),
        T_first_gripper=relative, relative_first_action_10d=rel10,
        relative_first_xyz_rpy_grasp=rel7, valid=valid, output_present=present,
        grasp_valid=hand_valid, pose_orientation_fallback=fallback,
        pose_sign_consistency_flip=sign_flipped, pinch_distance_m=gap,
        palm_length_m=palm, pinch_ratio=ratio, grasp_distance_fallback_used=hand_valid & ~good_palm,
        grasp_state_raw=raw, grasp_state_smoothed_pass1=pass1, grasp_state=final,
        gripper_open_fraction=np.where(hand_valid, 1 - final, np.nan),
        thumb_tip_camera_m=p[:, 0], index_tip_camera_m=p[:, 1],
        first_valid_frame_index=np.asarray(data['frame_index'][first] if first is not None else -1))
    calibration = calibration_for_episode(config, ep.name, data['frame_index'], data['zed_image_timestamp_ns'])
    if calibration is not None:
        base = np.full_like(pose, np.nan)
        base[valid] = calibration['T_base_camera'][valid] @ pose[valid] @ np.linalg.inv(calibration['T_tcp_gripper'])
        xarm = np.full((n, 6), np.nan)
        xarm[valid, :3] = base[valid, :3, 3] * 1000
        xarm[valid, 3:] = Rotation.from_matrix(base[valid, :3, :3]).as_euler('xyz')
        data.update(T_base_tcp=base, T_base_camera=calibration['T_base_camera'],
            T_tcp_gripper=calibration['T_tcp_gripper'], xarm_xyz_mm_rpy_rad=xarm,
            gripper_position=np.where(valid,
                calibration['gripper_open_position'] + final *
                (calibration['gripper_closed_position'] - calibration['gripper_open_position']), np.nan))
    metadata = dict(schema_version=1, episode=ep.name, frames=n, hand=hand,
        valid_frames=int(valid.sum()), model='WiLoR official ViT-H/16, 32 blocks, FP32',
        source_file=str(path.resolve()), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        camera_name='zed_left', coordinates='ZED left optical frame: X right, Y down, Z forward; metres',
        transform_convention='T_a_b maps column-vector coordinates from b to a',
        pose_definition='Origin=thumb/index tip midpoint; X=thumb MCP to index MCP; Y=orthogonalized wrist to MCP-midpoint; Z=X cross Y; upstream prev_R sign continuity',
        pose_builder='preprocess.AriaHandsTypes.MidpointFrameBuilder.build',
        action_camera_10d_order=['x_m','y_m','z_m','R00','R01','R10','R11','R20','R21','grasp'],
        position_training_normalized=False,
        action_camera_xyz_rpy_grasp_order=['x_m','y_m','z_m','roll_rad','pitch_rad','yaw_rad','grasp'],
        rpy_convention='SciPy extrinsic xyz: R=Rz(yaw) Ry(pitch) Rx(roll)',
        quaternion_order='xyzw, signs continuous within valid segments',
        relative_definition='T_first_gripper[t]=inverse(T_camera_gripper[first_valid]) @ T_camera_gripper[t]',
        relative_limitation='Camera-frame relative trajectory; camera motion is not removed without calibrated per-frame extrinsics',
        grasp_convention='1=closed, 0=open, -1=invalid; heuristic state, not measured contact',
        grasp_rule='tip_gap / palm_length < 1.0; palm_length=norm(middle MCP-wrist); when palm<=0.01m use tip_gap<0.105m',
        grasp_filter='Exact WiLoRHands._smooth_grasp_detection twice: 5-frame uniform_filter1d (reflect), >0.5, flip runs of length<=5 using upstream edge behavior',
        grasp_fields=['grasp_state_raw','grasp_state_smoothed_pass1','grasp_state'],
        gripper_open_fraction='1 - grasp_state; binary HumanEgo control, not calibrated physical aperture',
        geometry_smoothing=False, keypoint_interpolation=False,
        position_scale='Original monocular WiLoR metres; not adjusted using ZED depth',
        robot_base_calibrated=calibration is not None, actual_robot_commands_sent=False,
        robot_pose_semantics='calibrated robot TCP in robot base' if calibration else 'virtual gripper in ZED camera; not robot-base TCP',
        valid_grasp_closed_frames=int(np.sum(final == 1)),
        grasp_closed_intervals=grasp_intervals(final, data['frame_index'], data['time_s']),
        grasp_raw_closed_intervals=grasp_intervals(raw, data['frame_index'], data['time_s']),
        duration_s=float(data['time_s'][-1]), first_valid_frame_index=int(data['first_valid_frame_index']),
        camera_matrix=data['camera_matrix'].tolist(),
        outputs=[f'{STEM}.npz', f'{STEM}.csv', f'{STEM}.json'])
    if calibration is not None:
        metadata['calibration'] = dict(mode=calibration['mode'],
            formula='T_base_tcp = T_base_camera @ T_camera_gripper @ inverse(T_tcp_gripper)',
            T_tcp_gripper=calibration['T_tcp_gripper'].tolist(),
            gripper_open_position=calibration['gripper_open_position'],
            gripper_closed_position=calibration['gripper_closed_position'],
            gripper_position_unit=calibration['gripper_position_unit'],
            xarm_pose_units='xyz millimetres, extrinsic xyz RPY radians')
    metadata['qa'] = validate_results(data, metadata, p, calibration)
    return data, metadata


def validate_results(data, metadata, p, calibration):
    good = data['valid']
    t = data['T_camera_gripper']
    error = 0.0
    for name in ('T_camera_gripper', 'T_first_gripper'):
        for transform in data[name][good]:
            validate_transform(transform, name)
    if good.any():
        np.testing.assert_allclose(t[good, :3, 3], (p[good, 0] + p[good, 1]) / 2, atol=1e-12)
        first = np.flatnonzero(good)[0]
        np.testing.assert_allclose(data['T_first_gripper'][first], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(t[first] @ data['T_first_gripper'][good], t[good], atol=1e-12)
        for pose_key, action_key in (('T_camera_gripper','action_camera_10d'), ('T_first_gripper','relative_first_action_10d')):
            expected = data[pose_key][good, :3, :2].reshape(-1, 6)
            np.testing.assert_allclose(data[action_key][good, 3:9], expected, atol=1e-12)
        error = float(np.max(np.abs(Rotation.from_quat(data['quaternion_xyzw'][good]).as_matrix() - t[good, :3, :3])))
        assert error < 1e-10
        np.testing.assert_allclose(Rotation.from_euler('xyz', data['action_camera_xyz_rpy_grasp'][good, 3:6]).as_matrix(),
            t[good, :3, :3], atol=1e-10)
    for passes, key in ((1, 'grasp_state_smoothed_pass1'), (2, 'grasp_state')):
        np.testing.assert_array_equal(reference_grasp_smoothing(data['grasp_state_raw'], data['grasp_valid'], passes), data[key])
    np.testing.assert_array_equal(data['gripper_open_fraction'][data['grasp_valid']], 1 - data['grasp_state'][data['grasp_valid']])
    if calibration is None:
        assert 'T_base_tcp' not in data and 'xarm_xyz_mm_rpy_rad' not in data and 'gripper_position' not in data
    else:
        for transform in data['T_base_tcp'][good]:
            validate_transform(transform, 'T_base_tcp')
        reconstructed = np.linalg.inv(calibration['T_base_camera'][good]) @ data['T_base_tcp'][good] @ calibration['T_tcp_gripper']
        np.testing.assert_allclose(reconstructed, t[good], atol=1e-10)
        np.testing.assert_allclose(data['xarm_xyz_mm_rpy_rad'][good, :3] / 1000, data['T_base_tcp'][good, :3, 3], atol=1e-12)
    return dict(valid_se3=True, midpoint_positions_exact=True, first_relative_pose_identity=True,
        relative_pose_composition_verified=True, rotation6d_order_verified=True,
        rpy_rotation_roundtrip_verified=True, quaternion_max_matrix_error=error,
        grasp_pass1_and_pass2_equal_actual_upstream_method=True,
        invalid_robot_base_outputs_absent_without_calibration=calibration is None,
        calibrated_tcp_composition_verified=calibration is not None)


def write_episode(ep, data, metadata):
    n = len(data['frame_index'])
    fixed = {'camera_matrix', 'first_valid_frame_index', 'T_tcp_gripper'}
    frame_fields = [k for k in data if k not in fixed]
    payload = dict(data, camera_name=np.asarray('zed_left'), hand=np.asarray(metadata['hand']),
                   robot_base_calibrated=np.asarray(metadata['robot_base_calibrated']),
                   metadata_json=np.asarray(json.dumps(metadata)))
    np.savez_compressed(ep / f'{STEM}.npz', **payload)
    records = [{k: safe_json(data[k][i]) for k in frame_fields} for i in range(n)]
    (ep / f'{STEM}.json').write_text(json.dumps(dict(metadata=metadata, frames=records), indent=2, allow_nan=False) + '\n')
    scalars = ['frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s','valid','detection_confidence',
        'pinch_distance_m','palm_length_m','pinch_ratio','grasp_state_raw','grasp_state_smoothed_pass1','grasp_state','gripper_open_fraction']
    vectors = {'action_camera_xyz_rpy_grasp': ['x_m','y_m','z_m','roll_rad','pitch_rad','yaw_rad','grasp'],
        'quaternion_xyzw': ['x','y','z','w'],
        'action_camera_10d': ['x','y','z','R00','R01','R10','R11','R20','R21','grasp'],
        'relative_first_action_10d': ['x','y','z','R00','R01','R10','R11','R20','R21','grasp']}
    if metadata['robot_base_calibrated']:
        scalars.append('gripper_position')
        vectors['xarm_xyz_mm_rpy_rad'] = ['x_mm','y_mm','z_mm','roll_rad','pitch_rad','yaw_rad']
    with (ep / f'{STEM}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(scalars + [f'{k}_{suffix}' for k, suffixes in vectors.items() for suffix in suffixes])
        for i in range(n):
            row = [data[k][i] for k in scalars]
            row.extend(v for k in vectors for v in data[k][i])
            writer.writerow([safe_json(v) for v in row])
    with np.load(ep / f'{STEM}.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['T_camera_gripper'], data['T_camera_gripper'])
        np.testing.assert_array_equal(saved['grasp_state'], data['grasp_state'])
    assert len(json.loads((ep / f'{STEM}.json').read_text())['frames']) == n
    with (ep / f'{STEM}.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == n


def write_readme(data_root, summaries):
    text = '''# WiLoR → HumanEgo 机械臂代理动作

使用已有官方 WiLoR ViT-H/16 完整32层FP32结果，不重新推理。每段已输出 `wilor_robot_actions.npz`、`.json`、`.csv`。

## 当前结果

- 右手拇指尖与食指尖中点作为虚拟夹持中心。
- X轴为拇指MCP→食指MCP；Y轴为手腕→MCP中点并正交化；Z=X×Y。直接复用 `MidpointFrameBuilder.build(prev_R)` 保持符号连续。
- 默认未提供机器人外参，因此只得到 **ZED左目相机系的虚拟末端位姿**；不是机器人基座TCP。没有连接或控制机械臂。
- 保留WiLoR单目估计的米制尺度，未做ZED深度校准、轨迹平滑或关键点插值。

## 主要字段

| 字段 | 形状/意义 |
|---|---|
| `T_camera_gripper` | [N,4,4]，局部虚拟夹持坐标→ZED左目相机 |
| `action_camera_10d` | [N,10]，xyz米 + R前两列按行展平 + grasp；未做训练统计归一化 |
| `action_camera_xyz_rpy_grasp` | [N,7]，xyz米、外旋xyz roll/pitch/yaw弧度、grasp |
| `quaternion_xyzw` | [N,4]，旋转四元数 |
| `T_first_gripper` | [N,4,4]，inverse(首有效相机系pose) @ 当前pose |
| `relative_first_action_10d` | 首帧相对位姿的10维动作 |
| `pinch_distance_m`, `palm_length_m`, `pinch_ratio` | 指尖间距、腕→中指MCP掌长、两者比值 |
| `grasp_state_raw`, `grasp_state_smoothed_pass1`, `grasp_state` | 原始、第一遍、第二遍后开闭状态；1闭/0开/-1无效 |
| `gripper_open_fraction` | 1−grasp，0闭/1开；二值控制，不是真实夹爪宽度 |
| `valid`, `grasp_valid`, `frame_index`, `time_s` | 有效性及原始帧号、从首ZED图像开始的秒数 |
| `timestamp_unix_ns`, `zed_image_timestamp_ns` | 保留int64原始纳秒时间戳 |

6D旋转顺序严格为 `[R00,R01,R10,R11,R20,R21]`。4×4矩阵以列向量定义，平移单位米；相机X向右、Y向下、Z向前。相机若移动，`T_first_gripper` 不会自动消除相机运动。

## 开闭规则

严格沿用本仓库WiLoRHands：`pinch_ratio < 1.0`闭合；掌长≤0.01m时回退为`pinch_distance_m < 0.105`。随后原样运行两遍5帧均值、0.5二值阈值和最长5帧的flicker抑制，保留上游边界行为。逐帧QA直接执行上游方法比对。该状态是手势启发式，不是物理接触测量。

## 重新生成

```bash
preours/.egoforce_env/bin/python scripts/convert_wilor_to_robot_actions.py
```

## 可选机器人标定

`wilor_robot_calibration.example.json`的null必须替换成真实标定值，脚本不会将null当作单位矩阵。需要：`camera_name=zed_left`、`translation_unit=m`、`T_base_camera`、`T_tcp_gripper`、夹爪开闭端点及SDK单位。

```bash
preours/.egoforce_env/bin/python scripts/convert_wilor_to_robot_actions.py --calibration /absolute/path/measured_calibration.json
```

只有标定通过才额外导出：

`T_base_tcp = T_base_camera @ T_camera_gripper @ inverse(T_tcp_gripper)`

以及`xarm_xyz_mm_rpy_rad`（xyz毫米、RPY弧度）和`gripper_position`（指定SDK原始单位）。开合端点可递增或递减，但必须有限且不相等。

静态外参用[4,4]。移动相机可用[N,4,4]，必须同时给出完全匹配的`frame_index`与`zed_image_timestamp_ns`；多段不同外参放在JSON的`episodes[episode_name]`字典中。不得把未知的移动相机外参假设为恒定。输出仍是离线数据，不执行IK、可达性检查或机器人动作。

## QA与闭合区间

QA覆盖SE(3)、位姿中点、首帧相对变换、6D顺序、RPY/四元数往返、两遍抓取滤波与原仓库逐元素一致，以及文件读回。帧号从0计数，区间两端均包含。

'''
    for summary in summaries:
        intervals = ', '.join(f"{a['start_frame']}–{a['end_frame']} ({a['start_time_s']:.2f}–{a['end_time_s']:.2f}s)" for a in summary['grasp_closed_intervals']) or '无'
        text += f"- `{summary['episode']}`：{summary['valid_frames']}/{summary['frames']}有效；闭合 {intervals}。\n"
    (data_root / f'{STEM}_README.md').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--episode')
    parser.add_argument('--calibration', type=Path)
    args = parser.parse_args()
    config = None
    if args.calibration is not None:
        config = json.loads(args.calibration.read_text())
        if not isinstance(config, dict):
            parser.error('Calibration JSON must be an object')
    episodes = [args.data_root / args.episode] if args.episode else sorted(
        p.parent for p in args.data_root.glob('episode_*/hand_pose_wilor_official.npz'))
    if not episodes:
        parser.error('No official WiLoR results found')
    # Validate every episode/calibration before replacing any output.
    built = [(ep, *build_episode(ep, config)) for ep in episodes]
    summaries = []
    for ep, data, summary in built:
        if args.calibration is not None:
            summary['calibration_file'] = str(args.calibration.resolve())
            summary['calibration_sha256'] = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
        write_episode(ep, data, summary)
        summaries.append(summary)
        print(json.dumps(dict(episode=ep.name, valid=summary['valid_frames'],
            closed_intervals=summary['grasp_closed_intervals']), ensure_ascii=False), flush=True)
    result = dict(model='WiLoR ViT-H/16 + HumanEgo midpoint frame',
        total_frames=sum(s['frames'] for s in summaries), valid_frames=sum(s['valid_frames'] for s in summaries),
        robot_base_calibrated=config is not None, actual_robot_commands_sent=False, episodes=summaries)
    (args.data_root / f'{STEM}_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    example = dict(schema_version=1, camera_name='zed_left', translation_unit='m',
        T_base_camera=None, T_tcp_gripper=None, gripper_open_position=None,
        gripper_closed_position=None, gripper_position_unit='xarm_sdk_native',
        notes='Replace every null with measured values. T_a_b maps b to a. Never assume identity for unknown extrinsics. For per-frame camera poses also supply frame_index and zed_image_timestamp_ns; episode-specific values may go in episodes[episode_name].')
    example_path = args.data_root / 'wilor_robot_calibration.example.json'
    if not example_path.exists():
        example_path.write_text(json.dumps(example, indent=2) + '\n')
    write_readme(args.data_root, summaries)
    print(f"Completed {result['valid_frames']}/{result['total_frames']} valid offline actions. Calibrated: {config is not None}")


if __name__ == '__main__':
    main()
