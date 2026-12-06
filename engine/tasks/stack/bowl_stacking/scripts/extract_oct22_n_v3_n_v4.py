#!/usr/bin/env python3
"""Export independent virtual grasp-center paths with separate gripper events."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from make_continuous_gripper_trajectories import smooth_scalar, valid_segments
from prepare_oct19_robot_trajectories import (
    capture_inventory, checked_transform, encodings, plain, pose_steps, sha, write_json,
)

REPO = Path(__file__).resolve().parents[1]
SOURCES = ('tip_depth', 'palm_depth', 'wilor_fallback')
SIGMA, GAP = .1, .2


def load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key].copy() for key in arrays.files}


def counts(source):
    return {key: int(np.sum(source == key)) for key in np.unique(source)}


def source_weights(time, valid, source, stage):
    classes = SOURCES if 'wilor_model' not in source else ('wilor_model',)
    weights = np.zeros((len(time), len(classes)), float)
    if stage == 'raw':
        for j, name in enumerate(classes):
            weights[valid, j] = source[valid] == name
    else:
        for segment in valid_segments(valid, time, GAP):
            for i in segment:
                ids = segment[np.abs(time[segment] - time[i]) <= 3 * SIGMA + 1e-12]
                w = np.exp(-.5 * ((time[ids] - time[i]) / SIGMA) ** 2)
                for j, name in enumerate(classes):
                    weights[i, j] = w[source[ids] == name].sum() / w.sum()
    np.testing.assert_allclose(weights[valid].sum(axis=1), 1, atol=1e-14)
    return np.asarray(classes), weights


def write_points(stem, data):
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    fields = ['frame_index', 'zed_image_timestamp_ns', 'time_s', 'position_valid',
              'orientation_valid', 'pose_valid', 'position_source_raw',
              'depth_anchor_count_raw', 'pose_source_index',
              'center_x_m', 'center_y_m', 'center_z_m', 'qx', 'qy', 'qz', 'qw',
              'roll_rad', 'pitch_rad', 'yaw_rad', 'translation_step_mm', 'rotation_step_deg']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in range(len(data['frame_index'])):
            row = {key: plain(data[key][i]) for key in fields if key in data}
            row.update(zip(('center_x_m', 'center_y_m', 'center_z_m'),
                           plain(data['grasp_center_position_m'][i])))
            row.update(zip(('qx', 'qy', 'qz', 'qw'), plain(data['quaternion_xyzw'][i])))
            row.update(zip(('roll_rad', 'pitch_rad', 'yaw_rad'),
                           plain(data['rpy_xyz_unwrapped_rad'][i])))
            writer.writerow(row)
            row['zed_image_timestamp_ns'] = str(int(data['zed_image_timestamp_ns'][i]))
            row['T_reference_grasp_center'] = plain(data['T_reference_grasp_center'][i])
            row['position_source_weight_classes'] = plain(data['position_source_weight_classes'])
            row['position_source_weights'] = plain(data['position_source_weights'][i])
            records.append(row)
    write_json(stem.with_suffix('.json'), {
        'metadata': json.loads(str(data['metadata_json'])), 'frames': records,
    })


def signals(out, source):
    state = source['grasp_state'].astype(np.int8)
    valid = source['aperture_valid'].astype(bool)
    assert np.isin(state[valid], [0, 1]).all()
    fields = ['frame_index', 'zed_image_timestamp_ns', 'time_s', 'grasp_valid',
              'grasp_state', 'gripper_sdk_position']
    rows = []
    with (out / 'gripper_signals.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in range(len(state)):
            row = dict(frame_index=int(source['frame_index'][i]),
                       zed_image_timestamp_ns=int(source['zed_image_timestamp_ns'][i]),
                       time_s=float(source['time_s'][i]), grasp_valid=bool(valid[i]),
                       grasp_state=int(state[i]),
                       gripper_sdk_position=850 * (1 - int(state[i])) if valid[i] else None)
            writer.writerow(row)
            row['zed_image_timestamp_ns'] = str(row['zed_image_timestamp_ns'])
            rows.append(row)
    indices = np.flatnonzero(valid[1:] & valid[:-1] & (state[1:] != state[:-1])) + 1
    events = [dict(source_frame=int(source['frame_index'][i]),
                   source_index=int(i), time_s=float(source['time_s'][i]),
                   from_state=int(state[i-1]), to_state=int(state[i]),
                   command='close' if state[i] else 'open') for i in indices]
    write_json(out / 'gripper_events.json', dict(
        state_convention='0=open, 1=closed; SDK850=open, SDK0=closed',
        event_semantics='Saved demonstration signal edges, not measured physical contact or completion.',
        pose_policy='Independent signals. No previous/next pose copy, pose lock, or binary-state tool mapping.',
        execution_semantics='A runtime must reach the grasp/release center before actuating, account for the physical tool, and wait for grip/contact completion before proceeding.',
        robot_commands_sent=False, events=events, signals=rows))
    return events


def export(root, version, episode, fused, reference, base_camera, calibration, inputs):
    out = root / version / 'episodes' / episode
    out.mkdir(parents=True, exist_ok=True)
    raw = reference['raw']
    n = len(raw['time_s'])
    model_points = fused['keypoints_wilor_camera_m']
    fused_points = fused['keypoints_fused_camera_m']
    pure_center = model_points[:, :2].mean(axis=1)
    center = (fused_points if version == 'n_v3' else model_points)[:, :2].mean(axis=1)
    if version == 'n_v3':
        np.testing.assert_allclose(center, raw['position_camera_m'], rtol=0, atol=1e-14)
        source = fused['position_source'].copy()
        anchor_count = fused['depth_support_count'].copy()
        valid = raw['position_valid'] & np.isfinite(center).all(axis=1)
    else:
        source = np.full(n, 'wilor_model', dtype='<U16')
        anchor_count = np.zeros(n, np.int16)
        valid = raw['source_hand_present'] & np.isfinite(center).all(axis=1) & (center[:, 2] > 0)
    assert np.all(np.diff(raw['frame_index']) == 1)
    assert np.all(np.diff(raw['zed_image_timestamp_ns']) > 0)
    for key in ('frame_index', 'zed_image_timestamp_ns', 'camera_matrix'):
        np.testing.assert_array_equal(raw[key], fused[key])
    events = signals(out, raw)
    provenance = dict(
        frame_index=raw['frame_index'], zed_image_timestamp_ns=raw['zed_image_timestamp_ns'],
        position_source_raw=source, position_valid=valid,
        depth_anchor_count_raw=anchor_count,
        depth_anchor_indices_mps=np.asarray([5, 6, 8, 11]),
        depth_anchor_names=np.asarray(['wrist', 'thumb_mcp', 'index_mcp', 'middle_mcp']),
        source_keypoints_wilor_camera_m=model_points,
        raw_model_tip_midpoint_camera_m=pure_center,
        raw_output_tip_midpoint_camera_m=center,
        model_to_output_translation_m=center - pure_center,
        model_depth_used=np.asarray(version == 'n_v3'),
        supplied_depth_sample_m=fused['depth_sample_m'],
        supplied_depth_sample_valid=fused['depth_sample_valid'],
        supplied_depth_anchor_inlier=fused['anchor_inlier'],
        supplied_depth_arrays_usage=np.asarray('Used saved old fusion' if version == 'n_v3'
                                                else 'Diagnostic source only; none used in n_v4 output'),
    )
    np.savez_compressed(out / 'raw_position_provenance.npz', **provenance)
    variants = []
    for stage in ('raw', 'smoothed'):
        attitude = reference[stage]
        np.testing.assert_array_equal(attitude['frame_index'], raw['frame_index'])
        if stage == 'raw':
            xyz = center.copy()
        elif version == 'n_v3':
            xyz = attitude['position_camera_m'].copy()
        else:
            xyz = np.column_stack([smooth_scalar(raw['time_s'], center[:, axis], valid,
                                                SIGMA, GAP) for axis in range(3)])
        orientation_valid = attitude['rotation_valid'].astype(bool)
        pose_valid = valid & orientation_valid
        transform = np.full((n, 4, 4), np.nan)
        transform[pose_valid] = np.eye(4)
        transform[pose_valid, :3, :3] = attitude['rotation_matrix'][pose_valid]
        transform[pose_valid, :3, 3] = xyz[pose_valid]
        checked_transform(transform[pose_valid])
        classes, weights = source_weights(raw['time_s'], valid, source, stage)
        camera_to_base = np.full_like(transform, np.nan)
        camera_to_base[pose_valid] = base_camera @ transform[pose_valid]
        for frame, poses in (('camera', transform), ('base', camera_to_base)):
            quat, rpy, unwrap = encodings(poses, pose_valid, raw['time_s'])
            pair, step, angle = pose_steps(poses, pose_valid, raw['time_s'])
            metadata = dict(
                schema_version=1, trajectory_version=version, stage=stage, episode=episode,
                coordinate_frame='zed_left_rectified_optical' if frame == 'camera' else 'robot_base',
                camera_axis_convention='X right, Y down, Z forward; optical Z, metres',
                controlled_point='virtual_thumb_index_fingertip_midpoint', controlled_frame='grasp_center_not_flange',
                position_definition=('Saved old Sapiens2/ZED-depth-assisted WiLoR fingertip midpoint; no new fusion or thresholds'
                                     if version == 'n_v3' else
                                     'Pure WiLoR monocular left-hand 3D fingertip midpoint; no depth alignment, scaling, or first-frame translation'),
                orientation_definition='WiLoR global MANO thumb-IP/index-DIP SO(3) midpoint with the existing fixed left-hand gripper basis; source V5 before V6/n_v2 pose replacement',
                orientation_source_version='wilor_v5_' + stage,
                gripper_signal_file='gripper_signals.csv', gripper_event_file='gripper_events.json',
                gripper_changes_pose=False, switch_pose_replacement=False,
                binary_state_tool_compensation=False, flange_targets_exported=False,
                pose_source_index_definition='Current frame identity; smoothing uses neighboring same-episode samples independently of gripper state.',
                position_source_count_scope='Raw frame origins before temporal smoothing, not scalar coordinate counts or prediction confidence',
                position_source_classes=plain(classes),
                position_source_weights_definition='Normalized contributing raw-source Gaussian mass for this output position; raw stage is one-hot',
                position_smoothing='none' if stage == 'raw' else 'Normalized time-domain Gaussian sigma=0.1s, support=+/-0.3s, max_gap=0.2s; inherited V5 for n_v3, same filter on pure model XYZ for n_v4',
                orientation_smoothing='none' if stage == 'raw' else 'Inherited V5 Gaussian-weighted Rotation.mean on SO(3), sigma=0.1s, support=+/-0.3s',
                offline_future_frames_used=stage == 'smoothed',
                calibration_file=str(calibration), calibration_sha256=sha(calibration),
                camera_serial='19518649', camera_extrinsics_applied=frame == 'base',
                calibration_validation_status='insufficient_independent_poses',
                units=dict(position='metres', rpy='radians', quaternion_order='xyzw', euler='extrinsic xyz'),
                source_sha256=inputs,
                method_limit='Depth-assisted points retain predicted WiLoR relative shape and attitude. Monocular absolute scale/depth is not measured. Neither output is a physical contact/TCP measurement.',
                execution_note='Grasp-center targets are not flange commands. A compatible executor must apply calibrated physical tool geometry and event timing; do not feed these files into the old flange replay loader.',
                hardware_connections=0, robot_commands_sent=False,
            )
            data = {key: raw[key].copy() for key in (
                'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix')}
            data.update(
                grasp_center_position_m=poses[:, :3, 3].copy(),
                grasp_center_rotation_matrix=poses[:, :3, :3].copy(),
                T_reference_grasp_center=poses, position_valid=valid.copy(),
                orientation_valid=orientation_valid, pose_valid=pose_valid,
                quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrap,
                position_source_raw=source, position_source_weight_classes=classes,
                position_source_weights=weights, depth_anchor_count_raw=anchor_count,
                pose_source_index=np.arange(n, dtype=np.int32),
                gripper_pose_replaced=np.zeros(n, bool),
                step_valid=pair, translation_step_mm=step, rotation_step_deg=angle,
                T_base_camera=base_camera, coordinate_frame=np.asarray(metadata['coordinate_frame']),
                controlled_frame=np.asarray('grasp_center_not_flange'),
                metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
            )
            stem = out / f'grasp_center_{frame}_{version}_{stage}'
            write_points(stem, data)
            variants.append(dict(stage=stage, coordinate_frame=frame, pose_valid=int(pose_valid.sum()),
                                 max_step_mm=float(np.nanmax(step)), max_rotation_step_deg=float(np.nanmax(angle))))
    report = dict(episode=episode, frames=n, valid_position_frames=int(valid.sum()),
                  position_sources_raw=counts(source), events=events,
                  depth_supported_frames=int(np.sum(np.isin(source, ['tip_depth', 'palm_depth']) & valid)),
                  model_only_frames=int(np.sum(np.isin(source, ['wilor_fallback', 'wilor_model']) & valid)),
                  raw_anchor_support_distribution=counts(anchor_count),
                  invalid_position_frames=int((~valid).sum()), variants=variants)
    write_json(out / 'summary.json', report)
    return report


def finish(root, version, reports, calibration):
    out = root / version
    (out / 'calibration').mkdir(exist_ok=True)
    shutil.copy2(calibration, out / 'calibration' / 'extrinsics_zed.yaml')
    shutil.copy2(__file__, out / Path(__file__).name)
    total = sum(row['frames'] for row in reports)
    sources = {}
    for row in reports:
        for key, value in row['position_sources_raw'].items():
            sources[key] = sources.get(key, 0) + value
    report = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(),
                  version=version, episode_count=len(reports), total_frames=total,
                  position_sources_raw=sources,
                  depth_supported_frames=sum(r['depth_supported_frames'] for r in reports),
                  model_only_frames=sum(r['model_only_frames'] for r in reports),
                  source_percentages_raw={k: v / total * 100 for k, v in sources.items()},
                  no_switch_pose_lock=True, no_binary_state_tool_mapping=True,
                  output_frame='virtual grasp center, NOT robot flange',
                  hardware_connections=0, robot_commands_sent=False, episodes=reports)
    write_json(out / 'processing_report.json', report)
    method = ('沿用旧 Sapiens2 2D＋ZED 深度融合：可信指尖深度优先；否则腕部与掌部关节对齐 WiLoR 整体平移；掌部也不足时回退纯 WiLoR。'
              if version == 'n_v3' else
              '纯 WiLoR ViT-H/16 单目 3D 两指尖中点；完全不使用深度、掌部融合平移或首帧对齐。')
    text = f'''# {version} 抓取中心轨迹

{method}

共 {len(reports)} 段、{total} 帧。来源按原始轨迹逐帧统计：{json.dumps(sources, ensure_ascii=False)}。
姿态复用 V5 参考的 WiLoR 拇指 IP／食指 DIP 全局旋转中点及固定左手坐标基准。
raw 无新时间滤波；smoothed 的位置和旋转使用 100ms 高斯平滑、±300ms 支持，不跨无效帧或 >200ms 间隔。
来源计数对应 raw；smoothed 会混合邻帧，NPZ/JSON 的 position_source_weights 保留各来源的权重。

## 文件与坐标

episodes/<episode>/grasp_center_camera_{version}_{{raw,smoothed}}.npz/csv/json：ZED 左目光学系抓取中心。
episodes/<episode>/grasp_center_base_{version}_{{raw,smoothed}}.npz/csv/json：经该批外参转换到机器人基座的抓取中心。
XYZ 单位米，RPY 为 extrinsic xyz 弧度，四元数 xyzw；不是轴角。时间戳保留原始整数纳秒。
gripper_signals.csv 保留每帧 0开/1关（SDK850开/0关）；gripper_events.json 单独记录开闭边沿。

## 路径与开合独立

不复制上一帧或下一帧位姿，不锁定位姿，不按 0/1 切换工具长度。不导出法兰目标。
所有 pose_source_index 均为当前帧。开合只作为独立信号，修改它不会改变本版本路径。
这些点是 virtual grasp center，不可作为旧 replay 的 link_eef 法兰点直接执行。
执行端需要用实测工具几何换算：打开状态到达抓取中心，闭合时保持中心并确认抓稳，然后继续。
本次仅离线导出，未修复旧远程执行器，也没有连接或移动机械臂。

## 深度融合含义与限制

旧方案共有4候选锚点：腕部、拇指MCP、食指MCP、中指MCP（MPS索引5,6,8,11）。
优先腕部＋拇指MCP一致的2点分支；否则要求至少3个一致锚点。实际本批被接受帧均为3或4点。
它估计整体平移，WiLoR 相对手型、尺度和姿态仍是模型预测，不能称全部关节均由深度独立重建。
深度采样为7×7中位数，≥20有效像素、0.2<Z<3m、p90−p10≤40mm；锚点聚类40mm、最大平移250mm。
指尖分支要求掌部校验通过，两个指尖与掌部对齐模型均在30mm内。
外参独立验证只有1个姿态。深度是可见表面，骨架是模型几何；有效和平滑不等于物理抓取精度。
纯单目 n_v4 的绝对距离和尺度也未测量，不能预先认定更准。

逐帧来源见 CSV/NPZ，汇总见 processing_report.json。raw_position_provenance.npz 保存原始位置与源骨架。
'''
    (out / 'README.md').write_text(text)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=REPO / 'our_data' / '20261022')
    args = parser.parse_args()
    root = args.data_root.resolve()
    inventory, _ = capture_inventory(root)
    calibration = root / 'calibration' / 'zed_20261022_113447_416957' / 'extrinsics_zed.yaml'
    document = yaml.safe_load(calibration.read_text())
    base_camera = checked_transform(np.asarray(document['T_base_zed'], float))
    results = {version: [] for version in ('n_v3', 'n_v4')}
    hashes = {}
    for episode, n in inventory.items():
        fusion_path = root / 'work_v6' / 'episodes' / episode / 'sapiens2_depth_fused_actions.npz'
        reference_paths = {stage: root / 'processed_v6' / 'v5_reference' / episode / f'wilor_v5_{stage}.npz'
                           for stage in ('raw', 'smoothed')}
        inputs = [fusion_path, *reference_paths.values(), calibration]
        inputs += [root / 'policy_data' / episode / name for name in ('metadata.json', 'frames.jsonl')]
        hashes.update({str(p): sha(p) for p in inputs})
        source_hashes = {str(p): hashes[str(p)] for p in inputs}
        fused = load(fusion_path)
        reference = {stage: load(p) for stage, p in reference_paths.items()}
        assert len(fused['frame_index']) == n
        for version in results:
            results[version].append(export(root, version, episode, fused, reference,
                                           base_camera, calibration, source_hashes))
    for path, digest in hashes.items():
        assert sha(path) == digest, f'Source changed: {path}'
    for version in results:
        report = finish(root, version, results[version], calibration)
        print(json.dumps({key: report[key] for key in ('version', 'total_frames', 'position_sources_raw')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
