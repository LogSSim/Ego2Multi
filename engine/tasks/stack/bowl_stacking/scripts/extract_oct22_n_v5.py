#!/usr/bin/env python3
"""n_v5: preserve existing position/gripper; use HumanEgo MCP/wrist attitude."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from preprocess.AriaHandsTypes import MidpointFrameBuilder
from extract_oct22_n_v3_n_v4 import load, write_points
from make_continuous_gripper_trajectories import smooth_pose
from prepare_oct19_robot_trajectories import (
    checked_transform, encodings, plain, pose_steps, sha, write_json,
)

SIGMA, GAP = .1, .2
VERSION = 'n_v5'


def geometry_rotations(points, time, present):
    """Call the original builder, resetting continuity across missing frames/gaps."""
    n = len(points)
    rotation = np.full((n, 3, 3), np.nan)
    valid, fallback, flipped = [np.zeros(n, bool) for _ in range(3)]
    builder = MidpointFrameBuilder(use_sign_consistency=True)
    previous = None
    required = points[:, [0, 1, 5, 6, 8]]
    finite = (present & np.isfinite(required).all(axis=(1, 2)) &
              (required[..., 2] > 0).all(axis=1))
    for i in range(n):
        if i and time[i] - time[i - 1] > GAP:
            previous = None
        if not finite[i]:
            previous = None
            continue
        kwargs = dict(thumb_w=points[i, 0], index_w=points[i, 1],
                      thumb_base_w=points[i, 6], index_base_w=points[i, 8],
                      wrist_w=points[i, 5],
                      midpoint_w=points[i, :2].mean(axis=0))
        without_history = builder.build(**kwargs, prev_R=None)
        result = builder.build(**kwargs, prev_R=previous)
        if result is None or not np.isfinite(result).all():
            previous = None
            continue
        rotation[i] = result
        valid[i] = True
        fallback[i] = without_history is None
        flipped[i] = without_history is not None and without_history[:, 0] @ result[:, 0] < 0
        previous = result
    return rotation, valid, fallback, flipped


def stats(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return dict(count=int(len(a)), median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                maximum=float(a.max())) if len(a) else dict(count=0)


def episode_export(root, out, episode, source_version, inputs):
    source_dir = root / source_version / 'episodes' / episode
    source = {stage: load(source_dir / f'grasp_center_camera_{source_version}_{stage}.npz')
              for stage in ('raw', 'smoothed')}
    fused = load(root / 'work_v6' / 'episodes' / episode / 'sapiens2_depth_fused_actions.npz')
    raw, time = source['raw'], source['raw']['time_s']
    points_key = 'keypoints_fused_camera_m' if source_version == 'n_v3' else 'keypoints_wilor_camera_m'
    points = fused[points_key]
    n = len(time)
    for key in ('frame_index', 'zed_image_timestamp_ns', 'camera_matrix'):
        np.testing.assert_array_equal(fused[key], raw[key])
    rotation, valid, fallback, flipped = geometry_rotations(points, time, fused['output_present'])
    assert valid.all(), 'This release must retain all captured frames as usable targets'
    # Existing depth fusion translates every joint equally. Its historical geometric
    # attitude should match the same original builder; this is an independent audit.
    previous_geometric_error = np.rad2deg(Rotation.from_matrix(
        rotation[valid].transpose(0, 2, 1) @ fused['T_camera_gripper'][valid, :3, :3]).magnitude())
    np.testing.assert_allclose(previous_geometric_error, 0, atol=1e-10, rtol=0)
    transform = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = raw['grasp_center_position_m']
    filtered_rotation = smooth_pose(time, transform, valid, SIGMA, GAP)[:, :3, :3]
    target = out / 'episodes' / episode
    target.mkdir(parents=True)
    for name in ('gripper_signals.csv', 'gripper_events.json', 'raw_position_provenance.npz'):
        shutil.copy2(source_dir / name, target / name)
        assert sha(source_dir / name) == sha(target / name)
    np.savez_compressed(target / 'raw_orientation_provenance.npz',
        frame_index=raw['frame_index'], zed_image_timestamp_ns=raw['zed_image_timestamp_ns'],
        time_s=time, keypoint_indices_mps=np.asarray([5, 6, 8]),
        keypoint_names=np.asarray(['wrist', 'thumb_MCP', 'index_MCP']),
        keypoints_camera_m=points[:, [5, 6, 8]],
        raw_rotation_matrix=rotation, orientation_valid=valid,
        orientation_previous_frame_fallback=fallback, orientation_sign_consistency_flip=flipped,
        builder_source_sha256=np.asarray(sha(REPO / 'preprocess/AriaHandsTypes.py')))
    reports = []
    for stage in ('raw', 'smoothed'):
        baseline = source[stage]
        xyz = baseline['grasp_center_position_m'].copy()
        attitude = rotation if stage == 'raw' else filtered_rotation
        pose_valid = baseline['position_valid'] & valid
        camera = np.full((n, 4, 4), np.nan)
        camera[pose_valid] = np.eye(4)
        camera[pose_valid, :3, :3] = attitude[pose_valid]
        camera[pose_valid, :3, 3] = xyz[pose_valid]
        checked_transform(camera[pose_valid])
        old_error = np.full(n, np.nan)
        comparison_valid = pose_valid & baseline['orientation_valid']
        old_error[comparison_valid] = np.rad2deg(Rotation.from_matrix(
            baseline['grasp_center_rotation_matrix'][comparison_valid].transpose(0, 2, 1) @
            attitude[comparison_valid]).magnitude())
        base_camera = checked_transform(baseline['T_base_camera'])
        base = np.full_like(camera, np.nan)
        base[pose_valid] = base_camera @ camera[pose_valid]
        for frame, poses in (('camera', camera), ('base', base)):
            baseline_frame = load(source_dir / f'grasp_center_{frame}_{source_version}_{stage}.npz')
            metadata = json.loads(str(baseline_frame['metadata_json']))
            metadata.update(
                trajectory_version=VERSION, position_source_version=source_version,
                orientation_definition='Exact HumanEgo MidpointFrameBuilder: X=normalize(index_MCP-thumb_MCP); Y=orthogonalized MCP_midpoint-wrist; Z=X cross Y; prev_R sign consistency; no additional fixed MANO basis',
                orientation_source_version='HumanEgo MCP/wrist geometry',
                orientation_builder='preprocess.AriaHandsTypes.MidpointFrameBuilder.build',
                orientation_keypoint_source=points_key, orientation_keypoint_indices_mps=[5, 6, 8],
                orientation_smoothing='none' if stage == 'raw' else 'Gaussian-weighted Rotation.mean on SO(3); sigma=0.1s, support=+/-0.3s, max_gap=0.2s; one pass on raw geometric attitude',
                position_policy='Corresponding-stage position copied exactly from ' + source_version,
                gripper_policy='Unmodified independent binary signals from ' + source_version,
                wrist_to_tip_axis_used=False, extra_mano_to_gripper_rotation_applied=False,
                raw_orientation_uses_model_local_joint_rotations=False,
                orientation_geometry_origin='thumb/index fingertip midpoint; axis directions use MCP bases and wrist',
                orientation_previous_frame_fallback_count=int(fallback.sum()),
                orientation_sign_consistency_flip_count=int(flipped.sum()),
                source_sha256=inputs, hardware_connections=0, robot_commands_sent=False)
            data = {k: v.copy() for k, v in baseline_frame.items()}
            quat, rpy, unwrapped = encodings(poses, pose_valid, time)
            pair, distance, angle = pose_steps(poses, pose_valid, time)
            data.update(
                grasp_center_position_m=poses[:, :3, 3].copy(),
                grasp_center_rotation_matrix=poses[:, :3, :3].copy(),
                T_reference_grasp_center=poses, orientation_valid=valid.copy(), pose_valid=pose_valid,
                quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
                step_valid=pair, translation_step_mm=distance, rotation_step_deg=angle,
                orientation_previous_frame_fallback=fallback.copy(),
                orientation_sign_consistency_flip=flipped.copy(),
                orientation_difference_from_distal_joint_midpoint_deg=old_error,
                metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
            # New attitude can change the flange position after tool compensation;
            # it must not change the grasp-center XYZ or its source attribution.
            for key in ('grasp_center_position_m', 'position_valid', 'position_source_raw',
                        'position_source_weight_classes', 'position_source_weights',
                        'depth_anchor_count_raw', 'pose_source_index', 'gripper_pose_replaced'):
                np.testing.assert_array_equal(data[key], baseline_frame[key])
            write_points(target / f'grasp_center_{frame}_{VERSION}_{stage}', data)
            reports.append(dict(stage=stage, coordinate_frame=frame, frames=n,
                valid_frames=int(pose_valid.sum()), grasp_center_xyz_exactly_unchanged=True,
                max_step_mm=float(np.nanmax(distance)), max_rotation_step_deg=float(np.nanmax(angle)),
                difference_from_old_orientation_deg=stats(old_error)))
    counts = {str(k): int(v) for k, v in zip(*np.unique(raw['position_source_raw'], return_counts=True))}
    report = dict(episode=episode, frames=n, valid_frames=int(valid.sum()),
        position_source_version=source_version, position_sources_raw=counts,
        previous_frame_fallback_count=int(fallback.sum()), sign_consistency_flip_count=int(flipped.sum()),
        historical_humanego_geometry_match_max_deg=float(previous_geometric_error.max()),
        binary_gripper_signals_exactly_unchanged=True, variants=reports)
    write_json(target / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=REPO / 'our_data/20261022')
    parser.add_argument('--position-source', choices=['n_v3', 'n_v4'], default='n_v3')
    args = parser.parse_args()
    root = args.data_root.resolve()
    out = root / VERSION
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing version: {out}')
    source = root / args.position_source
    episodes = sorted(p.name for p in (source / 'episodes').iterdir() if p.is_dir())
    builder = REPO / 'preprocess/AriaHandsTypes.py'
    inputs = [p for p in source.rglob('*') if p.is_file()]
    inputs += [root / 'work_v6/episodes' / ep / 'sapiens2_depth_fused_actions.npz' for ep in episodes]
    inputs += [builder]
    hashes = {str(p): sha(p) for p in inputs}
    out.mkdir()
    reports = [episode_export(root, out, ep, args.position_source, hashes) for ep in episodes]
    (out / 'calibration').mkdir()
    shutil.copy2(source / 'calibration/extrinsics_zed.yaml', out / 'calibration/extrinsics_zed.yaml')
    shutil.copy2(__file__, out / Path(__file__).name)
    shutil.copy2(builder, out / 'HumanEgo_AriaHandsTypes.py')
    for path, digest in hashes.items():
        assert sha(path) == digest, f'Existing source changed: {path}'
    total = sum(r['frames'] for r in reports)
    counts = {}
    for report in reports:
        for key, value in report['position_sources_raw'].items():
            counts[key] = counts.get(key, 0) + value
    report = dict(status='complete', version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
        position_source_version=args.position_source, episode_count=len(reports), total_frames=total,
        position_sources_raw=counts, grasp_center_xyz_exactly_unchanged=True,
        binary_gripper_signals_exactly_unchanged=True,
        humanego_builder_exactly_reused=True, source_files_unchanged=True,
        no_switch_pose_lock=True, no_binary_state_tool_mapping=True,
        hardware_connections=0, robot_commands_sent=False, episodes=reports)
    write_json(out / 'processing_report.json', report)
    (out / 'README.md').write_text(f'''# n_v5 HumanEgo 几何姿态

本批 {len(reports)} 段、{total} 帧；位置严格复制 {args.position_source} 对应 raw/smoothed 阶段的两指尖中点，开合二值信号逐字节保留。
默认 n_v3 位置是已有 Sapiens2/ZED 深度辅助 WiLoR 融合；n_v4 才是纯模型位置。本版不重新推理或采样深度。

姿态直接调用 preprocess/AriaHandsTypes.py 的 MidpointFrameBuilder.build：
X = normalize(食指MCP − 拇指MCP)；Y = 腕部→两MCP中点方向在 X 的正交平面上的投影；Z = X×Y。
MPS21 索引：腕部5、拇指MCP6、食指MCP8。原点仍为拇指尖0与食指尖1中点。
使用原实现 prev_R 符号连续性；退化时可退回上一有效姿态，跨无效帧或 >200ms 间隔重置。
不再使用 MANO IP/DIP 全局旋转中点、不额外叠加 MANO 中立手基准，也不将腕部→指尖中点作为接近轴。
raw 为原始几何姿态；smoothed 为 SO(3) 加权平均，sigma=100ms、支持±300ms，离线使用前后帧。
位置保持现有对应阶段平滑结果，未重复滤波；0开/1关独立，不锁定、不复制切换帧位姿、不按开合切换工具长度。

episodes/*/grasp_center_{{camera,base}}_n_v5_{{raw,smoothed}}.npz/csv/json 是抓取中心位姿，不能作为法兰目标直接执行。
XYZ 单位米，RPY 为 extrinsic xyz 弧度，四元数 xyzw；相机/机器人基座变换沿用同批标定。
raw_orientation_provenance.npz 保存姿态骨架、原始旋转、连续性/退化标记；raw_position_provenance.npz 沿用位置来源。
姿态改变后，法兰 XYZ 也会随工具补偿旋转变化，即使抓取中心 XYZ 未变。名义工具几何和视觉骨架不能保证实物接触精度。
''')
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in paths))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
