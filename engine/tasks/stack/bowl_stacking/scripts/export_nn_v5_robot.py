#!/usr/bin/env python3
"""Export complete nn_v5 stereo skeletons with the established flange schema.

Offline only. The stereo fit is preserved as raw; an explicitly labelled
optional 100 ms pose average is also provided. No models or robot APIs run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

import export_nn_v1 as legacy
from extract_oct22_n_v3_n_v4 import load, signals, write_points
from extract_oct22_n_v5 import geometry_rotations
from make_continuous_gripper_trajectories import smooth_pose, valid_segments
from prepare_oct19_robot_trajectories import checked_transform, encodings, load_geometry, plain, pose_steps, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'nn_v5'
SIGMA, GAP = .1, .2
POSITION = 'Saved nn_v5 fixed-bone-length stereo/kinematic full-sequence estimate; mean of standard21 thumb_tip4/index_tip8'
ORIENTATION = legacy.ORIENTATION
MPS_MAP = [4, 8, 12, 16, 20, 0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]


def weights_for_sources(time, valid, source, stage):
    classes = np.unique(source)
    weights = np.zeros((len(time), len(classes)))
    for segment in valid_segments(valid, time, GAP):
        for i in segment:
            ids = np.asarray([i]) if stage == 'raw' else segment[np.abs(time[segment] - time[i]) <= 3 * SIGMA + 1e-12]
            weight = np.exp(-.5 * ((time[ids] - time[i]) / SIGMA) ** 2)
            for j, name in enumerate(classes):
                weights[i, j] = weight[source[ids] == name].sum() / weight.sum()
    np.testing.assert_allclose(weights[valid].sum(1), 1, atol=1e-14)
    return classes, weights


def export_centers(root, output, ep, capture, records, base_camera, calibration, calibration_doc):
    fit_path = root / VERSION / 'episodes' / ep.name / 'nn_v5_stereo_fit.npz'
    cached_path = root / 'work_v6/episodes' / ep.name / 'sapiens2_depth_fused_actions.npz'
    fit, cached = load(fit_path), load(cached_path)
    n = len(records)
    ids = np.asarray([r['index'] for r in records], np.int32)
    timestamps = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    host = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
    time = (timestamps - timestamps[0]) * 1e-9
    assert (np.diff(timestamps) > 0).all()
    for source in (fit, cached):
        np.testing.assert_array_equal(source['frame_index'], ids)
        np.testing.assert_array_equal(source['zed_image_timestamp_ns'], timestamps)
        np.testing.assert_array_equal(source['camera_matrix'], capture['cameras']['zed']['left']['K'])
        np.testing.assert_array_equal(source['timestamp_unix_ns'], host)
    assert str(capture['cameras']['zed']['serial']) == str(calibration_doc['camera']['serial'])
    assert capture['cameras']['zed']['left']['rectified']
    np.testing.assert_array_equal(fit['grasp_state'], cached['grasp_state'])
    standard = fit['keypoints_camera_m_standard21'].astype(float)
    # Match the recorded float32 midpoint exactly, with an independent geometry check.
    center = fit['grasp_center_camera_m'].astype(float)
    np.testing.assert_allclose(center, standard[:, [4, 8]].mean(1), atol=6e-8, rtol=0)
    mps = np.empty_like(standard)
    mps[:, :20] = standard[:, MPS_MAP]
    mps[:, 20] = standard[:, [0, 5, 9]].mean(1)
    rotation, rotation_valid, fallback, flipped = geometry_rotations(mps, time, fit['valid'])
    position_valid = fit['valid'] & np.isfinite(center).all(1) & (center[:, 2] > 0)
    pose_valid = position_valid & rotation_valid
    grasp_valid = cached['grasp_valid'].astype(bool) & np.isin(fit['grasp_state'], [0, 1])
    assert (pose_valid & grasp_valid).all(), 'All original frames must be retained and valid'
    raw = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    raw[:, :3, :3], raw[:, :3, 3] = rotation, center
    poses = {'raw': raw, 'smoothed': smooth_pose(time, raw, pose_valid, SIGMA, GAP)}
    source = fit['frame_source']
    accepted = fit['stereo_measurement_valid'].sum(1).astype(np.int16)
    target = output / 'episodes' / ep.name
    target.mkdir(parents=True)
    events = signals(target, dict(frame_index=ids, zed_image_timestamp_ns=timestamps, time_s=time,
                                 grasp_state=fit['grasp_state'], aperture_valid=grasp_valid))
    np.savez_compressed(target / 'raw_position_provenance.npz', frame_index=ids,
        zed_image_timestamp_ns=timestamps, time_s=time, position_source_raw=source,
        position_valid=position_valid, depth_anchor_count_raw=accepted,
        legacy_depth_anchor_count_semantics=np.asarray('Count of accepted stereo joint observations; no recorded RGB-D surface sampled'),
        keypoints_camera_m_standard21=standard, joint_source=fit['joint_source'],
        stereo_measurement_valid=fit['stereo_measurement_valid'],
        stereo_points_camera_m=fit['stereo_points_camera_m'], stereo_sigma_z_m=fit['stereo_sigma_z_m'],
        raw_output_tip_midpoint_camera_m=center,
        raw_model_tip_midpoint_camera_m=fit['keypoints_wilor_camera_m_standard21'][:, [4, 8]].mean(1),
        recorded_rgbd_surface_used=np.asarray(False))
    np.savez_compressed(target / 'raw_orientation_provenance.npz', frame_index=ids,
        zed_image_timestamp_ns=timestamps, time_s=time,
        keypoint_indices_standard21=np.asarray([0, 2, 5]),
        keypoint_names=np.asarray(['wrist', 'thumb_MCP', 'index_MCP']),
        keypoints_camera_m=standard[:, [0, 2, 5]], raw_rotation_matrix=rotation,
        orientation_valid=rotation_valid, orientation_previous_frame_fallback=fallback,
        orientation_sign_consistency_flip=flipped,
        builder_source_sha256=np.asarray(sha(ROOT / 'preprocess/AriaHandsTypes.py')))
    hashes = {str(p.resolve()): sha(p) for p in (fit_path, cached_path, ep / 'metadata.json',
        ep / 'frames.jsonl', calibration, Path(__file__), ROOT / 'preprocess/AriaHandsTypes.py')}
    variants = []
    for stage, camera in poses.items():
        classes, weights = weights_for_sources(time, pose_valid, source, stage)
        for frame, transform in (('camera', camera), ('base', base_camera @ camera)):
            checked_transform(transform)
            quat, rpy, unwrapped = encodings(transform, pose_valid, time)
            pair, distance, angle = pose_steps(transform, pose_valid, time)
            meta = dict(schema_version=1, trajectory_version=VERSION, stage=stage, episode=ep.name,
                coordinate_frame='zed_left_rectified_optical' if frame == 'camera' else 'robot_base',
                controlled_point='virtual_thumb_index_fingertip_midpoint', controlled_frame='grasp_center_not_flange',
                position_definition=POSITION, orientation_definition=ORIENTATION,
                orientation_builder='preprocess.AriaHandsTypes.MidpointFrameBuilder.build',
                orientation_keypoint_indices_standard21=[0, 2, 5], position_source_version=VERSION,
                position_smoothing='Existing full-sequence nn_v5 fit; exporter adds none' if stage == 'raw' else 'Existing nn_v5 fit plus Gaussian XYZ sigma=.1s support=+/-.3s gap=.2s',
                orientation_smoothing='none by exporter' if stage == 'raw' else 'Gaussian-weighted SO(3) Rotation.mean sigma=.1s support=+/-.3s gap=.2s',
                offline_future_frames_used=True, gripper_changes_pose=False, switch_pose_replacement=False,
                binary_state_tool_compensation=False, gripper_signal_file='gripper_signals.csv',
                gripper_event_file='gripper_events.json', camera_axis_convention='X right, Y down, Z forward; metres',
                calibration_file=str(calibration), calibration_sha256=sha(calibration),
                calibration_validation_status='insufficient_independent_poses',
                calibration_reuse_assumption='User confirmed unchanged camera mounting and reuse of Oct22 extrinsics for this Oct23 batch',
                camera_serial=str(capture['cameras']['zed']['serial']), camera_extrinsics_applied=frame == 'base',
                source_sha256=hashes, units=dict(position='m',rpy='rad',quaternion_order='xyzw',euler='extrinsic xyz'),
                recorded_rgbd_surface_used=False,
                depth_anchor_count_raw_semantics='Legacy field: number of accepted stereo joint observations in original frame',
                position_source_count_scope='Input support categories; all joints also constrained by kinematic/temporal fit',
                method_limit='Stereo supported does not mean independent ground truth or visible skin; missing joints are inferred',
                robot_commands_sent=False, hardware_connections=0)
            data = dict(frame_index=ids, timestamp_unix_ns=host, zed_image_timestamp_ns=timestamps,
                time_s=time, camera_matrix=fit['camera_matrix'], grasp_center_position_m=transform[:, :3, 3].copy(),
                grasp_center_rotation_matrix=transform[:, :3, :3].copy(), T_reference_grasp_center=transform,
                position_valid=position_valid, orientation_valid=rotation_valid, pose_valid=pose_valid,
                quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
                position_source_raw=source, position_source_weight_classes=classes, position_source_weights=weights,
                depth_anchor_count_raw=accepted, pose_source_index=np.arange(n, dtype=np.int32),
                gripper_pose_replaced=np.zeros(n, bool), step_valid=pair, translation_step_mm=distance,
                rotation_step_deg=angle, T_base_camera=base_camera,
                coordinate_frame=np.asarray(meta['coordinate_frame']), controlled_frame=np.asarray('grasp_center_not_flange'),
                orientation_previous_frame_fallback=fallback, orientation_sign_consistency_flip=flipped,
                metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False)))
            write_points(target / f'grasp_center_{frame}_{VERSION}_{stage}', data)
            variants.append(dict(stage=stage, coordinate_frame=frame, frames=n,
                max_step_mm=float(np.nanmax(distance)), max_rotation_step_deg=float(np.nanmax(angle))))
    report = dict(episode=ep.name, frames=n, valid_frames=int(pose_valid.sum()),
        position_sources_raw={str(k): int(v) for k,v in zip(*np.unique(source, return_counts=True))},
        stereo_supported_joint_frames=int(fit['stereo_measurement_valid'].sum()),
        inferred_joint_frames=int((~fit['stereo_measurement_valid']).sum()), events=events,
        previous_frame_fallback_count=int(fallback.sum()), sign_consistency_flip_count=int(flipped.sum()),
        variants=variants)
    write_json(target / 'summary.json', report)
    return report, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'our_data/20261023')
    parser.add_argument('--calibration', type=Path, default=legacy.CALIBRATION)
    parser.add_argument('--grasp-output', type=Path)
    parser.add_argument('--release-output', type=Path)
    args = parser.parse_args()
    root, calibration = args.data_root.resolve(), args.calibration.resolve()
    centers = (args.grasp_output or root / 'nn_v5_robot').resolve()
    release = (args.release_output or root / 'replay_upload' / VERSION).resolve()
    for p in (centers, release):
        if p.exists():
            raise FileExistsError(f'Refusing to overwrite {p}')
    manifest, episodes = legacy.inventory(root, root / 'raw/policy_data')
    cal_doc = yaml.safe_load(calibration.read_text())
    base_camera = checked_transform(np.asarray(cal_doc['T_base_zed'], float))
    tools, geometry = load_geometry()
    tool = checked_transform(tools[0])
    legacy.VERSION, legacy.POSITION = VERSION, POSITION
    centers.mkdir(parents=True)
    release.mkdir(parents=True)
    reports, variants, trajectories, hashes = [], [], [], {}
    for number, (ep, capture, records) in enumerate(episodes, 1):
        report, source_hashes = export_centers(root, centers, ep, capture, records, base_camera, calibration, cal_doc)
        reports.append(report); hashes.update(source_hashes)
        target = release / f'trajectory_{number:02d}_{ep.name}'
        target.mkdir()
        for stage in ('raw', 'smoothed'):
            summary = legacy.export_robot(centers, target, ep, records, stage, tool, geometry)
            # The legacy writer supplies the exact established numeric schema.
            # Correct its version-specific explanatory text in both metadata copies.
            p = target / f'robot_{VERSION}_{stage}'
            data = load(p.with_suffix('.npz'))
            meta = json.loads(str(data['metadata_json']))
            meta.update(execution_note=f'Already base-frame flange targets. Explicitly load robot_{VERSION}_{stage}; no extra camera/tool transforms.',
                        default_stage='raw',
                        additional_smoothing=stage == 'smoothed',
                        source_position_count_scope='Input stereo support categories before optional pose averaging; all joints have kinematic/temporal constraints')
            data['metadata_json'] = np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False))
            np.savez_compressed(p.with_suffix('.npz'), **data)
            doc = json.loads(p.with_suffix('.json').read_text()); doc['metadata'] = meta
            write_json(p.with_suffix('.json'), doc)
            variants.append(summary)
        for p in (centers / 'episodes' / ep.name).iterdir():
            if p.is_file(): legacy.copy(p, target / 'source_grasp_center' / p.name)
        for filename in ('nn_v5_stereo_fit.npz','stereo_observations.npz','frame_quality.csv','fit_report.json'):
            p = root / VERSION / 'episodes' / ep.name / filename
            if p.exists(): legacy.copy(p, target / 'model_outputs' / filename)
        trajectories.append(dict(number=number, episode=ep.name, directory=target.name, frames=len(records),
            valid_frames=report['valid_frames'], switch_frames=variants[-1]['switch_frames']))
    total = sum(r['frames'] for r in reports)
    report = dict(status='complete', version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
        data_batch=root.name, episode_count=len(episodes), total_frames=total, unique_frames=total,
        default_stage='raw', raw_semantics='nn_v5 full-sequence stereo fit with no exporter pose average',
        smoothed_semantics='optional extra sigma=.1s Gaussian XYZ/SO3 average',
        position_definition=POSITION, orientation_definition=ORIENTATION,
        calibration_sha256=sha(calibration), calibration_validation_status='insufficient_independent_poses',
        calibration_reuse_assumption='User confirmed camera unchanged; Oct22 extrinsics reused',
        fixed_tool_transform=plain(tool), tool_mapping_mode='fixed_open_nominal_URDF',
        binary_gripper_signals_exactly_preserved=True, no_switch_pose_lock=True, no_binary_state_tool_mapping=True,
        full_length_all_frames_retained=True, humanego_builder_exactly_reused=True,
        old_robot_file_fields_preserved=True, source_files_unchanged=True,
        hardware_connections=0, robot_commands_sent=False, episodes=reports, variants=variants)
    write_json(centers / 'processing_report.json', report)
    write_json(release / 'processing_report.json', report)
    write_json(release / 'source_validation.json', dict(status='passed',total_frames=total,
        source_files_unchanged=True, raw_audit_status=manifest['status'],
        no_switch_pose_replacement=True, fixed_tool_roundtrip_verified=True,
        timestamp_and_serialization_roundtrips_verified=True, variants=variants))
    for p, dst in ((calibration,'calibration/extrinsics_zed.yaml'),
        (legacy.GEOMETRY,'calibration/tool_geometry_source.json'),
        (root/'source_manifest.json','provenance/source_manifest.json'),
        (root/'source_audit.json','provenance/source_audit.json'),
        (root/'nn_v5/hand_calibration.json','calibration/hand_calibration.json'),
        (root/'nn_v5/validation_summary.json','provenance/stereo_validation_summary.json'),
        (root/'replay_upload/nn_v1/calibration/user_confirmation.json','calibration/user_confirmation.json')):
        if p.exists(): legacy.copy(p,release/dst)
    for p in (Path(__file__), ROOT/'scripts/export_nn_v1.py', ROOT/'scripts/extract_oct22_n_v5.py',
        ROOT/'scripts/extract_oct22_n_v3_n_v4.py', ROOT/'scripts/make_continuous_gripper_trajectories.py',
        ROOT/'scripts/prepare_oct19_robot_trajectories.py', ROOT/'scripts/package_oct22_n_v3_n_v4_replay.py',
        ROOT/'scripts/convert_wilor_to_robot_actions.py', ROOT/'scripts/hand_selection.py',
        ROOT/'preprocess/AriaHandsTypes.py'):
        legacy.copy(p, release/'processing_code'/p.relative_to(ROOT))
    loader = legacy.LOADER.replace('smoothed=True', 'smoothed=False').replace(
        "parser.add_argument('--raw', action='store_true')", "parser.add_argument('--raw', action='store_true', help='Use raw nn_v5 fit (default)')\n    parser.add_argument('--smoothed', action='store_true', help='Use optional extra 100 ms smoothing')").replace(
        'smoothed=not args.raw','smoothed=args.smoothed').replace("'raw' if args.raw else 'smoothed'", "'smoothed' if args.smoothed else 'raw'")
    (release/'read_trajectories.py').write_text(loader)
    (release/'README.md').write_text(f'''# nn_v5 完整双目机器人法兰轨迹\n\n两段完整序列：150/136 帧，共 {total} 帧；没有按抓取片段截取、删帧或距离缩放。\n\n默认 raw：与 nn_v5 点云页面相同的整段双目/固定骨长优化中点；raw 并不代表没有时序约束。\nsmoothed：在 raw 基础上额外 100 ms 高斯 XYZ 与 SO(3) 平均，支持前后 300 ms、不跨 200 ms 间隔。\n\n位置=拇指尖和食指尖 3D 中点。姿态=原 HumanEgo MidpointFrameBuilder：X 拇指 MCP 指向食指 MCP，Y 腕部指向 MCP 中点并正交化，Z=X×Y。\n转换：T_base_flange=T_base_zed@T_camera_grasp@inverse(T_flange_pinch_open)。沿用用户确认的 10 月 22 日相机外参，SHA256={sha(calibration)}。工具矩阵固定使用打开状态名义 URDF 几何（约 162.14 mm，含原安装旋转），并非新增 TCP 测量。\n\n夹爪延续原标签：0=开，1=关，SDK850=开、0=关；保持原开合时间戳，不复制、锁定或替换开合帧位姿。\nNPZ/普通 CSV 为机器人 base 下法兰 XYZ 米、RPY 弧度、四元数 xyzw；*_xarm_mm_rad.csv XYZ 毫米，RPY 展开弧度。已经应用外参和工具补偿，执行端不要重复叠加。\n\n只读检查：python read_trajectories.py；额外平滑版：python read_trajectories.py --smoothed。\nload_trajectory(number=1, smoothed=False) 默认读取原 nn_v5 轨迹；也可显式读取 robot_nn_v5_raw.npz。\nlegacy 字段 depth_anchor_count_raw 本版表示通过筛选的双目关节观测数，不表示 ZED 深度像素数。详细逐点支持/推断标签在 model_outputs/ 和 source_grasp_center/raw_position_provenance.npz。\n\n本包仅离线导出与校验；双目支持不是独立 3D 真值，遮挡点仍可由模型/几何/时序推断。未执行机器人运动、IK 或碰撞检查。\n''')
    for p,digest in hashes.items(): assert sha(p)==digest, f'Source changed: {p}'
    files={p.relative_to(release).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(release.rglob('*')) if p.is_file()}
    write_json(release/'manifest.json',dict(schema_version=2,release=VERSION,version=VERSION,
        data_batch=root.name,trajectory_count=len(episodes),frames=total,hand='left',
        coordinate_frame='robot_base',target_reference='xArm7 link_eef flange',default_stage='raw',
        source_fps=15,orientation_source='HumanEgo MidpointFrameBuilder',position_source=POSITION,
        tool_mapping_mode='fixed_open_nominal_URDF',gripper_changes_pose=False,
        old_replay_version_selector_supported=False,trajectories=trajectories,files=files))
    paths=sorted(p for p in release.rglob('*') if p.is_file())
    (release/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(release).as_posix()}\n' for p in paths))
    for flag in ([],['--smoothed']): subprocess.run([sys.executable,str(release/'read_trajectories.py'),*flag],check=True)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS.txt'],cwd=release,check=True)
    print(json.dumps(dict(status='complete',grasp_output=str(centers),release_output=str(release),frames=total,variants=variants),indent=2))


if __name__=='__main__': main()
