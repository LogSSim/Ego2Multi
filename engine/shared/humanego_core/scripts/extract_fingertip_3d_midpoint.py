#!/usr/bin/env python3
"""Independently backproject both fingertips, then average their 3D positions.

Sapiens2 standard-21 thumb[4]/index[8] pixels and aligned ZED optical depth
provide positions; saved WiLoR rotation and continuous aperture are shared.
No depth is sampled at the 2D midpoint. Missing fingertip samples stay missing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_sapiens2_3d_trajectories import sample_frame
from make_continuous_gripper_trajectories import load, plain, smooth_scalar, statistics, write_json

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('baseline', 'center', 'patch')
FINGERS = ('thumb', 'index')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backproject(uv, depth, K):
    """Keep original subpixel UV, and interpret depth as optical-axis Z."""
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    return rays * depth[:, None]


def project(xyz, K):
    pixel_h = xyz @ K.T
    return pixel_h[:, :2] / pixel_h[:, 2:3]


def pose_at(rotation, xyz):
    transform = np.repeat(np.eye(4)[None], len(xyz), axis=0)
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = xyz
    return transform


def motion(xyz, valid, time, max_gap):
    dt = np.r_[np.nan, np.diff(time)]
    usable = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= max_gap)
    step = np.full(len(time), np.nan)
    speed = step.copy()
    ids = np.flatnonzero(usable)
    step[ids] = np.linalg.norm(xyz[ids] - xyz[ids - 1], axis=1)
    speed[ids] = step[ids] / dt[ids]
    return step, speed, usable


def center_status(depth, uv, uv_valid, width, height):
    status = np.full(len(depth), 'invalid_center_depth', dtype='<U24')
    status[~uv_valid] = 'invalid_2d'
    for i in np.flatnonzero(uv_valid):
        x, y = np.rint(uv[i]).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            status[i] = 'image_border'
        elif np.isfinite(depth[i]):
            status[i] = 'center_depth_pass'
    return status


def frame_columns(data):
    """The CSV exports all useful pose, sampling and provenance fields."""
    columns = {}
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s',
                'source_frame_file', 'source_depth_array_sha256', 'midpoint_2d_valid',
                'rotation_valid', 'aperture_valid', 'gripper_open_fraction', 'gripper_closure_fraction',
                'baseline_position_source'):
        columns[key] = data[key]
    for finger in FINGERS:
        for j, axis in enumerate(('u', 'v')):
            columns[f'{finger}_{axis}_px'] = data[f'uv_{finger}_px'][:, j]
        columns[f'{finger}_2d_valid'] = data[f'{finger}_2d_valid']
        columns[f'{finger}_2d_score'] = data[f'{finger}_2d_score']
    for j, axis in enumerate(('u', 'v')):
        columns[f'midpoint_2d_{axis}_px'] = data['uv_midpoint_px'][:, j]
    for method in METHODS:
        for suffix in ('valid', 'action_valid', 'step_m', 'speed_m_s', 'step_valid',
                       'step_smoothed_m', 'speed_smoothed_m_s'):
            columns[f'{method}_{suffix}'] = data[f'{method}_{suffix}']
        for j, axis in enumerate(('x', 'y', 'z')):
            columns[f'{method}_{axis}_m'] = data[f'{method}_xyz_m'][:, j]
            columns[f'{method}_{axis}_smoothed_m'] = data[f'{method}_xyz_smoothed_m'][:, j]
        for j, axis in enumerate(('u', 'v')):
            columns[f'{method}_projected_{axis}_px'] = data[f'{method}_midpoint_projected_uv_px'][:, j]
        if method == 'baseline':
            continue
        columns[f'{method}_pinch_distance_m'] = data[f'{method}_pinch_distance_m']
        for finger in FINGERS:
            for suffix in ('depth_m', 'valid', 'status'):
                columns[f'{method}_{finger}_{suffix}'] = data[f'{method}_{finger}_{suffix}']
            for j, axis in enumerate(('x', 'y', 'z')):
                columns[f'{method}_{finger}_{axis}_m'] = data[f'{method}_{finger}_xyz_m'][:, j]
            if method == 'patch':
                for suffix in ('count', 'span_m', 'mad_m'):
                    columns[f'patch_{finger}_{suffix}'] = data[f'patch_{finger}_{suffix}']
    for j, axis in enumerate(('qx', 'qy', 'qz', 'qw')):
        columns[axis] = data['quaternion_xyzw'][:, j]
    for j, axis in enumerate(('roll_rad', 'pitch_rad', 'yaw_rad')):
        columns[axis] = data['rpy_xyz_rad'][:, j]
        columns[axis.replace('_rad', '_unwrapped_rad')] = data['rpy_xyz_unwrapped_rad'][:, j]
    for i in range(3):
        for j in range(3):
            columns[f'R{i}{j}'] = data['orientation_matrix'][:, i, j]
    return columns


def write_tabular(out, data, metadata):
    columns = frame_columns(data)
    fields = list(columns)
    records = []
    with (out / 'fingertip_3d_midpoint.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(data['frame_index'])):
            row = plain([columns[key][i] for key in fields])
            writer.writerow(row)
            record = dict(zip(fields, row))
            for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns'):
                record[key] = str(int(data[key][i]))
            records.append(record)
    write_json(out / 'fingertip_3d_midpoint.json', dict(metadata=metadata, frames=records))


def extract(ep, args):
    pred = load(ep / 'hand_pose_sapiens2.npz')
    baseline = load(ep / 'sapiens2_depth_fused_actions.npz')
    common_path = args.model_root / ep.name / 'wilor_raw.npz'
    common = load(common_path)
    capture = json.loads((ep / 'metadata.json').read_text())['cameras']['zed']
    if not capture['left']['rectified'] or 'optical Z in meters' not in capture['saved_depth']:
        raise ValueError('Expected aligned rectified ZED optical depth in metres')
    K = pred['camera_matrix']
    n = len(pred['frame_index'])
    for source in (baseline, common):
        for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix'):
            np.testing.assert_array_equal(pred[key], source[key])
    np.testing.assert_array_equal(K, capture['left']['K'])
    np.testing.assert_array_equal(baseline['T_camera_gripper'][:, :3, 3], common['position_camera_m'])
    np.testing.assert_allclose(common['time_s'], (pred['zed_image_timestamp_ns'] - pred['zed_image_timestamp_ns'][0]) / 1e9, rtol=0, atol=1e-12)
    assert pred['keypoints_2d_px'].shape == (n, 21, 2)
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(pred['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(pred['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    tips_uv = pred['keypoints_2d_px'][:, [4, 8]].astype(float)
    tips_valid = pred['keypoint_valid'][:, [4, 8]] & np.isfinite(tips_uv).all(axis=2)
    samples = []
    depth_hashes = []
    center_states = []
    for i, record in enumerate(records):
        with np.load(ep / record['file'], allow_pickle=False) as raw:
            depth = raw['zed_depth_m']
            if depth.shape != raw['zed_left_rgb'].shape[:2]:
                raise ValueError('Depth/RGB shape mismatch')
        sample = sample_frame(depth, tips_uv[i], tips_valid[i], K)
        samples.append(sample)
        center_states.append(center_status(sample['depth_center_pixel_m'], tips_uv[i], tips_valid[i], depth.shape[1], depth.shape[0]))
        depth_hashes.append(hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest())
    sampled = {key: np.stack([item[key] for item in samples]) for key in samples[0]}
    center_states = np.stack(center_states)
    data = {key: pred[key].copy() for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
    data.update(time_s=common['time_s'].copy(), uv_thumb_px=tips_uv[:, 0], uv_index_px=tips_uv[:, 1],
                uv_midpoint_px=tips_uv.mean(axis=1), midpoint_2d_valid=tips_valid.all(axis=1),
                thumb_2d_valid=tips_valid[:, 0], index_2d_valid=tips_valid[:, 1],
                thumb_2d_score=pred['keypoint_scores'][:, 4].copy(), index_2d_score=pred['keypoint_scores'][:, 8].copy(),
                orientation_matrix=common['T_camera_gripper'][:, :3, :3].copy(),
                rotation_valid=common['rotation_valid'].copy(), aperture_valid=common['aperture_valid'].copy(),
                gripper_open_fraction=common['gripper_open_fraction'].copy(),
                gripper_closure_fraction=common['gripper_closure_fraction'].copy(),
                quaternion_xyzw=common['quaternion_xyzw'].copy(), rpy_xyz_rad=common['rpy_xyz_rad'].copy(),
                rpy_xyz_unwrapped_rad=common['rpy_xyz_unwrapped_rad'].copy(),
                baseline_position_source=baseline['position_source'].copy(),
                source_frame_file=np.asarray([r['file'] for r in records]), source_depth_array_sha256=np.asarray(depth_hashes),
                camera_name=np.asarray('zed_left'), hand=np.asarray('right'), robot_base_calibrated=np.asarray(False))
    positions = {'baseline': baseline['T_camera_gripper'][:, :3, 3].copy()}
    validity = {'baseline': common['position_valid'].copy()}
    for method in ('center', 'patch'):
        depth = sampled['depth_center_pixel_m' if method == 'center' else 'depth_sample_m']
        finger_xyz = np.stack([backproject(tips_uv[:, j], depth[:, j], K) for j in range(2)], axis=1)
        finger_valid = tips_valid & np.isfinite(finger_xyz).all(axis=2)
        pair_valid = finger_valid.all(axis=1)
        midpoint = np.full((n, 3), np.nan)
        midpoint[pair_valid] = finger_xyz[pair_valid].mean(axis=1)
        pinch = np.full(n, np.nan)
        pinch[pair_valid] = np.linalg.norm(finger_xyz[pair_valid, 1] - finger_xyz[pair_valid, 0], axis=1)
        positions[method] = midpoint
        validity[method] = pair_valid
        data[f'{method}_pinch_distance_m'] = pinch
        data[f'{method}_depth_m'] = midpoint[:, 2].copy()  # Diagnostic mean of valid tip Z, never a UV-midpoint depth sample.
        states = center_states if method == 'center' else sampled['depth_sample_status']
        data[f'{method}_status'] = np.asarray([
            f'{method}_both_tip_depth_pass' if pair_valid[i] else f'thumb:{states[i, 0]};index:{states[i, 1]}'
            for i in range(n)])
        for j, finger in enumerate(FINGERS):
            data.update({f'{method}_{finger}_xyz_m': finger_xyz[:, j], f'{method}_{finger}_depth_m': depth[:, j],
                         f'{method}_{finger}_valid': finger_valid[:, j],
                         f'{method}_{finger}_status': center_states[:, j] if method == 'center' else sampled['depth_sample_status'][:, j]})
            if method == 'patch':
                for suffix, key in (('count', 'depth_patch_count'), ('span_m', 'depth_patch_span_m'), ('mad_m', 'depth_patch_mad_m')):
                    data[f'patch_{finger}_{suffix}'] = sampled[key][:, j]
    reports = {}
    time = data['time_s']
    for method in METHODS:
        xyz, valid = positions[method], validity[method]
        smoothed = np.stack([smooth_scalar(time, xyz[:, j], valid, args.sigma_s, args.max_gap_s) for j in range(3)], axis=1)
        step, speed, step_valid = motion(xyz, valid, time, args.max_gap_s)
        smooth_step, smooth_speed, _ = motion(smoothed, valid, time, args.max_gap_s)
        data.update({f'{method}_xyz_m': xyz, f'{method}_valid': valid, f'{method}_xyz_smoothed_m': smoothed,
                     f'{method}_midpoint_projected_uv_px': project(xyz, K),
                     f'{method}_step_m': step, f'{method}_speed_m_s': speed, f'{method}_step_valid': step_valid,
                     f'{method}_step_smoothed_m': smooth_step, f'{method}_speed_smoothed_m_s': smooth_speed,
                     f'T_camera_gripper_{method}': pose_at(data['orientation_matrix'], xyz),
                     f'T_camera_gripper_{method}_smoothed_position': pose_at(data['orientation_matrix'], smoothed),
                     f'{method}_action_valid': valid & data['rotation_valid'] & data['aperture_valid']})
        usable_delta = valid & validity['baseline']
        difference = np.full(n, np.nan)
        delta_z = difference.copy()
        difference[usable_delta] = np.linalg.norm(xyz[usable_delta] - positions['baseline'][usable_delta], axis=1)
        delta_z[usable_delta] = xyz[usable_delta, 2] - positions['baseline'][usable_delta, 2]
        reports[method] = dict(valid_frames=int(valid.sum()), invalid_frames=data['frame_index'][~valid],
                               adjacent_step_mm=statistics(step * 1000), speed_m_s=statistics(speed),
                               smoothed_step_mm=statistics(smooth_step * 1000),
                               difference_from_fusion_mm=statistics(difference * 1000),
                               z_signed_difference_from_fusion_m=statistics(delta_z),
                               abs_z_difference_over_5cm_frames=int(np.sum(np.abs(delta_z) > .05)))
    relative_common = str(common_path.relative_to(ROOT)) if common_path.is_relative_to(ROOT) else str(common_path)
    metadata = dict(episode=ep.name, frames=n,
                    position_experiment='Sapiens2 thumb_tip[4]/index_tip[8] 2D -> independent ZED optical depth -> independent 3D backprojection -> arithmetic mean in 3D',
                    midpoint_definition='P_mid=(Z_thumb*K^-1*[u_thumb,v_thumb,1] + Z_index*K^-1*[u_index,v_index,1])/2; NO depth sample at UV midpoint',
                    pixel_policy='Round each fingertip independently using np.rint only for its depth sample; preserve original subpixel UV for inverse-K backprojection',
                    center_policy='Each fingertip single pixel; finite and 0.2<Z<3m; both fingertips must be individually valid',
                    patch_policy='Each fingertip full 7x7 centred patch, no border truncation; >=20 finite 0.2<Z<3m samples and p90-p10<=0.04m; median Z; both fingertips must be individually valid',
                    validity_note='Numerical depth quality only; fingertip UV errors, occlusion and depth edges can still yield an incorrect hand surface',
                    fallback_policy='none; if either fingertip fails, midpoint is all-NaN; no fused XYZ substitution, interpolation or forward filling',
                    baseline_policy='Unmodified raw current Sapiens2/depth-assisted WiLoR fusion XYZ from sapiens2_depth_fused_actions.npz',
                    rotation_and_opening='Exact saved wilor_raw orientation, quaternion/RPY and continuous opening/closure for every position alternative',
                    position_smoothing='Additional offline normalized Gaussian XYZ candidates; no changes to rotation/opening; support +/-3*sigma, no crossing invalid frames or >max_gap_s gaps',
                    sigma_s=args.sigma_s, support_s=3 * args.sigma_s, max_gap_s=args.max_gap_s,
                    offline_future_frames_used=True, coordinate_frame='ZED left optical camera: X right, Y down, Z forward; metres',
                    robot_base_calibrated=False, actual_robot_commands_sent=False,
                    evaluation_limit='Differences, sample support and steps are diagnostics, not ground-truth error or model accuracy',
                    source_sha256={key: sha(ep / key) for key in ('hand_pose_sapiens2.npz', 'sapiens2_depth_fused_actions.npz', 'metadata.json', 'frames.jsonl')},
                    common_orientation_opening_file=relative_common, common_orientation_opening_sha256=sha(common_path))
    out = args.output_root / ep.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'fingertip_3d_midpoint.npz', **data, metadata_json=np.asarray(json.dumps(metadata)))
    write_tabular(out, data, metadata)
    report = dict(episode=ep.name, frames=n, both_tip_2d_valid_frames=int(tips_valid.all(axis=1).sum()),
                  methods=reports, tip_status_counts={f'{method}_{finger}': {s: int(np.sum(data[f'{method}_{finger}_status'] == s))
                                       for s in np.unique(data[f'{method}_{finger}_status'])}
                                       for method in ('center', 'patch') for finger in FINGERS})
    write_json(out / 'summary.json', report)
    print(json.dumps(plain(report)), flush=True)
    return report


def write_readme(output):
    (output / 'README.md').write_text('''# 双指独立深度反投影后的3D中点

每段 `fingertip_3d_midpoint.npz/.csv/.json` 保存三种位置：`baseline` 是原始融合位置，`center` 是两个指尖分别单像素取深度，`patch` 是两个指尖分别取 7×7 深度中位数。Sapiens2 标准21关键点拇指尖4、食指尖8各自反投影到 ZED 左目相机坐标，随后才平均两个 XYZ。**不在2D中点采深度，也不先平均两指深度再反投影2D中点。**

三个位置版本共用 `wilor_raw.npz` 的原始旋转矩阵、四元数/RPY与连续开合。`{method}_xyz_smoothed_m` 只额外平滑 XYZ：高斯 σ=100ms，支持 ±300ms，不跨无效帧或超过200ms的间隔；旋转与开合不作新的平滑。需要整套有效时使用 `{method}_action_valid`；位置有效用 `{method}_valid`。两个指尖任何一个深度无效，中点保持 NaN，JSON/CSV 空值不作回退补齐。

深度检查：光学 Z 为米，每指尖有限且 0.2<Z<3；7×7 必须完整，至少20个有效深度像素且 p90−p10≤40mm。通过质量检查只表示深度数值可用，不保证采到正确指尖表面。局部遮挡、关键点偏移、物体/手指边界仍可能产生错误；双指3D平均描述可见指尖表面中点，不等于已标定机器人TCP或物体中心。

NPZ 同时保存每指尖的 UV、深度、3D、有效状态、patch count/span/MAD，真实3D中点的重投影UV、逐帧源文件/深度SHA256，以及完整纳秒时间标识。`uv_midpoint_px` 只是两个 UV 的诊断平均；通常不等于真实3D中点的投影。JSON 纳秒时间使用字符串以保持精度；CSV纳秒时间为完整整数文本。

坐标为 ZED 左目光学相机系 X向右、Y向下、Z向前，单位米；尚无机器人基座/TCP标定。没有发送任何硬件命令。

运行：`preours/.egoforce_env/bin/python scripts/extract_fingertip_3d_midpoint.py`。需要原始三段采集 `frames/*.npz`、`hand_pose_sapiens2.npz`、`sapiens2_depth_fused_actions.npz`、`metadata.json`、`frames.jsonl`，以及 `new_data/model_gripper_comparison/episode_*/wilor_raw.npz`。只读取现有输入，不重新推理模型、不修改旧采集或四套对照。依赖 numpy/scipy 与 `extract_sapiens2_3d_trajectories.py`、`make_continuous_gripper_trajectories.py`。
''', encoding='utf-8')
    summary = json.loads((output / 'summary.json').read_text())
    rows = ['\n本轮三段共 %d 帧，两个指尖2D全部有效，但双指深度同时有效的覆盖率较低：\n' % summary['total_frames'],
            '| 片段 | 总帧 | 单像素双指有效 | 7×7双指有效 |', '|---|---:|---:|---:|']
    for episode in summary['episodes']:
        rows.append('| %s | %d | %d | %d |' % (episode['episode'].split('_')[2], episode['frames'],
                    episode['methods']['center']['valid_frames'], episode['methods']['patch']['valid_frames']))
    rows.append('\n合计单像素 %d/%d，7×7 %d/%d。主要缺失来自食指尖局部ZED深度无效；没有为提高覆盖率补点或降低质量门限。这些候选保留真实缺失，不能直接当作连续真机执行轨迹。\n' % (
        summary['total_valid_frames']['center'], summary['total_frames'], summary['total_valid_frames']['patch'], summary['total_frames']))
    with (output / 'README.md').open('a', encoding='utf-8') as handle:
        handle.write('\n'.join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--model-root', type=Path, default=ROOT / 'new_data/model_gripper_comparison')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/fingertip_3d_midpoint')
    parser.add_argument('--sigma-s', type=float, default=.1)
    parser.add_argument('--max-gap-s', type=float, default=.2)
    args = parser.parse_args()
    if not np.isfinite(args.sigma_s) or args.sigma_s <= 0:
        parser.error('sigma-s must be positive')
    if not np.isfinite(args.max_gap_s) or args.max_gap_s <= 0:
        parser.error('max-gap-s must be positive')
    episodes = sorted(path.parent for path in args.data_root.glob('episode_*/hand_pose_sapiens2.npz'))
    if not episodes:
        parser.error('No Sapiens2 input')
    args.output_root.mkdir(parents=True, exist_ok=True)
    reports = [extract(ep, args) for ep in episodes]
    write_json(args.output_root / 'summary.json', dict(total_frames=sum(r['frames'] for r in reports), episodes=reports,
               total_valid_frames={method: sum(r['methods'][method]['valid_frames'] for r in reports) for method in METHODS}))
    write_readme(args.output_root)


if __name__ == '__main__':
    main()
