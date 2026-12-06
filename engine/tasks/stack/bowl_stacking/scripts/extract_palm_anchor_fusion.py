#!/usr/bin/env python3
"""Fuse Sapiens2 palm-anchor ZED depth with fixed WiLoR hand geometry.

Only a per-frame translation is estimated. Saved raw WiLoR rotation, scale,
shape, and continuous aperture stay unchanged; missing estimates remain NaN.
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
ANCHOR_STD = np.asarray([0, 2, 5, 9, 13, 17], dtype=np.int16)
ANCHOR_MPS = np.asarray([5, 6, 8, 11, 14, 17], dtype=np.int16)
ANCHOR_NAMES = np.asarray(['wrist', 'thumb_MCP', 'index_MCP', 'middle_MCP', 'ring_MCP', 'pinky_MCP'])
METHODS = ('baseline', 'multi')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pose_at(rotation, xyz):
    result = np.repeat(np.eye(4)[None], len(xyz), axis=0)
    result[:, :3, :3] = rotation
    result[:, :3, 3] = xyz
    return result


def motion(xyz, valid, time, gap):
    dt = np.r_[np.nan, np.diff(time)]
    usable = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= gap)
    step = np.full(len(time), np.nan)
    speed = step.copy()
    ids = np.flatnonzero(usable)
    step[ids] = np.linalg.norm(xyz[ids] - xyz[ids - 1], axis=1)
    speed[ids] = step[ids] / dt[ids]
    return step, speed, usable


def robust_translation(offsets, available, threshold):
    """Coordinate median seed, followed by monotone Euclidean pruning.

    No rejected anchor is reintroduced. Re-estimate the coordinate median
    until every retained anchor lies within the fixed 3D residual threshold.
    The final candidate is diagnostic; callers enforce support requirements.
    """
    seed = np.full(3, np.nan)
    final = seed.copy()
    seed_residual = np.full(len(offsets), np.nan)
    residual = seed_residual.copy()
    retained = np.zeros(len(offsets), bool)
    iterations = 0
    if not available.any():
        return seed, final, seed_residual, residual, retained, iterations
    seed = np.median(offsets[available], axis=0)
    seed_residual[available] = np.linalg.norm(offsets[available] - seed, axis=1)
    retained = available & (seed_residual <= threshold)
    while retained.any():
        iterations += 1
        final = np.median(offsets[retained], axis=0)
        residual[available] = np.linalg.norm(offsets[available] - final, axis=1)
        updated = retained & (residual <= threshold)
        if np.array_equal(updated, retained):
            break
        retained = updated
    if not retained.any():
        final[:] = np.nan
    return seed, final, seed_residual, residual, retained, iterations


def frame_columns(data):
    columns = {}
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s',
                'source_frame_file', 'source_depth_array_sha256', 'model_valid',
                'rotation_valid', 'aperture_valid', 'gripper_open_fraction', 'gripper_closure_fraction',
                'baseline_position_source', 'multi_status', 'multi_depth_anchor_count',
                'multi_inlier_count', 'multi_inlier_mcp_count', 'robust_iterations', 'quality_confidence'):
        columns[key] = data[key]
    for method in METHODS:
        for suffix in ('valid', 'action_valid', 'step_m', 'speed_m_s', 'step_valid',
                       'step_smoothed_m', 'speed_smoothed_m_s'):
            columns[f'{method}_{suffix}'] = data[f'{method}_{suffix}']
        for j, axis in enumerate('xyz'):
            columns[f'{method}_{axis}_m'] = data[f'{method}_xyz_m'][:, j]
            columns[f'{method}_{axis}_smoothed_m'] = data[f'{method}_xyz_smoothed_m'][:, j]
    for j, axis in enumerate('xyz'):
        for key in ('model_tip_midpoint_camera_m', 'model_alignment_translation_m',
                    'robust_seed_translation_m', 'robust_candidate_translation_m'):
            columns[f'{key[:-2]}_{axis}_m'] = data[key][:, j]
    for j, label in enumerate(data['quality_confidence_component_names']):
        columns[f'quality_{label}'] = data['quality_confidence_components'][:, j]
    for j, anchor in enumerate(ANCHOR_NAMES):
        columns[f'{anchor}_standard21_id'] = np.full(len(data['frame_index']), ANCHOR_STD[j])
        columns[f'{anchor}_wilor_mps21_id'] = np.full(len(data['frame_index']), ANCHOR_MPS[j])
        for k, axis in enumerate(('u', 'v')):
            columns[f'{anchor}_{axis}_px'] = data['anchor_uv_px'][:, j, k]
        for suffix in ('2d_valid', '2d_score', 'depth_valid', 'depth_m', 'count', 'span_m',
                       'mad_m', 'status', 'available', 'inlier', 'seed_residual_m', 'residual_m'):
            columns[f'{anchor}_{suffix}'] = data[f'anchor_{suffix}'][:, j]
        for k, axis in enumerate('xyz'):
            columns[f'{anchor}_observed_{axis}_m'] = data['anchor_depth_xyz_m'][:, j, k]
            columns[f'{anchor}_translation_{axis}_m'] = data['anchor_translation_m'][:, j, k]
    for j, label in enumerate(('qx', 'qy', 'qz', 'qw')):
        columns[label] = data['quaternion_xyzw'][:, j]
    for j, label in enumerate(('roll_rad', 'pitch_rad', 'yaw_rad')):
        columns[label] = data['rpy_xyz_rad'][:, j]
        columns[label.replace('_rad', '_unwrapped_rad')] = data['rpy_xyz_unwrapped_rad'][:, j]
    for i in range(3):
        for j in range(3):
            columns[f'R{i}{j}'] = data['orientation_matrix'][:, i, j]
    return columns


def write_tabular(out, data, metadata):
    columns = frame_columns(data)
    fields = list(columns)
    records = []
    with (out / 'palm_anchor_fusion.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i in range(len(data['frame_index'])):
            row = plain([columns[key][i] for key in fields])
            writer.writerow(row)
            record = dict(zip(fields, row))
            for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns'):
                record[key] = str(int(data[key][i]))
            records.append(record)
    write_json(out / 'palm_anchor_fusion.json', dict(metadata=metadata, frames=records))


def extract(ep, args):
    pred = load(ep / 'hand_pose_sapiens2.npz')
    baseline = load(ep / 'sapiens2_depth_fused_actions.npz')
    model_path = args.model_root / ep.name / 'wilor_raw.npz'
    common = load(model_path)
    official_path = ep / 'hand_pose_wilor_official.npz'
    official = load(official_path)
    capture = json.loads((ep / 'metadata.json').read_text())['cameras']['zed']
    if not capture['left']['rectified'] or 'optical Z in meters' not in capture['saved_depth']:
        raise ValueError('Expected aligned rectified ZED optical depth in metres')
    K = pred['camera_matrix']
    n = len(pred['frame_index'])
    for source in (baseline, common, official):
        for key in ('frame_index', 'zed_image_timestamp_ns', 'camera_matrix'):
            np.testing.assert_array_equal(pred[key], source[key])
    np.testing.assert_array_equal(pred['timestamp_unix_ns'], common['timestamp_unix_ns'])
    np.testing.assert_array_equal(K, capture['left']['K'])
    np.testing.assert_array_equal(baseline['T_camera_gripper'][:, :3, 3], common['position_camera_m'])
    # This source is the unshifted upstream monocular estimate, not the saved
    # depth-assisted trajectory translation. Its explicit MPS order matters.
    model = common['source_keypoints_camera_m'].copy()
    np.testing.assert_array_equal(model, official['keypoints_camera_m'][:, 1])
    if 'HumanEgo MPS 21' not in str(official['joint_order']):
        raise ValueError('Unexpected WiLoR skeleton joint order')
    np.testing.assert_array_equal(common['source_hand_present'], official['output_present'][:, 1])
    np.testing.assert_allclose(common['time_s'], (pred['zed_image_timestamp_ns'] - pred['zed_image_timestamp_ns'][0]) / 1e9, rtol=0, atol=1e-12)
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(pred['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(pred['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    uv = pred['keypoints_2d_px'][:, ANCHOR_STD].astype(float)
    uv_valid = pred['keypoint_valid'][:, ANCHOR_STD] & np.isfinite(uv).all(axis=2)
    samples = []
    depth_hashes = []
    for i, record in enumerate(records):
        with np.load(ep / record['file'], allow_pickle=False) as raw:
            depth = raw['zed_depth_m']
            if depth.shape != raw['zed_left_rgb'].shape[:2]:
                raise ValueError('Depth/RGB shape mismatch')
        sample = sample_frame(depth, uv[i], uv_valid[i], K)
        # sample_frame has the same inverse-K formula for this standard K.
        # Recompute using the full inverse for clarity and independent QA.
        rays = np.c_[uv[i], np.ones(len(ANCHOR_STD))] @ np.linalg.inv(K).T
        sample['keypoints_depth_camera_m'] = rays * sample['depth_sample_m'][:, None]
        samples.append(sample)
        depth_hashes.append(hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest())
    sampled = {key: np.stack([item[key] for item in samples]) for key in samples[0]}
    observed = sampled['keypoints_depth_camera_m']
    model_anchor = model[:, ANCHOR_MPS]
    model_valid = common['source_hand_present'] & np.isfinite(model).all(axis=(1, 2)) & (model[:, [0, 1, *ANCHOR_MPS], 2] > 0).all(axis=1)
    available = sampled['depth_sample_valid'] & model_valid[:, None] & np.isfinite(model_anchor).all(axis=2)
    offsets = observed - model_anchor
    offsets[~available] = np.nan
    seeds = np.full((n, 3), np.nan)
    candidates = seeds.copy()
    seed_residuals = np.full((n, len(ANCHOR_STD)), np.nan)
    residuals = seed_residuals.copy()
    inliers = np.zeros_like(available)
    iterations = np.zeros(n, np.int16)
    for i in range(n):
        seeds[i], candidates[i], seed_residuals[i], residuals[i], inliers[i], iterations[i] = robust_translation(offsets[i], available[i], args.residual_threshold_m)
    counts = inliers.sum(axis=1)
    mcp_counts = inliers[:, 1:].sum(axis=1)
    multi_valid = model_valid & (counts >= args.min_inliers) & (mcp_counts >= args.min_mcp_inliers)
    alignment = np.full((n, 3), np.nan)
    alignment[multi_valid] = candidates[multi_valid]
    model_tip = model[:, [0, 1]].mean(axis=1)
    multi = np.full((n, 3), np.nan)
    multi[multi_valid] = model_tip[multi_valid] + alignment[multi_valid]
    shifted_model = model + alignment[:, None]
    # A common absolute model translation cancels from observed - model + tip.
    relative = model - model[:, 5:6]
    np.testing.assert_allclose(multi[multi_valid], (candidates + model[:, 5])[multi_valid] + relative[multi_valid][:, [0, 1]].mean(axis=1), rtol=0, atol=1e-12)
    state = np.full(n, 'multi_anchor_pass', dtype='<U32')
    state[~model_valid] = 'invalid_model'
    state[model_valid & (available.sum(axis=1) < args.min_inliers)] = 'insufficient_depth_anchors'
    state[model_valid & (available.sum(axis=1) >= args.min_inliers) & (counts < args.min_inliers)] = 'inconsistent_anchor_offsets'
    state[model_valid & (counts >= args.min_inliers) & (mcp_counts < args.min_mcp_inliers)] = 'insufficient_mcp_inliers'
    quality = np.full((n, 4), np.nan)
    for i in np.flatnonzero(multi_valid):
        use = inliers[i]
        quality[i] = [counts[i] / len(ANCHOR_STD), np.mean(sampled['depth_patch_count'][i, use]) / 49,
                      np.clip(1 - np.median(sampled['depth_patch_span_m'][i, use]) / .04, 0, 1),
                      np.clip(1 - np.median(residuals[i, use]) / args.residual_threshold_m, 0, 1)]
    data = {key: pred[key].copy() for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
    data.update(time_s=common['time_s'].copy(),
                source_keypoints_camera_m=model, model_relative_to_wrist_m=relative,
                model_valid=model_valid, model_tip_midpoint_camera_m=model_tip,
                model_keypoints_aligned_camera_m=shifted_model,
                model_alignment_translation_m=alignment, multi_translation_m=alignment,
                multi_thumb_tip_camera_m=shifted_model[:, 0], multi_index_tip_camera_m=shifted_model[:, 1],
                translated_model_tip_midpoint_camera_m=multi,
                robust_seed_translation_m=seeds, robust_candidate_translation_m=candidates, robust_iterations=iterations,
                anchor_joint_ids=ANCHOR_STD, anchor_joint_ids_sapiens=ANCHOR_STD, anchor_joint_ids_wilor=ANCHOR_MPS,
                anchor_model_joint_ids=ANCHOR_MPS, anchor_names=ANCHOR_NAMES,
                anchor_uv_px=uv, anchor_2d_valid=uv_valid, anchor_2d_score=pred['keypoint_scores'][:, ANCHOR_STD].copy(),
                anchor_depth_xyz_m=observed, anchor_depth_m=sampled['depth_sample_m'],
                anchor_depth_valid=sampled['depth_sample_valid'], anchor_status=sampled['depth_sample_status'],
                anchor_count=sampled['depth_patch_count'], anchor_span_m=sampled['depth_patch_span_m'],
                anchor_mad_m=sampled['depth_patch_mad_m'], anchor_translation_m=offsets, anchor_available=available,
                anchor_seed_residual_m=seed_residuals, anchor_residual_m=residuals, anchor_inlier=inliers,
                multi_status=state, multi_depth_anchor_count=available.sum(axis=1),
                multi_inlier_count=counts, multi_inlier_mcp_count=mcp_counts, multi_mcp_inlier_count=mcp_counts,
                quality_confidence_components=quality,
                quality_confidence_component_names=np.asarray(['inlier_fraction', 'pixel_support_fraction', 'local_depth_consistency', 'translation_consistency']),
                quality_confidence=np.mean(quality, axis=1), multi_support_score=np.mean(quality, axis=1),
                orientation_matrix=common['T_camera_gripper'][:, :3, :3].copy(),
                rotation_valid=common['rotation_valid'].copy(), aperture_valid=common['aperture_valid'].copy(),
                gripper_open_fraction=common['gripper_open_fraction'].copy(),
                gripper_closure_fraction=common['gripper_closure_fraction'].copy(),
                quaternion_xyzw=common['quaternion_xyzw'].copy(), rpy_xyz_rad=common['rpy_xyz_rad'].copy(),
                rpy_xyz_unwrapped_rad=common['rpy_xyz_unwrapped_rad'].copy(),
                baseline_position_source=baseline['position_source'].copy(),
                source_frame_file=np.asarray([r['file'] for r in records]), source_depth_array_sha256=np.asarray(depth_hashes),
                camera_name=np.asarray('zed_left'), hand=np.asarray('right'), robot_base_calibrated=np.asarray(False))
    positions = {'baseline': common['position_camera_m'].copy(), 'multi': multi}
    validity = {'baseline': common['position_valid'].copy(), 'multi': multi_valid}
    reports = {}
    for method in METHODS:
        xyz, valid = positions[method], validity[method]
        smoothed = np.stack([smooth_scalar(data['time_s'], xyz[:, j], valid, args.sigma_s, args.max_gap_s) for j in range(3)], axis=1)
        step, speed, step_valid = motion(xyz, valid, data['time_s'], args.max_gap_s)
        smooth_step, smooth_speed, _ = motion(smoothed, valid, data['time_s'], args.max_gap_s)
        data.update({f'{method}_xyz_m': xyz, f'{method}_valid': valid, f'{method}_xyz_smoothed_m': smoothed,
                     f'{method}_step_m': step, f'{method}_speed_m_s': speed, f'{method}_step_valid': step_valid,
                     f'{method}_step_smoothed_m': smooth_step, f'{method}_speed_smoothed_m_s': smooth_speed,
                     f'T_camera_gripper_{method}': pose_at(data['orientation_matrix'], xyz),
                     f'T_camera_gripper_{method}_smoothed_position': pose_at(data['orientation_matrix'], smoothed),
                     f'{method}_action_valid': valid & data['rotation_valid'] & data['aperture_valid']})
        good = valid & validity['baseline']
        delta = np.full(n, np.nan)
        dz = delta.copy()
        delta[good] = np.linalg.norm(xyz[good] - positions['baseline'][good], axis=1)
        dz[good] = xyz[good, 2] - positions['baseline'][good, 2]
        reports[method] = dict(valid_frames=int(valid.sum()), invalid_frames=data['frame_index'][~valid],
                               adjacent_step_mm=statistics(step * 1000), speed_m_s=statistics(speed),
                               smoothed_step_mm=statistics(smooth_step * 1000),
                               difference_from_fusion_mm=statistics(delta * 1000),
                               z_signed_difference_from_fusion_m=statistics(dz))
    common_relative = str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path)
    metadata = dict(episode=ep.name, frames=n,
                    position_experiment='Sapiens2 palm-anchor pixels -> independent ZED optical-depth samples -> robust per-frame WiLoR whole-hand translation -> unchanged WiLoR thumb/index-tip 3D midpoint',
                    position_formula='offset_j=Z_j*K^-1*[u_j,v_j,1]-model_joint_j; alignment=coordinatewise median retained offsets; XYZ=mean(model_tips[0,1])+alignment',
                    model_source='wilor_raw.source_keypoints_camera_m, verified exactly equal to hand_pose_wilor_official.keypoints_camera_m[:,1]; UNCORRECTED monocular upstream 3D',
                    model_joint_order='HumanEgo MPS21: tips[0:5],wrist[5],thumbMCP[6],thumbIP[7],indexMCP[8],middleMCP[11],ringMCP[14],pinkyMCP[17],derived_palm[20]; not standard21',
                    sapiens_anchor_ids=ANCHOR_STD.tolist(), wilor_anchor_ids=ANCHOR_MPS.tolist(), anchor_names=ANCHOR_NAMES.tolist(),
                    patch_policy=dict(radius_px=3, width_px=7, min_valid_pixels=20, min_depth_m=.2, max_depth_m=3., max_p90_p10_m=.04, full_window_required=True),
                    pixel_policy='np.rint separately per anchor for depth patch; original subpixel UV used in full inverse-K backprojection',
                    robust_policy='Coordinatewise median seed of all available offset vectors; keep Euclidean residual<=threshold; recompute median and monotonically prune until stable; never reintroduce outliers; final support needs >=3 anchors and >=2 MCP anchors',
                    residual_threshold_m=args.residual_threshold_m, min_inliers=args.min_inliers, min_mcp_inliers=args.min_mcp_inliers,
                    robust_iterations_bound='At most number_of_anchors+1 (each non-stable iteration removes >=1 anchor)',
                    validity_note='Numerical depth quality and model/depth consistency only. Depth is the visible hand/object/background surface, while model joints are internal skeleton points; no thickness correction, hand segmentation, or calibrated accuracy confidence.',
                    quality_confidence_definition='Uncalibrated numerical support score: mean(inliers/6, mean retained patch pixels/49, clip(1-median retained p90-p10/0.04), clip(1-median retained translation residual/threshold)); all-NaN when multi invalid; not probability or pose accuracy',
                    fallback_policy='none; fewer accepted anchors means NaN XYZ. No fingertip-depth fallback, baseline substitution, interpolation, forward filling or temporal filter during fusion',
                    model_geometry_preserved='Only translation changes; WiLoR R, shape, scale, inter-joint distances, and raw continuous opening/closure stay unchanged',
                    baseline_policy='Unmodified existing Sapiens2/depth-assisted WiLoR fusion XYZ from sapiens2_depth_fused_actions.npz via wilor_raw.position_camera_m',
                    rotation_and_opening='Exact saved wilor_raw orientation/quaternion/RPY and continuous opening/closure for baseline and multi, raw and XYZ-smoothed variants',
                    position_smoothing='Additional offline normalized Gaussian XYZ candidates; sigma=100ms, support +/-300ms; no crossing invalid frames or >200ms gaps; no change to R/opening',
                    sigma_s=args.sigma_s, support_s=3 * args.sigma_s, max_gap_s=args.max_gap_s, offline_future_frames_used=True,
                    coordinate_frame='ZED left optical camera: X right, Y down, Z forward; metres',
                    robot_base_calibrated=False, actual_robot_commands_sent=False, has_3d_ground_truth=False,
                    evaluation_limit='Coverage, residual, jitter and method differences are diagnostics, not ground-truth error or evidence of improved accuracy',
                    source_sha256={name: sha(ep / name) for name in ('hand_pose_sapiens2.npz', 'sapiens2_depth_fused_actions.npz', 'hand_pose_wilor_official.npz', 'metadata.json', 'frames.jsonl')},
                    common_orientation_opening_file=common_relative, common_orientation_opening_sha256=sha(model_path))
    out = args.output_root / ep.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'palm_anchor_fusion.npz', **data, metadata_json=np.asarray(json.dumps(metadata)))
    write_tabular(out, data, metadata)
    # Threshold sweep is diagnostic only, using model/anchor consistency,
    # never selected by closeness to the baseline or desired coverage.
    sweeps = []
    for threshold in (.02, .03, .04):
        sweep_counts = np.array([robust_translation(offsets[i], available[i], threshold)[4] for i in range(n)])
        sweep_valid = model_valid & (sweep_counts.sum(axis=1) >= args.min_inliers) & (sweep_counts[:, 1:].sum(axis=1) >= args.min_mcp_inliers)
        sweeps.append(dict(threshold_m=threshold, valid_frames=int(sweep_valid.sum())))
    report = dict(episode=ep.name, frames=n, methods=reports,
                  anchor_local_depth_valid_counts={name: int(sampled['depth_sample_valid'][:, j].sum()) for j, name in enumerate(ANCHOR_NAMES)},
                  depth_available_anchor_count_distribution={str(k): int(np.sum(available.sum(axis=1) == k)) for k in range(7)},
                  inlier_count_distribution={str(k): int(np.sum(counts == k)) for k in range(7)},
                  status_counts={s: int(np.sum(state == s)) for s in np.unique(state)},
                  residual_seed_mm=statistics(seed_residuals * 1000), retained_residual_mm=statistics(residuals[inliers] * 1000),
                  quality_confidence=statistics(data['quality_confidence']), robust_threshold_diagnostic=sweeps,
                  source_sha256=metadata['source_sha256'], file_sha256=sha(out / 'palm_anchor_fusion.npz'))
    write_json(out / 'summary.json', report)
    print(json.dumps(plain(report)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--model-root', type=Path, default=ROOT / 'new_data/model_gripper_comparison')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/palm_anchor_fusion')
    parser.add_argument('--residual-threshold-m', type=float, default=.03)
    parser.add_argument('--min-inliers', type=int, default=3)
    parser.add_argument('--min-mcp-inliers', type=int, default=2)
    parser.add_argument('--sigma-s', type=float, default=.1)
    parser.add_argument('--max-gap-s', type=float, default=.2)
    args = parser.parse_args()
    for name in ('residual_threshold_m', 'sigma_s', 'max_gap_s'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f'{name} must be positive')
    if not 1 <= args.min_inliers <= 6 or not 1 <= args.min_mcp_inliers <= 5:
        parser.error('Invalid support requirements')
    episodes = sorted(path.parent for path in args.data_root.glob('episode_*/hand_pose_sapiens2.npz'))
    if not episodes:
        parser.error('No Sapiens2 episodes found')
    args.output_root.mkdir(parents=True, exist_ok=True)
    reports = [extract(ep, args) for ep in episodes]
    write_json(args.output_root / 'summary.json', dict(total_frames=sum(r['frames'] for r in reports),
               valid_frames=sum(r['methods']['multi']['valid_frames'] for r in reports),
               episodes=reports, evaluation_limit='No ground-truth comparison; numerical support and model/depth agreement do not establish hand position accuracy'))
    (args.output_root / 'README.md').write_text('''# 掌部多点深度＋WiLoR几何实验\n\n三段数据仅重新估计WiLoR整体平移：Sapiens2标准21的腕0、拇MCP2、食MCP5、中MCP9、环MCP13、小MCP17，分别对应WiLoR MPS21的5、6、8、11、14、17。WiLoR输入骨架经逐元素核对，确为未经深度融合的官方单目预测。\n\n各锚点独立7×7深度中位数，完整窗口且至少20个有效像素（0.2<Z<3米）、p90-p10≤4厘米。用各自原始亚像素UV和完整K逆矩阵反投影。观测3D减去同名WiLoR关节点得到平移候选；先取坐标中位数，剔除超过3厘米欧氏残差的点，重新估计中位数并仅继续剔除直至稳定。最终至少3锚点，且至少2个MCP。新XYZ=WiLoR两指尖3D中点＋最终平移。\n\n姿态、相对几何、尺度和连续开合保持原始WiLoR值。无效XYZ为NaN，不用旧方案替代，不做指尖深度fallback，不插值。另存仅XYZ高斯平滑候选：σ100ms，±300ms，不跨无效帧或>200ms间隔；它使用未来帧，不改变姿态和开合。\n\n每段palm_anchor_fusion.npz/csv/json包含旧baseline、新multi原始和仅XYZ平滑位置、完整R/quaternion/RPY/开合、有效标记、所有锚点采样与剔除信息、源SHA及逐帧深度SHA。NPZ保留标准21和MPS21索引映射。JSON纳秒时间戳为字符串，CSV为完整整数文本。summary.json报告支持率与运动/差异诊断。\n\nquality_confidence是数值支持分数，包含锚点数、patch像素数、局部深度跨度、平移一致性四项；不是精度、概率或接触置信度。深度观测可见表面，WiLoR关节处于内部，两者仍有厚度偏差；当前无手部分割、厚度补偿或真值，不能把一致性/平滑提升视作准确度提升。\n\n坐标为ZED左目光学相机系，X右/Y下/Z前，单位米，尚无机器人基座/TCP标定，未发送机器人命令。旧baseline保留其上游已有处理，不是完全未处理原始模型结果。\n\n复现：`preours/.egoforce_env/bin/python scripts/extract_palm_anchor_fusion.py`；依赖numpy/scipy及scripts/extract_sapiens2_3d_trajectories.py和make_continuous_gripper_trajectories.py，需要原episode帧深度及小型输入NPZ。\n''', encoding='utf-8')


if __name__ == '__main__':
    main()
