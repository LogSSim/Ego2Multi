#!/usr/bin/env python3
"""Causal RGB-D object SE(3) estimates for existing 1112_50 FIX demonstrations.

Reuses cached semantic detections and old XYZ references. No hands/actions enter
object orientation estimation. Rotations are geometric estimates, not measured
CAD poses: the ring has an explicit SO(2) symmetry gauge. Native depth is only
used by this geometry front end; the policy image branch uses left RGB alone.
"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'ict_object_se3_rgbd_v1'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def rigid_fit(a, b):
    """Least-squares T_b_a; reflection is explicitly excluded."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a-ca).T @ (b-cb))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    return rotation, cb-rotation@ca


def angle_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1))))


def proper_rotation(rotation):
    rotation = np.asarray(rotation)
    return (np.isfinite(rotation).all()
            and np.max(np.abs(rotation.T@rotation-np.eye(3))) < 2e-5
            and abs(np.linalg.det(rotation)-1) < 2e-5)


def pca_frame(points, previous=None):
    """Object surface PCA frame with causal sign choice, as in HumanEgo PCA.

    Long axis defines X; visible-surface normal defines Z. Axial spin is a
    gauge at initialization and is tracked geometrically thereafter.
    """
    center = np.median(points, axis=0)
    _, values, vt = np.linalg.svd(points-center, full_matrices=False)
    if values[1] < .005:
        raise ValueError('Degenerate object surface')
    x, z = vt[0].copy(), vt[-1].copy()
    reference_x = np.array([1., 0., 0.]) if previous is None else previous[:, 0]
    reference_z = -center if previous is None else previous[:, 2]
    if x@reference_x < 0:
        x *= -1
    if z@reference_z < 0:
        z *= -1
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    rotation = np.column_stack([x, y, z])
    if not proper_rotation(rotation):
        raise ValueError('Invalid PCA rotation')
    return rotation, values**2 / len(points)


def register_surface(previous, current, seed_rotation=None, max_iterations=18):
    """Robust trimmed point-to-point ICP, previous camera cloud -> current."""
    seed = np.eye(3) if seed_rotation is None else seed_rotation
    rotation = seed.copy()
    translation = np.median(current, axis=0)-rotation@np.median(previous, axis=0)
    tree = cKDTree(current)
    for _ in range(max_iterations):
        transformed = previous@rotation.T+translation
        distances, indices = tree.query(transformed)
        accepted = distances < min(.014, max(.003, float(np.quantile(distances, .8))))
        if accepted.sum() < 60:
            raise ValueError('Insufficient ICP surface correspondences')
        dr, dt = rigid_fit(transformed[accepted], current[indices[accepted]])
        rotation, translation = dr@rotation, dr@translation+dt
        if np.linalg.norm(dt) < 1e-5 and angle_deg(dr) < .01:
            break
    distances, _ = tree.query(previous@rotation.T+translation)
    good = distances < .008
    fraction = float(good.mean())
    rmse = float(np.sqrt(np.mean(distances[good]**2))) if good.any() else 1.
    if fraction < .65 or rmse > .005 or angle_deg(rotation) > 35:
        raise ValueError('ICP residual, support or angular velocity failed')
    return rotation, translation, dict(rmse_m=rmse, inlier_fraction=fraction,
                                        delta_rotation_deg=angle_deg(rotation))


def crop_mask(rgb, target, box):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = np.rint(box).astype(int)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1+1), min(h, y1+1)
    if x1-x0 < 8 or y1-y0 < 8:
        raise ValueError('Invalid cached object detection')
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    lower, upper = ((18, 70, 50), (45, 255, 255)) if target == 0 else ((90, 65, 35), (140, 255, 255))
    crop = cv2.inRange(hsv, lower, upper)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(crop)
    if count < 2:
        raise ValueError('No color support inside cached detection')
    largest = 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])
    crop = (labels == largest).astype(np.uint8)*255
    crop = cv2.erode(crop, np.ones((3, 3), np.uint8))
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = crop
    return mask


def lift_mask(depth, mask, K, max_points=650, *, trim_depth=True):
    rows, cols = np.nonzero((mask > 0) & np.isfinite(depth) & (depth > .15) & (depth < 2.5))
    if len(rows) < 100:
        raise ValueError('Insufficient object depth')
    z = depth[rows, cols].astype(np.float64)
    if trim_depth:
        median = np.median(z)
        mad = 1.4826*np.median(np.abs(z-median))
        good = np.abs(z-median) < max(.012, 3*mad)
        rows, cols, z = rows[good], cols[good], z[good]
    if len(z) < 100:
        raise ValueError('Insufficient consistent object depth')
    selection = np.linspace(0, len(z)-1, min(max_points, len(z))).astype(int)
    rows, cols, z = rows[selection], cols[selection], z[selection]
    return np.column_stack([(cols-K[0, 2])*z/K[0, 0], (rows-K[1, 2])*z/K[1, 1], z])


def plane_rotation(points, marker_z_camera, marker_x_camera):
    """Measured plane normal + marker-X tangent gauge for an SO(2) ring."""
    # The carried lemon/hand can be inside the ring projection. An initial
    # all-points SVD would fit those foreground points as part of the table.
    rng = np.random.default_rng(104729)
    accepted, best_count = None, 0
    for _ in range(64):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1]-sample[0], sample[2]-sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if abs(normal@marker_z_camera) < np.cos(np.radians(45)):
            continue
        candidate = np.abs((points-sample[0])@normal) < .004
        if candidate.sum() > best_count:
            accepted, best_count = candidate, int(candidate.sum())
    if accepted is None or best_count < max(80, len(points)*.55):
        raise ValueError('No dominant ring tabletop plane')
    for _ in range(4):
        center = points[accepted].mean(0)
        _, _, vt = np.linalg.svd(points[accepted]-center, full_matrices=False)
        z = vt[-1]
        residual = (points-center)@z
        accepted = np.abs(residual) < max(.003, 3*1.4826*np.median(np.abs(residual[accepted])))
        if accepted.sum() < 80:
            raise ValueError('Insufficient ring plane support')
    if z@marker_z_camera < 0:
        z *= -1
    # Marker PnP is not a depth-plane ground truth. Keep the measured normal
    # and report disagreement instead of snapping a real tabletop to it.
    normal_difference = float(np.degrees(np.arccos(np.clip(z@marker_z_camera, -1, 1))))
    if normal_difference > 45:
        raise ValueError('Ring depth plane grossly inconsistent with tabletop')
    x = marker_x_camera-z*(marker_x_camera@z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.column_stack([x, y, z])
    rms = float(np.sqrt(np.mean(((points[accepted]-center)@z)**2)))
    if rms > .005 or not proper_rotation(rotation):
        raise ValueError('Unreliable ring plane')
    return rotation, dict(plane_rmse_m=rms, plane_inlier_fraction=float(accepted.mean()),
                           plane_center_camera_m=center.tolist(),
                           marker_normal_difference_deg=normal_difference,
                           axial_yaw_observable=False, axial_yaw_gauge='marker X projected onto measured plane')


class CausalObjectOrientations:
    def __init__(self):
        self.previous_points = None
        self.previous_rotation = None
        self.previous_pca = None

    def lemon(self, points):
        pca, eigenvalues = pca_frame(points, self.previous_pca)
        evidence = dict(eigenvalues_m2=eigenvalues.tolist(),
                        principal_axis_ratio=float(eigenvalues[0]/max(1e-12, eigenvalues[1])),
                        full_rotation_ground_truth=False,
                        axial_spin_observability='weak for near-symmetric untextured surface')
        if self.previous_points is None:
            rotation, method = pca, 'HumanEgo_style_PCA_surface_initialization'
        else:
            # Prefer the small-motion basin; PCA seed is an independently
            # evaluated alternative for actual larger object turns.
            candidates = []
            for seed in [np.eye(3), pca@self.previous_pca.T]:
                try:
                    delta, _, quality = register_surface(self.previous_points, points, seed)
                    candidates.append((quality['rmse_m'], delta, quality))
                except ValueError:
                    pass
            if not candidates:
                self.previous_points = None
                raise ValueError('Object registration failed; no rotation was held or filled')
            _, delta, quality = min(candidates, key=lambda item: item[0])
            rotation = delta@self.previous_rotation
            evidence.update(quality)
            method = 'causal_trimmed_RGBD_ICP'
        if not proper_rotation(rotation):
            raise ValueError('Invalid tracked object rotation')
        self.previous_points = points.copy()
        self.previous_rotation = rotation.copy()
        self.previous_pca = pca.copy()
        evidence['method'] = method
        return rotation, evidence


def process_episode(source_root, old_root, output, name):
    start = time.monotonic()
    converted = source_root/'converted'/name
    records_path = converted/'frames.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    metadata = json.loads((converted/'metadata.json').read_text())
    condition_dir = old_root/'conditions'/'fix'/name
    diagnostics_path = condition_dir/'diagnostics.jsonl'
    diagnostics = [json.loads(line) for line in diagnostics_path.read_text().splitlines()]
    condition_path = condition_dir/'conditions.npz'
    old_actions = old_root/'fix_robot'/'episodes'/(name+'.npz')
    with np.load(condition_path, allow_pickle=False) as a:
        positions = a['object_position6'].reshape(-1, 2, 3).copy()
        observed = a['object_valid2'].copy()
        indices = a['frame_index'].copy()
        timestamps = a['camera_image_timestamp_ns'].copy()
    with np.load(old_actions, allow_pickle=False) as a:
        camera_marker = np.linalg.inv(a['T_marker_camera'][:, 0])
    if len(records) != len(positions) or len(diagnostics) != len(records):
        raise ValueError('Frames and cached semantic conditions differ')
    np.testing.assert_array_equal(indices, [r['index'] for r in records])
    np.testing.assert_array_equal(timestamps, [r['fix']['image_timestamp_ns'] for r in records])
    out = output/'object_poses'/name
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(version=VERSION, episode=name, code_sha256=digest(__file__),
                    condition_sha256=digest(condition_path),
                    diagnostics_sha256=digest(diagnostics_path), records_sha256=digest(records_path))
    receipt_path = out/'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['identity'] != identity or digest(out/'poses.npz') != receipt['sha256']:
            raise ValueError('Existing 6D data differs from current sources')
        return receipt
    K = np.asarray(metadata['cameras']['fix']['left']['K'], np.float64)
    n = len(records)
    poses = np.broadcast_to(np.eye(4), (n, 2, 4, 4)).copy()
    valid = np.zeros((n, 2), bool)
    evidence = []
    tracker = CausalObjectOrientations()
    previews = set(np.linspace(0, n-1, 9).round().astype(int))
    angle_jumps = []
    previous_t = None
    for i, record in enumerate(records):
        with np.load(converted/record['file'], allow_pickle=False) as a:
            rgb, depth = a['fix_left_rgb'], a['fix_depth_m']
        t = record['fix']['image_timestamp_ns']*1e-9
        if previous_t is not None and t-previous_t > .12:
            tracker = CausalObjectOrientations()
        previous_t = t
        row = []
        for target in range(2):
            info = dict(valid=False, object='lemon' if target == 0 else 'ring')
            try:
                if not observed[i, target]:
                    raise ValueError('Old same-frame object XYZ is missing')
                target_info = diagnostics[i]['targets'][target]
                if not target_info['valid']:
                    raise ValueError('Cached same-frame semantic detection is missing')
                if target == 0:
                    mask = crop_mask(rgb, target, target_info['segmentation']['box_xyxy'])
                    points = lift_mask(depth, mask, K)
                    rotation, quality = tracker.lemon(points)
                    if 'delta_rotation_deg' in quality:
                        angle_jumps.append(quality['delta_rotation_deg'])
                else:
                    ellipse = target_info['ring_interior']
                    mask = np.zeros(depth.shape, np.uint8)
                    cv2.ellipse(mask, (tuple(ellipse['center_px']),
                                      tuple(.60*np.asarray(ellipse['outer_ellipse_sizes_px'])),
                                      ellipse['angle_deg']), 255, -1)
                    # A current lemon over the ring must not tilt the table fit.
                    # A tilted tabletop has a real depth gradient; a depth
                    # band would collapse plane support to a narrow stripe.
                    points = lift_mask(depth, mask, K, trim_depth=False)
                    rotation, quality = plane_rotation(points, camera_marker[i, :3, 2], camera_marker[i, :3, 0])
                    quality['method'] = 'measured_ring_interior_plane_with_SO2_gauge'
                poses[i, target, :3, :3] = camera_marker[i, :3, :3].T@rotation
                if target == 0:
                    poses[i, target, :3, 3] = positions[i, target]
                else:
                    # Use the measured plane for both orientation and center.
                    ray = np.linalg.solve(K, np.r_[ellipse['center_px'], 1.])
                    normal = rotation[:, 2]
                    center = np.asarray(quality['plane_center_camera_m'])
                    point = ray*(normal@center)/(normal@ray)
                    if not .15 < point[2] < 2.5:
                        raise ValueError('Invalid measured ring plane intersection')
                    marker_point = camera_marker[i, :3, :3].T@(point-camera_marker[i, :3, 3])
                    poses[i, target, :3, 3] = marker_point
                    quality['old_center_change_m'] = float(np.linalg.norm(marker_point-positions[i, target]))
                valid[i, target] = True
                info.update(valid=True, **quality)
                if i in previews:
                    camera_pose = camera_marker[i]@poses[i, target]
                    axes = np.vstack([np.zeros(3), np.eye(3)*.035])
                    xyz = axes@camera_pose[:3, :3].T+camera_pose[:3, 3]
                    pixels = xyz@K.T
                    pixels = np.rint(pixels[:, :2]/pixels[:, 2:]).astype(int)
                    for axis, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 90, 255)]):
                        cv2.arrowedLine(rgb, tuple(pixels[0]), tuple(pixels[axis+1]), color, 3, tipLength=.2)
            except (ValueError, np.linalg.LinAlgError) as error:
                info['error'] = str(error)
                if target == 0:
                    tracker = CausalObjectOrientations()
            row.append(info)
        evidence.append(dict(frame_index=int(indices[i]), targets=row))
        if i in previews:
            cv2.putText(rgb, f'6D lemon={valid[i,0]} ring={valid[i,1]}', (16, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
            cv2.imwrite(str(out/f'frame_{i:06d}.jpg'), cv2.cvtColor(cv2.resize(rgb, (640, 360)), cv2.COLOR_RGB2BGR))
    description = dict(identity, frame='desk_marker', lemon_positions_unchanged_from_old_conditions=True,
                       ring_position='current ellipse center ray intersected with current measured depth plane',
                       rotation_encoding='SE3 matrix; policy uses interleaved first two rotation columns',
                       object_frames=['PCA initialized surface frame, causal RGB-D ICP transport',
                                      'ring center; measured plane normal, marker X tangent SO2 gauge'],
                       ring_axial_yaw_observable=False, lemon_axial_spin_observability='weak',
                       cad_pose_ground_truth=False, future_frames_used=False, hand_actions_used=False,
                       invalid_encoding='identity matrix sentinel; corresponding whole token is masked')
    path = out/'poses.npz'
    tmp = out/'poses.partial.npz'
    np.savez_compressed(tmp, T_marker_object=poses, object_valid2=valid,
                        frame_index=indices, camera_image_timestamp_ns=timestamps,
                        metadata_json=np.asarray(json.dumps(description)))
    tmp.replace(path)
    (out/'diagnostics.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in evidence))
    receipt = dict(identity=identity, status='passed', sha256=digest(path), frames=n,
                   valid_counts=valid.sum(0).tolist(), valid_fraction=valid.mean(0).tolist(),
                   lemon_delta_rotation_deg_p95=float(np.percentile(angle_jumps, 95)) if angle_jumps else None,
                   elapsed_s=round(time.monotonic()-start, 2), metadata=description)
    write_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT/'our_data/1112_50_marker')
    parser.add_argument('--old-root', type=Path, default=ROOT/'our_data/1112_50_act_ours_targets_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episode', action='append')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    names = args.episode or sorted(p.stem for p in (args.old_root/'fix_robot/episodes').glob('*.npz'))
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completed, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process_episode, args.source_root, args.old_root, args.output, n): n for n in names}
        for future in as_completed(pending):
            name = pending[future]
            try:
                receipt = future.result()
                completed.append(receipt)
                print(json.dumps(dict(episode=name, valid_fraction=receipt['valid_fraction'],
                                      elapsed_s=receipt['elapsed_s'])), flush=True)
            except Exception as error:
                failures.append(dict(episode=name, type=type(error).__name__, error=str(error)))
                print(json.dumps(failures[-1]), flush=True)
            write_json(args.output/'object_pose_status.json', dict(
                status='running', completed=len(completed), requested=len(names), failures=failures,
                elapsed_s=round(time.monotonic()-started, 2)))
    total = sum(r['frames'] for r in completed)
    report = dict(status='passed' if not failures else 'failed', requested=len(names),
                  completed=len(completed), failures=failures, frames=total,
                  valid_counts=np.sum([r['valid_counts'] for r in completed], axis=0).tolist() if completed else [],
                  elapsed_s=round(time.monotonic()-started, 2), episodes=completed)
    write_json(args.output/'object_pose_status.json', report)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
