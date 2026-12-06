#!/usr/bin/env python3
"""Build a two-view HumanEgo RGB-D ACT dataset.

The left view is reused byte-for-byte from the reviewed HumanEgo cleaned
dataset.  The right RGB view is cleaned with the same DINO/SAM2/LaMa engine
and current-frame virtual gripper renderer.  The capture only stores ZED
depth aligned to the rectified left camera, so a right-camera depth image is
created by calibrated rectified stereo reprojection with a nearest-depth
z-buffer.  It is deliberately recorded as a derived modality; the left raw
depth is never silently copied into the right channel.

Output episodes use ``rgb[N,2,H,W,3]``, ``depth[N,2,H,W]`` and
``camera_state9[N,18]`` (left then right).  Labels and current robot state
are copied from the reviewed source without modification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

H, W = 180, 320
MIN_Z, MAX_Z = .05, 5.0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n')
    tmp.replace(path)


def load_right_calibration(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    data = yaml.safe_load(path.read_text())
    camera = data.get('camera', data)
    k = np.asarray(camera['K'], np.float64)
    t = np.asarray(data['T_base_zed_right'], np.float64)
    if k.shape != (3, 3) or t.shape != (4, 4):
        raise ValueError('right calibration must contain K[3,3] and T_base_zed_right[4,4]')
    baseline = float(data.get('baseline_m', 0.06284166127443314))
    if not np.isfinite(k).all() or not np.isfinite(t).all() or baseline <= 0:
        raise ValueError('non-finite right calibration or invalid baseline')
    return k, t, baseline


def right_depth_from_left(left_z: np.ndarray, fx: float, baseline: float) -> np.ndarray:
    """Reproject rectified left optical-Z depth into the right image.

    Rectified ZED views have parallel optical axes.  For a left pixel ``u``
    with optical depth ``z``, ``u_right = u - fx*baseline/z``.  A z-buffer
    keeps the nearest point where several left pixels land at one right pixel;
    holes remain zero and are represented by the depth validity channel in
    ACT.  This is preferable to feeding left-aligned depth under a right RGB.
    """
    z = np.asarray(left_z, np.float32)
    if z.ndim != 2:
        raise ValueError('left depth must be HxW')
    h, w = z.shape
    valid = np.isfinite(z) & (z > MIN_Z) & (z < MAX_Z)
    yy, xx = np.nonzero(valid)
    zv = z[yy, xx].astype(np.float32)
    ur = np.rint(xx.astype(np.float64) - float(fx) * float(baseline) / zv).astype(np.int32)
    inside = (ur >= 0) & (ur < w)
    yy, ur, zv = yy[inside], ur[inside], zv[inside]
    out = np.zeros((h, w), np.float32)
    # Sort nearest first, then the first assignment is a z-buffer winner.
    order = np.argsort(zv, kind='stable')
    flat = out.ravel()
    keys = yy[order].astype(np.int64) * w + ur[order]
    _, first = np.unique(keys, return_index=True)
    chosen = order[first]
    flat[keys[first]] = zv[chosen]
    return out


def resize_depth(z: np.ndarray) -> np.ndarray:
    reduced = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
    good = np.isfinite(reduced) & (reduced > MIN_Z) & (reduced < MAX_Z)
    return np.where(good, reduced, np.float32(0.0)).astype(np.float32)


def read_records(raw_episode: Path) -> list[dict]:
    rows = [json.loads(s) for s in (raw_episode / 'frames.jsonl').read_text().splitlines()
            if s.strip()]
    if not rows:
        raise ValueError(f'{raw_episode}: no frame records')
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=ROOT / 'our_data/policy_data/act_training/prepared_humanego_object_rgb/episodes')
    ap.add_argument('--raw-root', type=Path, default=ROOT / 'our_data/policy_data/grasp')
    ap.add_argument('--right-calibration', type=Path, default=ROOT / 'our_data/policy_data/right_calibration_20261028/extrinsics_zed_right.yaml')
    ap.add_argument('--output', type=Path, default=ROOT / 'our_data/policy_data/act_training/prepared_humanego_dual_rgbd')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--episode', action='append')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    source, raw_root, output = map(lambda x: x.resolve(), (args.source, args.raw_root, args.output))
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(source.glob('episode_*.npz'))
    if args.episode:
        requested = set(args.episode)
        paths = [p for p in paths if p.stem in requested]
        if {p.stem for p in paths} != requested:
            raise ValueError('requested episode is absent from the reviewed left dataset')
    if not paths:
        raise ValueError('no source episodes')
    k_right, t_right, baseline = load_right_calibration(args.right_calibration)
    k_right_small = np.diag([W / 1280., H / 720., 1.]) @ k_right
    from preprocess.EmbodimentCleanRGB import CleanImageEngine
    from stereo_rgbd_utils import stereo_depth_pair
    if args.device.startswith('cuda'):
        sys.path.insert(0, str(ROOT / 'preours'))
        from post_process import prepare_cuda_runtime
        prepare_cuda_runtime()
    engine = CleanImageEngine.from_default(device=args.device)
    contract = engine.runtime_contract()
    report = dict(schema_version=1, status='running', created_utc=datetime.now(timezone.utc).isoformat(),
                  source_root=str(source), raw_root=str(raw_root), output_root=str(output),
                  right_calibration=str(args.right_calibration),
                  right_calibration_sha256=sha(args.right_calibration),
                  camera_names=['zed_left', 'zed_right'], input_modalities=[
                      'zed_left_rgb_clean', 'zed_right_rgb_clean',
                      'zed_left_depth_m', 'derived_zed_right_depth_m'],
                  depth_alignment='left raw optical-Z reprojected at native resolution to right rectified view using K_left, K_right and baseline; nearest z-buffer; holes zero',
                  baseline_m=baseline, visual_contract=contract, episodes=[])
    write_json(output / 'runtime_contract.json', contract)
    for number, path in enumerate(paths, 1):
        target = output / 'episodes' / path.name
        diag_path = output / 'diagnostics' / (path.stem + '.json')
        if args.resume and target.is_file() and diag_path.is_file():
            report['episodes'].append(json.loads(diag_path.read_text())['summary'])
            continue
        with np.load(path, allow_pickle=False) as left:
            source_arrays = {key: left[key].copy() for key in left.files}
        for required in ('rgb', 'state_action10', 'camera_matrix', 'T_base_zed', 'T_flange_pinch_open'):
            if required not in source_arrays:
                raise ValueError(f'{path}: missing {required}')
        left_rgb = source_arrays['rgb']
        n = len(left_rgb)
        raw_episode = raw_root / path.stem
        records = read_records(raw_episode)
        if len(records) != n:
            raise ValueError(f'{path.stem}: source/RAW frame count differs ({n} vs {len(records)})')
        # The reviewed left source stores both the policy-grid K and the
        # original 1280x720 calibration.  Reproject the native left depth
        # with the complete pair of calibrated intrinsics before reducing it
        # to the policy grid; using only right fx is inaccurate when the two
        # principal points/focal lengths differ.
        k_left_native = np.asarray(
            source_arrays.get('original_camera_matrix'), np.float64)
        if k_left_native.shape != (3, 3):
            k_left_native = np.asarray(source_arrays['camera_matrix'], np.float64)
            k_left_native = np.diag([1280. / W, 720. / H, 1.]) @ k_left_native
        if not np.isfinite(k_left_native).all():
            raise ValueError(f'{path}: left camera intrinsics are not finite')
        right_rgb = np.empty_like(left_rgb)
        left_depth = np.empty((n, H, W), np.float32)
        right_depth = np.empty_like(left_depth)
        mask_left = np.asarray(source_arrays.get('arm_removal_mask', np.zeros((n, H, W), np.uint8)))
        if mask_left.shape != (n, H, W):
            raise ValueError(f'{path}: left arm_removal_mask must have shape {(n,H,W)}, got {mask_left.shape}')
        masks_right = np.empty((n, H, W), np.uint8)
        protected_right = np.empty_like(masks_right)
        frame_diags = []
        for i, row in enumerate(records):
            frame_path = raw_episode / row['file']
            with np.load(frame_path, allow_pickle=False) as raw:
                rgb = raw['zed_right_rgb']
                zleft = raw['zed_depth_m']
            if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
                raise ValueError(f'{frame_path}: unexpected right RGB shape/dtype')
            if zleft.shape != (720, 1280) or zleft.dtype != np.float32:
                raise ValueError(f'{frame_path}: unexpected left depth shape/dtype')
            resized = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            result = engine.process(resized, source_arrays['state_action10'][i], k_right_small,
                                    t_right, source_arrays['T_flange_pinch_open'], domain='human')
            right_rgb[i] = result['rendered_rgb']
            masks_right[i] = (np.asarray(result['mask']) > 0).astype(np.uint8) * 255
            protected_right[i] = (np.asarray(result['protected_object_mask']) > 0).astype(np.uint8) * 255
            # Keep both RGB-D views embodiment-free.  Projection is done at
            # native resolution with K_left and K_right, then reduced after
            # z-buffering; holes stay zero and are exposed as a validity mask.
            left_depth[i], right_depth[i] = stereo_depth_pair(
                zleft, k_left_native, k_right, baseline,
                output_hw=(H, W), left_mask=mask_left[i], right_mask=masks_right[i])
            frame_diags.append(dict(frame=i, mask_fraction=float((masks_right[i] > 0).mean()),
                                    right_depth_valid_fraction=float((right_depth[i] > 0).mean())))
        # Left camera pose is already in the reviewed source.  Right pose is a
        # fixed camera extrinsic and is repeated causally for every frame.
        left_t = np.asarray(source_arrays['T_base_zed'], np.float32)
        right_t = t_right.astype(np.float32)
        left_pose = np.r_[left_t[:3, 3], left_t[:3, :2].reshape(6)].astype(np.float32)
        right_pose = np.r_[right_t[:3, 3], right_t[:3, :2].reshape(6)].astype(np.float32)
        source_arrays['rgb'] = np.stack((left_rgb, right_rgb), axis=1)
        source_arrays['depth'] = np.stack((left_depth, right_depth), axis=1)
        source_arrays['camera_state9'] = np.concatenate((
            np.broadcast_to(left_pose, (n, 9)), np.broadcast_to(right_pose, (n, 9))), axis=1)
        source_arrays['camera_matrix'] = np.stack((source_arrays['camera_matrix'], k_right_small.astype(np.float32)))
        source_arrays['arm_removal_mask'] = np.stack((mask_left, masks_right), axis=1)
        source_arrays['protected_object_mask'] = np.stack((source_arrays.get('protected_object_mask', np.zeros((n,H,W), np.uint8)), protected_right), axis=1)
        meta = json.loads(str(source_arrays['metadata_json']))
        meta.update(dual_camera=dict(camera_names=['zed_left','zed_right'], right_calibration=str(args.right_calibration),
                                     right_calibration_sha256=sha(args.right_calibration), baseline_m=baseline,
                                     right_rgb_cleaning='same HumanEgo DINO+SAM2+LaMa+virtual-gripper contract',
                                     left_depth_source='raw zed_depth_m aligned to left rectified optical view',
                                     right_depth_source='derived from left depth with native-resolution K_left/K_right rectified stereo z-buffer',
                                     right_depth_holes_are_zero=True),
                    depth_arrays_deserialized=True)
        source_arrays['metadata_json'] = np.asarray(json.dumps(meta, ensure_ascii=False))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **source_arrays)
        tmp.replace(target)
        summary = dict(episode=path.stem, frames=n, prepared_path=str(target),
                       right_mask_fraction_mean=float(np.mean([x['mask_fraction'] for x in frame_diags])),
                       left_depth_valid_fraction=float((left_depth > 0).mean()),
                       right_depth_valid_fraction=float((right_depth > 0).mean()),
                       labels_copied_unchanged=True, rgb_shape=list(source_arrays['rgb'].shape),
                       depth_shape=list(source_arrays['depth'].shape), camera_state_shape=list(source_arrays['camera_state9'].shape),
                       output_sha256=sha(target))
        write_json(diag_path, dict(status='passed', summary=summary, frames=frame_diags))
        report['episodes'].append(summary)
        write_json(output / 'preparation_report.partial.json', report)
        print(f'[{number}/{len(paths)}] {path.stem}: {n} frames', flush=True)
    report.update(status='passed', episodes_count=len(report['episodes']),
                  frames_total=sum(x['frames'] for x in report['episodes']),
                  completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output / 'preparation_report.json', report)
    print(json.dumps({k: report[k] for k in ('status','episodes_count','frames_total')}, indent=2))


if __name__ == '__main__':
    main()
