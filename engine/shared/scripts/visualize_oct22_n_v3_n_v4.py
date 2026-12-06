#!/usr/bin/env python3
"""Render saved Oct22 n_v3/n_v4/n_v5 skeletons and exact independent pose paths."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from visualize_oct19_replay_skeletons import (
    affine, draw_bones, fixed_crop, load, project, transform,
    S_CHAINS, M_CHAINS, THUMB, INDEX,
)
from visualize_oct22_n_v2 import sha, validate_video

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261022'
FFMPEG = str(ROOT / 'preours/.env/bin/ffmpeg')
FPS, WIDTH, HEIGHT = 15, 1600, 1120
BG, WHITE, MUTED = (24, 22, 20), (243, 243, 240), (180, 182, 183)
RAW_COLOR = (225, 100, 225)
EPISODES = (
    'episode_20261022_114108_396046_9dc3d2',
    'episode_20261022_114120_292045_c032b4',
)


def put(im, value, xy, scale=.55, color=WHITE, thick=1):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def trace(im, points, row, crop, color, thickness):
    uv = transform(points[max(0, row - 14):row + 1], crop)
    for a, b in zip(uv[:-1], uv[1:]):
        if np.isfinite([a, b]).all() and np.abs([a, b]).max() < 10000:
            cv2.line(im, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                     color, thickness, cv2.LINE_AA)


def render(rgb, sapiens, pose, robot, bones_uv, raw_uv, smooth_uv, row, number, crop, version):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    n = len(pose['frame_index'])
    state = int(robot['grasp_state'][row])
    label = 'OPEN (0)' if state == 0 else 'CLOSED (1)'
    source = str(pose['position_source_raw'][row])
    source_color = (80, 130, 255) if source == 'wilor_fallback' else MUTED
    put(canvas, f'OCT22 | EPISODE {number}/2 | LEFT HAND | {version} | frame {int(pose["frame_index"][row]):03d}/{n-1:03d}',
        (16, 27), .70, WHITE, 2)
    put(canvas, f't = {float(pose["time_s"][row]):.3f} s | 15 fps | grasp: {label} | raw position source: {source}',
        (16, 54), .54, source_color, 2 if source == 'wilor_fallback' else 1)
    if bool(robot['gripper_switch'][row]):
        put(canvas, 'SWITCH: pose independent; current frame', (1110, 54), .47, THUMB, 2)
    cv2.line(canvas, (16, 70), (1584, 70), (60, 60, 60), 3)
    cv2.line(canvas, (16, 70), (16 + int(1568 * (row + 1) / n), 70), (80, 200, 255), 3)
    top, bottom = 110, 596
    overview = cv2.resize(rgb, (800, 450), interpolation=cv2.INTER_AREA)
    x, y, cw, ch = crop
    scale = np.array([800 / rgb.shape[1], 450 / rgb.shape[0]])
    a, b = tuple(np.rint(np.array([x, y]) * scale).astype(int)), tuple(np.rint(np.array([x + cw, y + ch]) * scale).astype(int))
    cv2.rectangle(overview, a, b, (80, 200, 255), 2, cv2.LINE_AA)
    clean = cv2.warpAffine(rgb, affine(crop), (800, 450), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    canvas[top:top + 450, :800] = overview
    canvas[top:top + 450, 800:] = clean
    left, right = clean.copy(), clean.copy()
    draw_bones(left, transform(sapiens['keypoints_2d_px'][row], crop),
               sapiens['keypoint_valid'][row], S_CHAINS, (4, 8))
    draw_bones(right, transform(bones_uv[row], crop), np.isfinite(bones_uv[row]).all(-1),
               M_CHAINS, (0, 1))
    trace(right, raw_uv, row, crop, RAW_COLOR, 2)
    trace(right, smooth_uv, row, crop, (235, 235, 235), 2)
    raw_point = transform(raw_uv[row], crop)
    if np.isfinite(raw_point).all() and np.abs(raw_point).max() < 10000:
        cv2.circle(right, tuple(np.rint(raw_point).astype(int)), 9, RAW_COLOR, 2, cv2.LINE_AA)
    if pose['pose_valid'][row]:
        T = pose['T_reference_grasp_center'][row]
        xyz = np.vstack([T[:3, 3], T[:3, 3] + .04 * T[:3, :3].T])
        uv = transform(project(xyz, pose['camera_matrix']), crop)
        if np.isfinite(uv).all() and np.abs(uv).max() < 10000:
            p = tuple(np.rint(uv[0]).astype(int))
            for j, color in enumerate([(55, 55, 255), (70, 245, 70), (255, 100, 65)], 1):
                q = tuple(np.rint(uv[j]).astype(int))
                cv2.arrowedLine(right, p, q, color, 2, cv2.LINE_AA, tipLength=.15)
                put(right, 'XYZ'[j - 1], tuple(np.array(q) + [5, -4]), .43, color, 2)
            cv2.circle(right, p, 7, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(right, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
    canvas[bottom:bottom + 450, :800] = left
    canvas[bottom:bottom + 450, 800:] = right
    if version == 'n_v3':
        skeleton_label = 'WiLoR + depth-fusion'
    elif version == 'n_v4':
        skeleton_label = 'Pure WiLoR'
    else:
        skeleton_label = 'WiLoR + depth-fusion | HumanEgo pose'
    for title, xx, yy in [
        ('ZED RGB | full frame', 12, 96), ('RGB | fixed hand-region crop', 812, 96),
        ('Sapiens2-1B | saved 2D skeleton', 12, 582),
        (f'{skeleton_label} | 3D projection + {version} axes', 812, 582),
    ]:
        put(canvas, title, (xx, yy), .55, WHITE, 2)
    put(canvas, f'Thumb orange | index cyan | other fingers green | accepted 2D: {int(sapiens["keypoint_valid"][row].sum())}/21',
        (14, 1071), .46, MUTED)
    xyz = robot['position_base_m'][row] * 1000
    put(canvas, f'Flange/base mm: X {xyz[0]:.1f}  Y {xyz[1]:.1f}  Z {xyz[2]:.1f} | fixed OPEN tool reference',
        (855, 1071), .43, MUTED)
    put(canvas, f'Raw {version} center: magenta ring/trace | saved smoothed center: white/XYZ axes | trace: last 15 frames',
        (14, 1098), .46, MUTED)
    put(canvas, 'No pose lock/replacement at gripper switching', (1130, 1098), .43, MUTED)
    return canvas


def render_version(version):
    out = BATCH / f'replay_preview_{version}'
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        schema_version=1, date='2026-10-22', version=version, source_fps=FPS,
        video_width=WIDTH, video_height=HEIGHT, total_frames=0,
        all_source_frames_included=True, additional_smoothing=False,
        skeleton=('saved keypoints_fused_camera_m, global depth translation of WiLoR'
                  if version in ('n_v3', 'n_v5') else
                  'saved pure keypoints_wilor_camera_m, no depth correction'),
        skeleton_order='MPS: tips0..4, wrist5; chains from visualize_oct19_replay_skeletons.M_CHAINS',
        skeleton_chains=[list(chain) for chain in M_CHAINS],
        pose_axes=('exact saved smoothed T_reference_grasp_center, projected with saved K; '
                   'n_v5 uses HumanEgo wrist/MCP geometric frame'
                   if version == 'n_v5' else
                   'exact saved smoothed T_reference_grasp_center, projected with saved K'),
        gripper_definition={'0': 'open', '1': 'closed'},
        gripper_switch_pose='Independent current-frame poses; no previous/next-frame substitution or lock',
        flange_mapping='fixed nominal open-state URDF tool transform for all frames',
        source_notice='Overlay is an estimate, not accuracy ground truth; smoothed poses can use neighboring frames.',
        episodes=[],
    )
    all_hashes = {}
    for number, episode in enumerate(EPISODES, 1):
        raw_dir = BATCH / 'policy_data' / episode
        cache = BATCH / 'work_v6/episodes' / episode
        poses = BATCH / version / 'episodes' / episode
        replay = BATCH / 'replay_upload' / version / f'trajectory_{number:02d}_{episode}'
        paths = [cache / 'hand_pose_wilor_official.npz', cache / 'hand_pose_sapiens2.npz',
                 cache / 'sapiens2_depth_fused_actions.npz',
                 poses / f'grasp_center_camera_{version}_smoothed.npz',
                 poses / f'grasp_center_camera_{version}_raw.npz',
                 replay / f'robot_{version}_smoothed.npz']
        w, s, fused, pose, raw_pose, robot = map(load, paths)
        records_path = raw_dir / 'frames.jsonl'
        records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
        n = len(records)
        assert n == (106 if number == 1 else 110)
        assert str(w['operation_hand']) == str(s['hand']) == str(fused['hand']) == 'left'
        assert not w['output_present'][:, 1].any()
        for data in (w, s, fused, pose, raw_pose, robot):
            np.testing.assert_array_equal(data['frame_index'], [r['index'] for r in records])
            np.testing.assert_array_equal(data['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
            np.testing.assert_array_equal(data['camera_matrix'], w['camera_matrix'])
        for data in (pose, raw_pose):
            np.testing.assert_array_equal(data['pose_source_index'], np.arange(n))
            assert not data['gripper_pose_replaced'].any()
            assert data['pose_valid'].all()
        np.testing.assert_array_equal(pose['T_reference_grasp_center'], robot['T_camera_gripper'])
        np.testing.assert_array_equal(robot['pose_source_index'], np.arange(n))
        assert not robot['pose_held_for_gripper_switch'].any()
        assert not robot['pose_replaced_with_next_frame'].any()
        np.testing.assert_allclose(robot['T_base_flange'] @ robot['T_flange_pinch'], robot['T_base_virtual_hand'], atol=1e-12)
        np.testing.assert_array_equal(robot['T_flange_pinch'], np.repeat(robot['T_flange_pinch_open'][None], n, axis=0))
        signals_path = poses / 'gripper_signals.csv'
        with signals_path.open() as stream:
            signals = list(csv.DictReader(stream))
        np.testing.assert_array_equal(robot['grasp_state'], [int(row['grasp_state']) for row in signals])
        np.testing.assert_array_equal(robot['zed_image_timestamp_ns'], [int(row['zed_image_timestamp_ns']) for row in signals])
        assert np.isin(robot['grasp_state'], [0, 1]).all()
        np.testing.assert_allclose(project(w['keypoints_camera_m'][:, 0], w['camera_matrix']),
                                   w['keypoints_projection_px'][:, 0], atol=.0002, rtol=0)
        fused_uv = project(fused['keypoints_fused_camera_m'], w['camera_matrix'])
        model_uv = project(fused['keypoints_wilor_camera_m'], w['camera_matrix'])
        bones_uv = fused_uv if version in ('n_v3', 'n_v5') else model_uv
        # Keep the same fixed crop in both versions to support direct visual comparison.
        crop = fixed_crop(w, s, np.concatenate([fused_uv, model_uv], axis=0))
        raw_uv = project(raw_pose['T_reference_grasp_center'][:, :3, 3], w['camera_matrix'])
        smooth_uv = project(pose['T_reference_grasp_center'][:, :3, 3], w['camera_matrix'])
        source_paths = paths + [records_path, signals_path] + [raw_dir / r['file'] for r in records]
        source_hashes = {str(path.relative_to(BATCH)): sha(path) for path in source_paths}
        all_hashes.update(source_hashes)
        switches = np.flatnonzero(robot['gripper_switch'])
        fallbacks = np.flatnonzero(raw_pose['position_source_raw'] == 'wilor_fallback')
        jumps = np.flatnonzero(np.nan_to_num(raw_pose['translation_step_mm']) > 50)
        important = set(switches.tolist() + fallbacks.tolist() + jumps.tolist())
        snapshots = {0, n // 2, n - 1}
        snapshots.update(i + delta for i in important for delta in (-1, 0, 1) if 0 <= i + delta < n)
        mp4 = f'episode_{number:02d}_skeletons.mp4'
        proc = subprocess.Popen([
            FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'bgr24',
            '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / mp4),
        ], stdin=subprocess.PIPE)
        try:
            for row, record in enumerate(records):
                with np.load(raw_dir / record['file'], allow_pickle=False) as archive:
                    rgb = cv2.cvtColor(archive['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                frame = render(rgb, s, pose, robot, bones_uv, raw_uv, smooth_uv, row, number, crop, version)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if row in snapshots:
                    assert cv2.imwrite(str(out / f'ep{number:02d}_frame_{row:03d}.jpg'), frame,
                                       [cv2.IMWRITE_JPEG_QUALITY, 94])
                if row == n // 2:
                    assert cv2.imwrite(str(out / f'poster_{number:02d}.jpg'), frame)
                    if number == 1:
                        assert cv2.imwrite(str(out / 'poster.jpg'), frame)
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('Video encoding failed')
        validation = validate_video(out / mp4, n, FFMPEG)
        manifest['episodes'].append(dict(
            number=number, episode=episode, frames=n, mp4=mp4, poster=f'poster_{number:02d}.jpg',
            duration_s=n / FPS, fixed_crop_xywh=crop.tolist(),
            gripper_switch_frames=switches.tolist(), depth_fallback_frames=fallbacks.tolist(),
            raw_over_50mm_rows=jumps.tolist(), snapshot_frames=sorted(snapshots),
            raw_position_source_counts={str(k): int(c) for k, c in zip(*np.unique(raw_pose['position_source_raw'], return_counts=True))},
            source_hashes=source_hashes, frame_identity_and_timestamps_verified=True,
            exact_uploaded_camera_pose_verified=True, fixed_tool_transform_verified=True,
            mp4_validation=validation,
        ))
        manifest['total_frames'] += n
        print(f'{version} episode {number}: {n} frames encoded and fully decoded', flush=True)
    playlist = out / 'concat_mp4.txt'
    playlist.write_text(''.join(f"file '{episode['mp4']}'\n" for episode in manifest['episodes']))
    combined = out / 'all_skeletons.mp4'
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist),
                    '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    manifest['combined_mp4_validation'] = validate_video(combined, manifest['total_frames'], FFMPEG)
    for relative, digest in all_hashes.items():
        assert sha(BATCH / relative) == digest, relative
    manifest['source_files_unchanged_after_render'] = True
    manifest['combined'] = dict(mp4='all_skeletons.mp4', poster='poster.jpg', frames=manifest['total_frames'])
    manifest['output_sha256'] = {path.name: sha(path) for path in sorted(out.glob('*')) if path.is_file() and path.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(status='complete', version=version, frames=manifest['total_frames'], output=str(out))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('n_v3', 'n_v4', 'n_v5', 'both'), default='both')
    args = parser.parse_args()
    for version in ('n_v3', 'n_v4') if args.version == 'both' else (args.version,):
        render_version(version)


if __name__ == '__main__':
    main()
