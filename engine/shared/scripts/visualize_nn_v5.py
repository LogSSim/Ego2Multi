#!/usr/bin/env python3
"""Render both full nn_v5 stereo episodes and the exact exported replay poses.

No inference or additional visual smoothing is performed. Original left/right
RGB, fitted standard-21 joints, and the saved raw/smoothed replay centers keep
the original frame order and timestamps.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from visualize_oct19_replay_skeletons import (
    affine, draw_bones, load, project, S_CHAINS, transform,
)
from visualize_oct22_n_v2 import sha
from visualize_wilor_thumb_index import validate_video


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261023'
FFMPEG = str(ROOT / 'preours/.env/bin/ffmpeg')
FPS, WIDTH, HEIGHT = 15, 1600, 1120
BG, WHITE, MUTED = (24, 22, 20), (243, 243, 240), (180, 182, 183)
RED, ACCEPTED = (30, 35, 245), (90, 245, 100)
EPISODES = (
    'episode_20261023_174416_266780_b13ac5',
    'episode_20261023_174433_555011_78cef7',
)


def put(im, value, xy, scale=.55, color=WHITE, thick=1):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def crop_from_points(points):
    points = np.asarray(points).reshape(-1, 2)
    points = points[np.isfinite(points).all(-1)]
    assert len(points)
    lo, hi = points.min(0) - 48, points.max(0) + 48
    center = (lo + hi) / 2
    width = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]) * 16 / 9, 480.)
    return np.r_[center - [width / 2, width * 9 / 32], [width, width * 9 / 16]]


def pixel(point):
    return tuple(np.rint(point).astype(int))


def trace(im, points, row, mapping):
    uv = mapping(points[max(0, row - 14):row + 1])
    for a, b in zip(uv[:-1], uv[1:]):
        if np.isfinite([a, b]).all() and np.abs([a, b]).max() < 10000:
            cv2.line(im, pixel(a), pixel(b), RED, 2, cv2.LINE_AA)


def skeleton(im, uv, accepted, measurements):
    valid = np.isfinite(uv).all(-1)
    # Faint circles are independent 2D network estimates, not projected 3D.
    for p in measurements:
        if np.isfinite(p).all() and np.abs(p).max() < 10000:
            cv2.circle(im, pixel(p), 5, (190, 190, 190), 1, cv2.LINE_AA)
    draw_bones(im, uv, valid, S_CHAINS, (4, 8))
    for j in range(21):
        if valid[j] and np.abs(uv[j]).max() < 10000:
            p = pixel(uv[j])
            if accepted[j]:
                cv2.rectangle(im, (p[0] - 5, p[1] - 5), (p[0] + 5, p[1] + 5), ACCEPTED, 1, cv2.LINE_AA)
            else:
                cv2.circle(im, p, 7, RED, 2, cv2.LINE_AA)


def pose_overlay(im, uv, center_uv, axes_uv, row, mapping):
    trace(im, uv, row, mapping)
    p = mapping(uv[row])
    if np.isfinite(p).all() and np.abs(p).max() < 10000:
        cv2.circle(im, pixel(p), 8, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(im, pixel(p), 5, RED, -1, cv2.LINE_AA)
    points = mapping(axes_uv)
    if np.isfinite(points).all() and np.abs(points).max() < 10000:
        origin = pixel(points[0])
        for j, color in enumerate([(55, 55, 255), (70, 245, 70), (255, 100, 65)], 1):
            p = pixel(points[j])
            cv2.arrowedLine(im, origin, p, color, 2, cv2.LINE_AA, tipLength=.15)
            put(im, 'XYZ'[j - 1], tuple(np.array(p) + [5, -4]), .43, color, 2)
    p = mapping(center_uv)
    if np.isfinite(p).all() and np.abs(p).max() < 10000:
        cv2.circle(im, pixel(p), 9, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(im, pixel(p), 7, WHITE, 2, cv2.LINE_AA)


def render(lrgb, rrgb, fit, pose, robot, row, number, crops, uv, raw_uv, smooth_uv, axes_uv):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    n = len(fit['frame_index'])
    state = int(robot['grasp_state'][row])
    count = int(fit['stereo_measurement_valid'][row].sum())
    put(canvas, f'OCT23 | nn_v5 STEREO | EPISODE {number}/2 | LEFT HAND | frame {int(fit["frame_index"][row]):03d}/{n - 1:03d}',
        (16, 27), .70, WHITE, 2)
    put(canvas, f't = {float(pose["time_s"][row]):.3f} s | 15 fps | grasp: {"OPEN (0)" if state == 0 else "CLOSED (1)"} | accepted stereo {count}/21',
        (16, 54), .56, MUTED)
    if robot['gripper_switch'][row]:
        put(canvas, 'SWITCH: pose independent, no locking', (1120, 54), .48, RED, 2)
    cv2.line(canvas, (16, 70), (1584, 70), (60, 60, 60), 3)
    cv2.line(canvas, (16, 70), (16 + int(1568 * (row + 1) / n), 70), (80, 200, 255), 3)
    hand = lrgb.copy()
    skeleton(hand, uv[0][row], fit['stereo_measurement_valid'][row], fit['left_uv'][row])
    pose_overlay(hand, raw_uv[0], smooth_uv[0][row], axes_uv[0], row, lambda x: x)
    # Add no opaque labels to the full-frame hand video: preserve all image pixels.
    for eye, rgb in enumerate((lrgb, rrgb)):
        full = cv2.resize(rgb, (800, 450), interpolation=cv2.INTER_AREA)
        x, y, cw, ch = crops[eye]
        scale = np.array([800 / rgb.shape[1], 450 / rgb.shape[0]])
        cv2.rectangle(full, pixel(np.array([x, y]) * scale), pixel(np.array([x + cw, y + ch]) * scale),
                      (80, 200, 255), 2, cv2.LINE_AA)
        canvas[110:560, eye * 800:(eye + 1) * 800] = full
        panel = cv2.warpAffine(rgb, affine(crops[eye]), (800, 450), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
        mapping = lambda x, c=crops[eye]: transform(x, c)
        measured = fit['left_uv'][row] if eye == 0 else fit['right_uv'][row]
        skeleton(panel, mapping(uv[eye][row]), fit['stereo_measurement_valid'][row], mapping(measured))
        pose_overlay(panel, raw_uv[eye], smooth_uv[eye][row], axes_uv[eye], row, mapping)
        canvas[596:1046, eye * 800:(eye + 1) * 800] = panel
    for title, xx, yy in [
        ('ZED LEFT RGB | full image, complete motion', 12, 96),
        ('ZED RIGHT RGB | full image, complete motion', 812, 96),
        ('LEFT | nn_v5 3D projection + HumanEgo pose axes', 12, 582),
        ('RIGHT | same 3D joints in calibrated right camera', 812, 582),
    ]:
        put(canvas, title, (xx, yy), .54, WHITE, 2)
    put(canvas, 'Thumb orange | index cyan | other fingers green | square: stereo accepted | red ring: inferred joint',
        (14, 1071), .46, MUTED)
    xyz = robot['position_base_m'][row] * 1000
    put(canvas, f'Flange/base mm: {xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f} | fixed OPEN tool',
        (1025, 1071), .43, MUTED)
    put(canvas, 'Solid red/XYZ: exact saved RAW replay center and pose | white ring: optional smoothed center | trace: 15 frames',
        (14, 1098), .46, MUTED)
    put(canvas, 'Grey circles: independent 2D estimates', (1250, 1098), .43, MUTED)
    return canvas, hand


def encoder(path, width, height):
    return subprocess.Popen([
        FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'bgr24',
        '-video_size', f'{width}x{height}', '-framerate', str(FPS), '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-threads', '3', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path),
    ], stdin=subprocess.PIPE)


def validate(path, n, width, height):
    info = validate_video(path, n, FFMPEG)
    assert (info['width'], info['height']) == (width, height)
    probe = subprocess.run([str(Path(FFMPEG).with_name('ffprobe')), '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate,avg_frame_rate', '-of', 'json', str(path)],
        text=True, capture_output=True, check=True)
    timing = json.loads(probe.stdout)['streams'][0]
    assert Fraction(timing['r_frame_rate']) == Fraction(timing['avg_frame_rate']) == FPS
    return dict(info, **timing, duration_s=n / FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BATCH / 'replay_preview_nn_v5')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema_version=1, version='nn_v5', source_fps=FPS, total_frames=0,
        all_source_frames_included=True, additional_visual_smoothing=False,
        skeleton='Exact saved nn_v5_stereo_fit keypoints_camera_m_standard21',
        skeleton_order='standard21: wrist0, thumb1..4, index5..8, middle9..12, ring13..16, little17..20',
        pose_axes='Exact saved raw grasp_center_camera_nn_v5_raw T_reference_grasp_center, corresponding to default raw replay',
        camera_transform='Right-camera XYZ = left-camera XYZ - [stereo_baseline_m, 0, 0]',
        center_definition='Average of thumb tip4 and index tip8 in camera XYZ, not average of 2D projections',
        source_notice='Accepted stereo means image-consistent model landmarks, not ground-truth anatomical joint centers. Other joints use kinematic and temporal inference.',
        gripper_definition={'0': 'open', '1': 'closed'},
        gripper_switch_pose='Independent current-frame poses; no previous/next substitution or locking',
        episodes=[])
    source_hashes = {}
    for number, episode in enumerate(EPISODES, 1):
        raw = BATCH / 'raw/policy_data' / episode
        fits = BATCH / 'nn_v5/episodes' / episode
        replay = BATCH / 'replay_upload/nn_v5' / f'trajectory_{number:02d}_{episode}'
        centers = BATCH / 'nn_v5_robot/episodes' / episode
        paths = [fits / 'nn_v5_stereo_fit.npz', centers / 'grasp_center_camera_nn_v5_raw.npz',
                 centers / 'grasp_center_camera_nn_v5_smoothed.npz', replay / 'robot_nn_v5_raw.npz']
        fit, raw_pose, pose, robot = map(load, paths)
        records_path = raw / 'frames.jsonl'
        records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
        n = len(records)
        assert n == (150 if number == 1 else 136)
        ids = np.array([r['index'] for r in records])
        timestamps = np.array([r['zed']['image_timestamp_ns'] for r in records])
        for data in (fit, pose, raw_pose, robot):
            np.testing.assert_array_equal(data['frame_index'], ids)
            np.testing.assert_array_equal(data['zed_image_timestamp_ns'], timestamps)
            np.testing.assert_array_equal(data['camera_matrix'], fit['camera_matrix'])
        for data in (pose, raw_pose):
            assert data['pose_valid'].all()
            np.testing.assert_array_equal(data['pose_source_index'], np.arange(n))
            assert not data['gripper_pose_replaced'].any()
        np.testing.assert_allclose(raw_pose['T_reference_grasp_center'][:, :3, 3], fit['grasp_center_camera_m'], atol=1e-7, rtol=0)
        np.testing.assert_allclose(fit['grasp_center_camera_m'], fit['keypoints_camera_m_standard21'][:, [4, 8]].mean(1), atol=1e-7, rtol=0)
        np.testing.assert_array_equal(raw_pose['T_reference_grasp_center'], robot['T_camera_gripper'])
        np.testing.assert_array_equal(robot['grasp_state'], fit['grasp_state'])
        assert np.isin(robot['grasp_state'], [0, 1]).all()
        assert not robot['pose_held_for_gripper_switch'].any()
        assert not robot['pose_replaced_with_next_frame'].any()
        np.testing.assert_array_equal(robot['pose_source_index'], np.arange(n))
        np.testing.assert_allclose(robot['T_base_flange'] @ robot['T_flange_pinch'], robot['T_base_virtual_hand'], atol=1e-12)
        baseline = float(fit['stereo_baseline_m'])
        shifts = [np.zeros(3), np.array([baseline, 0, 0])]
        ks = [fit['camera_matrix'], fit['camera_matrix_right']]
        uv = [project(fit['keypoints_camera_m_standard21'] - shift, k) for shift, k in zip(shifts, ks)]
        raw_xyz = raw_pose['T_reference_grasp_center'][:, :3, 3]
        smooth_xyz = pose['T_reference_grasp_center'][:, :3, 3]
        raw_uv = [project(raw_xyz - shift, k) for shift, k in zip(shifts, ks)]
        smooth_uv = [project(smooth_xyz - shift, k) for shift, k in zip(shifts, ks)]
        crops = [crop_from_points(np.concatenate([p.reshape(-1, 2), c.reshape(-1, 2), d.reshape(-1, 2)]))
                 for p, c, d in zip(uv, raw_uv, smooth_uv)]
        hashes = {str(p.relative_to(BATCH)): sha(p) for p in paths + [records_path] + [raw / r['file'] for r in records]}
        source_hashes.update(hashes)
        names = dict(mp4=f'episode_{number:02d}_skeletons.mp4',
                     hand_mp4=f'episode_{number:02d}_hand_nn_v5.mp4',
                     stereo_rgb_mp4=f'episode_{number:02d}_stereo_rgb.mp4')
        writers = [encoder(out / names['mp4'], WIDTH, HEIGHT),
                   encoder(out / names['hand_mp4'], 1280, 720),
                   encoder(out / names['stereo_rgb_mp4'], 2560, 720)]
        switches = np.flatnonzero(robot['gripper_switch']).tolist()
        snapshots = {0, n // 2, n - 1, *switches}
        if number == 1:
            snapshots.update([1, 3, 12, 15])
        else:
            snapshots.add(109)
        try:
            for row, record in enumerate(records):
                with np.load(raw / record['file'], allow_pickle=False) as archive:
                    left = cv2.cvtColor(archive['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                    right = cv2.cvtColor(archive['zed_right_rgb'], cv2.COLOR_RGB2BGR)
                assert left.shape == right.shape == (720, 1280, 3)
                t = raw_pose['T_reference_grasp_center'][row]
                axes_xyz = np.vstack([t[:3, 3], t[:3, 3] + .04 * t[:3, :3].T])
                axes_uv = [project(axes_xyz - shift, k) for shift, k in zip(shifts, ks)]
                frame, hand = render(left, right, fit, pose, robot, row, number, crops, uv, raw_uv, smooth_uv, axes_uv)
                for writer, image in zip(writers, (frame, hand, np.concatenate([left, right], axis=1))):
                    writer.stdin.write(np.ascontiguousarray(image).tobytes())
                if row in snapshots:
                    assert cv2.imwrite(str(out / f'ep{number:02d}_frame_{row:03d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if row == n // 2:
                    assert cv2.imwrite(str(out / f'poster_{number:02d}.jpg'), frame)
                    if number == 1:
                        assert cv2.imwrite(str(out / 'poster.jpg'), frame)
        finally:
            for writer in writers:
                writer.stdin.close()
            codes = [writer.wait() for writer in writers]
            if any(codes):
                raise RuntimeError(f'Video encoding failed: {codes}')
        checks = dict(mp4_validation=validate(out / names['mp4'], n, WIDTH, HEIGHT),
                      hand_mp4_validation=validate(out / names['hand_mp4'], n, 1280, 720),
                      stereo_rgb_mp4_validation=validate(out / names['stereo_rgb_mp4'], n, 2560, 720))
        manifest['episodes'].append(dict(number=number, episode=episode, frames=n, duration_s=n / FPS,
            **names, **checks, poster=f'poster_{number:02d}.jpg',
            fixed_crop_left_xywh=crops[0].tolist(), fixed_crop_right_xywh=crops[1].tolist(),
            gripper_switch_frames=switches, snapshot_frames=sorted(snapshots),
            accepted_stereo_joints=int(fit['stereo_measurement_valid'].sum()),
            frame_identity_and_timestamps_verified=True, exact_uploaded_camera_pose_verified=True,
            source_hashes=hashes))
        manifest['total_frames'] += n
        print(f'nn_v5 episode {number}: all {n} frames rendered and fully decoded in 3 videos', flush=True)
    playlist = out / 'concat_mp4.txt'
    playlist.write_text(''.join(f"file '{e['mp4']}'\n" for e in manifest['episodes']))
    combined = out / 'all_skeletons.mp4'
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist),
        '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    manifest['combined_mp4_validation'] = validate(combined, manifest['total_frames'], WIDTH, HEIGHT)
    manifest['combined'] = dict(mp4=combined.name, poster='poster.jpg', frames=manifest['total_frames'])
    for relative, digest in source_hashes.items():
        assert sha(BATCH / relative) == digest, relative
    manifest['source_files_unchanged_after_render'] = True
    manifest['output_sha256'] = {p.name: sha(p) for p in sorted(out.glob('*')) if p.is_file() and p.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(status='complete', version='nn_v5', frames=manifest['total_frames'], output=str(out))), flush=True)


if __name__ == '__main__':
    main()
