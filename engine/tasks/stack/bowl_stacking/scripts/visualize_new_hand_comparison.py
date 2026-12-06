#!/usr/bin/env python3
"""Render saved EgoForce / WiLoR predictions on identical ZED-left images.

No model inference, smoothing, or prediction repair is performed here.
Both methods use identical intrinsics, frame indices and per-frame crop bounds.
Outputs are browser-compatible H.264 videos, posters and a validation manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BG = (24, 20, 15)  # All drawing arrays and colours are BGR.
WHITE = (245, 243, 237)
MUTED = (174, 164, 147)
CYAN = (226, 211, 70)
ORANGE = (89, 173, 255)
ALERT = (98, 103, 255)
PANEL_W, PANEL_H = 640, 360
VIDEO_W, VIDEO_H = 1280, 888
FPS = 15
CHAINS = [(5, 6, 7, 0), (5, 8, 9, 10, 1), (11, 12, 13, 2),
          (14, 15, 16, 3), (17, 18, 19, 4), (8, 11, 14, 17, 5)]
EDGES = [(a, b) for chain in CHAINS for a, b in zip(chain, chain[1:])]


def label(image, text, xy, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def project(points, K, present):
    """Project only geometrically valid hand outputs; report invalid poses."""
    valid = present & np.isfinite(points).all(axis=(-2, -1)) & (points[..., 2] > 0).all(axis=-1)
    uv = np.full(points.shape[:-1] + (2,), np.nan, np.float64)
    p = points[valid] @ K.T
    uv[valid] = p[..., :2] / p[..., 2:3]
    return uv, valid


def shared_crops(uvs, boxes, width, height):
    """Same crop for both models/variants, including all positive-depth outputs.

    Only crop framing is temporally stabilised. Geometry is never smoothed.
    A per-frame expansion preserves outlying predictions instead of clipping them.
    """
    n = len(boxes)
    bounds = []
    for i in range(n):
        points = np.concatenate([uv[i].reshape(-1, 2) for uv in uvs])
        points = points[np.isfinite(points).all(1)]
        box_pts = boxes[i].reshape(-1, 2)
        box_pts = box_pts[np.isfinite(box_pts).all(1)]
        points = np.concatenate([points, box_pts])
        if len(points):
            lo = np.maximum(points.min(0) - 24, [0, 0])
            hi = np.minimum(points.max(0) + 24, [width, height])
        else:
            lo, hi = np.array([0, 0]), np.array([width, height])
        bounds.append([*lo, *hi])
    bounds = np.asarray(bounds)
    centers = (bounds[:, :2] + bounds[:, 2:]) / 2
    ratio = PANEL_W / PANEL_H
    crops = []
    for i in range(n):
        center = np.median(centers[max(0, i - 2):min(n, i + 3)], axis=0)
        half = np.maximum(center - bounds[i, :2], bounds[i, 2:] - center)
        crop_w = min(float(width), max(480.0, 2 * half[0], 2 * half[1] * ratio))
        crop_h = crop_w / ratio
        x = np.clip(center[0] - crop_w / 2, 0, width - crop_w)
        y = np.clip(center[1] - crop_h / 2, 0, height - crop_h)
        crops.append((x, y, crop_w, crop_h))
    return np.asarray(crops, dtype=np.float32)


def skeleton_panel(rgb_bgr, uv, crop, color, show_box=None):
    x, y, w, h = crop
    sx, sy = PANEL_W / w, PANEL_H / h
    matrix = np.array([[sx, 0, -x * sx], [0, sy, -y * sy]], dtype=np.float32)
    panel = cv2.warpAffine(rgb_bgr, matrix, (PANEL_W, PANEL_H), flags=cv2.INTER_LINEAR)
    if show_box is not None:
        bx, by, bw, bh = show_box
        p = (round((bx - x) * sx), round((by - y) * sy))
        q = (round((bx + bw - x) * sx), round((by + bh - y) * sy))
        cv2.rectangle(panel, p, q, (160, 160, 160), 1, cv2.LINE_AA)
    for hand in uv:
        if not np.isfinite(hand).all():
            continue
        pts = (hand - [x, y]) * [sx, sy]
        pts = np.round(pts).astype(np.int32)
        for a, b in EDGES:
            cv2.line(panel, tuple(pts[a]), tuple(pts[b]), (12, 12, 12), 4, cv2.LINE_AA)
            cv2.line(panel, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for j, p in enumerate(pts[:20]):
            r = 4 if j in (0, 1, 5) else 2
            cv2.circle(panel, tuple(p), r + 1, (12, 12, 12), -1, cv2.LINE_AA)
            cv2.circle(panel, tuple(p), r, color if j in (0, 1) else WHITE, -1, cv2.LINE_AA)
    return panel


def compose(image, ego, wilor, uv_ego, uv_wilor, valid_ego, valid_wilor,
            present_ego, crop, episode_no, idx, n, relative_s, raw):
    canvas = np.full((VIDEO_H, VIDEO_W, 3), BG, np.uint8)
    name = 'raw' if raw else 'Kalman translation'
    label(canvas, 'EgoForce', (20, 34), 0.95, CYAN, 2)
    label(canvas, name, (198, 34), 0.58, MUTED)
    label(canvas, 'WiLoR-mini', (660, 34), 0.95, ORANGE, 2)
    label(canvas, 'raw', (870, 34), 0.58, MUTED)
    for col in (0, 1):
        label(canvas, f'EP {episode_no:02d}  |  Frame {idx:03d}/{n-1:03d}  |  Capture +{relative_s:.3f}s',
              (col * PANEL_W + 20, 64), 0.52, MUTED)
    full = (0, 0, image.shape[1], image.shape[0])
    for col, (uv, color) in enumerate(((uv_ego, CYAN), (uv_wilor, ORANGE))):
        x = col * PANEL_W
        canvas[80:440, x:x + PANEL_W] = skeleton_panel(image, uv, full, color, crop)
        label(canvas, 'HAND DETAIL  /  identical crop', (x + 20, 465), 0.52, MUTED)
        canvas[480:840, x:x + PANEL_W] = skeleton_panel(image, uv, crop, color)
    cv2.line(canvas, (640, 0), (640, VIDEO_H - 1), (66, 56, 44), 2)
    for col, (points, valid, color) in enumerate(((ego, valid_ego, CYAN), (wilor, valid_wilor, ORANGE))):
        visible = np.flatnonzero(valid)
        if len(visible):
            hand = points[visible[-1]]
            text = f'Wrist Z {hand[5,2]:.3f} m  |  Thumb-index gap {1000*np.linalg.norm(hand[0]-hand[1]):.0f} mm'
        else:
            text = 'INVALID POSE (Z <= 0)' if col == 0 and present_ego.any() else 'No valid pose'
            color = ALERT
        label(canvas, text, (col * PANEL_W + 20, 870), 0.54, color)
    if np.any(present_ego & ~valid_ego):
        for y in (95, 495):
            cv2.rectangle(canvas, (15, y), (625, y + 58), BG, -1)
            label(canvas, 'Invalid 3D pose: points behind camera', (29, y + 25), 0.60, ALERT, 2)
            label(canvas, 'Prediction retained in source; projection omitted', (29, y + 47), 0.48, MUTED)
    return canvas


class Encoder:
    def __init__(self, path, ffmpeg):
        self.path = path
        self.process = subprocess.Popen([
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pixel_format', 'bgr24', '-video_size', f'{VIDEO_W}x{VIDEO_H}',
            '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '4', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def add(self, frame):
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.process.stdin.close()
        error = self.process.stderr.read().decode()
        code = self.process.wait()
        if code:
            raise RuntimeError(f'{self.path}: encoder failed ({code}): {error}')


def load_predictions(ep):
    with np.load(ep / 'hand_pose_egoforce.npz') as d:
        ego = {key: d[key] for key in d.files}
    with np.load(ep / 'hand_pose_wilor.npz') as d:
        wilor = {key: d[key] for key in d.files}
    return ego, wilor


def render_episode(ep, number, out, ffmpeg):
    meta = json.loads((ep / 'metadata.json').read_text())
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    n = len(records)
    ego, wilor = load_predictions(ep)
    for data in (ego, wilor):
        np.testing.assert_array_equal(data['frame_index'], [r['index'] for r in records])
        np.testing.assert_array_equal(data['timestamp_unix_ns'], [r['zed']['host_unix_ns'] for r in records])
    K = np.array(meta['cameras']['zed']['left']['K'])
    width, height = meta['cameras']['zed']['left']['image_size']
    raw, smooth = ego['keypoints_camera_raw_m'], ego['keypoints_camera_smoothed_m']
    wi = wilor['keypoints_camera_m']
    uv_raw, valid_raw = project(raw, K, ego['output_present'])
    uv_smooth, valid_smooth = project(smooth, K, ego['output_present'])
    uv_wi, valid_wi = project(wi, K, wilor['output_present'])
    crops = shared_crops([uv_raw, uv_smooth, uv_wi], wilor['hand_bbox'], width, height)
    paths = [out / f'episode_{number:02d}_compare.mp4', out / f'episode_{number:02d}_raw_compare.mp4']
    writers = [Encoder(p, ffmpeg) for p in paths]
    t = np.array([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
    ts = (t - t[0]) / 1e9
    stills = set([0, n // 4, n // 2, 3 * n // 4, n - 1])
    # A representative gesture frame is used for the poster. Known anomalies
    # remain in the complete videos and are explicitly saved in the manifest.
    poster_frame = n // 3
    poster = None
    try:
        for i, record in enumerate(records):
            with np.load(ep / record['file']) as data:
                image = cv2.cvtColor(data['zed_left_rgb'], cv2.COLOR_RGB2BGR)
            for mode, (points, uv, valid) in enumerate(((smooth, uv_smooth, valid_smooth), (raw, uv_raw, valid_raw))):
                frame = compose(image, points[i], wi[i], uv[i], uv_wi[i], valid[i], valid_wi[i],
                                ego['output_present'][i], crops[i], number, i, n, ts[i], bool(mode))
                writers[mode].add(frame)
                if mode == 0 and i == poster_frame:
                    poster = frame.copy()
                    cv2.imwrite(str(out / f'poster_{number:02d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if i in stills:
                    tag = 'raw' if mode else 'smoothed'
                    cv2.imwrite(str(out / f'ep{number:02d}_{tag}_{i:03d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if i % 40 == 0:
                print(f'EP {number:02d}: {i+1}/{n}', flush=True)
    finally:
        for writer in writers:
            writer.close()
    np.savez_compressed(out / f'episode_{number:02d}_geometry.npz',
                        frame_index=ego['frame_index'], image_timestamp_ns=t,
                        crop_xywh_px=crops, K=K, egoforce_raw_valid=valid_raw,
                        egoforce_smoothed_valid=valid_smooth, wilor_valid=valid_wi)
    return {
        'episode': ep.name, 'number': number, 'frames': n,
        'capture_duration_s': float(ts[-1]), 'playback_duration_s': n / FPS,
        'egoforce_raw_invalid_frame_indices': np.flatnonzero((ego['output_present'] & ~valid_raw).any(1)).tolist(),
        'videos': [p.name for p in paths],
        'prediction_sha256': {name: hashlib.sha256((ep / name).read_bytes()).hexdigest()
                              for name in ('hand_pose_egoforce.npz', 'hand_pose_wilor.npz')}
    }, poster


def validate_video(path, expected_frames, ffmpeg):
    ffprobe = str(Path(ffmpeg).with_name('ffprobe'))
    if not Path(ffprobe).exists():
        ffprobe = shutil.which('ffprobe')
    result = subprocess.run([ffprobe, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                             '-show_entries', 'stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames',
                             '-of', 'json', str(path)], check=True, text=True, capture_output=True)
    info = json.loads(result.stdout)['streams'][0]
    assert int(info['nb_read_frames']) == expected_frames, (path, info)
    assert (info['width'], info['height'], info['codec_name'], info['pix_fmt']) == (VIDEO_W, VIDEO_H, 'h264', 'yuv420p')
    subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True, capture_output=True)
    return info


def make_contact_sheet(posters, out):
    # Each row shows the exact same common crop in both methods.
    strips = []
    for i, poster in enumerate(posters):
        strip = np.full((418, VIDEO_W, 3), BG, np.uint8)
        label(strip, f'EP {i+1:02d} | EgoForce (Kalman)', (20, 37), 0.76, CYAN, 2)
        label(strip, 'WiLoR-mini (raw)', (660, 37), 0.76, ORANGE, 2)
        strip[58:418] = poster[480:840]
        strips.append(strip)
    cv2.imwrite(str(out / 'contact_sheet.jpg'), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or str(ROOT / 'preours/.env/bin/ffmpeg'))
    args = parser.parse_args()
    out = args.output or args.data_root / 'hand_pose_comparison'
    out.mkdir(parents=True, exist_ok=True)
    episodes = sorted(p for p in args.data_root.glob('episode_*') if p.is_dir())
    summaries, posters = [], []
    for i, ep in enumerate(episodes, 1):
        summary, poster = render_episode(ep, i, out, args.ffmpeg)
        summaries.append(summary)
        posters.append(poster)
    playlist = out / 'concat.txt'
    playlist.write_text(''.join(f"file 'episode_{i:02d}_compare.mp4'\n" for i in range(1, len(episodes)+1)))
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(out / 'comparison_all.mp4')], check=True)
    validations = {}
    for summary in summaries:
        for name in summary['videos']:
            validations[name] = validate_video(out / name, summary['frames'], args.ffmpeg)
    validations['comparison_all.mp4'] = validate_video(out / 'comparison_all.mp4', sum(s['frames'] for s in summaries), args.ffmpeg)
    make_contact_sheet(posters, out)
    manifest = {
        'input_camera': 'ZED left, rectified RGB', 'render_resolution': [VIDEO_W, VIDEO_H],
        'playback_fps': FPS, 'time_labels': 'relative ZED image_timestamp_ns (capture time)',
        'layout': 'EgoForce left / WiLoR-mini right; top full view, bottom identical crop',
        'egoforce_default': 'keypoints_camera_smoothed_m (built-in Kalman translation only)',
        'egoforce_raw_alternative': 'keypoints_camera_raw_m',
        'wilor': 'keypoints_camera_m (raw WiLoR-mini)',
        'geometry': '3D predictions projected with metadata cameras.zed.left.K; no extra model inference or filtering',
        'negative_depth_handling': 'invalid pose marked visibly; behind-camera skeleton not projected',
        'comparison_limit': 'visualisation of model predictions, not ground truth or an accuracy ranking',
        'episodes': summaries, 'video_validation': validations
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (out / 'README.md').write_text(
        '# EgoForce 与 WiLoR 手部对比\n\n'
        '打开 `index.html` 可播放三段、切换 EgoForce 原始/平移平滑版本、慢放或逐帧查看。\n\n'
        '左：EgoForce，青色；右：WiLoR-mini，橙色。上方是完整 ZED 左目，下方是双方共用的手部裁剪。'
        '骨架由保存的三维点和 ZED 内参投影，没有重跑模型或额外平滑关键点。\n\n'
        '默认 EgoForce 使用内置 Kalman 平移平滑，WiLoR 使用原始结果；原始对比视频提供无平滑对照。'
        '两边为同一原始帧，15 FPS 播放；时间标签是 ZED 图像采集相对时间。因采集中有间隙，'
        '视频时长可能略短于实际采集时长。\n\n'
        '第 1 段原始 EgoForce 在帧 51 出现负深度，原始对比中明确标记异常并跳过相机后方投影，'
        '平滑视频保留其偏移。展示不能替代三维真值精度验证。\n\n'
        '汇总视频：`comparison_all.mp4`；特写概览：`contact_sheet.jpg`；'
        '具体帧数、数据哈希、裁剪和视频解码检查见 `manifest.json`。\n', encoding='utf-8')
    print(f'Finished: {out}; {sum(s["frames"] for s in summaries)} frames; all videos decoded successfully', flush=True)


if __name__ == '__main__':
    main()
