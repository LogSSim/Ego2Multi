#!/usr/bin/env python3
"""Render saved EgoForce, WiLoR-mini and full official WiLoR predictions.

No model inference or prediction filtering is performed. Each three-column
comparison uses one ZED-left frame and one shared crop. H.264 videos, close-up
contact sheets, an HTML player and a provenance/validation manifest are saved
separately from the earlier two-model comparison.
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
FPS = 15
COL_W = 512
VIDEO_W, VIDEO_H = 1536, 976
CONTEXT_Y, CONTEXT_H = 76, 288
DETAIL_Y, DETAIL_H = 412, 512
BG = (23, 17, 12)
TEXT = (246, 241, 233)
MUTED = (176, 157, 139)
ACCENTS = [(187, 218, 90), (94, 170, 248), (253, 173, 166)]
# The same finger colours are used in all model columns (BGR).
FINGER_COLORS = [(91, 157, 255), (99, 225, 143), (231, 212, 79),
                 (255, 166, 101), (237, 126, 217)]
CHAINS = [(5, 6, 7, 0), (5, 8, 9, 10, 1), (5, 11, 12, 13, 2),
          (5, 14, 15, 16, 3), (5, 17, 18, 19, 4)]
FILES = ['hand_pose_egoforce.npz', 'hand_pose_wilor.npz', 'hand_pose_wilor_official.npz']
METHODS = ['EgoForce', 'WiLoR-mini', 'WiLoR official full']
SUBTITLES = ['Kalman translation only', 'raw output', 'FP32 / all transformer blocks']


def text(image, value, xy, scale=.5, color=TEXT, thickness=1):
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def project(points, K, present):
    valid = (present & np.isfinite(points).all(axis=(-2, -1))
             & (points[..., 2] > 0).all(axis=-1))
    uv = np.full(points.shape[:-1] + (2,), np.nan, np.float64)
    camera = points[valid] @ K.T
    uv[valid] = camera[..., :2] / camera[..., 2:3]
    return uv, valid


def common_crops(uvs, boxes, present, width, height):
    """Frame tight views from detector boxes, identically for all methods.

    Only framing centres use a 3-frame median; all displayed keypoints stay
    unchanged. Full views retain the context for predictions outside the crop.
    """
    n = len(uvs[0])
    bounds = []
    for i in range(n):
        items = []
        for detector, mask in zip(boxes, present):
            for box in detector[i][mask[i]]:
                if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                    items.extend([box[:2], box[2:]])
        if not items:
            points = np.concatenate([uv[i].reshape(-1, 2) for uv in uvs])
            points = points[np.isfinite(points).all(1)]
            points = points[(points[:, 0] >= 0) & (points[:, 0] < width)
                            & (points[:, 1] >= 0) & (points[:, 1] < height)]
            items = points.tolist()
        if items:
            items = np.asarray(items)
            lo, hi = items.min(0), items.max(0)
        else:
            lo, hi = np.array([width / 2 - 160, height / 2 - 160]), np.array([width / 2 + 160, height / 2 + 160])
        bounds.append([*lo, *hi])
    bounds = np.asarray(bounds)
    centres = (bounds[:, :2] + bounds[:, 2:]) / 2
    crops = []
    for i in range(n):
        centre = np.median(centres[max(0, i - 1):min(n, i + 2)], axis=0)
        half = np.maximum(centre - bounds[i, :2], bounds[i, 2:] - centre)
        side = min(float(min(width, height)), max(300., 2 * half.max() + 72.))
        xy = np.clip(centre - side / 2, [0, 0], [width - side, height - side])
        crops.append([*xy, side, side])
    return np.asarray(crops, dtype=np.float32)


def panel(image, uv, crop, output_size, show_crop=None):
    x, y, w, h = crop
    ow, oh = output_size
    sx, sy = ow / w, oh / h
    affine = np.array([[sx, 0, -x * sx], [0, sy, -y * sy]], np.float32)
    result = cv2.warpAffine(image, affine, (ow, oh), flags=cv2.INTER_LINEAR)
    if show_crop is not None:
        bx, by, bw, bh = show_crop
        cv2.rectangle(result, (round((bx - x) * sx), round((by - y) * sy)),
                      (round((bx + bw - x) * sx), round((by + bh - y) * sy)),
                      (206, 206, 206), 1, cv2.LINE_AA)
    detail = oh == DETAIL_H
    for hand in uv:
        if not np.isfinite(hand).all():
            continue
        points = (hand - [x, y]) * [sx, sy]
        # Prevent numeric overflow in drawing while retaining out-of-frame flags.
        points = np.clip(np.round(points), -100000, 100000).astype(np.int32)
        for chain, color in zip(CHAINS, FINGER_COLORS):
            for a, b in zip(chain, chain[1:]):
                cv2.line(result, tuple(points[a]), tuple(points[b]), (15, 15, 15), 4 if detail else 3, cv2.LINE_AA)
                cv2.line(result, tuple(points[a]), tuple(points[b]), color, 2 if detail else 1, cv2.LINE_AA)
            for j in chain[1:]:
                tip = j < 5
                radius = (5 if tip else 3) if detail else (3 if tip else 2)
                cv2.circle(result, tuple(points[j]), radius + 1, (15, 15, 15), -1, cv2.LINE_AA)
                cv2.circle(result, tuple(points[j]), radius, color if tip else TEXT, -1, cv2.LINE_AA)
        for a, b in [(8, 11), (11, 14), (14, 17)]:
            cv2.line(result, tuple(points[a]), tuple(points[b]), (218, 218, 218), 1, cv2.LINE_AA)
        cv2.circle(result, tuple(points[5]), 4 if detail else 2, TEXT, -1, cv2.LINE_AA)
    return result


def compose(image, points, uvs, valid, present, crop, episode, frame_index, count, relative_s):
    result = np.full((VIDEO_H, VIDEO_W, 3), BG, np.uint8)
    full = [0, 0, image.shape[1], image.shape[0]]
    for col in range(3):
        x = col * COL_W
        text(result, METHODS[col], (x + 17, 31), .8, ACCENTS[col], 2)
        text(result, SUBTITLES[col], (x + 17, 57), .49, MUTED)
        result[CONTEXT_Y:CONTEXT_Y + CONTEXT_H, x:x + COL_W] = panel(image, uvs[col], full, (COL_W, CONTEXT_H), crop)
        text(result, 'FINGER DETAIL  /  shared crop', (x + 17, 394), .54, MUTED)
        result[DETAIL_Y:DETAIL_Y + DETAIL_H, x:x + COL_W] = panel(image, uvs[col], crop, (COL_W, DETAIL_H))
        valid_hands = np.flatnonzero(valid[col])
        if len(valid_hands):
            p = points[col][valid_hands[-1]]
            value = f'Wrist Z {p[5, 2]:.3f} m  |  Pinch {1000 * np.linalg.norm(p[0] - p[1]):.0f} mm'
            color = ACCENTS[col]
        else:
            value = 'INVALID POSE (Z <= 0 / nonfinite)' if present[col].any() else 'No hand detected'
            color = (92, 125, 255)
        text(result, value, (x + 17, 948), .51, color)
        text(result, f'EP {episode:02d} | Frame {frame_index:03d}/{count - 1:03d} | Capture +{relative_s:.3f}s',
             (x + 17, 969), .44, MUTED)
        xy = uvs[col][valid[col], :20].reshape(-1, 2)
        offcrop = ((xy[:, 0] < crop[0]) | (xy[:, 0] >= crop[0] + crop[2])
                   | (xy[:, 1] < crop[1]) | (xy[:, 1] >= crop[1] + crop[3]))
        if offcrop.any():
            cv2.rectangle(result, (x + 5, DETAIL_Y + 5), (x + COL_W - 5, DETAIL_Y + 33), BG, -1)
            text(result, f'{offcrop.sum()} predicted joints outside detail - see full view',
                 (x + 12, DETAIL_Y + 24), .45, (106, 177, 252))
        if col:
            cv2.line(result, (x, 0), (x, VIDEO_H - 1), (70, 52, 39), 2)
    return result


class Encoder:
    def __init__(self, path, ffmpeg):
        self.path = path
        self.process = subprocess.Popen([
            ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pixel_format', 'bgr24', '-video_size', f'{VIDEO_W}x{VIDEO_H}',
            '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '4', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def add(self, frame):
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.process.stdin.close()
        error = self.process.stderr.read().decode()
        code = self.process.wait()
        if code:
            raise RuntimeError(f'{self.path}: ffmpeg exited {code}: {error}')


def validate_video(path, expected_frames, ffmpeg):
    probe = str(Path(ffmpeg).with_name('ffprobe'))
    if not Path(probe).is_file():
        probe = shutil.which('ffprobe')
    result = subprocess.run([probe, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                             '-show_entries', 'stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames',
                             '-of', 'json', str(path)], check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)['streams'][0]
    assert int(info['nb_read_frames']) == expected_frames, (path, info)
    assert (info['width'], info['height'], info['codec_name'], info['pix_fmt']) == (VIDEO_W, VIDEO_H, 'h264', 'yuv420p')
    subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True, capture_output=True)
    return info


def render_episode(ep, number, output, ffmpeg):
    metadata = json.loads((ep / 'metadata.json').read_text())
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    n = len(records)
    K = np.asarray(metadata['cameras']['zed']['left']['K'])
    width, height = metadata['cameras']['zed']['left']['image_size']
    capture_t = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    host_t = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
    data = []
    timestamp_source = {}
    for filename in FILES:
        with np.load(ep / filename) as z:
            values = {k: z[k] for k in z.files}
        np.testing.assert_array_equal(values['frame_index'], [r['index'] for r in records])
        t = values['timestamp_unix_ns']
        timestamp_source[filename] = 'image capture' if np.array_equal(t, capture_t) else 'host receive'
        assert np.array_equal(t, capture_t) or np.array_equal(t, host_t), f'{filename}: timestamps do not match frames'
        assert values['output_present'].shape == (n, 2)
        if 'camera_matrix' in values:
            np.testing.assert_allclose(values['camera_matrix'], K, rtol=0, atol=1e-4)
        data.append(values)
    points = [data[0]['keypoints_camera_smoothed_m'], data[1]['keypoints_camera_m'], data[2]['keypoints_camera_m']]
    for p in points:
        assert p.shape == (n, 2, 21, 3)
    projected = [project(p, K, d['output_present']) for p, d in zip(points, data)]
    uvs, valid = [item[0] for item in projected], [item[1] for item in projected]
    crops = common_crops(uvs, [d['hand_bbox'] for d in data[1:]], [d['output_present'] for d in data[1:]], width, height)
    video_path = output / f'episode_{number:02d}_compare.mp4'
    encoder = Encoder(video_path, ffmpeg)
    still_frames = sorted(set([0, n // 3, n // 2, 2 * n // 3, n - 1]))
    poster = None
    contact_frames = []
    try:
        for i, record in enumerate(records):
            with np.load(ep / record['file']) as z:
                image = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
            assert image.shape == (height, width, 3)
            frame = compose(image, [p[i] for p in points], [uv[i] for uv in uvs],
                            [mask[i] for mask in valid], [d['output_present'][i] for d in data],
                            crops[i], number, i, n, (capture_t[i] - capture_t[0]) / 1e9)
            encoder.add(frame)
            if i in still_frames:
                cv2.imwrite(str(output / f'ep{number:02d}_frame_{i:03d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if i == n // 3:
                poster = frame.copy()
                cv2.imwrite(str(output / f'poster_{number:02d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if i in (n // 3, 2 * n // 3):
                contact_frames.append((i, frame.copy()))
            if i % 40 == 0:
                print(f'EP {number:02d}: {i + 1}/{n}', flush=True)
    finally:
        encoder.close()
    np.savez_compressed(output / f'episode_{number:02d}_geometry.npz',
                        frame_index=data[0]['frame_index'], image_timestamp_ns=capture_t,
                        crop_xywh_px=crops, K=K, egoforce_valid=valid[0],
                        wilor_mini_valid=valid[1], wilor_official_valid=valid[2])
    summary = {
        'episode': ep.name, 'number': number, 'frames': n, 'video': video_path.name,
        'poster': f'poster_{number:02d}.jpg', 'capture_duration_s': float((capture_t[-1] - capture_t[0]) / 1e9),
        'playback_duration_s': n / FPS, 'timestamp_source': timestamp_source,
        'present_frames_left_right': {method: d['output_present'].sum(0).tolist() for method, d in zip(METHODS, data)},
        'invalid_pose_frames': {method: np.flatnonzero((d['output_present'] & ~mask).any(1)).tolist()
                                for method, d, mask in zip(METHODS, data, valid)},
        'prediction_sha256': {filename: hashlib.sha256((ep / filename).read_bytes()).hexdigest() for filename in FILES},
        'video_validation': validate_video(video_path, n, ffmpeg),
    }
    return summary, poster, contact_frames


def contact_strip(number, frame_index, frame):
    strip = np.full((574, VIDEO_W, 3), BG, np.uint8)
    for col, name in enumerate(METHODS):
        text(strip, f'EP {number:02d} | Frame {frame_index:03d} | {name}',
             (col * COL_W + 16, 27), .54, ACCENTS[col], 1)
        text(strip, SUBTITLES[col], (col * COL_W + 16, 49), .43, MUTED)
    strip[62:574] = frame[DETAIL_Y:DETAIL_Y + DETAIL_H]
    return strip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or str(ROOT / 'preours/.env/bin/ffmpeg'))
    args = parser.parse_args()
    output = args.output or args.data_root / 'hand_pose_full_comparison'
    episodes = sorted(p for p in args.data_root.glob('episode_*') if p.is_dir())
    missing = [str(ep / filename) for ep in episodes for filename in FILES if not (ep / filename).is_file()]
    if missing:
        raise SystemExit('Missing saved predictions; run model extraction first:\n' + '\n'.join(missing))
    if not episodes:
        raise SystemExit('No episode directories')
    output.mkdir(parents=True, exist_ok=True)
    summaries, overview, sequence = [], [], []
    for i, ep in enumerate(episodes, 1):
        summary, poster, selected = render_episode(ep, i, output, args.ffmpeg)
        summaries.append(summary)
        overview.append(contact_strip(i, summary['frames'] // 3, poster))
        sequence.extend(contact_strip(i, index, frame) for index, frame in selected)
    for name, rows in [('contact_sheet.jpg', overview), ('contact_sheet_sequence.jpg', sequence)]:
        cv2.imwrite(str(output / name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])
    playlist = output / 'concat.txt'
    playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    all_video = output / 'comparison_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(all_video)], check=True)
    manifest = {
        'camera': 'ZED rectified left RGB', 'render_resolution': [VIDEO_W, VIDEO_H], 'playback_fps': FPS,
        'time_labels': 'relative ZED image_timestamp_ns capture timestamps',
        'methods_left_to_right': METHODS, 'egoforce': 'saved built-in Kalman translation only',
        'wilor_mini': 'saved raw output', 'wilor_official': 'official full model, all transformer blocks, FP32 without FP16',
        'checkpoint_relationship': 'WiLoR-mini and official WiLoR use the same pretrained checkpoint; runtime implementation differs',
        'crop': 'same per-frame square for all methods, based on shared detector bounding boxes; crop centres use 3-frame median only',
        'geometry': 'saved 3D keypoints projected with actual ZED K; no new inference, no smoothing or repair of predictions',
        'projection_limit': 'nonfinite or behind-camera output omitted and marked; off-crop joints counted on close-up panel',
        'comparison_limit': 'predicted projections for visual inspection; no independent ground-truth accuracy ranking',
        'episodes': summaries,
        'combined_video_validation': validate_video(all_video, sum(s['frames'] for s in summaries), args.ffmpeg),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (output / 'README.md').write_text(
        '# EgoForce / WiLoR-mini / WiLoR 官方完整模型\n\n'
        '打开 `index.html` 播放全部或单段三列对比，可慢放、逐帧和下载。完整视频为 `comparison_all.mp4`。\n\n'
        '三列依次为 EgoForce 内置 Kalman 平移平滑、WiLoR-mini 原始输出、官方 WiLoR 完整层数 FP32 输出（无 FP16）。'
        '两种 WiLoR 使用同一 checkpoint，本次比较运行实现。\n\n'
        '上方保留 ZED 左目全景，下方三列共享同一手部裁剪，五指颜色在模型间相同。'
        '裁剪中心采用 3 帧中位数以稳定观察；关键点未再平滑或修补。出界预测在特写上计数提示，全景保留上下文。\n\n'
        '帧索引从 0 开始，视频按 15 FPS 播放，画面时间采用 ZED 采集时间戳。'
        '模型预测投影仅供检查，没有独立真值；不据此声称精度排名。原始采集未修改。\n\n'
        '特写预览：`contact_sheet.jpg`；每段两时刻预览：`contact_sheet_sequence.jpg`。'
        '输入哈希、逐帧裁剪、有效性及视频完整解码检查见 `manifest.json` 和 `episode_*_geometry.npz`。\n', encoding='utf-8')
    print(f'Finished {len(summaries)} episodes / {sum(s["frames"] for s in summaries)} frames: {output}', flush=True)


if __name__ == '__main__':
    main()
