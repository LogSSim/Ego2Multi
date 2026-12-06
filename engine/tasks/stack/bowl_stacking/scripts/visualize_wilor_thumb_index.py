#!/usr/bin/env python3
"""Reproduce the 1280x720 official WiLoR thumb/index overlay gallery.

Reads saved official predictions and original ZED-left frames; no inference,
smoothing, repair or depth fitting is applied. Slot 1 is the right hand.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BG, TEXT, MUTED = (24, 17, 13), (245, 241, 236), (184, 165, 148)
THUMB, INDEX, MID = (0, 169, 255), (255, 134, 44), (232, 232, 232)
THUMB_CHAIN, INDEX_CHAIN = (5, 6, 7, 0), (5, 8, 9, 10, 1)

def put(image, value, xy, scale=.6, color=TEXT, thickness=1):
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def load_predictions(ep, hand):
    with np.load(ep / 'hand_pose_wilor_official.npz', allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    xyz = data['keypoints_camera_m'][:, hand]
    uv = data['keypoints_projection_px'][:, hand]
    present = data['output_present'][:, hand]
    valid = present & np.isfinite(xyz[:, [0, 1]]).all(axis=(1, 2))
    distance = np.full(len(xyz), np.nan, np.float32)
    midpoint = np.full((len(xyz), 3), np.nan, np.float32)
    midpoint_uv = np.full((len(xyz), 2), np.nan, np.float32)
    distance[valid] = np.linalg.norm(xyz[valid, 0] - xyz[valid, 1], axis=1)
    midpoint[valid] = (xyz[valid, 0] + xyz[valid, 1]) / 2
    # The displayed white dot is the 2D midpoint between the two tip markers.
    midpoint_uv[valid] = (uv[valid, 0] + uv[valid, 1]) / 2
    return data, xyz, uv, present, distance, midpoint, midpoint_uv

def trail(image, history, color):
    finite = [p for p in history if np.isfinite(p).all()]
    for i, (a, b) in enumerate(zip(finite, finite[1:]), 1):
        alpha = i / len(finite)
        col = tuple(int((1 - .35 * alpha) * 30 + (.35 * alpha) * c) for c in color)
        cv2.line(image, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), col,
                 max(1, round(1 + 3 * alpha)), cv2.LINE_AA)

def draw_chain(image, uv, chain, color):
    points = uv[list(chain)]
    if not np.isfinite(points).all():
        return
    pts = np.round(points).astype(int)
    for a, b in zip(pts, pts[1:]):
        cv2.line(image, tuple(a), tuple(b), (20, 20, 20), 5, cv2.LINE_AA)
        cv2.line(image, tuple(a), tuple(b), color, 2, cv2.LINE_AA)
    for j, p in zip(chain, pts):
        radius = 7 if j in (0, 1) else 5
        cv2.circle(image, tuple(p), radius + 2, (18, 18, 18), -1, cv2.LINE_AA)
        cv2.circle(image, tuple(p), radius, color if j in (0, 1) else TEXT, -1, cv2.LINE_AA)

def render_frame(rgb, uv, xyz, present, distance, midpoint, midpoint_uv, frame_no, count, ep_no, histories):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = image.shape[:2]
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 76), BG, -1)
    image = cv2.addWeighted(overlay, .90, image, .10, 0)
    for history, color in zip(histories, (THUMB, INDEX, MID)):
        trail(image, history, color)
    if present and np.isfinite(xyz).all() and (xyz[:, 2] > 0).all():
        draw_chain(image, uv, THUMB_CHAIN, THUMB)
        draw_chain(image, uv, INDEX_CHAIN, INDEX)
        if np.isfinite(midpoint_uv).all():
            p = tuple(np.round(midpoint_uv).astype(int))
            cv2.circle(image, p, 8, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(image, p, 5, MID, -1, cv2.LINE_AA)
            put(image, 'mid', (p[0] + 10, p[1] - 8), .45, MID)
        for j, name, color, off in ((0, 'T', THUMB, (-16, -12)), (1, 'I', INDEX, (8, -12))):
            p = np.round(uv[j]).astype(int)
            put(image, name, (int(p[0] + off[0]), int(p[1] + off[1])), .55, color, 2)
    put(image, f'WiLoR ViT-H/16  |  THUMB + INDEX  |  EP {ep_no:02d}  |  frame {frame_no:03d}/{count - 1:03d}',
        (16, 29), .67, TEXT, 2)
    if np.isfinite(distance) and np.isfinite(midpoint).all():
        put(image, f'thumb-index distance  {distance * 1000:.1f} mm   |   midpoint Z  {midpoint[2]:.3f} m',
            (16, 58), .57, MUTED)
    else:
        put(image, 'invalid pose' if present else 'right hand not detected', (16, 58), .57, (95, 137, 255))
    cv2.line(image, (w - 270, 28), (w - 238, 28), THUMB, 4, cv2.LINE_AA)
    put(image, 'thumb', (w - 228, 33), .48, THUMB)
    cv2.line(image, (w - 145, 28), (w - 113, 28), INDEX, 4, cv2.LINE_AA)
    put(image, 'index', (w - 103, 33), .48, INDEX)
    return image

def validate_video(path, expected, ffmpeg):
    probe = shutil.which('ffprobe') or str(Path(ffmpeg).with_name('ffprobe'))
    result = subprocess.run([probe, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,pix_fmt,width,height,nb_read_frames', '-of', 'json', str(path)],
        check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)['streams'][0]
    assert int(info['nb_read_frames']) == expected, (path, info)
    subprocess.run([ffmpeg, '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True, capture_output=True)
    return info

def render_episode(ep, ep_no, output, ffmpeg, hand, trail_len):
    data, xyz, uv, present, distance, midpoint, midpoint_uv = load_predictions(ep, hand)
    records = [json.loads(x) for x in (ep / 'frames.jsonl').read_text().splitlines() if x.strip()]
    n = len(xyz)
    assert len(records) == n
    meta = json.loads((ep / 'metadata.json').read_text())
    fps = float(meta['settings']['fps'])
    w, h = meta['cameras']['zed']['left']['image_size']
    video = output / f'episode_{ep_no:02d}_thumb_index.mp4'
    proc = subprocess.Popen([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
        '-pixel_format', 'bgr24', '-video_size', f'{w}x{h}', '-framerate', str(fps), '-i', 'pipe:0', '-an',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(video)], stdin=subprocess.PIPE)
    histories = [[], [], []]
    poster = None
    try:
        for i, rec in enumerate(records):
            with np.load(ep / rec['file']) as z:
                rgb = z['zed_left_rgb']
            for history, point in zip(histories, (uv[i, 0], uv[i, 1], midpoint_uv[i])):
                history.append(point.copy())
                del history[:-trail_len]
            frame = render_frame(rgb, uv[i], xyz[i], bool(present[i]), float(distance[i]), midpoint[i],
                                 midpoint_uv[i], int(data['frame_index'][i]), n, ep_no, histories)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if i in {0, n // 3, n // 2, 2 * n // 3, n - 1}:
                cv2.imwrite(str(output / f'ep{ep_no:02d}_frame_{i:03d}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if i == n // 2:
                poster = frame.copy()
            if i % 40 == 0:
                print(f'EP {ep_no:02d}: {i + 1}/{n}', flush=True)
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg failed')
    np.savez_compressed(output / f'episode_{ep_no:02d}_thumb_index_trajectory.npz',
        frame_index=data['frame_index'], thumb_tip_camera_m=xyz[:, 0], index_tip_camera_m=xyz[:, 1],
        midpoint_camera_m=midpoint, thumb_tip_px=uv[:, 0], index_tip_px=uv[:, 1], midpoint_px=midpoint_uv,
        distance_m=distance, output_present=present, camera_matrix=data['camera_matrix'])
    return {'episode': ep.name, 'episode_number': ep_no, 'frames': n, 'video': video.name, 'fps': fps,
            'distance_valid_frames': int(np.isfinite(distance).sum()),
            'distance_min_m': float(np.nanmin(distance)), 'distance_max_m': float(np.nanmax(distance)),
            'video_validation': validate_video(video, n, ffmpeg)}, poster

def write_index(output, summaries):
    cards = [f'<article><h2>Episode {s["episode_number"]:02d}</h2><video controls preload="metadata" src="{s["video"]}"></video><p>{s["frames"]} frames · valid distance {s["distance_valid_frames"]}</p></article>' for s in summaries]
    (output / 'index.html').write_text("""<!doctype html><meta charset='utf-8'><title>WiLoR thumb/index</title>
<style>body{background:#17110d;color:#eee;font:16px system-ui;margin:28px}h1{font-weight:600}article{margin:26px 0}video{width:min(1280px,96vw);background:#000}a{color:#8fd3ff}</style>
<h1>WiLoR ViT-H/16 · thumb + index only</h1>
<p>Original ZED-left RGB with official 2D projections. Orange = thumb, blue = index; trails show recent frames.</p>
<p><a href='comparison_all.mp4'>Play all episodes</a> · <a href='contact_sheet.jpg'>Contact sheet</a></p>
""" + '\n'.join(cards) + '\n', encoding='utf-8')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--hand', type=int, default=1, choices=(0, 1))
    ap.add_argument('--trail', type=int, default=18)
    ap.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or str(ROOT / 'preours/.env/bin/ffmpeg'))
    args = ap.parse_args()
    output = args.output or args.data_root / 'hand_pose_thumb_index_comparison'
    output.mkdir(parents=True, exist_ok=True)
    episodes = sorted(p for p in args.data_root.glob('episode_*') if (p / 'hand_pose_wilor_official.npz').is_file())
    if not episodes:
        raise SystemExit('No official WiLoR NPZ files found')
    summaries, posters = [], []
    for i, ep in enumerate(episodes, 1):
        s, poster = render_episode(ep, i, output, args.ffmpeg, args.hand, max(1, args.trail))
        summaries.append(s); posters.append(poster)
    cv2.imwrite(str(output / 'contact_sheet.jpg'), np.vstack([cv2.resize(p, (640, 360), interpolation=cv2.INTER_AREA) for p in posters]), [cv2.IMWRITE_JPEG_QUALITY, 96])
    concat = output / 'concat.txt'
    concat.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    video = output / 'comparison_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(concat), '-c', 'copy', '-movflags', '+faststart', str(video)], check=True)
    manifest = {'method': 'WiLoR official ViT-H/16 full precision; saved predictions, no new inference',
        'hand_slot': args.hand, 'finger_chains_mps': {'thumb': list(THUMB_CHAIN), 'index': list(INDEX_CHAIN)},
        'trail_frames': args.trail, 'episodes': summaries, 'combined_video': video.name,
        'combined_video_validation': validate_video(video, sum(s['frames'] for s in summaries), args.ffmpeg)}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    write_index(output, summaries)
    (output / 'README.md').write_text('# WiLoR ViT-H/16：拇指和食指轨迹\n\n原始 ZED 左目 RGB 叠加官方 WiLoR 完整模型投影。橙色拇指，蓝色食指，细线为最近18帧尖端轨迹；顶部显示两指3D距离和中点Z深度。腕点仅作两条指链的锚点。\n\ncomparison_all.mp4 为全部视频；episode_*_thumb_index.mp4 为单段；index.html 为播放器，contact_sheet.jpg 为预览。完整指尖姿态在各 episode/thumb_index_trajectory.npz 中。\n', encoding='utf-8')
    print(f'Finished {len(summaries)} episodes / {sum(s["frames"] for s in summaries)} frames: {output}', flush=True)

if __name__ == '__main__':
    main()
