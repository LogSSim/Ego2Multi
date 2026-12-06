#!/usr/bin/env python3
"""Visualize selected V6 anomalies from saved RGB/depth and saved trajectories.

No inference, resampling, filtering or trajectory writes are performed.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import yaml

from visualize_continuous_gripper import geometry, project, text
from visualize_wilor_four_anchor_v2 import warp, pixel, marker, chart, depth_image
from visualize_wilor_four_anchor_v3 import crop_with_padding
from visualize_wilor_four_anchor_v6 import load_episode, metrics_for, render_panels, METHODS
from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1600, 1620, 15
BG, WHITE, MUTED = (26, 22, 18), (243, 244, 242), (180, 174, 159)
BAD, OK, WARN = (85, 85, 248), (111, 229, 121), (60, 185, 250)
ANCHORS = ((5, 'Wrist'), (6, 'Thumb MCP'), (8, 'Index MCP'), (11, 'Middle MCP'))
CURVES = [('v5_raw', 'V5 raw', (65, 170, 251)),
          ('v6_raw', 'V6 raw', (204, 223, 61)),
          ('v5_smoothed', 'V5 smooth', (226, 139, 212)),
          ('v6_smoothed', 'V6 smooth', (111, 229, 121))]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def intervals(cases, n):
    windows = []
    for case in cases:
        focus = case['focus_rows']
        windows.append((max(0, min(focus) - 12), min(n - 1, max(focus) + 12)))
    merged = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def shared_crop(d, cfg, rows):
    points = [project(d['fused_reference_joints_camera_m'][rows].reshape(-1, 3), d['camera_matrix'])]
    for key, _, _ in METHODS:
        for row in rows:
            xyz, R = d[f'{key}_xyz_m'][row], d[f'{key}_rotation_matrix'][row]
            if not (np.isfinite(xyz).all() and np.isfinite(R).all()):
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, xyz
            uv = project(geometry(T, cfg['visualkpts_gripper_width_max'], cfg), d['camera_matrix'])
            if np.isfinite(uv).all() and np.abs(uv).max() < 5000:
                points.append(uv)
    return crop_with_padding(np.concatenate(points), 40, 460)


def selected_snapshots(cases, n, extra=None):
    rows = set()
    for case in cases:
        focus = case['focus_rows']
        rows.update((min(focus) - 1, min(focus), max(focus), max(focus) + 1, case['row']))
        for run in case.get('fallback_runs', []):
            rows.update((run['start_row'] - 1, run['start_row'], run['end_row'], run['end_row'] + 1))
    if extra:
        rows.update((extra['row'] - 1, extra['row'], extra['row'] + 1))
    return {r for r in rows if 0 <= r < n}


def frame_roles(d, row, cases, extra):
    roles = []
    if d['pose_held_for_gripper_switch'][row]:
        roles.append('HOLD: pose copied from previous frame')
    elif row > 0 and d['pose_held_for_gripper_switch'][row - 1]:
        roles.append('REJOIN: saved V5 pose resumes')
    if str(d['position_source'][row]) == 'wilor_fallback':
        roles.append('DEPTH FUSION FALLBACK')
    if any(c['kind'] == 'raw_model_attitude_step' and row in (c['row'] - 1, c['row']) for c in cases):
        roles.append('RAW MODEL ATTITUDE STEP')
    if extra and row == extra['row']:
        roles.append('DEPTH OFFSET RESET')
    return ' | '.join(roles) or 'Context frame'


def render(rgb, depth, d, fused, row, number, crop, cfg, metrics, cases, segment, extra):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    role = frame_roles(d, row, cases, extra)
    color = BAD if any(t in role for t in ('FALLBACK', 'ATTITUDE', 'RESET')) else WHITE
    text(canvas, f'ANOMALY REVIEW | demo {number:02d} | ' + role, (14, 28), .61, color, 2)
    source = str(d['position_source'][row])
    text(canvas, f'{cases[0]["episode"]} | source={source} | grasp={int(d["grasp_state_raw"][row])} (1=closed, 0=open)', (14, 54), .46, MUTED)
    panels = render_panels(rgb, d, row, number, crop, cfg, metrics, include_charts=False, labels=True)
    canvas[70:1200] = panels
    text(canvas, 'Aligned ZED depth + saved Sapiens2 anchors', (14, 1225), .48, WHITE)
    heat = warp(depth_image(depth), crop)
    uv = pixel(fused['keypoints_input_mps_px'][row], crop)
    for j, name in ANCHORS:
        accepted = bool(fused['anchor_inlier'][row, j])
        valid = bool(fused['depth_sample_valid'][row, j])
        color = OK if accepted else WARN if valid else BAD
        marker(heat, uv[j], color, 7, not accepted)
        if np.isfinite(uv[j]).all() and np.abs(uv[j]).max() < 10000:
            text(heat, name, tuple(np.rint(uv[j] + [10, -10]).astype(int)), .6, color, 2)
    canvas[1240:1510, 14:494] = cv2.resize(heat, (480, 270), interpolation=cv2.INTER_NEAREST)
    text(canvas, 'Depth 0.2-1.2m; black = invalid', (14, 1535), .43, MUTED)
    text(canvas, 'Green=used / orange=rejected / red=no sample', (14, 1558), .40, MUTED)
    support = int(fused['depth_support_count'][row])
    text(canvas, f'Position branch: {source}', (510, 1225), .48, BAD if source == 'wilor_fallback' else WHITE, 2)
    text(canvas, f'Accepted depth anchors: {support}/4', (510, 1250), .46, WHITE)
    for i, (j, name) in enumerate(ANCHORS):
        valid = bool(fused['depth_sample_valid'][row, j])
        accepted = bool(fused['anchor_inlier'][row, j])
        state = 'USED' if accepted else 'NOT USED' if valid else 'NO SAMPLE'
        z = float(fused['depth_sample_m'][row, j])
        value = f'{z:.3f}m' if np.isfinite(z) else '--'
        text(canvas, f'{name:10s} {state:9s} Z={value}', (510, 1280 + 25 * i), .45,
             OK if accepted else WARN if valid else BAD)
    offset = d['translation_offset_m'][row] * 1000
    text(canvas, f'Offset mm: {offset[0]:+.1f} {offset[1]:+.1f} {offset[2]:+.1f}', (510, 1390), .46, WHITE)
    if row:
        delta_offset = np.linalg.norm(d['translation_offset_m'][row] - d['translation_offset_m'][row - 1]) * 1000
        delta_model = np.linalg.norm(fused['keypoints_wilor_camera_m'][row, :2].mean(axis=0) - fused['keypoints_wilor_camera_m'][row - 1, :2].mean(axis=0)) * 1000
        text(canvas, f'Adjacent model center step: {delta_model:.2f} mm', (510, 1418), .43, MUTED)
        text(canvas, f'Adjacent depth offset change: {delta_offset:.2f} mm', (510, 1444), .43, MUTED)
    text(canvas, 'Fallback can mean missing OR inconsistent anchors.', (510, 1480), .39, MUTED)
    text(canvas, 'Attitude comes from WiLoR MANO, independent of depth.', (510, 1503), .38, MUTED)
    for i, (key, label, color) in enumerate(CURVES):
        text(canvas, label, (1015 + (i % 2) * 230, 1220 + (i // 2) * 21), .42, color)
    lo, hi = segment
    sl = slice(lo, hi + 1)
    step_hi = max(1., max(float(np.nanmax(metrics['step'][key][sl])) for key, _, _ in CURVES) * 1.08)
    angle_hi = max(1., max(float(np.nanmax(metrics['rstep'][key][sl])) for key, _, _ in CURVES) * 1.08)
    chart(canvas, [(metrics['step'][key][sl], c) for key, _, c in CURVES], row - lo,
          d['time_s'][sl], (1005, 1250, 584, 160), 'Position step [mm] per source frame', 0, step_hi)
    chart(canvas, [(metrics['rstep'][key][sl], c) for key, _, c in CURVES], row - lo,
          d['time_s'][sl], (1005, 1412, 584, 160), 'Rotation step [deg] per source frame', 0, angle_hi)
    text(canvas, f'Context rows {lo}-{hi}; 15 fps. All panels use one fixed crop. X red / Y green / Z blue.', (14, 1590), .44, MUTED)
    text(canvas, 'ZED optical camera frame [m]. Saved trajectories unchanged. Virtual gripper dimensions are display only; robot TCP not calibrated.', (14, 1611), .42, MUTED)
    return canvas


def mp4_writer(path, ffmpeg):
    return subprocess.Popen([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
        '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)


def transcode_webm(path, ffmpeg):
    target = path.with_suffix('.webm')
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(path), '-an',
        '-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '5', '-row-mt', '1', '-threads', '6',
        '-b:v', '0', '-crf', '29', '-pix_fmt', 'yuv420p', str(target)], check=True)
    return target


def event_record(case, d, rows, number, snapshots):
    row = case['row']
    focus = case['focus_rows']
    associated = set(focus)
    associated.update((min(focus) - 1, max(focus) + 1))
    if case['kind'] == 'raw_model_attitude_step':
        associated.update((row - 1, row + 1, row + 2))
    for run in case.get('fallback_runs', []):
        associated.update((run['start_row'] - 1, run['start_row'], run['end_row'], run['end_row'] + 1))
    return dict(id=case['id'], title_zh=case['title_zh'], kind=case['kind'], row=row,
        frame_index=int(d['frame_index'][row]), time_s=float(d['time_s'][row]), clip_frame=rows.index(row),
        focus_rows=focus, description_zh=case['explanation_zh'], metrics=case.get('metrics'),
        images=[dict(row=r, image=f'ep{number:02d}_frame{int(d["frame_index"][r]):03d}.jpg')
                for r in sorted(associated & snapshots)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'our_data/work_v6/episodes')
    parser.add_argument('--trajectory-root', type=Path, default=ROOT / 'our_data/processed_v6/trajectories')
    parser.add_argument('--output', type=Path, default=ROOT / 'our_data/processed_v6/anomaly_review')
    parser.add_argument('--ffmpeg', default=str(ROOT / 'preours/.env/bin/ffmpeg'))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((out / 'selection_audit.json').read_text())
    cfg_path = ROOT / 'cfg/preprocess/base/VisualKpts.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    # Put the most diagnostic model / rejoin / depth examples first.
    names = sorted(audit['episode_names'], key=lambda n: (0 if '105605' in n else 1 if '105501' in n else 2 if '105934' in n else 3, n))
    manifest = dict(schema_version=1, generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        fps=FPS, video_size_wh=[WIDTH, HEIGHT], read_only=True, source_coordinate_frame='ZED left optical: X right, Y down, Z forward; metres',
        context_frames=12, case_count=audit['case_count'], fallback_frame_count=audit['fallback_frame_count'],
        selection_sha256=sha(out / 'selection_audit.json'), config_sha256=sha(cfg_path),
        renderer_sha256=sha(Path(__file__)), episodes=[], cases=audit['cases'])
    combined_rows, contact = [], []
    rendered_fallbacks = 0
    for number, name in enumerate(names, 1):
        print(f'Rendering {number}/{len(names)}: {name}', flush=True)
        ep = args.data_root / name
        source = args.trajectory_root / name
        d, records = load_episode(source, args.data_root)
        fused = load(ep / 'sapiens2_depth_fused_actions.npz')
        for key in ('frame_index', 'zed_image_timestamp_ns', 'camera_matrix', 'position_source', 'translation_offset_m'):
            np.testing.assert_array_equal(d[key], fused[key])
        n = len(records)
        cases = [case for case in audit['cases'] if case['episode'] == name]
        extra = audit['additional_depth_branch_evidence'] if audit['additional_depth_branch_evidence']['episode'] == name else None
        windows = intervals(cases, n)
        rows = [row for lo, hi in windows for row in range(lo, hi + 1)]
        snapshots = selected_snapshots(cases, n, extra) & set(rows)
        # Model jump and V6 hold/rejoin are deliberately visible together.
        for case in cases:
            if case['kind'] == 'raw_model_attitude_step':
                snapshots.update(r for r in (case['row'] - 1, case['row'], case['row'] + 1, case['row'] + 2) if r in rows)
        crop = shared_crop(d, cfg, rows)
        metrics = metrics_for(d)
        source_paths = [source / 'comparison.npz', ep / 'frames.jsonl', ep / 'hand_pose_wilor_official.npz',
                        ep / 'hand_pose_sapiens2.npz', ep / 'sapiens2_depth_fused_actions.npz']
        source_paths += [source / f'wilor_v6_{s}.npz' for s in ('raw', 'smoothed')]
        source_paths += [args.trajectory_root.parent / 'v5_reference' / name / f'wilor_v5_{s}.npz' for s in ('raw', 'smoothed')]
        hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
        video = out / f'ep{number:02d}_anomalies.mp4'
        proc = mp4_writer(video, args.ffmpeg)
        poster_row = cases[0]['row'] if number != 1 else next(c['row'] for c in cases if c['kind'] == 'raw_model_attitude_step')
        poster = f'ep{number:02d}_poster.jpg'
        segments = []
        for lo, hi in windows:
            segments.append(dict(start_row=lo, end_row=hi, clip_start_frame=rows.index(lo), clip_end_frame=rows.index(hi)))
        try:
            for clip_row, row in enumerate(rows):
                path = ep / records[row]['file']
                hashes[str(path.relative_to(ROOT))] = sha(path)
                with np.load(path, allow_pickle=False) as frame:
                    rgb = cv2.cvtColor(frame['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                    depth = frame['zed_depth_m']
                segment = next((lo, hi) for lo, hi in windows if lo <= row <= hi)
                image = render(rgb, depth, d, fused, row, number, crop, cfg, metrics, cases, segment, extra)
                proc.stdin.write(np.ascontiguousarray(image).tobytes())
                if row in snapshots:
                    cv2.imwrite(str(out / f'ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if row == poster_row:
                    cv2.imwrite(str(out / poster), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    tile = np.full((640, 800, 3), BG, np.uint8)
                    text(tile, f'Demo {number:02d} {name.split("_")[2]} | frame {row}', (10, 25), .58, WHITE)
                    tile[40:605, 0:800] = cv2.resize(image[70:1200], (800, 565), interpolation=cv2.INTER_AREA)
                    text(tile, frame_roles(d, row, cases, extra)[:100], (10, 628), .44, WHITE)
                    contact.append(tile)
                combined_rows.append(dict(episode=name, row=row))
                if (clip_row + 1) % 25 == 0:
                    print(f'  {clip_row + 1}/{len(rows)} source frames', flush=True)
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f'ffmpeg failed for {name}')
        mp4_check = validate_video(video, len(rows), args.ffmpeg)
        webm = transcode_webm(video, args.ffmpeg)
        webm_check = validate_video(webm, len(rows), args.ffmpeg)
        for path in source_paths:
            assert sha(path) == hashes[str(path.relative_to(ROOT))], f'Source changed during render: {path}'
        events = [event_record(case, d, rows, number, snapshots) for case in cases]
        if extra:
            c = dict(extra, id='depth_offset_reset', kind='depth_correction_reset',
                     focus_rows=[extra['row'] - 1, extra['row']], explanation_zh=extra['explanation_zh'])
            events.append(event_record(c, d, rows, number, snapshots))
        fallback = np.flatnonzero(d['position_source'] == 'wilor_fallback').tolist()
        assert set(fallback).issubset(rows)
        rendered_fallbacks += len(fallback)
        manifest['episodes'].append(dict(number=number, name=name, frames=len(rows), original_frames=n,
            crop_xywh=crop.tolist(), panel_crops_xywh=[crop.tolist()] * 4, rows=rows,
            frame_indices=d['frame_index'][rows].astype(int).tolist(), time_s=d['time_s'][rows].astype(float).tolist(),
            zed_image_timestamp_ns=[str(int(v)) for v in d['zed_image_timestamp_ns'][rows]],
            segments=segments, source_sha256=hashes, video=video.name, video_webm=webm.name,
            poster=poster, events=events, fallback_rows=fallback, mp4_validation=mp4_check, webm_validation=webm_check))
        write_json(out / 'manifest.partial.json', manifest)
        print(f'Finished demo {number:02d}: {len(rows)} clip frames; {len(fallback)} fallback frames', flush=True)
    assert rendered_fallbacks == audit['fallback_frame_count'] == 32
    assert len(manifest['episodes']) == audit['episode_count'] == 7
    manifest['total_frames'] = len(combined_rows)
    combined = dict(frames=len(combined_rows), rows=combined_rows, poster=manifest['episodes'][0]['poster'])
    for extension, field in (('mp4', 'video'), ('webm', 'video_webm')):
        playlist = out / f'concat_{extension}.txt'
        playlist.write_text(''.join(f"file '{ep[field]}'\n" for ep in manifest['episodes']))
        target = out / f'all_anomalies.{extension}'
        command = [args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                   '-i', str(playlist), '-c', 'copy']
        if extension == 'mp4': command += ['-movflags', '+faststart']
        subprocess.run(command + [str(target)], check=True)
        combined[field] = target.name
        combined[f'{extension}_validation'] = validate_video(target, len(combined_rows), args.ffmpeg)
    manifest['combined'] = combined
    cols = 2
    sheet = np.full((640 * ((len(contact) + cols - 1) // cols), 1600, 3), BG, np.uint8)
    for i, tile in enumerate(contact):
        sheet[(i // cols) * 640:(i // cols + 1) * 640, (i % cols) * 800:(i % cols + 1) * 800] = tile
    cv2.imwrite(str(out / 'contact_sheet.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    write_json(out / 'manifest.json', manifest)
    (out / 'README.md').write_text('''# 新数据异常片段可视化

7 段 demo、9 个审计窗口，外加深度校正归零事件。全部 32 帧融合回退均包含在视频中。
左列 V5，右列 V6；上行原始，下行已有平滑。HOLD 是夹爪切换帧复制前一帧位姿；REJOIN 是下一帧恢复。当前融合骨架始终属于当前帧。

视频保留异常前后 12 帧上下文，相邻窗口合并，同 demo 不相邻窗口直接拼接。所有源帧以 15fps 编码，无重复封面帧。HTML 逐帧工具通过 manifest 精确映射回源帧与 ZED 时间戳；曲线步长仍以原始相邻帧计算，不计算剪辑边界步长。

底部深度图标出保存的 Sapiens2 锚点及深度采样是否通过：绿为融合使用，橙为采样有效但未使用，红为未获得有效深度采样。回退可能来自锚点不足或平移不一致，并非都意味着整幅深度图缺失。WiLoR 姿态与深度分支独立。

这些是估计轨迹的异常变化，缺少真值。坐标仍为 ZED 左目光学相机系，显示夹爪尺寸仅用于可视化。没有标定机器人基座/TCP。未修改轨迹或模型输出，未发送机器人命令。

selection_audit.json 记录筛选证据；manifest.json 记录每帧映射、固定裁剪、输入 SHA256 及视频完整解码结果；qa.json 为独立复核。

复现：preours/.egoforce_env/bin/python scripts/visualize_our_data_anomalies.py
页面：preours/.egoforce_env/bin/python scripts/build_our_data_anomaly_gallery.py
''', encoding='utf8')
    print(json.dumps(dict(episodes=7, frames=len(combined_rows), fallback_frames=32, output=str(out)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
