#!/usr/bin/env python3
"""Render saved binary/raw and continuous/smoothed gripper trajectories.

The same fixed crop is used for all three columns and every frame of each episode.
The geometry is the project's display-only VisualKpts gripper, not calibrated
robot hardware. This script only reads trajectory files; it never estimates or
changes poses or jaw commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import yaml

from visualize_wilor_thumb_index import validate_video


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, PANEL_W, PANEL_H, FPS = 1920, 1020, 640, 360, 15
BG, WHITE, MUTED = (26, 22, 18), (242, 243, 241), (183, 177, 163)
OLD, NEW, SWITCH = (70, 166, 250), (203, 221, 66), (76, 220, 255)
OPEN_ONLY = (241, 165, 227)
AXIS_COLORS = ((80, 80, 245), (105, 235, 105), (245, 155, 75))


def text(img, message, xy, scale=.55, color=WHITE, thickness=1):
    cv2.putText(img, message, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def line(img, a, b, color, thickness=2, outline=True):
    if not np.isfinite([a, b]).all():
        return
    a, b = (tuple(np.clip(np.rint(p), -10000, 10000).astype(int)) for p in (a, b))
    if outline:
        cv2.line(img, a, b, (15, 15, 15), thickness + 3, cv2.LINE_AA)
    cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def project(points, K):
    points = np.asarray(points)
    p = points @ K.T
    with np.errstate(invalid='ignore', divide='ignore'):
        uv = p[..., :2] / p[..., 2:3]
    uv[points[..., 2] <= 0] = np.nan
    return uv


def geometry(T, width, cfg):
    finger, root = cfg['visualkpts_gripper_finger_len'], cfg['visualkpts_gripper_root_depth']
    local = np.array([[-width / 2, 0, 0], [width / 2, 0, 0],
                      [-width / 2, -finger, 0], [width / 2, -finger, 0],
                      [0, -finger - root, 0]])
    return local @ T[:3, :3].T + T[:3, 3]


def step_distances(poses):
    xyz = np.r_[np.nan, np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) * 1000]
    rotations = poses[:, :3, :3]
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    trace = np.trace(relative, axis1=1, axis2=2)
    angle = np.r_[np.nan, np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))]
    return xyz, angle


def fixed_crop(d, cfg, image_shape):
    """One crop enclosing both trajectories at maximum jaw opening."""
    h, w = image_shape[:2]
    points = []
    for name in ('T_camera_gripper_raw', 'T_camera_gripper'):
        for pose in d[name]:
            points.append(project(geometry(pose, cfg['visualkpts_gripper_width_max'], cfg),
                                  d['camera_matrix']))
    uv = np.concatenate(points)
    uv = uv[np.isfinite(uv).all(axis=1)]
    if not len(uv):
        return np.array([0, 0, w, h], dtype=float)
    lo, hi = uv.min(axis=0) - 95, uv.max(axis=0) + 95
    ratio = PANEL_W / PANEL_H
    cw = min(float(w), max(768., hi[0] - lo[0], (hi[1] - lo[1]) * ratio))
    ch = cw / ratio
    if ch > h:
        ch, cw = float(h), float(h) * ratio
    center = (lo + hi) / 2
    xy = np.clip(center - np.array([cw, ch]) / 2, [0, 0], [w - cw, h - ch])
    return np.array([*xy, cw, ch])


def local_uv(uv, crop):
    return (uv - crop[:2]) * np.array([PANEL_W, PANEL_H]) / crop[2:]


def draw_gripper(panel, poses, row, opening, K, cfg, crop, color):
    pose = poses[row]
    width = cfg['visualkpts_gripper_width_min'] + opening * (
        cfg['visualkpts_gripper_width_max'] - cfg['visualkpts_gripper_width_min'])
    uv = local_uv(project(geometry(pose, width, cfg), K), crop)
    history = local_uv(project(poses[max(0, row - 20):row + 1, :3, 3], K), crop)
    for a, b in zip(history, history[1:]):
        line(panel, a, b, (180, 180, 180), 1)
    for a, b in ((4, 2), (4, 3), (2, 0), (3, 1)):
        line(panel, uv[a], uv[b], color, 4)
    for p in uv:
        if np.isfinite(p).all():
            cv2.circle(panel, tuple(np.rint(p).astype(int)), 4, WHITE, -1, cv2.LINE_AA)
    axes = np.vstack([pose[:3, 3], pose[:3, 3] + .055 * pose[:3, :3].T])
    auv = local_uv(project(axes, K), crop)
    for j, col in enumerate(AXIS_COLORS, 1):
        line(panel, auv[0], auv[j], col, 2)
        if np.isfinite(auv[j]).all():
            text(panel, 'XYZ'[j - 1], tuple(np.rint(auv[j] + [4, -5]).astype(int)), .5, col, 2)
    if np.isfinite(auv[0]).all():
        center = tuple(np.rint(auv[0]).astype(int))
        cv2.circle(panel, center, 7, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(panel, center, 4, WHITE, -1, cv2.LINE_AA)
        text(panel, 'TCP', (center[0] + 12, center[1] + 17), .47, WHITE, 2)
    return width


def draw_chart(canvas, values, colors, row, time_s, switches, x, title, fixed_range=None):
    x0, y0, w, h = x + 57, 738, 557, 175
    vals = np.concatenate(values)
    vals = vals[np.isfinite(vals)]
    lo, hi = fixed_range or (0., max(1., float(vals.max()) * 1.08 if len(vals) else 1.))
    text(canvas, title, (x + 18, 702), .56, WHITE, 1)
    total = max(1e-6, float(time_s[-1]))
    xx = x0 + time_s / total * w
    for s in switches:
        sx = int(round(xx[s]))
        cv2.rectangle(canvas, (sx - 2, y0), (sx + 2, y0 + h), (65, 67, 66), -1)
    for fraction in (0., .5, 1.):
        yy = round(y0 + fraction * h)
        cv2.line(canvas, (x0, yy), (x0 + w, yy), (68, 62, 53), 1)
        text(canvas, f'{hi - fraction * (hi - lo):.1f}', (x + 9, yy + 5), .42, MUTED)
    for value, color in zip(values, colors):
        yy = y0 + (hi - value) / (hi - lo) * h
        pts = np.column_stack((xx, yy))
        for a, b in zip(pts, pts[1:]):
            if np.isfinite([a, b]).all():
                line(canvas, a, b, color, 2, outline=False)
        if np.isfinite(pts[row]).all():
            cv2.circle(canvas, tuple(np.rint(pts[row]).astype(int)), 4, color, -1, cv2.LINE_AA)
    cursor = round(xx[row])
    cv2.line(canvas, (cursor, y0 - 6), (cursor, y0 + h + 5), WHITE, 1)
    text(canvas, '0 s', (x0, y0 + h + 24), .43, MUTED)
    text(canvas, f'{total:.2f} s', (x0 + w - 52, y0 + h + 24), .43, MUTED)


def render(image, d, row, number, cfg, crop, metrics):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    matrix = np.array([[PANEL_W / crop[2], 0, -crop[0] * PANEL_W / crop[2]],
                       [0, PANEL_H / crop[3], -crop[1] * PANEL_H / crop[3]]], dtype=np.float32)
    panel = cv2.warpAffine(image, matrix, (PANEL_W, PANEL_H))
    for col in range(3):
        canvas[88:448, col * PANEL_W:(col + 1) * PANEL_W] = panel
    text(canvas, 'BEFORE | raw pose + binary', (18, 33), .69, OLD, 2)
    text(canvas, 'OPENING ONLY | raw pose + continuous', (658, 33), .62, OPEN_ONLY, 2)
    text(canvas, 'AFTER | smoothed pose + continuous', (1298, 33), .64, NEW, 2)
    is_switch = row in metrics['switches']
    label = f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s'
    text(canvas, label, (18, 67), .59, WHITE)
    text(canvas, 'BINARY SWITCH FRAME' if is_switch else 'Same fixed crop for this episode', (658, 67), .58, SWITCH if is_switch else MUTED)
    text(canvas, 'Separate opening change from pose smoothing', (1298, 67), .49, MUTED)
    if is_switch:
        cv2.rectangle(canvas, (1, 86), (WIDTH - 2, 449), SWITCH, 2)
    old_open = 1. - float(d['grasp_state_binary'][row])
    new_open = float(d['gripper_open_fraction'][row])
    for col, (key, opening, color) in enumerate((('T_camera_gripper_raw', old_open, OLD),
                                                ('T_camera_gripper_raw', new_open, OPEN_ONLY),
                                                ('T_camera_gripper', new_open, NEW))):
        x = col * PANEL_W
        width = draw_gripper(canvas[88:448, x:x + PANEL_W], d[key], row, opening,
                             d['camera_matrix'], cfg, crop, color)
        xyz = d[key][row, :3, 3]
        text(canvas, f'Opening {opening:.3f}  |  drawn width {width * 100:.1f} cm', (x + 18, 483), .59, color, 2)
        text(canvas, f'TCP XYZ [m] {xyz[0]:+.3f}  {xyz[1]:+.3f}  {xyz[2]:+.3f}', (x + 18, 518), .55, WHITE)
        metric_column = 1 if col == 2 else 0
        dp, dr = metrics['xyz'][metric_column][row], metrics['angle'][metric_column][row]
        msg = 'First frame: no preceding step' if row == 0 else f'Previous-frame step:  {dp:.2f} mm  |  {dr:.2f} deg'
        text(canvas, msg, (x + 18, 551), .52, MUTED)
        text(canvas, ('Original opening and original pose', 'Only opening changes; TCP and axes stay original',
                      'Opening plus independently smoothed TCP and axes')[col], (x + 18, 591), .48, color)
    for x in (640, 1280):
        cv2.line(canvas, (x, 4), (x, 617), (77, 68, 57), 1)
    text(canvas, 'Curves: orange = before, cyan = after. Middle column shares the right opening and left pose. Gray bands = binary switches.', (18, 661), .58, MUTED)
    draw_chart(canvas, [1. - d['grasp_state_binary'], d['gripper_open_fraction']], [OLD, NEW], row,
               d['time_s'], metrics['switches'], 0, 'Opening fraction: 0 closed / 1 open', (0., 1.))
    draw_chart(canvas, metrics['xyz'], [OLD, NEW], row, d['time_s'], metrics['switches'], 640,
               'Adjacent TCP translation [mm]')
    draw_chart(canvas, metrics['angle'], [OLD, NEW], row, d['time_s'], metrics['switches'], 1280,
               'Adjacent SO(3) rotation [deg]')
    text(canvas, 'Display geometry only: 5-18 cm is not calibrated jaw width. White dot = virtual TCP; RGB axes = XYZ.',
         (18, 971), .54, MUTED)
    text(canvas, 'Offline Gaussian smoothing: sigma 100 ms, +/-300 ms window (future frames). Smoother motion is not evidence of greater accuracy.',
         (18, 1001), .51, MUTED)
    return canvas


def load_episode(ep, source_root):
    path = ep / 'robot_trajectory_continuous.npz'
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    records = [json.loads(row) for row in (source_root / ep.name / 'frames.jsonl').read_text().splitlines() if row.strip()]
    n = len(records)
    np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    for key in ('T_camera_gripper', 'T_camera_gripper_raw'):
        if d[key].shape != (n, 4, 4) or not np.isfinite(d[key]).all():
            raise ValueError(f'{path}: finite complete 4x4 poses are required')
    for key in ('gripper_open_fraction', 'gripper_open_fraction_raw'):
        if d[key].shape != (n,) or not np.isfinite(d[key]).all() or not ((d[key] >= 0) & (d[key] <= 1)).all():
            raise ValueError(f'{path}: invalid {key}')
    if not np.isin(d['grasp_state_binary'], [0, 1]).all():
        raise ValueError(f'{path}: grasp state must be binary')
    xyz_raw, angle_raw = step_distances(d['T_camera_gripper_raw'])
    xyz_new, angle_new = step_distances(d['T_camera_gripper'])
    metrics = dict(xyz=[xyz_raw, xyz_new], angle=[angle_raw, angle_new],
                   switches=np.flatnonzero(np.diff(d['grasp_state_binary']) != 0) + 1)
    return d, records, metrics


def write_page(out, summaries, transitions):
    options = '<option value="all">全部三段</option>' + ''.join(
        f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in summaries)
    buttons = ''.join(f'<button class="jump" data-clip="{d["episode_number"]}" data-frame="{max(0,d["row_index"]-4)}">第 {d["episode_number"]} 段 · 切换帧 {d["frame_index"]}</button>' for d in transitions)
    sources = json.dumps({str(s['number']): {'webm': s['video_webm'], 'mp4': s['video']} for s in summaries}
                         | {'all': {'webm': 'continuous_gripper_all.webm', 'mp4': 'continuous_gripper_all.mp4'}})
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>连续夹爪与位姿前后对比</title><style>
body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.6 system-ui}main{max-width:1600px;margin:auto;padding:22px}h1{font-size:27px;margin-bottom:8px}p{color:#bcc8cf}video{width:100%;max-height:78vh;background:#000}button,select,a{font:inherit}button,select{color:#eef3f5;background:#2c3e49;border:1px solid #4b6170;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9ccefc}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:7px}.note{padding:12px 18px;background:#23343f;border-radius:8px}.old{color:#faa646}.new{color:#42ddcb}img{max-width:100%}</style><main>
<h1>夹爪连续开合 + 位姿平滑：三段轨迹前后对比</h1>
<p><span class="old">左：原始位姿＋二值开合。</span>中：原始位姿＋连续开合。<span class="new">右：平滑位姿＋连续开合。</span>通过中列可以区分开口变化与位姿平滑的作用。三列及整段视频使用同一个固定显示裁剪，白点表示虚拟 TCP 中心，红绿蓝分别表示 X/Y/Z 轴。每次二值切换帧均已标出。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option></select><a id="download" href="continuous_gripper_all.mp4" download>下载完整视频</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="continuous_gripper_all.webm" aria-label="连续夹爪与位姿前后对比"></video>
<div class="toolbar">BUTTONS</div>
<div class="note">曲线中的开口统一表示 0=闭合、1=张开；旧数据 grasp_state 的 0=张开、1=闭合，在图中已经反向转换。连续值是由人手开合估计的代理量，5–18 cm 是项目 VisualKpts 的示意几何尺寸，不能直接当作实际夹爪距离。</div>
<p>位置、旋转和开口采用离线平滑（高斯 σ=100 ms，前后各 300 ms 窗口），因此使用了未来帧；当前结果适合离线轨迹提取。位姿平滑会改变运动，曲线更平滑不表示估计更准确。下方分别显示开口、相邻帧位置步长和 SO(3) 旋转角步长，灰色竖带为旧二值开合切换。中列开口等于右列、位姿等于左列，因此没有重复绘制曲线。</p>
<p><a href="transitions.jpg">所有切换前后静态对照</a> · <a href="transitions.json">切换位置与数值</a> · <a href="manifest.json">来源及视频检查记录</a> · <a href="README.md">说明</a></p></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';let pendingFrame=null;function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;v.load()}c.onchange=()=>{pendingFrame=null;loadClip()};v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value);if(pendingFrame!==null){v.currentTime=(pendingFrame+.25)/15;pendingFrame=null}});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);document.querySelectorAll('.jump').forEach(b=>b.onclick=()=>{v.pause();c.value=b.dataset.clip;pendingFrame=Number(b.dataset.frame);loadClip()});if(format!=='webm')loadClip();</script></html>'''
    (out / 'index.html').write_text(html.replace('OPTIONS', options).replace('BUTTONS', buttons).replace('SOURCES', sources), encoding='utf8')


def add_webm(out, manifest, ffmpeg):
    """Transcode rendered MP4s for browsers without an H.264 decoder."""
    for episode in manifest['episodes']:
        source = out / episode['video']
        target = source.with_suffix('.webm')
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
            '-map', '0:v:0', '-an', '-c:v', 'libvpx-vp9', '-deadline', 'good', '-cpu-used', '4',
            '-row-mt', '1', '-tile-columns', '2', '-threads', '8', '-b:v', '0', '-crf', '28',
            '-pix_fmt', 'yuv420p', str(target)], check=True)
        episode['video_webm'] = target.name
        episode['webm_validation'] = validate_video(target, episode['frames'], ffmpeg)
        print(f'{target.name}: VP9 encoded and fully decoded', flush=True)
    playlist = out / 'concat_webm.txt'
    playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    combined = out / 'continuous_gripper_all.webm'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(playlist), '-map', '0:v:0', '-c', 'copy', str(combined)], check=True)
    manifest['combined_webm_validation'] = validate_video(combined, manifest['total_frames'], ffmpeg)
    manifest['browser_playback'] = 'VP9 WebM preferred; H.264 MP4 retained for download and compatible browsers'
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--input-root', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--ffmpeg', default=str(ROOT / 'preours/.env/bin/ffmpeg'))
    ap.add_argument('--webm-only', action='store_true', help='Convert existing MP4s and refresh the page without reading raw RGB frames')
    args = ap.parse_args()
    inputs = args.input_root or args.data_root / 'sapiens2_continuous_gripper'
    out = args.output or inputs / 'preview'
    out.mkdir(parents=True, exist_ok=True)
    if args.webm_only:
        manifest = json.loads((out / 'manifest.json').read_text())
        transitions = json.loads((out / 'transitions.json').read_text())
        add_webm(out, manifest, args.ffmpeg)
        write_page(out, manifest['episodes'], transitions)
        print(f'Completed browser playback update: {out}', flush=True)
        return
    cfg = yaml.safe_load((ROOT / 'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes = sorted(p for p in inputs.glob('episode_*') if p.is_dir())
    if not episodes:
        raise ValueError(f'No input episodes in {inputs}')
    summaries, transitions, transition_rows = [], [], []
    for number, ep in enumerate(episodes, 1):
        d, records, metrics = load_episode(ep, args.data_root)
        raw_ep = args.data_root / ep.name
        with np.load(raw_ep / records[0]['file'], allow_pickle=False) as z:
            crop = fixed_crop(d, cfg, z['zed_left_rgb'].shape)
        path = out / f'episode_{number:02d}_continuous_gripper.mp4'
        proc = subprocess.Popen([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                                 '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS),
                                 '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast',
                                 '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        selected = {int(x) for s in metrics['switches'] for x in (s - 1, s)}
        snapshots = {}
        try:
            for row, record in enumerate(records):
                with np.load(raw_ep / record['file'], allow_pickle=False) as z:
                    image = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                frame = render(image, d, row, number, cfg, crop, metrics)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if row in selected:
                    cv2.imwrite(str(out / f'ep{number:02d}_frame_{int(d["frame_index"][row]):03d}.jpg'), frame)
                    snapshots[row] = frame[:650].copy()
                if number == 1 and row == (int(metrics['switches'][0]) if len(metrics['switches']) else len(records) // 2):
                    cv2.imwrite(str(out / 'poster.jpg'), frame)
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('ffmpeg encoding failed')
        for s in metrics['switches']:
            s = int(s)
            row_img = np.hstack([cv2.resize(snapshots[s - 1], (1152, 390), interpolation=cv2.INTER_AREA),
                                cv2.resize(snapshots[s], (1152, 390), interpolation=cv2.INTER_AREA)])
            header = np.full((48, 2304, 3), BG, np.uint8)
            text(header, f'EP {number:02d} | switch at frame {int(d["frame_index"][s]):03d} | PREVIOUS FRAME', (15, 31), .65, WHITE, 2)
            text(header, 'SWITCH FRAME | BINARY / OPENING ONLY / SMOOTHED', (1167, 31), .65, SWITCH, 2)
            transition_rows.append(np.vstack([header, row_img]))
            transitions.append(dict(episode_number=number, episode=ep.name, row_index=s,
                frame_index=int(d['frame_index'][s]), time_s=float(d['time_s'][s]),
                grasp_state_before=int(d['grasp_state_binary'][s - 1]), grasp_state_after=int(d['grasp_state_binary'][s]),
                continuous_open_before=float(d['gripper_open_fraction'][s - 1]), continuous_open_after=float(d['gripper_open_fraction'][s]),
                xyz_step_mm_before=float(metrics['xyz'][0][s]), xyz_step_mm_after=float(metrics['xyz'][1][s]),
                rotation_step_deg_before=float(metrics['angle'][0][s]), rotation_step_deg_after=float(metrics['angle'][1][s])))
        summaries.append(dict(number=number, episode=ep.name, frames=len(records), video=path.name,
            fixed_crop_xywh=crop.tolist(), transition_frames=d['frame_index'][metrics['switches']].tolist(),
            source_sha256=hashlib.sha256((ep / 'robot_trajectory_continuous.npz').read_bytes()).hexdigest(),
            validation=validate_video(path, len(records), args.ffmpeg)))
        print(f'{ep.name}: {len(records)} frames rendered, {len(metrics["switches"])} switches', flush=True)
    if transition_rows:
        cv2.imwrite(str(out / 'transitions.jpg'), np.vstack(transition_rows))
    (out / 'transitions.json').write_text(json.dumps(transitions, indent=2) + '\n')
    concat = out / 'concat.txt'
    concat.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined = out / 'continuous_gripper_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(concat),
                    '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    total = sum(s['frames'] for s in summaries)
    manifest = dict(total_frames=total, playback_fps=FPS, episodes=summaries, transition_count=len(transitions),
        camera='zed_left', display_geometry='VisualKpts.yaml, 5-18 cm; not a calibrated robot jaw width',
        smoothing='offline Gaussian sigma 100 ms, +/-300 ms future/past window; changes motion, not evidence of accuracy',
        combined_validation=validate_video(combined, total, args.ffmpeg))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    add_webm(out, manifest, args.ffmpeg)
    write_page(out, summaries, transitions)
    readme = '''# 连续夹爪前后对比\n\n左列为原 Sapiens2 深度融合位姿与二值开合；中列为同一原位姿与连续开口；右列为保存的平滑位姿与连续开口代理量。三列视图在每段内使用固定共同裁剪，裁剪不会随夹爪开合变化。白点是虚拟 TCP 中心，红/绿/蓝轴分别为 X/Y/Z。\n\n视频曲线将旧 grasp_state 反向为开口：0=闭合、1=张开。夹爪几何取 VisualKpts.yaml 的 5–18 cm，仅供示意，没有实机开口标定。连续值也不是测得的实机开口距离。\n\n平滑参数为离线高斯 sigma 100 ms、前后各 300 ms 窗口，使用未来帧。平滑会改变运动，不能据此声称精度提高。原始/平滑相邻帧的位置步长以 mm 显示，旋转步长采用 SO(3) 测地角，单位度。\n\n全部帧按 15 fps 播放；图中时间采用实际 ZED 时间戳。transitions.jpg 展示每次二值切换的前一帧和切换帧，各帧均包含原始/仅连续开口/位姿同时平滑三列对比。transitions.json 保存对应数值。manifest.json 保存输入 SHA256、固定裁剪、分段及合并视频的完整解码计帧检查。\n'''
    (out / 'README.md').write_text(readme, encoding='utf8')
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
