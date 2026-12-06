#!/usr/bin/env python3
"""Compare saved WiLoR monocular and ZED-depth-fused end-effector trajectories.

Rendering only: no inference, filtering, interpolation, or robot commands.
Translation correction is a model disagreement, not a ground-truth error.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import yaml

from visualize_wilor_robot_actions import project, segments, crop_from, local_pixels, line
from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 1000, 15
BG, WHITE, MUTED = (25, 23, 19), (244, 242, 235), (178, 172, 159)
MONO, FUSED = (174, 163, 153), (169, 225, 68)
THUMB, INDEX = (70, 170, 255), (235, 160, 60)
OPEN, CLOSED = (60, 185, 255), (236, 180, 110)
REJECTED = (75, 128, 230)


def text(img, value, xy, scale=.6, color=WHITE, thick=1):
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def circle(img, p, color, radius=4, width=-1):
    if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
        cv2.circle(img, tuple(np.rint(p).astype(int)), radius, color, width, cv2.LINE_AA)


def draw_pose(img, T, closed, K, crop, cfg, color, thick, axes=False):
    uv = local_pixels(project(segments(T, closed, cfg), K), crop)
    for a, b in ((4, 2), (4, 3), (2, 0), (3, 1)):
        line(img, uv[a], uv[b], color, thick)
    if axes:
        world_axes = np.vstack([T[:3, 3], T[:3, 3] + .045*T[:3, :3].T])
        axis_uv = local_pixels(project(world_axes, K), crop)
        for j, col in enumerate(((75, 75, 245), (100, 225, 100), (245, 150, 65)), 1):
            line(img, axis_uv[0], axis_uv[j], col, 2)
            if np.isfinite(axis_uv[j]).all():
                text(img, 'XYZ'[j-1], tuple(np.rint(axis_uv[j] + [3, -4]).astype(int)), .4, col)


def draw_chart(canvas, a, b, frame, axis, box):
    """One metric axis, fixed bounds across the entire episode."""
    x, y, w, h = box
    vals = np.concatenate([a[:, axis], b[:, axis]])
    finite = vals[np.isfinite(vals)]
    if not len(finite):
        return
    low, high = finite.min(), finite.max()
    pad = max(.012, .12*(high-low))
    low, high = low-pad, high+pad
    x0, y0, w0, h0 = x+57, y+30, w-71, h-56
    text(canvas, 'XYZ'[axis]+' [m]', (x+10, y+18), .52)
    for frac in (0, .5, 1):
        yy = round(y0+frac*h0)
        cv2.line(canvas, (x0, yy), (x0+w0, yy), (62, 57, 50), 1)
        text(canvas, f'{high-frac*(high-low):.2f}', (x+5, yy+5), .38, MUTED)
    n = len(a)
    for data, col, width in ((a, MONO, 2), (b, FUSED, 2)):
        xx = x0+np.arange(n)/max(1, n-1)*w0
        yy = y0+(high-data[:, axis])/(high-low)*h0
        pts = np.column_stack([xx, yy])
        for p, q in zip(pts, pts[1:]):
            if np.isfinite([p, q]).all():
                cv2.line(canvas, tuple(np.rint(p).astype(int)), tuple(np.rint(q).astype(int)), col, width, cv2.LINE_AA)
        circle(canvas, pts[frame], col, 4)
    cursor = round(x0+frame/max(1, n-1)*w0)
    cv2.line(canvas, (cursor, y0-3), (cursor, y0+h0+3), WHITE, 1)
    text(canvas, '0', (x0, y0+h0+17), .36, MUTED)
    text(canvas, f'frame {n-1}', (x0+w0-75, y0+h0+17), .36, MUTED)


def render(image, d, source, i, ep_no, cfg):
    mono, fused = d['mono_T'][i], d['fused_T'][i]
    K, uv = source['camera_matrix'], source['keypoints_projection_px'][i, 1]
    closed = bool(d['grasp'][i] == 1)
    fused_verts = project(segments(fused, closed, cfg), K)
    mono_verts = project(segments(mono, closed, cfg), K)
    crop = np.array(crop_from(np.vstack([uv[[0, 1, 5, 6, 7, 8, 9, 10]], mono_verts, fused_verts]), image.shape[1], image.shape[0]))
    x, y, cw, ch = crop
    M = np.array([[640/cw, 0, -x*640/cw], [0, 480/ch, -y*480/ch]], np.float32)
    panel = cv2.warpAffine(image, M, (640, 480))
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    canvas[80:560, :640] = panel
    canvas[80:560, 640:] = panel
    left, right = canvas[80:560, :640], canvas[80:560, 640:]
    local_uv = local_pixels(uv, crop)
    for chain, col in (((5, 6, 7, 0), THUMB), ((5, 8, 9, 10, 1), INDEX)):
        for a, b in zip(chain, chain[1:]):
            line(left, local_uv[a], local_uv[b], col, 2)
        for j in chain:
            circle(left, local_uv[j], col, 5 if j in (0, 1) else 3)
    for j in range(len(uv)):
        circle(left, local_uv[j], FUSED if d['used'][i, j] else REJECTED, 7, 2)
    draw_pose(right, mono, closed, K, crop, cfg, MONO, 1)
    draw_pose(right, fused, closed, K, crop, cfg, FUSED, 4, axes=True)
    for transforms, color in ((d['mono_T'], MONO), (d['fused_T'], FUSED)):
        history = local_pixels(project(transforms[max(0, i-20):i+1, :3, 3], K), crop)
        for a, b in zip(history, history[1:]):
            line(right, a, b, color, 1)
    status_color = FUSED if d['depth_valid'][i] else REJECTED
    text(canvas, 'WiLoR 2D + aligned ZED depth', (18, 32), .74, WHITE, 2)
    text(canvas, 'WiLoR rotation + depth-fused position', (659, 32), .70, WHITE, 2)
    text(canvas, f'EP {ep_no:02d} | frame {i:03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][i]:.3f}s', (18, 64), .54, MUTED)
    text(canvas, f'{d["method"][i]} | {"CLOSE (1)" if closed else "OPEN (0)"}', (660, 64), .57, status_color, 2)
    mono_xyz, fused_xyz = mono[:3, 3], fused[:3, 3]
    delta = fused_xyz-mono_xyz
    text(canvas, f'MONO  XYZ [m]  {mono_xyz[0]:+.3f}   {mono_xyz[1]:+.3f}   {mono_xyz[2]:+.3f}', (20, 590), .60, MONO)
    text(canvas, f'FUSED XYZ [m]  {fused_xyz[0]:+.3f}   {fused_xyz[1]:+.3f}   {fused_xyz[2]:+.3f}', (660, 590), .60, FUSED)
    text(canvas, f'Position correction: {np.linalg.norm(delta)*1000:.1f} mm | valid depth points: {int(d["used"][i].sum())}/21', (20, 624), .54, MUTED)
    rpy = np.degrees(d['rpy'][i])
    text(canvas, f'RPY [deg] {rpy[0]:+.1f}  {rpy[1]:+.1f}  {rpy[2]:+.1f} | rotation unchanged', (660, 624), .52, MUTED)
    for axis in range(3):
        draw_chart(canvas, d['mono_T'][:, :3, 3], d['fused_T'][:, :3, 3], i, axis, (axis*426+4, 649, 422, 180))
    text(canvas, 'DEPTH', (18, 864), .43, MUTED)
    text(canvas, 'GRASP', (18, 901), .43, MUTED)
    n = len(d['frame_index'])
    for j in range(n):
        a = round(100+1156*j/n); b = round(100+1156*(j+1)/n)
        cv2.rectangle(canvas, (a, 844), (b, 871), FUSED if d['depth_valid'][j] else REJECTED, -1)
        cv2.rectangle(canvas, (a, 883), (b, 908), CLOSED if d['grasp'][j] == 1 else OPEN, -1)
    cursor = round(100+1156*(i+.5)/n)
    cv2.line(canvas, (cursor, 839), (cursor, 913), WHITE, 2)
    text(canvas, 'Gray: monocular | Green: fused / valid depth | Orange rings: unavailable depth', (20, 942), .52, MUTED)
    text(canvas, 'ZED camera frame, meters. Correction is not ground-truth error. Grasp remains the original HumanEgo command.', (20, 972), .49, MUTED)
    cv2.line(canvas, (640, 0), (640, 560), (75, 68, 61), 1)
    return canvas


def write_page(out, summaries):
    options = '<option value="all">全部片段</option>'+''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in summaries)
    sources = json.dumps({str(s['number']):s['video'] for s in summaries}|{'all':'depth_fusion_all.mp4'})
    html = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WiLoR + ZED 深度融合</title>
<style>body{margin:0;background:#151a1f;color:#edf2f5;font:16px/1.65 system-ui}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bdcbd3}video{width:100%;max-height:78vh;background:#000}select,button,a{font:inherit;color:#eff3f5}select,button{background:#2b414e;border:1px solid #496577;border-radius:6px;padding:8px 14px;margin:4px}a{color:#a4d1f7}.toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.note{padding:12px 18px;background:#25332e;border-radius:8px}.swatch{font-weight:700;color:#44e1a9}</style>
<main><h1>WiLoR 姿态 + ZED 深度位置</h1><p>左侧为 WiLoR 投影关键点和深度采样状态；右侧为虚拟夹爪。<span class="swatch">绿色</span>表示融合位置，灰色表示原单目估计；朝向和夹爪开合沿用原结果。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option></select><a id="download" href="depth_fusion_all.mp4" download>下载视频</a></div>
<video id="video" aria-label="深度融合轨迹对照视频" controls playsinline preload="metadata" poster="poster.jpg" src="depth_fusion_all.mp4"></video>
<div class="note">XYZ 曲线展示两版位置的差异；修正量是两种估计的差值，不是真值误差。绿色圆环为有效深度采样点，橙色圆环为无效深度采样点。DEPTH 时间条标示该帧是否具有有效深度位置估计；GRASP 中橙色为张开、蓝色为闭合。位置来源切换时可能出现跳变；此处展示原始融合轨迹，未做位置平滑。</div>
<p>位姿位于 ZED 相机坐标系，单位米；虚拟夹爪尺寸仅用于显示。转成实际机械臂基座与 TCP 位姿仍需标定。WiLoR 的投影关键点用作深度采样位置，并非独立训练的 2D 检测器。</p>
<p><a href="contact_sheet.jpg">多帧预览</a> · <a href="manifest.json">视频检查记录</a></p></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed');c.onchange=()=>{v.src=sources[c.value];document.getElementById('download').href=v.src;v.load()};v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);</script></html>'''
    (out/'index.html').write_text(html.replace('OPTIONS', options).replace('SOURCES', sources), encoding='utf8')


def load_episode(ep):
    with np.load(ep/'wilor_depth_fused_actions.npz') as z:
        fused = {k: z[k] for k in z.files}
    with np.load(ep/'hand_pose_wilor_official.npz') as z:
        source = {k: z[k] for k in ('camera_matrix', 'keypoints_projection_px', 'frame_index')}
    np.testing.assert_array_equal(fused['frame_index'], source['frame_index'])
    np.testing.assert_allclose(fused['T_camera_gripper'][:, :3, :3], fused['T_camera_gripper_wilor'][:, :3, :3], atol=1e-7)
    method_names = {'tip_depth': 'TIP DEPTH', 'palm_depth': 'PALM DEPTH', 'wilor_fallback': 'WILOR FALLBACK'}
    methods = np.asarray(fused['position_source']).astype(str)
    unknown = set(methods) - set(method_names)
    if unknown:
        raise ValueError(f'Unknown position sources: {unknown}')
    d = dict(mono_T=fused['T_camera_gripper_wilor'], fused_T=fused['T_camera_gripper'],
             frame_index=fused['frame_index'], time_s=fused['time_s'], grasp=fused['grasp_state'],
             rpy=fused['action_camera_xyz_rpy_grasp'][:, 3:6], used=fused['depth_sample_valid'],
             depth_valid=methods != 'wilor_fallback', method=np.array([method_names[m] for m in methods]))
    if not np.asarray(fused['valid']).all():
        raise ValueError('Preview currently requires valid fallback poses for all frames')
    return d, source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT/'new_data')
    ap.add_argument('--ffmpeg', default=str(ROOT/'preours/.env/bin/ffmpeg'))
    args = ap.parse_args()
    out = args.data_root/'wilor_depth_fusion_preview'
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT/'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes = sorted(p for p in args.data_root.glob('episode_*') if p.is_dir())
    summaries, posters = [], []
    for num, ep in enumerate(episodes, 1):
        d, source = load_episode(ep)
        records = [json.loads(l) for l in (ep/'frames.jsonl').read_text().splitlines() if l.strip()]
        if len(records) != len(d['frame_index']):
            raise ValueError('Frame count does not match')
        path = out/f'episode_{num:02d}_depth_fusion.mp4'
        proc = subprocess.Popen([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        closed = np.flatnonzero(d['grasp'] == 1)
        representative = int(closed[len(closed)//2]) if len(closed) else len(records)//2
        try:
            for i, r in enumerate(records):
                with np.load(ep/r['file']) as z:
                    image = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                frame = render(image, d, source, i, num, cfg)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if i in (0, representative):
                    cv2.imwrite(str(out/f'ep{num:02d}_frame_{i:03d}.jpg'), frame)
                    posters.append(frame.copy())
                    if num == 1 and i == representative:
                        cv2.imwrite(str(out/'poster.jpg'), frame)
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('ffmpeg encoding failed')
        validation = validate_video(path, len(records), args.ffmpeg)
        summaries.append(dict(number=num, episode=ep.name, frames=len(records), video=path.name, depth_valid_frames=int(d['depth_valid'].sum()), validation=validation))
        print(f'{ep.name}: {len(records)} frames rendered', flush=True)
    cv2.imwrite(str(out/'contact_sheet.jpg'), np.vstack([cv2.resize(x, (960, 750)) for x in posters]))
    playlist = out/'concat.txt'
    playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined = out/'depth_fusion_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    manifest = dict(episodes=summaries, total_frames=sum(x['frames'] for x in summaries), playback_fps=FPS, camera='zed_left', robot_base_calibrated=False, combined_validation=validate_video(combined, sum(x['frames'] for x in summaries), args.ffmpeg))
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    write_page(out, summaries)
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
