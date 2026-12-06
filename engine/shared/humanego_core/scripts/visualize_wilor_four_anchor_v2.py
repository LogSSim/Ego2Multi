#!/usr/bin/env python3
"""Read-only visualization of two WiLoR grasp-center definitions.

Each episode uses one fixed RGB crop in all four panels. Saved raw/smoothed
rotations and continuous opening are identical within each comparison row.
The display gripper is not calibrated hardware.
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
import yaml
from visualize_continuous_gripper import geometry, line, project, text, AXIS_COLORS
from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, PW, PH, BLOCK, FPS = 1600, 1430, 800, 450, 560, 15
BG, WHITE, MUTED = (26, 22, 18), (243, 244, 242), (180, 174, 159)
V1, V2, BAD = (65, 170, 251), (204, 223, 61), (85, 85, 248)
METHODS = [('v1_raw', 'V1 | fingertip center | raw', V1),
           ('v2_raw', 'V2 | distal-segment center | raw', V2),
           ('v1_smoothed', 'V1 | fingertip center | smoothed', V1),
           ('v2_smoothed', 'V2 | distal-segment center | smoothed', V2)]
JOINT_LABELS = ('T-tip', 'T-IP', 'I-tip', 'I-DIP')
JOINT_COLORS = ((235, 138, 226), (194, 100, 188), (252, 190, 91), (188, 129, 45))
DEPTH_MIN, DEPTH_MAX = .2, 1.2


def pixel(uv, crop, width=PW, height=PH):
    return (np.asarray(uv) - crop[:2]) * np.array([width, height]) / crop[2:]


def marker(image, p, color, radius=5, hollow=False):
    if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
        xy = tuple(np.rint(p).astype(int))
        cv2.circle(image, xy, radius + 2, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(image, xy, radius, color, 2 if hollow else -1, cv2.LINE_AA)


def fixed_crop(points, shape, padding, min_width):
    h, w = shape[:2]
    points = np.asarray(points).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return np.array([0., 0., float(w), float(h)])
    lo, hi = points.min(axis=0) - padding, points.max(axis=0) + padding
    cw = min(float(w), max(float(min_width), hi[0] - lo[0], (hi[1] - lo[1]) * PW / PH))
    ch = cw * PH / PW
    if ch > h:
        ch, cw = float(h), float(h) * PW / PH
    xy = np.clip((lo + hi) / 2 - [cw / 2, ch / 2], [0, 0], [w - cw, h - ch])
    return np.array([*xy, cw, ch])


def stage_for(key):
    return 'raw' if key.endswith('_raw') else 'smoothed'


def choose_crops(d, shape, cfg):
    hand = project(d['fused_selected_joints_camera_m'].reshape(-1, 3), d['camera_matrix'])
    hand = hand[np.isfinite(hand).all(axis=1)]
    points = [hand]
    for key, _, _ in METHODS:
        stage = stage_for(key)
        for row, xyz in enumerate(d[f'{key}_xyz_m']):
            R = d[f'{stage}_rotation_matrix'][row]
            if not np.isfinite(xyz).all() or not np.isfinite(R).all():
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, xyz
            uv = project(geometry(T, cfg['visualkpts_gripper_width_max'], cfg), d['camera_matrix'])
            if np.isfinite(uv).all() and np.max(np.abs(uv)) < 5000:
                points.append(uv)
    return fixed_crop(np.concatenate(points), shape, 60, 800), fixed_crop(hand, shape, 60, 420)


def warp(image, crop):
    M = np.array([[PW / crop[2], 0, -crop[0] * PW / crop[2]],
                  [0, PH / crop[3], -crop[1] * PH / crop[3]]], dtype=np.float32)
    return cv2.warpAffine(image, M, (PW, PH), flags=cv2.INTER_NEAREST)


def draw_landmarks(image, d, row, crop):
    uv = pixel(project(d['fused_selected_joints_camera_m'][row], d['camera_matrix']), crop)
    for a, b, color in ((0, 1, JOINT_COLORS[0]), (2, 3, JOINT_COLORS[2])):
        line(image, uv[a], uv[b], color, 2)
    for p, label, color in zip(uv, JOINT_LABELS, JOINT_COLORS):
        marker(image, p, color, 4, hollow=True)
        if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
            text(image, label, tuple(np.rint(p + [7, -7]).astype(int)), .42, color, 2)
    mids = np.stack([d['thumb_segment_midpoint_camera_m'][row], d['index_segment_midpoint_camera_m'][row]])
    muv = pixel(project(mids, d['camera_matrix']), crop)
    for p, color in zip(muv, (JOINT_COLORS[0], JOINT_COLORS[2])):
        marker(image, p, color, 4)
    line(image, muv[0], muv[1], (170, 170, 170), 1)
    # The gray comparison arrow uses the raw saved centers in every panel.
    cuv = pixel(project(np.stack([d['v1_raw_xyz_m'][row], d['v2_raw_xyz_m'][row]]), d['camera_matrix']), crop)
    line(image, cuv[0], cuv[1], (185, 185, 185), 1)


def draw_pose(image, d, row, key, crop, color, cfg):
    xyz = d[f'{key}_xyz_m'][row]
    stage = stage_for(key)
    if not np.isfinite(xyz).all():
        text(image, 'NO VALID POSITION', (18, 35), .65, BAD, 2)
        return
    R, opening = d[f'{stage}_rotation_matrix'][row], d[f'gripper_open_{stage}'][row]
    if bool(d[f'{stage}_action_valid'][row]) and np.isfinite(R).all() and np.isfinite(opening):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, xyz
        width = cfg['visualkpts_gripper_width_min'] + float(opening) * (
            cfg['visualkpts_gripper_width_max'] - cfg['visualkpts_gripper_width_min'])
        uv = pixel(project(geometry(T, width, cfg), d['camera_matrix']), crop)
        for a, b in ((4, 2), (4, 3), (2, 0), (3, 1)):
            line(image, uv[a], uv[b], color, 3)
        for p in uv:
            marker(image, p, color, 3)
        axes = np.vstack([xyz, xyz + .045 * R.T])
        axis_uv = pixel(project(axes, d['camera_matrix']), crop)
        for j, axis_color in enumerate(AXIS_COLORS, 1):
            line(image, axis_uv[0], axis_uv[j], axis_color, 2)
            if np.isfinite(axis_uv[j]).all() and np.max(np.abs(axis_uv[j])) < 10000:
                text(image, 'XYZ'[j - 1], tuple(np.rint(axis_uv[j] + [4, -4]).astype(int)), .4, axis_color, 2)
    else:
        text(image, 'POSITION ONLY: ACTION INVALID', (18, 35), .52, BAD, 2)
    p = pixel(project(xyz[None], d['camera_matrix'])[0], crop)
    marker(image, p, WHITE, 5)
    if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
        text(image, 'Center', tuple(np.rint(p + [8, 18]).astype(int)), .43, WHITE, 2)


def depth_image(depth):
    good = np.isfinite(depth) & (depth > 0)
    norm = np.zeros(depth.shape, dtype=np.uint8)
    norm[good] = np.rint(np.clip((depth[good] - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN), 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~good] = (15, 15, 15)
    return color


def chart(canvas, values_colors, row, time_s, rect, title, lo, hi):
    x, y, w, h = rect
    x0, y0, cw, ch = x + 53, y + 35, w - 75, h - 68
    text(canvas, title, (x + 5, y + 17), .48, WHITE)
    xx = x0 + (time_s - time_s[0]) / max(1e-6, float(time_s[-1] - time_s[0])) * cw
    for fraction in (0., .5, 1.):
        yy = round(y0 + fraction * ch)
        cv2.line(canvas, (x0, yy), (x0 + cw, yy), (68, 62, 53), 1)
        text(canvas, f'{hi - fraction * (hi - lo):.2f}', (x + 2, yy + 4), .37, MUTED)
    for values, color in values_colors:
        points = np.column_stack([xx, y0 + (hi - values) / (hi - lo) * ch])
        for a, b in zip(points, points[1:]):
            if np.isfinite([a, b]).all():
                line(canvas, a, b, color, 2, outline=False)
        marker(canvas, points[row], color, 3)
    cursor = round(xx[row])
    cv2.line(canvas, (cursor, y0 - 4), (cursor, y0 + ch + 4), WHITE, 1)
    text(canvas, f'{time_s[0]:.1f}s', (x0, y0 + ch + 22), .37, MUTED)
    text(canvas, f'{time_s[-1]:.2f}s', (x0 + cw - 62, y0 + ch + 22), .37, MUTED)


def metrics_for(d):
    z = [d[f'{key}_xyz_m'][:, 2] for key, _, _ in METHODS]
    finite = np.concatenate(z); finite = finite[np.isfinite(finite)]
    displacement = {stage: np.linalg.norm(d[f'v2_{stage}_xyz_m'] - d[f'v1_{stage}_xyz_m'], axis=1) * 1000 for stage in ('raw','smoothed')}
    finite_delta = np.concatenate(list(displacement.values())); finite_delta = finite_delta[np.isfinite(finite_delta)]
    return dict(z=z, zrange=(float(finite.min())-.025, float(finite.max())+.025), displacement=displacement,
                delta_hi=max(1., float(finite_delta.max())*1.1))


def render(rgb, depth, d, row, number, crops, cfg, metrics):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    crop, hand_crop = crops
    panel = warp(rgb, crop)
    for i, (key, label, color) in enumerate(METHODS):
        x, y = (i % 2) * PW, (i // 2) * BLOCK
        text(canvas, label, (x + 14, y + 29), .64, color, 2)
        text(canvas, f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s',
             (x + 14, y + 52), .43, MUTED)
        canvas[y+62:y+62+PH, x:x+PW] = panel
        target = canvas[y+62:y+62+PH, x:x+PW]
        draw_landmarks(target, d, row, crop)
        draw_pose(target, d, row, key, crop, color, cfg)
        xyz = d[f'{key}_xyz_m'][row]
        stage = stage_for(key)
        opening = float(d[f'gripper_open_{stage}'][row])
        text(canvas, f'XYZ [m] {xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f} | open={opening:.3f}', (x + 14, y + 538), .49, WHITE)
        if i % 2:
            cv2.line(canvas, (x, y), (x, y+BLOCK-8), (78, 69, 58), 1)
    text(canvas, 'Same row shares rotation + continuous opening. Raw fused landmarks shown in all panels; lower row includes saved smoothing.', (14, 1135), .45, WHITE)
    heat = warp(depth_image(depth), hand_crop)
    draw_landmarks(heat, d, row, hand_crop)
    canvas[1180:1360, 14:334] = cv2.resize(heat, (320, 180), interpolation=cv2.INTER_NEAREST)
    text(canvas, 'Aligned depth | raw reference bones', (14, 1165), .43, WHITE)
    text(canvas, '0.2-1.2 m; black = missing', (14, 1380), .40, MUTED)
    chart(canvas, [(metrics['z'][0], V1),(metrics['z'][1], V2)], row, d['time_s'], (365,1148,600,238), 'Raw center Z [m] | orange V1 / cyan V2', *metrics['zrange'])
    chart(canvas, [(metrics['displacement']['raw'],WHITE),(metrics['displacement']['smoothed'],(230,150,220))], row, d['time_s'], (985,1148,600,238), 'V2 - V1 distance [mm] | white raw / pink smooth', 0., metrics['delta_hi'])
    text(canvas, 'Four-anchor depth translation stays unchanged. V2 averages thumb tip/IP and index tip/DIP. No hardware TCP / pad-thickness calibration or 3D truth.', (14, 1414), .43, MUTED)
    return canvas


def load_episode(ep, data_root):
    source = ep / 'center_comparison.npz'
    with np.load(source, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    records = [json.loads(row) for row in (data_root / ep.name / 'frames.jsonl').read_text().splitlines() if row.strip()]
    n = len(records)
    np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    np.testing.assert_array_equal(d['selected_joint_ids'], [0,7,1,10])
    for key, _, _ in METHODS:
        assert d[f'{key}_xyz_m'].shape == (n,3)
    assert d['fused_selected_joints_camera_m'].shape == (n,4,3)
    return d, records


def select_cases(d, number):
    delta = np.linalg.norm(d['v2_raw_xyz_m']-d['v1_raw_xyz_m'],axis=1)
    chosen = {}
    finite = np.flatnonzero(np.isfinite(delta))
    if len(finite):
        row = int(finite[np.argmax(delta[finite])])
        chosen.setdefault(row,[]).append(f'largest raw center shift {delta[row]*1000:.1f} mm (not error)')
    opening = d['gripper_open_raw']
    for fn,label in ((np.argmin,'minimum continuous opening'),(np.argmax,'maximum continuous opening')):
        finite = np.flatnonzero(np.isfinite(opening))
        if len(finite):
            row = int(finite[fn(opening[finite])])
            chosen.setdefault(row,[]).append(label + ' (not contact ground truth)')
    return [dict(episode_number=number,row_index=row,frame_index=int(d['frame_index'][row]),
                 time_s=float(d['time_s'][row]),selection='; '.join(labels),
                 image=f'case_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg',
                 detail=f'detail_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg')
            for row,labels in sorted(chosen.items())]


def save_detail(out, case, rgb, depth, d, row):
    """Tight landmark crop without virtual-jaw geometry, to expose 14mm shift."""
    joints = project(d['fused_selected_joints_camera_m'][row],d['camera_matrix'])
    crop = fixed_crop(joints,rgb.shape,50,300)
    canvas = np.full((630,WIDTH,3),BG,np.uint8)
    for col,image in enumerate((rgb,depth_image(depth))):
        panel = warp(image,crop)
        draw_landmarks(panel,d,row,crop)
        for key,color,label in (('v1_raw',V1,'V1'),('v2_raw',V2,'V2')):
            p = pixel(project(d[f'{key}_xyz_m'][row:row+1],d['camera_matrix'])[0],crop)
            marker(panel,p,color,7)
            if np.isfinite(p).all() and np.max(np.abs(p))<10000:
                # Put definition labels on opposite sides of their nearby markers.
                shift = [-35,24] if key=='v1_raw' else [10,-14]
                text(panel,label,tuple(np.rint(p+shift).astype(int)),.55,color,2)
        canvas[75:525,col*PW:(col+1)*PW] = panel
    text(canvas,f'EP {case["episode_number"]:02d} frame {int(d["frame_index"][row]):03d} | raw center detail',(14,30),.64,WHITE,2)
    text(canvas,'Same local crop | aligned depth | not fingertip depth samples',(PW+14,30),.48,WHITE,2)
    text(canvas,'Rings: tip / previous joint. Small solid dots: distal segment midpoints.',(14,60),.45,MUTED)
    delta = d['v2_raw_xyz_m'][row]-d['v1_raw_xyz_m'][row]
    text(canvas,f'V2 - V1 [mm]: X {delta[0]*1000:+.2f}  Y {delta[1]*1000:+.2f}  Z {delta[2]*1000:+.2f} | norm {np.linalg.norm(delta)*1000:.2f}',(14,554),.58,WHITE,2)
    text(canvas,'V1 orange: fingertip midpoint. V2 cyan: mean of the four points. Shared four-anchor translation.',(14,584),.5,MUTED)
    text(canvas,'Depth black = missing. Bones are fused model projections; center shift is not calibrated pad thickness or accuracy.',(14,614),.47,MUTED)
    cv2.imwrite(str(out/case['detail']),canvas)


def write_page(out, manifest, cases):
    options = '<option value="all">全部三段</option>' + ''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources = json.dumps({str(s['number']):{'webm':s['video_webm'],'mp4':s['video']} for s in manifest['episodes']} |
                         {'all':{'webm':'wilor_four_anchor_v2_all.webm','mp4':'wilor_four_anchor_v2_all.mp4'}})
    links = ''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["detail"]}">中心局部放大</a>：{s["selection"]}</li>' for s in cases)
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WiLoR 四锚点融合 · V1 / V2夹持中心</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1600px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:85vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}img{max-width:100%}</style><main>
<h1>四锚点深度融合：指尖中心 V1 ／ 末节中心 V2</h1>
<p>左列 V1 为拇指尖与食指尖的3D中点；右列 V2 为拇指尖、拇指IP、食指尖、食指DIP四点的3D均值，即两个末节中点再求平均。上行为原始轨迹，下行为平滑轨迹。同一行两版共用 WiLoR 姿态与连续开合，每段采用同一固定 RGB 裁剪。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="wilor_four_anchor_v2_all.mp4" download>下载 MP4</a><a id="download-webm" href="wilor_four_anchor_v2_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="wilor_four_anchor_v2_all.webm" aria-label="V1指尖与V2末节中心轨迹对比"></video>
<div class="note">V2保留既有手腕＋拇指根、食指根、中指根深度融合的整体平移，只改变夹持中心定义。圆环为原始融合骨架：T-tip/T-IP是拇指尖／IP，I-tip/I-DIP是食指尖／DIP；实心小点为各末节中点，白点为各版轨迹中心。所有面板都显示同一原始骨架作为参考，平滑后的中心不要求与原始骨架严格重合。</div>
<p>下方显示对齐深度、原始中心Z和V2相对V1的中心距离。深度色域固定0.2–1.2m，黑色表示缺失，显示骨架由融合模型投影而来，不表示这些骨架点直接测到了深度。坐标为ZED左相机系、单位米；全部362帧按15fps显示，曲线用原始时间戳。</p>
<p>图示夹爪使用VisualKpts宽度5–18cm，是虚拟可视化，尚未标定实际TCP、接触垫或夹爪厚度。V2的中心偏移会随手指弯曲改变，不能将更贴合画面或更平滑当作3D更准确的证明。</p>
<p><a href="contact_sheet.jpg">代表案例</a> · <a href="wilor_four_anchor_v2_paths.png">3D路径与XYZ偏移图</a> · <a href="manifest.json">来源及完整解码验证</a> · <a href="cases.json">案例选择记录</a> · <a href="README.md">说明</a></p><ul>CASES</ul></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;document.getElementById('download-webm').href=sources[c.value].webm;v.load()}c.onchange=loadClip;v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);if(format!=='webm')loadClip();</script></html>'''
    (out/'index.html').write_text(page.replace('OPTIONS',options).replace('SOURCES',sources).replace('CASES',links),encoding='utf8')


def webm(out, manifest, ffmpeg):
    for ep in manifest['episodes']:
        source = out / ep['video']; target = source.with_suffix('.webm')
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(source),'-an',
                        '-c:v','libvpx-vp9','-deadline','good','-cpu-used','4','-row-mt','1','-tile-columns','2',
                        '-threads','8','-b:v','0','-crf','28','-pix_fmt','yuv420p',str(target)],check=True)
        ep['video_webm'] = target.name
        ep['webm_validation'] = validate_video(target,ep['frames'],ffmpeg)
    playlist = out/'concat_webm.txt'
    playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    target = out/'wilor_four_anchor_v2_all.webm'
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy',str(target)],check=True)
    manifest['combined_webm_validation'] = validate_video(target,manifest['total_frames'],ffmpeg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    ap.add_argument('--input-root',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--ffmpeg',default=str(ROOT/'preours/.env/bin/ffmpeg'))
    ap.add_argument('--cases-only',action='store_true')
    args = ap.parse_args()
    inputs = args.input_root or args.data_root/'wilor_four_anchor_v2'
    out = args.output or inputs/'preview'; out.mkdir(parents=True,exist_ok=True)
    cfg = yaml.safe_load((ROOT/'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes = sorted(p for p in inputs.glob('episode_*') if p.is_dir())
    if not episodes:
        raise ValueError(f'No V2 comparisons in {inputs}')
    summaries,cases,contact = [],[],[]
    for number,ep in enumerate(episodes,1):
        d,records = load_episode(ep,args.data_root)
        raw_ep = args.data_root/ep.name
        with np.load(raw_ep/records[0]['file'],allow_pickle=False) as z:
            crops = choose_crops(d,z['zed_left_rgb'].shape,cfg)
        metrics = metrics_for(d); chosen = select_cases(d,number)
        path = out/f'episode_{number:02d}_wilor_four_anchor_v2.mp4'
        proc = None
        if not args.cases_only:
            proc = subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo',
                '-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','pipe:0',
                '-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
        try:
            for row,record in enumerate(records):
                is_case = any(case['row_index']==row for case in chosen)
                is_poster = number==1 and row==len(records)//2
                if args.cases_only and not is_case and not is_poster:
                    continue
                with np.load(raw_ep/record['file'],allow_pickle=False) as z:
                    rgb = cv2.cvtColor(z['zed_left_rgb'],cv2.COLOR_RGB2BGR); depth = z['zed_depth_m']
                frame = render(rgb,depth,d,row,number,crops,cfg,metrics)
                if proc:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if is_poster:
                    cv2.imwrite(str(out/'poster.jpg'),frame)
                for case in chosen:
                    if case['row_index']==row:
                        canvas = np.full((HEIGHT+62,WIDTH,3),BG,np.uint8); canvas[:HEIGHT] = frame
                        text(canvas,'CASE: '+case['selection'],(14,HEIGHT+25),.47,WHITE)
                        text(canvas,'Center shift is a definition difference, not a measured accuracy error.',(14,HEIGHT+50),.46,MUTED)
                        cv2.imwrite(str(out/case['image']),canvas)
                        save_detail(out,case,rgb,depth,d,row)
                        contact.append(cv2.resize(canvas,(800,round(canvas.shape[0]*.5)),interpolation=cv2.INTER_AREA))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait()!=0:
                    raise RuntimeError('ffmpeg encoding failed')
        if hashlib.sha256((ep/'center_comparison.npz').read_bytes()).hexdigest()!=d['_source_sha256']:
            raise RuntimeError(f'Input changed during rendering: {ep}')
        summary = dict(number=number,episode=ep.name,frames=len(records),video=path.name,
                       fixed_rgb_crop_xywh=crops[0].tolist(),fixed_depth_crop_xywh=crops[1].tolist(),
                       valid_counts={key:int(np.isfinite(d[f'{key}_xyz_m']).all(axis=1).sum()) for key,_,_ in METHODS},
                       source_sha256=d['_source_sha256'])
        if not args.cases_only:
            summary['validation'] = validate_video(path,len(records),args.ffmpeg)
        summaries.append(summary); cases.extend(dict(case,episode=ep.name) for case in chosen)
        print(f'{ep.name}: cases saved' if args.cases_only else f'{ep.name}: {len(records)} frames rendered',flush=True)
    if contact:
        if len(contact)%2: contact.append(np.full_like(contact[0],BG))
        cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack([np.hstack(contact[i:i+2]) for i in range(0,len(contact),2)]))
    (out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    if args.cases_only:
        return
    playlist = out/'concat.txt'; playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined = out/'wilor_four_anchor_v2_all.mp4'
    subprocess.run([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy','-movflags','+faststart',str(combined)],check=True)
    total = sum(ep['frames'] for ep in summaries)
    manifest = dict(total_frames=total,playback_fps=FPS,episodes=summaries,
        note='V1 fingertip center versus V2 distal-segment center. Each row shares rotation and continuous opening; four-anchor translation unchanged. Display-only gripper, no calibrated pad thickness or 3D ground truth.',
        depth_display_range_m=[DEPTH_MIN,DEPTH_MAX],combined_validation=validate_video(combined,total,args.ffmpeg))
    webm(out,manifest,args.ffmpeg)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for suffix in ('.png','.pdf'):
        scientific = inputs/('wilor_four_anchor_v2_paths'+suffix)
        if scientific.exists():
            shutil.copy2(scientific,out/scientific.name)
    write_page(out,manifest,cases)
    (out/'README.md').write_text('''# 四锚点融合 V1 / V2 夹持中心对照

四面板左列V1两指尖中心，右列V2两末节中心；上原始，下平滑，同一行姿态与连续开合完全共用。V2采用WiLoR MPS21索引[0,7,1,10]（拇指尖/IP、食指尖/DIP）均值。四锚点深度融合整体平移沿用；不重新估计模型，不按0/1开合切换中心。

全部面板显示相同的原始融合骨架作参考，圆环为四点，实心小点为两个末节中点，白点为真实投影轨迹中心；平滑中心可与原始骨架不重合。每段固定RGB和手部深度裁剪，深度黑色为缺失，显示色域0.2–1.2m；投影骨架不代表该点直接有深度测量。

夹爪图示5–18cm采用VisualKpts配置，仅用于显示，未标定硬件TCP、接触垫或厚度。ZED左相机坐标，米，无3D真值；中心距离是定义差异，不是精度误差。V2随末节弯曲变化，其运动速度和加速度应结合真机映射评估。

362帧按15fps显示，曲线采用原始时间戳，分段和合并MP4/WebM均完整解码计帧；manifest记录源NPZ SHA256、固定裁剪和验证。案例含每段最大位移、开合极值，均非接触真值。
''',encoding='utf8')
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    main()
