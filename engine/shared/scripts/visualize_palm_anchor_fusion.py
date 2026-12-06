#!/usr/bin/env python3
"""Render palm-anchor depth translation with shared raw WiLoR rotation/opening.

Only saved XYZ values are compared. All columns share the same RGB frame,
episode-fixed crop, rotation and jaw command. Invalid positions stay missing.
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
from visualize_continuous_gripper import geometry, line, project, text, AXIS_COLORS
from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, PW, PH, FPS = 1920, 1120, 640, 360, 15
BG, WHITE, MUTED = (26, 22, 18), (243, 244, 242), (180, 174, 159)
BAD, INLIER, OUTLIER = (85, 85, 248), (115, 230, 100), (60, 165, 250)
METHODS = [('baseline', 'Existing depth fusion | raw XYZ', (70, 166, 250)),
           ('multi', '6 palm anchors | raw XYZ', (207, 222, 63)),
           ('smooth', '6 palm anchors | XYZ smoothed only', (220, 158, 231))]
ANCHOR_LABELS = ('W', 'T', 'I', 'M', 'R', 'P')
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


def choose_crops(d, shape, cfg):
    hand = d['anchor_uv_px'].reshape(-1, 2)
    hand = hand[np.isfinite(hand).all(axis=1)]
    points = [hand]
    for key, _, _ in METHODS:
        for row in np.flatnonzero(d[f'{key}_valid']):
            R = d['orientation_matrix'][row]
            if not np.isfinite(R).all():
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, d[f'{key}_xyz_m'][row]
            uv = project(geometry(T, cfg['visualkpts_gripper_width_max'], cfg), d['camera_matrix'])
            if np.isfinite(uv).all() and np.max(np.abs(uv)) < 5000:
                points.append(uv)
    return fixed_crop(np.concatenate(points), shape, 70, 800), fixed_crop(hand, shape, 75, 480)


def warp(image, crop):
    M = np.array([[PW / crop[2], 0, -crop[0] * PW / crop[2]],
                  [0, PH / crop[3], -crop[1] * PH / crop[3]]], dtype=np.float32)
    return cv2.warpAffine(image, M, (PW, PH), flags=cv2.INTER_NEAREST)


def anchor_color(d, row, j):
    if bool(d['anchor_inlier'][row, j]):
        return INLIER
    return OUTLIER if bool(d['anchor_depth_valid'][row, j]) else BAD


def draw_anchors(image, d, row, crop, boxes=True):
    for j, uv in enumerate(d['anchor_uv_px'][row]):
        if not np.isfinite(uv).all():
            continue
        color = anchor_color(d, row, j)
        p = pixel(uv, crop)
        marker(image, p, color, 3, not bool(d['anchor_inlier'][row, j]))
        if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
            text(image, ANCHOR_LABELS[j], tuple(np.rint(p + [6, -6]).astype(int)), .39, color, 2)
        if boxes:
            a, b = pixel(np.stack([np.rint(uv) - 3.5, np.rint(uv) + 3.5]), crop)
            if np.max(np.abs([a, b])) < 10000:
                cv2.rectangle(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 1)


def draw_pose(image, d, row, key, crop, color, cfg):
    if not bool(d[f'{key}_valid'][row]):
        text(image, 'NO ACCEPTED POSITION', (20, 35), .66, BAD, 2)
        return
    xyz, R = d[f'{key}_xyz_m'][row], d['orientation_matrix'][row]
    if np.isfinite(R).all() and np.isfinite(d['gripper_open_fraction'][row]):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, xyz
        width = cfg['visualkpts_gripper_width_min'] + float(d['gripper_open_fraction'][row]) * (
            cfg['visualkpts_gripper_width_max'] - cfg['visualkpts_gripper_width_min'])
        uv = pixel(project(geometry(T, width, cfg), d['camera_matrix']), crop)
        for a, b in ((4, 2), (4, 3), (2, 0), (3, 1)):
            line(image, uv[a], uv[b], color, 3)
        for p in uv:
            marker(image, p, color, 3)
        axes = np.vstack([xyz, xyz + .05 * R.T])
        axis_uv = pixel(project(axes, d['camera_matrix']), crop)
        for j, axis_color in enumerate(AXIS_COLORS, 1):
            line(image, axis_uv[0], axis_uv[j], axis_color, 2)
            if np.isfinite(axis_uv[j]).all() and np.max(np.abs(axis_uv[j])) < 10000:
                text(image, 'XYZ'[j - 1], tuple(np.rint(axis_uv[j] + [4, -4]).astype(int)), .43, axis_color, 2)
    else:
        text(image, 'POSITION ONLY: SHARED ROTATION INVALID', (12, 35), .44, BAD, 2)
    uv = pixel(project(xyz[None], d['camera_matrix'])[0], crop)
    marker(image, uv, WHITE, 5)
    if np.isfinite(uv).all() and np.max(np.abs(uv)) < 10000:
        text(image, 'TCP', tuple(np.rint(uv + [8, 18]).astype(int)), .44, WHITE, 2)


def depth_image(depth):
    good = np.isfinite(depth) & (depth > 0)
    norm = np.zeros(depth.shape, dtype=np.uint8)
    norm[good] = np.rint(np.clip((depth[good] - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN), 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~good] = (15, 15, 15)
    return color


def chart(canvas, values_list, row, time_s, x, title, lo, hi):
    x0, y0, w, h = x + 64, 778, 551, 227
    text(canvas, title, (x + 18, 742), .58, WHITE, 1)
    t = (time_s - time_s[0]) / max(1e-6, float(time_s[-1] - time_s[0]))
    xx = x0 + t * w
    for fraction in (0., .5, 1.):
        yy = round(y0 + fraction * h)
        cv2.line(canvas, (x0, yy), (x0 + w, yy), (68, 62, 53), 1)
        text(canvas, f'{hi - fraction * (hi - lo):.2f}', (x + 5, yy + 5), .41, MUTED)
    for values, (_, _, color) in zip(values_list, METHODS):
        yy = y0 + (hi - values) / (hi - lo) * h
        points = np.column_stack([xx, yy])
        for a, b in zip(points, points[1:]):
            if np.isfinite([a, b]).all():
                line(canvas, a, b, color, 2, outline=False)
        marker(canvas, points[row], color, 3)
    cursor = round(xx[row])
    cv2.line(canvas, (cursor, y0 - 6), (cursor, y0 + h + 6), WHITE, 1)
    text(canvas, f'{time_s[0]:.1f}s', (x0, y0 + h + 24), .42, MUTED)
    text(canvas, f'{time_s[-1]:.2f}s', (x0 + w - 62, y0 + h + 24), .42, MUTED)


def metrics_for(d):
    depths, steps = [], []
    for key, _, _ in METHODS:
        xyz = d[f'{key}_xyz_m'].astype(float).copy()
        good = d[f'{key}_valid'].astype(bool) & np.isfinite(xyz).all(axis=1)
        xyz[~good] = np.nan
        depths.append(xyz[:, 2])
        distance = np.full(len(xyz), np.nan)
        dt = np.diff(d['time_s'])
        pair_good = good[:-1] & good[1:] & (dt > 0) & (dt <= .2)
        distance[1:][pair_good] = np.linalg.norm(np.diff(xyz, axis=0)[pair_good], axis=1) * 1000
        steps.append(distance)
    finite_z = np.concatenate(depths)
    finite_z = finite_z[np.isfinite(finite_z)]
    lo = max(0., float(finite_z.min()) - .03) if len(finite_z) else 0.
    hi = float(finite_z.max()) + .03 if len(finite_z) else 1.
    finite_step = np.concatenate(steps)
    finite_step = finite_step[np.isfinite(finite_step)]
    return dict(depths=depths, steps=steps, zrange=(lo, hi),
                step_hi=max(1., float(finite_step.max()) * 1.08) if len(finite_step) else 1.)


def render(rgb, depth, d, row, number, crops, cfg, metrics):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    crop, hand_crop = crops
    panel = warp(rgb, crop)
    local_count = int(d['anchor_depth_valid'][row].sum())
    inlier_count = int(d['anchor_inlier'][row].sum())
    for col, (key, label, color) in enumerate(METHODS):
        x = col * PW
        canvas[88:448, x:x + PW] = panel
        target = canvas[88:448, x:x + PW]
        draw_pose(target, d, row, key, crop, color, cfg)
        draw_anchors(target, d, row, crop)
        if bool(d[f'{key}_valid'][row]):
            marker(target, pixel(project(d[f'{key}_xyz_m'][row:row+1], d['camera_matrix'])[0], crop), WHITE, 4)
        text(canvas, label, (x + 16, 32), .62, color, 2)
        subtitle = (f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s'
                    if col == 0 else 'Same RGB / fixed crop / raw rotation / opening')
        text(canvas, subtitle, (x + 16, 64), .45, MUTED)
        valid = bool(d[f'{key}_valid'][row])
        text(canvas, 'POSITION ACCEPTED' if valid else 'POSITION INVALID | no fallback', (x + 16, 480), .61, color if valid else BAD, 2)
        xyz = d[f'{key}_xyz_m'][row]
        text(canvas, f'XYZ [m] {xyz[0]:+.3f}  {xyz[1]:+.3f}  {xyz[2]:+.3f}' if valid else 'XYZ [m] --  --  --', (x + 16, 514), .57, WHITE)
        step = metrics['steps'][col][row]
        text(canvas, f'Adjacent step: {step:.1f} mm' if np.isfinite(step) else 'Adjacent step: unavailable across gap', (x + 16, 547), .52, MUTED)
        if key == 'baseline':
            text(canvas, 'Original Sapiens2 + depth fused position', (x + 16, 580), .49, MUTED)
            text(canvas, 'Raw position / no new temporal smoothing', (x + 16, 610), .48, MUTED)
        else:
            text(canvas, f'Local pass: {local_count}/6 | offset inliers: {inlier_count}/6', (x + 16, 580), .51, MUTED)
            q = float(d['quality_confidence'][row])
            text(canvas, f'Fit score: {q:.3f} (not accuracy probability)' if np.isfinite(q) else 'Fit score: unavailable (position invalid)', (x + 16, 610), .46, MUTED)
        if col:
            cv2.line(canvas, (x, 0), (x, 625), (78, 69, 58), 1)
    text(canvas, '6 anchors: W wrist; T/I/M/R/P finger MCPs | green offset inlier; orange offset rejected; red invalid', (18, 651), .52, WHITE)
    text(canvas, f'Shared raw WiLoR orientation and opening ({float(d["gripper_open_fraction"][row]):.3f}). Right column smooths XYZ only; missing frames remain missing.', (18, 684), .50, MUTED)
    heat = warp(depth_image(depth), hand_crop)
    draw_anchors(heat, d, row, hand_crop)
    canvas[758:1018, 18:480] = cv2.resize(heat, (462, 260), interpolation=cv2.INTER_NEAREST)
    text(canvas, 'Aligned ZED depth | fixed hand crop', (18, 742), .56, WHITE)
    gradient = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 22, axis=1)
    canvas[759:1015, 497:519] = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    text(canvas, f'{DEPTH_MIN:.1f}m', (526, 772), .47, MUTED)
    text(canvas, f'{DEPTH_MAX:.1f}m', (526, 1013), .47, MUTED)
    text(canvas, 'Black: missing | 7x7 boxes at anchor pixels', (18, 1043), .44, MUTED)
    chart(canvas, metrics['depths'], row, d['time_s'], 640, 'TCP Z [m] | gaps retained', *metrics['zrange'])
    chart(canvas, metrics['steps'], row, d['time_s'], 1280, 'Adjacent XYZ step [mm]', 0., metrics['step_hi'])
    text(canvas, 'Depth anchors set global translation; relative fingertip shape, rotation and continuous opening stay from WiLoR. No 3D ground truth.', (18, 1080), .51, MUTED)
    text(canvas, 'Multiple anchors can agree on the wrong visible surface. Inspect RGB/depth boxes; a lower motion step is not proof of higher accuracy.', (18, 1108), .51, MUTED)
    return canvas


def load_episode(ep, data_root):
    source = ep / 'palm_anchor_fusion.npz'
    with np.load(source, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    d['smooth_xyz_m'] = d['multi_xyz_smoothed_m']
    d['smooth_valid'] = d['multi_valid']
    records = [json.loads(row) for row in (data_root / ep.name / 'frames.jsonl').read_text().splitlines() if row.strip()]
    n = len(records)
    np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
    if 'zed_image_timestamp_ns' in d:
        np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    for key, _, _ in METHODS:
        assert d[f'{key}_xyz_m'].shape == (n, 3)
        assert d[f'{key}_valid'].shape == (n,)
        assert np.isfinite(d[f'{key}_xyz_m'][d[f'{key}_valid']]).all()
        assert np.isnan(d[f'{key}_xyz_m'][~d[f'{key}_valid']]).all()
    assert d['anchor_uv_px'].shape == (n, 6, 2)
    return d, records


def select_cases(d, number):
    chosen = {}
    good = d['multi_valid'].astype(bool) & d['baseline_valid'].astype(bool)
    delta = np.linalg.norm(d['multi_xyz_m'] - d['baseline_xyz_m'], axis=1)
    good &= np.isfinite(delta)
    if good.any():
        row = int(np.nanargmax(np.where(good, delta, np.nan)))
        chosen.setdefault(row, []).append(f'largest raw XYZ disagreement: {delta[row]*1000:.1f} mm (not error)')
    bad = np.flatnonzero(~d['multi_valid'].astype(bool))
    if len(bad):
        chosen.setdefault(int(bad[len(bad)//2]), []).append('multi-anchor invalid (middle invalid frame)')
    else:
        candidates = np.flatnonzero(np.any(d['anchor_depth_valid'] & ~d['anchor_inlier'], axis=1))
        if len(candidates):
            row = int(candidates[np.argmax((d['anchor_depth_valid'] & ~d['anchor_inlier']).sum(axis=1)[candidates])])
            chosen.setdefault(row, []).append('most rejected local-pass anchors')
        candidates = np.flatnonzero(d['multi_valid'])
        if len(candidates):
            row = int(candidates[np.argmin(d['quality_confidence'][candidates])])
            chosen.setdefault(row, []).append('lowest accepted fit score')
    for frame_index, phase in {1: ((91, 'open'), (47, 'closed')),
                               2: ((117, 'open'), (71, 'closed')),
                               3: ((133, 'open'), (81, 'closed'))}.get(number, ()):
        rows = np.flatnonzero(d['frame_index'] == frame_index)
        if len(rows):
            chosen.setdefault(int(rows[0]), []).append(f'{phase} RGB/depth review representative (not contact annotation)')
    return [dict(episode_number=number, row_index=row, frame_index=int(d['frame_index'][row]),
                 time_s=float(d['time_s'][row]), selection='; '.join(labels),
                 image=f'case_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg',
                 depth_detail=f'depth_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg')
            for row, labels in sorted(chosen.items())]


def save_depth_detail(out, case, rgb, depth, d, row):
    crop = fixed_crop(d['anchor_uv_px'][row], rgb.shape, 80, 440)
    h = PH + 305
    canvas = np.full((h, 2 * PW, 3), BG, np.uint8)
    for col, image in enumerate((rgb, depth_image(depth))):
        panel = warp(image, crop)
        draw_anchors(panel, d, row, crop)
        canvas[80:80 + PH, col * PW:(col + 1) * PW] = panel
    text(canvas, f'EP {case["episode_number"]:02d} frame {int(d["frame_index"][row]):03d} | RGB anchors', (18, 31), .66, WHITE, 2)
    text(canvas, 'Aligned ZED depth | same crop', (PW + 18, 31), .66, WHITE, 2)
    text(canvas, 'Green offset inlier | orange offset rejected | red invalid', (18, 62), .43, MUTED)
    text(canvas, 'Fixed colors 0.2-1.2 m | black = missing', (PW + 18, 62), .49, MUTED)
    zbase, zraw, zsmooth = (d[f'{key}_xyz_m'][row,2] for key, _, _ in METHODS)
    text(canvas, f'TCP Z [m]: fusion {zbase:.3f} | multi raw {zraw:.3f} | multi XYZ smooth {zsmooth:.3f}', (18, PH + 109), .55, WHITE, 2)
    text(canvas, f'Local valid {int(d["anchor_depth_valid"][row].sum())}/6 | offset inliers {int(d["anchor_inlier"][row].sum())}/6 | fit score {float(d["quality_confidence"][row]):.3f}', (18, PH + 138), .52, WHITE)
    for j in range(6):
        col, jj = j // 3, j % 3
        z = d['anchor_depth_m'][row, j]
        r = d['anchor_residual_m'][row, j]
        count = int(d['anchor_count'][row,j])
        status = str(d['anchor_status'][row,j])
        accepted = 'inlier' if d['anchor_inlier'][row,j] else 'not used'
        msg = f'{ANCHOR_LABELS[j]}  Z={z:.3f}m n={count:02d} r={r*1000:.1f}mm | {status} / {accepted}'
        text(canvas, msg, (18 + col * PW, PH + 173 + 28*jj), .43, anchor_color(d,row,j))
    text(canvas, 'Visible-surface consistency does not establish anatomical hand depth; these cases are review observations, not ground truth.', (18, h-14), .47, MUTED)
    cv2.imwrite(str(out / case['depth_detail']), canvas)


def write_page(out, manifest, cases):
    options = '<option value="all">全部三段</option>' + ''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources = json.dumps({str(s['number']): {'webm': s['video_webm'], 'mp4': s['video']} for s in manifest['episodes']} |
                         {'all': {'webm': 'palm_anchor_fusion_all.webm', 'mp4': 'palm_anchor_fusion_all.mp4'}})
    links = ''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["depth_detail"]}">RGB/深度局部放大</a>：{s["selection"]}</li>' for s in cases)
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>掌部多点深度＋WiLoR位置对比</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1700px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:78vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}</style><main>
<h1>掌部六锚点深度校正 WiLoR 整体位置：原始／平滑对比</h1>
<p>左：原有 Sapiens2＋深度融合位置；中：Sapiens2 估计手腕和五个指根的 2D，每点取 7×7 深度中位数反投影到3D，从各点与 WiLoR 对应点的位置差中剔除异常并求整体平移，再用 WiLoR 两指尖相对几何得到夹持中点；右：仅对新版 XYZ 进行时间平滑。三列共享原始 RGB、每段固定裁剪、WiLoR 原始朝向和连续开合，姿态和开合没有新增平滑。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="palm_anchor_fusion_all.mp4" download>下载 MP4</a><a id="download-webm" href="palm_anchor_fusion_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="palm_anchor_fusion_all.webm" aria-label="掌部多点深度校正WiLoR位置对比"></video>
<div class="note">绿色为与整体平移一致的候选锚点（不足三点时仍不输出位置）；橙色为局部深度通过、但与整体平移不一致的异常点；红色为深度或2D无效。W 为手腕，T/I/M/R/P 为拇指／食指／中指／无名指／小指的指根。深度不足的帧保持缺失，不回退、不插值、不绘伪造TCP；平滑也不补缺失。数值一致仍可能共同采到物体或背景，Fit score 是启发式一致性指标，不是准确率或概率。</div>
<p>左下为每段固定手部裁剪的对齐 ZED 深度，黑色是深度缺失，色域固定为 0.2–1.2 m（只在显示时截断）。采样框为 7×7。白点表示各自 TCP 的真实投影，投影贴合和曲线平滑都不能证明3D更准确，应结合锚点区域、Z／XYZ和有效帧检查。本数据没有3D真值。</p>
<p>图示夹爪宽度 5–18 cm 为 VisualKpts 可视化配置，不是硬件标定值。坐标为 ZED 左相机系、单位米。全部 362 帧按 15 fps 显示，曲线采用原始时间戳。</p>
<p><a href="contact_sheet.jpg">代表性案例总览</a> · <a href="manifest.json">来源与完整解码记录</a> · <a href="cases.json">案例选择记录</a> · <a href="README.md">说明</a></p><ul>CASES</ul></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;document.getElementById('download-webm').href=sources[c.value].webm;v.load()}c.onchange=loadClip;v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);if(format!=='webm')loadClip();</script></html>'''
    (out / 'index.html').write_text(page.replace('OPTIONS', options).replace('SOURCES', sources).replace('CASES', links), encoding='utf8')


def webm(out, manifest, ffmpeg):
    for ep in manifest['episodes']:
        source = out / ep['video']
        target = source.with_suffix('.webm')
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source), '-an',
            '-c:v', 'libvpx-vp9', '-deadline', 'good', '-cpu-used', '4', '-row-mt', '1', '-tile-columns', '2',
            '-threads', '8', '-b:v', '0', '-crf', '28', '-pix_fmt', 'yuv420p', str(target)], check=True)
        ep['video_webm'] = target.name
        ep['webm_validation'] = validate_video(target, ep['frames'], ffmpeg)
    playlist = out / 'concat_webm.txt'
    playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    target = out / 'palm_anchor_fusion_all.webm'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy', str(target)], check=True)
    manifest['combined_webm_validation'] = validate_video(target, manifest['total_frames'], ffmpeg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--input-root', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--ffmpeg', default=str(ROOT / 'preours/.env/bin/ffmpeg'))
    ap.add_argument('--cases-only', action='store_true', help='Render diagnostic stills without video encoding')
    args = ap.parse_args()
    inputs = args.input_root or args.data_root / 'palm_anchor_fusion'
    out = args.output or inputs / 'preview'
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / 'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes = sorted(p for p in inputs.glob('episode_*') if p.is_dir())
    if not episodes:
        raise ValueError(f'No fusion inputs in {inputs}')
    summaries, cases, contact = [], [], []
    for number, ep in enumerate(episodes, 1):
        d, records = load_episode(ep, args.data_root)
        raw_ep = args.data_root / ep.name
        with np.load(raw_ep / records[0]['file'], allow_pickle=False) as z:
            crops = choose_crops(d, z['zed_left_rgb'].shape, cfg)
        metrics = metrics_for(d)
        chosen = select_cases(d, number)
        path = out / f'episode_{number:02d}_palm_anchor_fusion.mp4'
        proc = None
        if not args.cases_only:
            proc = subprocess.Popen([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0',
                '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        try:
            for row, record in enumerate(records):
                is_case = any(case['row_index'] == row for case in chosen)
                is_poster = number == 1 and row == len(records)//2
                if args.cases_only and not is_case and not is_poster:
                    continue
                with np.load(raw_ep / record['file'], allow_pickle=False) as z:
                    rgb = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                    depth = z['zed_depth_m']
                frame = render(rgb, depth, d, row, number, crops, cfg, metrics)
                if proc:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if is_poster:
                    cv2.imwrite(str(out / 'poster.jpg'), frame)
                for case in chosen:
                    if case['row_index'] == row:
                        canvas = np.full((HEIGHT + 70, WIDTH, 3), BG, np.uint8)
                        canvas[:HEIGHT] = frame
                        text(canvas, 'CASE SELECTION: ' + case['selection'], (18, HEIGHT + 29), .52, WHITE)
                        text(canvas, 'Largest disagreement is not largest error. Invalid frames retain missing positions.', (18, HEIGHT + 56), .49, MUTED)
                        cv2.imwrite(str(out / case['image']), canvas)
                        save_depth_detail(out, case, rgb, depth, d, row)
                        contact.append(cv2.resize(canvas, (1440, round(canvas.shape[0]*.75)), interpolation=cv2.INTER_AREA))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError('ffmpeg encoding failed')
        if hashlib.sha256((ep / 'palm_anchor_fusion.npz').read_bytes()).hexdigest() != d['_source_sha256']:
            raise RuntimeError(f'Input changed during rendering: {ep}')
        summary = dict(number=number, episode=ep.name, frames=len(records), video=path.name,
            fixed_rgb_crop_xywh=crops[0].tolist(), fixed_depth_crop_xywh=crops[1].tolist(),
            valid_counts={key: int(d[f'{key}_valid'].sum()) for key, _, _ in METHODS},
            source_sha256=d['_source_sha256'])
        if not args.cases_only:
            summary['validation'] = validate_video(path, len(records), args.ffmpeg)
        summaries.append(summary)
        cases.extend(dict(case, episode=ep.name) for case in chosen)
        print(f'{ep.name}: diagnostic stills saved' if args.cases_only else f'{ep.name}: {len(records)} frames rendered', flush=True)
    if contact:
        cv2.imwrite(str(out / 'contact_sheet.jpg'), np.vstack(contact))
    (out / 'cases.json').write_text(json.dumps(cases, indent=2)+'\n')
    if args.cases_only:
        return
    playlist = out / 'concat.txt'
    playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined = out / 'palm_anchor_fusion_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    total = sum(ep['frames'] for ep in summaries)
    manifest = dict(total_frames=total, playback_fps=FPS, episodes=summaries,
        note='Common raw WiLoR rotation/opening; six palm anchors robustly shift model XYZ. Right column smooths XYZ only. Invalid frames remain missing. Fit score is not accuracy probability.',
        depth_display_range_m=[DEPTH_MIN, DEPTH_MAX], combined_validation=validate_video(combined,total,args.ffmpeg))
    webm(out, manifest, args.ffmpeg)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    write_page(out, manifest, cases)
    (out / 'README.md').write_text('''# 掌部六锚点深度校正 WiLoR 位置

三列为原有融合原始XYZ、新版掌部六锚点XYZ、新版仅XYZ平滑。三列共享原始WiLoR旋转矩阵和连续开合；只改变位置，不重新推理。

每段固定同一RGB裁剪，另有固定手区深度裁剪；色域0.2–1.2米，黑色为无效深度。采样框7×7，W为腕、T/I/M/R/P为五指指根；绿色为平移一致候选点（不足三点仍不输出位置），橙色为局部深度通过但整体平移不一致，红色无效。每帧显示本地点数、inlier数与fit score。该分数是启发式一致性指标，不是准确概率。

无效轨迹保留NaN，不回退、不插值；仅XYZ平滑也不补缺失。相邻步长不跨无效或>0.2s间隔。数值一致仍可能共同采到物体/背景，无3D真值，不能按平滑或RGB贴合判断精度。夹爪图示5–18cm来自VisualKpts显示配置，不是硬件标定。

全部362帧15fps，分段及合并均有MP4和VP9 WebM，并通过完整解码计帧；manifest记录源NPZ SHA256、固定裁剪、有效帧及视频核验。cases含每段最大分歧、无效/异常点或最低fit-score、开闭代表帧，供目视审查。
''', encoding='utf8')
    print(f'Completed: {out}',flush=True)


if __name__ == '__main__':
    main()
