#!/usr/bin/env python3
"""Compare fusion with the average of independently lifted fingertip points.

All columns use the same image, fixed episode crop, orientation, and opening.
Direct estimates have no fallback. A valid depth is a numerical observation of
the visible surface, not evidence that the pixel belongs to the hand.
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
BAD, THUMB, INDEX, MID = (85, 85, 248), (65, 160, 254), (242, 145, 60), (240, 233, 85)
METHODS = [('baseline', 'Existing depth fusion', (70, 166, 250)),
           ('center', 'Each tip: single pixel -> 3D average', (220, 158, 231)),
           ('patch', 'Each tip: 7x7 median -> 3D average', (207, 222, 63))]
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
    hand = np.concatenate([d[k] for k in ('uv_thumb_px', 'uv_index_px', 'uv_midpoint_px')])
    visible_hand = hand[np.isfinite(hand).all(axis=1)]
    points = [visible_hand]
    for key, _, _ in METHODS:
        for row in np.flatnonzero(d[f'{key}_valid']):
            R = d['orientation_matrix'][row]
            if not np.isfinite(R).all():
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, d[f'{key}_xyz_m'][row]
            pts = project(geometry(T, cfg['visualkpts_gripper_width_max'], cfg), d['camera_matrix'])
            if np.isfinite(pts).all() and np.max(np.abs(pts)) < 5000:
                points.append(pts)
    return (fixed_crop(np.concatenate(points), shape, 70, 800),
            fixed_crop(visible_hand, shape, 75, 480))


def warp(image, crop):
    M = np.array([[PW / crop[2], 0, -crop[0] * PW / crop[2]],
                  [0, PH / crop[3], -crop[1] * PH / crop[3]]], dtype=np.float32)
    return cv2.warpAffine(image, M, (PW, PH), flags=cv2.INTER_NEAREST)


def draw_2d(image, d, row, crop):
    uv = pixel(np.stack([d['uv_thumb_px'][row], d['uv_index_px'][row], d['uv_midpoint_px'][row]]), crop)
    line(image, uv[0], uv[1], (210, 210, 210), 1)
    for p, color, label, offset in zip(uv, (THUMB, INDEX, MID), ('T', 'I', 'M'),
                                      ((-15, -8), (8, -7), (-17, 18))):
        if label == 'M' and np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
            cv2.circle(image, tuple(np.rint(p).astype(int)), 8, MID, 1, cv2.LINE_AA)
        else:
            marker(image, p, color, 4)
        if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
            text(image, label, tuple(np.rint(p + offset).astype(int)), .43, color, 1)


def draw_tip_windows(image, d, row, crop):
    """Show both depth sampling patches; the arithmetic 2D midpoint is unused."""
    for name, color in (('thumb', THUMB), ('index', INDEX)):
        uv = d[f'uv_{name}_px'][row]
        if not np.isfinite(uv).all():
            continue
        a, b = pixel(np.stack([np.rint(uv) - 3.5, np.rint(uv) + 3.5]), crop)
        if np.max(np.abs([a, b])) < 10000:
            cv2.rectangle(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 1)


def draw_pose(image, d, row, key, crop, color, cfg):
    if not bool(d[f'{key}_valid'][row]):
        text(image, 'NO ACCEPTED POSITION', (20, 35), .66, BAD, 2)
        return
    xyz, R = d[f'{key}_xyz_m'][row], d['orientation_matrix'][row]
    center_uv = pixel(project(xyz[None], d['camera_matrix'])[0], crop)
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
    marker(image, center_uv, WHITE, 5)
    if np.isfinite(center_uv).all() and np.max(np.abs(center_uv)) < 10000:
        text(image, 'TCP', tuple(np.rint(center_uv + [8, 18]).astype(int)), .44, WHITE, 2)


def depth_image(depth):
    good = np.isfinite(depth) & (depth > 0)
    norm = np.zeros(depth.shape, dtype=np.uint8)
    norm[good] = np.rint(np.clip((depth[good] - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN), 0, 1) * 255).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~good] = (15, 15, 15)
    return color


def chart(canvas, metrics, row, time_s, x, title, lo, hi):
    x0, y0, w, h = x + 64, 778, 551, 227
    text(canvas, title, (x + 18, 742), .60, WHITE, 1)
    t = (time_s - time_s[0]) / max(1e-6, float(time_s[-1] - time_s[0]))
    xx = x0 + t * w
    for fraction in (0., .5, 1.):
        yy = round(y0 + fraction * h)
        cv2.line(canvas, (x0, yy), (x0 + w, yy), (68, 62, 53), 1)
        text(canvas, f'{hi - fraction * (hi - lo):.2f}', (x + 5, yy + 5), .41, MUTED)
    for values, (_, _, color) in zip(metrics, METHODS):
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
        delta = d[f'{key}_step_m'].astype(float).copy() * 1000
        delta[~d[f'{key}_step_valid'].astype(bool)] = np.nan
        steps.append(delta)
    finite_z = np.concatenate(depths)
    finite_z = finite_z[np.isfinite(finite_z)]
    lo = max(0., float(finite_z.min()) - .03) if len(finite_z) else 0.
    hi = float(finite_z.max()) + .03 if len(finite_z) else 1.
    finite_step = np.concatenate(steps)
    finite_step = finite_step[np.isfinite(finite_step)]
    step_hi = max(1., float(finite_step.max()) * 1.08) if len(finite_step) else 1.
    return dict(depths=depths, steps=steps, zrange=(lo, hi), step_hi=step_hi)


def value_string(value):
    return f'{float(value):.3f} m' if np.isfinite(value) else 'missing/nonfinite'


def render(rgb, depth, d, row, number, crops, cfg, metrics):
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    crop, hand_crop = crops
    panel = warp(rgb, crop)
    for col, (key, label, color) in enumerate(METHODS):
        x = col * PW
        canvas[88:448, x:x + PW] = panel
        target = canvas[88:448, x:x + PW]
        draw_pose(target, d, row, key, crop, color, cfg)
        draw_2d(target, d, row, crop)
        # Different tip depths move the projection of the 3D average away from
        # the arithmetic 2D midpoint. The white TCP must remain visible.
        if bool(d[f'{key}_valid'][row]):
            tcp = pixel(project(d[f'{key}_xyz_m'][row:row + 1], d['camera_matrix'])[0], crop)
            marker(target, tcp, WHITE, 4)
        text(canvas, label, (x + 16, 32), .65, color, 2)
        subtitle = (f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s'
                    if col == 0 else 'Same RGB / fixed crop / orientation / opening')
        text(canvas, subtitle, (x + 16, 64), .47, MUTED)
        valid = bool(d[f'{key}_valid'][row])
        status_title = ('FUSED POSITION AVAILABLE' if key == 'baseline' else 'BOTH TIP SAMPLES ACCEPTED') if valid else 'POSITION INVALID | no fallback'
        text(canvas, status_title, (x + 16, 480), .59, color if valid else BAD, 2)
        xyz = d[f'{key}_xyz_m'][row]
        msg = f'XYZ [m] {xyz[0]:+.3f}  {xyz[1]:+.3f}  {xyz[2]:+.3f}' if valid else 'XYZ [m] --  --  --'
        text(canvas, msg, (x + 16, 514), .57, WHITE)
        step = metrics['steps'][col][row]
        text(canvas, f'Adjacent step: {step:.1f} mm' if np.isfinite(step) else 'Adjacent step: unavailable across gap', (x + 16, 547), .53, MUTED)
        if key == 'baseline':
            text(canvas, 'Original Sapiens2 + depth fused position', (x + 16, 580), .49, MUTED)
            text(canvas, 'Raw position / no new temporal smoothing', (x + 16, 610), .48, MUTED)
        else:
            zt, zi = d[f'{key}_thumb_depth_m'][row], d[f'{key}_index_depth_m'][row]
            text(canvas, f'T depth: {value_string(zt)} | I: {value_string(zi)}', (x + 16, 580), .46, MUTED)
            st, si = str(d[f'{key}_thumb_status'][row]), str(d[f'{key}_index_status'][row])
            text(canvas, f'T: {st} | I: {si}', (x + 16, 610), .40, MUTED if valid else BAD)
        if col:
            cv2.line(canvas, (x, 0), (x, 625), (78, 69, 58), 1)
    text(canvas, 'T = thumb  I = index  M = 2D midpoint (not sampled)  |  white TCP = projected 3D average  |  no fallback', (18, 651), .53, WHITE)
    text(canvas, f'Shared raw WiLoR orientation and opening ({float(d["gripper_open_fraction"][row]):.3f}). Display gripper width 5-18 cm is not calibrated hardware.', (18, 684), .53, MUTED)
    # Heatmap uses its own episode-fixed hand region for easier depth inspection.
    heat = warp(depth_image(depth), hand_crop)
    draw_2d(heat, d, row, hand_crop)
    draw_tip_windows(heat, d, row, hand_crop)
    canvas[758:1018, 18:480] = cv2.resize(heat, (462, 260), interpolation=cv2.INTER_NEAREST)
    text(canvas, 'Aligned ZED depth | fixed hand crop', (18, 742), .56, WHITE)
    gradient = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 22, axis=1)
    canvas[759:1015, 497:519] = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    text(canvas, f'{DEPTH_MIN:.1f}m', (526, 772), .47, MUTED)
    text(canvas, f'{DEPTH_MAX:.1f}m', (526, 1013), .47, MUTED)
    text(canvas, 'Black: missing | colors clip outside 0.2-1.2 m', (18, 1043), .44, MUTED)
    chart(canvas, metrics['depths'], row, d['time_s'], 640, 'TCP Z [m] | gaps are retained', *metrics['zrange'])
    chart(canvas, metrics['steps'], row, d['time_s'], 1280, 'Adjacent XYZ step [mm]', 0., metrics['step_hi'])
    text(canvas, 'Numerical acceptance is not anatomical ground truth. Fingertip edge pixels can sample an object or background, or have missing depth.', (18, 1080), .53, MUTED)
    text(canvas, 'Lift each fingertip independently: P = (Zt inv(K) [ut,vt,1] + Zi inv(K) [ui,vi,1]) / 2. Compare Z/XYZ and sample regions.', (18, 1108), .51, MUTED)
    return canvas


def load_episode(ep, data_root):
    source = ep / 'fingertip_3d_midpoint.npz'
    with np.load(source, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    records = [json.loads(row) for row in (data_root / ep.name / 'frames.jsonl').read_text().splitlines() if row.strip()]
    n = len(records)
    np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
    if 'zed_image_timestamp_ns' in d:
        np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    for key, _, _ in METHODS:
        if d[f'{key}_xyz_m'].shape != (n, 3) or d[f'{key}_valid'].shape != (n,):
            raise ValueError(f'{source}: bad position shape')
        if not np.isfinite(d[f'{key}_xyz_m'][d[f'{key}_valid']]).all():
            raise ValueError(f'{source}: accepted position is nonfinite')
    for key in ('uv_thumb_px', 'uv_index_px', 'uv_midpoint_px'):
        if d[key].shape != (n, 2):
            raise ValueError(f'{source}: bad {key} shape')
    return d, records


def select_cases(d, number):
    chosen = {}
    for key in ('center', 'patch'):
        bad = np.flatnonzero(~d[f'{key}_valid'].astype(bool))
        if len(bad):
            chosen.setdefault(int(bad[len(bad) // 2]), []).append(f'{key} invalid (middle invalid frame)')
        delta = np.linalg.norm(d[f'{key}_xyz_m'] - d['baseline_xyz_m'], axis=1)
        good = d[f'{key}_valid'].astype(bool) & d['baseline_valid'].astype(bool) & np.isfinite(delta)
        if good.any():
            row = int(np.nanargmax(np.where(good, delta, np.nan)))
            chosen.setdefault(row, []).append(f'{key} largest valid disagreement: {delta[row] * 1000:.1f} mm')
    # This geometric diagnostic has no ground-truth interpretation. It shows
    # why lifting both tips before averaging differs from averaging UV first.
    separation = np.abs(d['patch_thumb_depth_m'] - d['patch_index_depth_m'])
    valid = d['patch_valid'].astype(bool) & np.isfinite(separation)
    if valid.any():
        row = int(np.nanargmax(np.where(valid, separation, np.nan)))
        chosen.setdefault(row, []).append(f'largest accepted tip-depth difference: {separation[row] * 1000:.1f} mm')
    for frame_index, phase in {1: ((91, 'open'), (47, 'closed')),
                               2: ((117, 'open'), (71, 'closed')),
                               3: ((133, 'open'), (81, 'closed'))}.get(number, ()):
        rows = np.flatnonzero(d['frame_index'] == frame_index)
        if len(rows):
            chosen.setdefault(int(rows[0]), []).append(f'{phase} representative RGB/depth review (not contact annotation)')
    if not chosen:
        chosen[len(d['frame_index']) // 2] = ['episode midpoint']
    return [dict(episode_number=number, row_index=row, frame_index=int(d['frame_index'][row]),
                 time_s=float(d['time_s'][row]), selection='; '.join(labels),
                 image=f'case_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg',
                 depth_detail=f'depth_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg')
            for row, labels in sorted(chosen.items())]


def save_depth_detail(out, case, rgb, depth, d, row):
    crop = fixed_crop(np.stack([d['uv_thumb_px'][row], d['uv_index_px'][row]]), rgb.shape, 70, 400)
    canvas = np.full((PH + 220, 2 * PW, 3), BG, np.uint8)
    for col, image in enumerate((rgb, depth_image(depth))):
        panel = warp(image, crop)
        draw_2d(panel, d, row, crop)
        draw_tip_windows(panel, d, row, crop)
        if d['patch_valid'][row]:
            uv = pixel(project(d['patch_xyz_m'][row:row + 1], d['camera_matrix'])[0], crop)
            marker(panel, uv, WHITE, 5)
            text(panel, '3D M', tuple(np.rint(uv + [8, 18]).astype(int)), .43, WHITE, 2)
        canvas[80:80 + PH, col * PW:(col + 1) * PW] = panel
    text(canvas, f'EP {case["episode_number"]:02d} frame {int(d["frame_index"][row]):03d} | RGB sample region', (18, 31), .66, WHITE, 2)
    text(canvas, 'Aligned ZED depth | same crop', (PW + 18, 31), .66, WHITE, 2)
    text(canvas, 'T/I: tips + 7x7 boxes | M: unsampled 2D midpoint', (18, 62), .5, MUTED)
    text(canvas, 'Fixed colors 0.2-1.2 m | black = missing', (PW + 18, 62), .5, MUTED)
    message = f'TCP Z: fused {value_string(d["baseline_xyz_m"][row,2])} | single {value_string(d["center_xyz_m"][row,2])} | 7x7 {value_string(d["patch_xyz_m"][row,2])}'
    text(canvas, message, (18, PH + 112), .54, WHITE, 2)
    for j, key in enumerate(('center', 'patch')):
        msg = f'{key}: T {value_string(d[f"{key}_thumb_depth_m"][row])} ({str(d[f"{key}_thumb_status"][row])}) | I {value_string(d[f"{key}_index_depth_m"][row])} ({str(d[f"{key}_index_status"][row])})'
        text(canvas, msg, (18, PH + 143 + 26 * j), .46, MUTED)
    text(canvas, 'A tip pixel can sample a visible object/background. Numeric validity does not prove hand depth.', (18, PH + 203), .51, MUTED)
    cv2.imwrite(str(out / case['depth_detail']), canvas)


def write_page(out, manifest, cases):
    options = '<option value="all">全部三段</option>' + ''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources = json.dumps({str(s['number']): {'webm': s['video_webm'], 'mp4': s['video']} for s in manifest['episodes']} |
                         {'all': {'webm': 'fingertip_3d_midpoint_all.webm', 'mp4': 'fingertip_3d_midpoint_all.mp4'}})
    links = ''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["depth_detail"]}">RGB/深度局部放大</a>：{s["selection"]}</li>' for s in cases)
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两指尖分别反投影3D后求中点：位置对比</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1700px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:78vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}</style><main>
<h1>两指尖分别取深度、反投影 3D 后平均：与现有融合位置比较</h1>
<p>左：现有 Sapiens2＋深度融合位置；中：Sapiens2 估计两指尖2D，各取单像素深度，分别反投影到3D再求 XYZ 平均；右：各取7×7邻域筛选后的深度中位数，分别反投影再求平均。三列共享原始 RGB、每段固定裁剪、WiLoR 原始朝向与连续开口，仅替换 XYZ。T/I 为两指尖，M 为未取样的2D中点，白色 TCP 为实际3D平均点的投影；两指深度不同，白点可能不在M处。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="fingertip_3d_midpoint_all.mp4" download>下载 MP4</a><a id="download-webm" href="fingertip_3d_midpoint_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="fingertip_3d_midpoint_all.webm" aria-label="两指尖独立反投影3D平均与融合位置对比"></video>
<div class="note">两个直接深度方案均不使用回退或时间插值。深度无效时保留缺失，画面不绘制伪造的夹爪位置，曲线断开。两指尖深度都有效才输出中点，有效仅表示通过数值检查；指尖边缘、遮挡或2D定位误差仍可能取到物体、背景或混合深度。不能视为手部真实位置的保证，曲线差异也不是精度排名。</div>
<p>左下为每段固定手部区域的对齐 ZED 深度图，黑色表示缺失，颜色范围固定为 0.2–1.2 m，超出该范围仅在显示时截断。橙色/蓝色框是两个指尖各自的7×7取样区域，指间2D中点不取深度。Z 和相邻帧位置步长保留全部有效值，无时间平滑。两指尖重投影吻合也不能证明深度属于手，需查看两个取样区域、深度和XYZ数值。</p>
<p>夹爪图示宽度 5–18 cm 取自 VisualKpts，仅供可视化，不是实机标定值。坐标为 ZED 左相机系，单位米。本次不执行机器人动作。</p>
<p><a href="contact_sheet.jpg">代表性案例总览</a> · <a href="manifest.json">来源及视频完整解码记录</a> · <a href="cases.json">案例选择记录</a> · <a href="README.md">说明</a></p><ul>CASES</ul></main>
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
    target = out / 'fingertip_3d_midpoint_all.webm'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist),
                    '-c', 'copy', str(target)], check=True)
    manifest['combined_webm_validation'] = validate_video(target, manifest['total_frames'], ffmpeg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--input-root', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--ffmpeg', default=str(ROOT / 'preours/.env/bin/ffmpeg'))
    args = ap.parse_args()
    inputs = args.input_root or args.data_root / 'fingertip_3d_midpoint'
    out = args.output or inputs / 'preview'
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / 'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes = sorted(p for p in inputs.glob('episode_*') if p.is_dir())
    if not episodes:
        raise ValueError(f'No comparison inputs in {inputs}')
    summaries, cases, contact = [], [], []
    for number, ep in enumerate(episodes, 1):
        d, records = load_episode(ep, args.data_root)
        raw_ep = args.data_root / ep.name
        with np.load(raw_ep / records[0]['file'], allow_pickle=False) as z:
            crops = choose_crops(d, z['zed_left_rgb'].shape, cfg)
        metrics = metrics_for(d)
        chosen = select_cases(d, number)
        path = out / f'episode_{number:02d}_fingertip_3d_midpoint.mp4'
        proc = subprocess.Popen([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
            '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0',
            '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        try:
            for row, record in enumerate(records):
                with np.load(raw_ep / record['file'], allow_pickle=False) as z:
                    rgb = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                    depth = z['zed_depth_m']
                frame = render(rgb, depth, d, row, number, crops, cfg, metrics)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if number == 1 and row == len(records) // 2:
                    cv2.imwrite(str(out / 'poster.jpg'), frame)
                for case in chosen:
                    if case['row_index'] == row:
                        canvas = np.full((HEIGHT + 70, WIDTH, 3), BG, np.uint8)
                        canvas[:HEIGHT] = frame
                        text(canvas, 'CASE SELECTION: ' + case['selection'], (18, HEIGHT + 29), .54, WHITE)
                        text(canvas, 'Largest disagreement is not largest error. Invalid frames retain missing positions.', (18, HEIGHT + 56), .49, MUTED)
                        cv2.imwrite(str(out / case['image']), canvas)
                        save_depth_detail(out, case, rgb, depth, d, row)
                        contact.append(cv2.resize(canvas, (1440, round(canvas.shape[0] * .75)), interpolation=cv2.INTER_AREA))
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError('ffmpeg encoding failed')
        summaries.append(dict(number=number, episode=ep.name, frames=len(records), video=path.name,
            fixed_rgb_crop_xywh=crops[0].tolist(), fixed_depth_crop_xywh=crops[1].tolist(),
            valid_counts={key: int(d[f'{key}_valid'].sum()) for key, _, _ in METHODS},
            source_sha256=hashlib.sha256((ep / 'fingertip_3d_midpoint.npz').read_bytes()).hexdigest(),
            validation=validate_video(path, len(records), args.ffmpeg)))
        cases.extend(dict(case, episode=ep.name) for case in chosen)
        print(f'{ep.name}: {len(records)} frames rendered', flush=True)
    if contact:
        cv2.imwrite(str(out / 'contact_sheet.jpg'), np.vstack(contact))
    (out / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    playlist = out / 'concat.txt'
    playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined = out / 'fingertip_3d_midpoint_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    total = sum(ep['frames'] for ep in summaries)
    manifest = dict(total_frames=total, playback_fps=FPS, episodes=summaries,
        note='Same raw orientation/opening and fixed crop. Independently lift each fingertip to 3D, average XYZ. No fallback. Numerical validity is not anatomical truth.',
        depth_display_range_m=[DEPTH_MIN, DEPTH_MAX],
        combined_validation=validate_video(combined, total, args.ffmpeg))
    webm(out, manifest, args.ffmpeg)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_page(out, manifest, cases)
    (out / 'README.md').write_text("""# 两指尖独立反投影3D后平均的位置对比

三列为现有融合、两指尖分别取单像素深度反投影后平均、两指尖分别取7×7鲁棒深度反投影后平均。三列用同一RGB帧、每段固定裁剪、WiLoR原始朝向与连续开口，仅更换XYZ。指间2D中点不取深度。必须两tip均有效才生成平均点；无回退、无时间插值，失效不绘TCP，步长不跨缺失相连。

左下为固定手区域的ZED深度，色域固定0.2–1.2m，黑色为缺失。T/I为拇指尖与食指尖，橙/蓝框为各7×7采样区域，M为未采样的2D中点；白色TCP为实际3D平均的投影。当两tip深度不同时，白点可能不在M处。颜色截断只用于绘图。

数值有效不证明采到了手指：边缘、遮挡、定位误差仍可能取到物体或背景。最大分歧不是最大误差。视频比较原始位置，无额外时间平滑；5–18cm夹爪图示宽度不是实机标定值。坐标为ZED左相机系，单位米。

三段和合并视频均有MP4、VP9 WebM，全部362帧保留，15fps播放，曲线用原始ZED时间戳。均通过完整解码计帧，manifest.json记录源NPZ SHA256、裁剪、有效帧、视频核验；cases.json记录案例选择，含失效、最大分歧、最大两tip深度差及open/closed表面审查代表帧。
""", encoding='utf8')
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
