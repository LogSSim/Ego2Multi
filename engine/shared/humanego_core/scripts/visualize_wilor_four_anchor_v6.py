#!/usr/bin/env python3
"""Render saved V5/V6 poses with an exact one-frame hold on gripper switches."""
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
from visualize_wilor_four_anchor_v2 import warp, pixel, marker, chart
from visualize_wilor_four_anchor_v3 import crop_with_padding
from plot_wilor_four_anchor_v6 import rotation_difference_deg, position_steps, rotation_steps, event_metrics

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, PW, PH, BLOCK, FPS = 1600, 1430, 800, 450, 560, 15
BG, WHITE, MUTED = (26, 22, 18), (243, 244, 242), (180, 174, 159)
V5, V6, BAD = (65, 170, 251), (204, 223, 61), (85, 85, 248)
METHODS = [('v5_raw', 'V5 | original pose | raw', V5), ('v6_raw', 'V6 | hold on gripper switch | raw', V6),
           ('v5_smoothed', 'V5 | original pose | smoothed', V5), ('v6_smoothed', 'V6 | hold on gripper switch | smoothed', V6)]
JOINT_LABELS = ('T-tip (0)', 'T-IP (7)', 'I-tip (1)', 'I-DIP (10)')
JOINT_COLORS = ((235, 138, 226), (194, 100, 188), (252, 190, 91), (188, 129, 45))


def stage_for(key): return 'raw' if key.endswith('_raw') else 'smoothed'


def metrics_for(d):
    step = {key: position_steps(d[f'{key}_xyz_m']) for key, _, _ in METHODS}
    rstep = {key: rotation_steps(d[f'{key}_rotation_matrix']) for key, _, _ in METHODS}
    def upper(values):
        values = np.concatenate([np.asarray(v).ravel() for v in values]); values = values[np.isfinite(values)]
        return max(1., float(values.max()) * 1.08) if len(values) else 1.
    return {'step': step, 'rstep': rstep, 'step_hi': upper(step.values()), 'rstep_hi': upper(rstep.values())}


def draw_bones(panel, d, row, crop, labels=False):
    uv = pixel(project(d['fused_reference_joints_camera_m'][row], d['camera_matrix']), crop)
    for a, b in ((0, 1), (2, 3)): line(panel, uv[a], uv[b], JOINT_COLORS[a], 2)
    line(panel, uv[0], uv[2], (175, 175, 175), 1)
    for j, p in enumerate(uv):
        marker(panel, p, JOINT_COLORS[j], 5 if j in (0, 2) else 4, True)
        if labels and np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
            shift = [7, 24] if j % 2 == 0 else [7, -12]
            text(panel, JOINT_LABELS[j], tuple(np.rint(p + shift).astype(int)), .43, JOINT_COLORS[j], 1)


def draw_pose(panel, d, row, key, crop, color, cfg):
    xyz = d[f'{key}_xyz_m'][row]; stage = stage_for(key)
    # Each method has its own rotation: V6 changes R as well as XYZ at switches.
    R = d[f'{key}_rotation_matrix'][row]; opening = d[f'gripper_open_{stage}'][row]
    if not d[f'{key}_action_valid'][row] or not (np.isfinite(xyz).all() and np.isfinite(R).all() and np.isfinite(opening)):
        text(panel, 'NO VALID ACTION', (18, 35), .6, BAD, 2); return
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, xyz
    width = cfg['visualkpts_gripper_width_min'] + float(opening) * (cfg['visualkpts_gripper_width_max'] - cfg['visualkpts_gripper_width_min'])
    uv = pixel(project(geometry(T, width, cfg), d['camera_matrix']), crop)
    for a, b in ((4, 2), (4, 3), (2, 0), (3, 1)): line(panel, uv[a], uv[b], color, 3)
    for p in uv: marker(panel, p, color, 3)
    uv = pixel(project(np.vstack([xyz, xyz + .045 * R.T]), d['camera_matrix']), crop)
    for j, axis_color in enumerate(AXIS_COLORS, 1):
        line(panel, uv[0], uv[j], axis_color, 2)
        if np.isfinite(uv[j]).all() and np.max(np.abs(uv[j])) < 10000:
            text(panel, 'XYZ'[j - 1], tuple(np.rint(uv[j] + [4, -4]).astype(int)), .4, axis_color, 2)
    marker(panel, uv[0], WHITE, 5)
    if key.startswith('v6') and d['pose_held_for_gripper_switch'][row]:
        source = int(d['pose_hold_source_index'][row])
        text(panel, f'HOLD: V5 pose from row {source}', (14, 30), .57, WHITE, 2)
    elif d['gripper_switch'][row]: text(panel, 'GRIPPER SWITCH: original V5 pose', (14, 30), .48, WHITE, 2)
    elif row and d['gripper_switch'][row - 1]: text(panel, 'REJOIN: original V5 pose resumes', (14, 30), .48, WHITE, 2)


def choose_crop(d, cfg, row=None):
    ref = d['fused_reference_joints_camera_m'] if row is None else d['fused_reference_joints_camera_m'][row:row + 1]
    points = [project(ref.reshape(-1, 3), d['camera_matrix'])]
    for key, _, _ in METHODS:
        idx = range(len(d['frame_index'])) if row is None else [row]
        for i in idx:
            xyz, R = d[f'{key}_xyz_m'][i], d[f'{key}_rotation_matrix'][i]
            if not np.isfinite(xyz).all() or not np.isfinite(R).all(): continue
            T = np.eye(4); T[:3, :3], T[:3, 3] = R, xyz
            uv = project(geometry(T, cfg['visualkpts_gripper_width_max'], cfg), d['camera_matrix'])
            if np.isfinite(uv).all() and np.max(np.abs(uv)) < 5000: points.append(uv)
    return crop_with_padding(np.concatenate(points), 60 if row is None else 36, 800 if row is None else 300)


def render_panels(rgb, d, row, number, crop, cfg, metrics, include_charts=True, labels=False):
    height = HEIGHT if include_charts else 1130
    canvas = np.full((height, WIDTH, 3), BG, np.uint8); base = warp(rgb, crop)
    for i, (key, label, color) in enumerate(METHODS):
        x, y = (i % 2) * PW, (i // 2) * BLOCK
        text(canvas, label, (x + 14, y + 28), .59, color, 2)
        text(canvas, f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s', (x + 14, y + 51), .43, MUTED)
        target = canvas[y + 62:y + 62 + PH, x:x + PW]; target[:] = base
        draw_bones(target, d, row, crop, labels); draw_pose(target, d, row, key, crop, color, cfg)
        xyz = d[f'{key}_xyz_m'][row]; stage = stage_for(key)
        p = metrics['step'][key][row]; a = metrics['rstep'][key][row]
        text(canvas, f'XYZ {xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f} m | open={d[f"gripper_open_{stage}"][row]:.0f} | step {p:.2f}mm / {a:.2f}deg', (x + 14, y + 538), .45, WHITE)
    if not include_charts: return canvas
    text(canvas, 'V6: previous V5 pose only on each gripper-switch frame. Next frame resumes V5. Each method uses its own saved rotation.', (14, 1138), .44, WHITE)
    chart(canvas, [(metrics['step']['v5_raw'], V5), (metrics['step']['v6_raw'], V6)], row, d['time_s'], (6, 1151, 524, 231), 'Raw position step [mm] | orange V5 / cyan V6', 0., metrics['step_hi'])
    chart(canvas, [(metrics['rstep']['v5_raw'], V5), (metrics['rstep']['v6_raw'], V6)], row, d['time_s'], (535, 1151, 524, 231), 'Raw rotation step [deg] | orange V5 / cyan V6', 0., metrics['rstep_hi'])
    chart(canvas, [(d['gripper_open_raw'], WHITE)], row, d['time_s'], (1065, 1151, 524, 231), 'Unchanged binary opening | 0 closed / 1 open', -.05, 1.05)
    text(canvas, 'The switch-frame step is zero in V6; local pose motion returns on the following frame and can form a larger rejoin jump.', (14, 1400), .44, MUTED)
    text(canvas, 'Raw fused bones refer to the current frame. Held pose can differ from that skeleton. Virtual gripper; no calibrated robot TCP.', (14, 1420), .44, MUTED)
    return canvas


def load_episode(ep, data_root):
    source = ep / 'comparison.npz'
    with np.load(source, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
    d['_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    records = [json.loads(row) for row in (data_root / ep.name / 'frames.jsonl').read_text().splitlines() if row.strip()]
    n = len(records)
    np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    # Skeleton references can be copied from V5; they are not held or recomputed.
    if 'fused_reference_joints_camera_m' not in d:
        with np.load(data_root / 'wilor_four_anchor_v5' / ep.name / 'center_comparison.npz', allow_pickle=False) as z:
            for key in ('fused_reference_joints_camera_m', 'reference_joint_ids', 'reference_joint_names', 'fused_selected_joints_camera_m', 'selected_joint_ids', 'selected_joint_names'):
                if key in z: d[key] = z[key]
    np.testing.assert_array_equal(d['reference_joint_ids'], [0, 7, 1, 10])
    assert d['fused_reference_joints_camera_m'].shape == (n, 4, 3)
    for key, _, _ in METHODS:
        assert d[f'{key}_xyz_m'].shape == (n, 3)
        assert d[f'{key}_rotation_matrix'].shape == (n, 3, 3)
        assert d[f'{key}_action_valid'].shape == (n,)
    for stage in ('raw', 'smoothed'):
        assert set(np.unique(d[f'gripper_open_{stage}'])).issubset({0, 1})
        np.testing.assert_array_equal(d[f'gripper_open_{stage}'], 1 - d[f'grasp_state_{stage}'])
    np.testing.assert_array_equal(d['gripper_open_raw'], d['gripper_open_smoothed'])
    switches = np.r_[False, np.diff(d['grasp_state_raw']) != 0]
    np.testing.assert_array_equal(d['gripper_switch'], switches)
    np.testing.assert_array_equal(d['pose_held_for_gripper_switch'], switches)
    for i in np.flatnonzero(switches):
        assert d['pose_hold_source_index'][i] == i - 1
        for stage in ('raw', 'smoothed'):
            for field in ('xyz_m', 'rotation_matrix'):
                np.testing.assert_array_equal(d[f'v6_{stage}_{field}'][i], d[f'v5_{stage}_{field}'][i - 1])
    for stage in ('raw', 'smoothed'):
        for field in ('xyz_m', 'rotation_matrix'):
            np.testing.assert_array_equal(d[f'v6_{stage}_{field}'][~switches], d[f'v5_{stage}_{field}'][~switches])
    return d, records


def select_cases(d, number, metrics):
    selected = {}
    for i in np.flatnonzero(d['gripper_switch']):
        change = f"{int(d['grasp_state_raw'][i-1])}->{int(d['grasp_state_raw'][i])}"
        for j, role in ((i - 1, 'before'), (i, 'switch / held'), (i + 1, 'rejoin')):
            if 0 <= j < len(d['frame_index']): selected.setdefault(int(j), []).append(f'event frame {int(d["frame_index"][i])} {change}: {role}')
    cases = []
    for row, labels in sorted(selected.items()):
        frame = int(d['frame_index'][row])
        values = {}
        for key, _, _ in METHODS:
            values[key] = {'translation_step_mm': float(metrics['step'][key][row]), 'rotation_step_deg': float(metrics['rstep'][key][row])}
        cases.append({'episode_number': number, 'row_index': row, 'frame_index': frame, 'time_s': float(d['time_s'][row]), 'selection': '; '.join(labels),
                      'pose_held': bool(d['pose_held_for_gripper_switch'][row]), 'pose_source_row_index': int(d['pose_hold_source_index'][row]),
                      'step_metrics': values, 'image': f'case_ep{number:02d}_frame{frame:03d}.jpg', 'detail': f'detail_ep{number:02d}_frame{frame:03d}.jpg'})
    return cases


def write_page(out, manifest, cases):
    options = '<option value="all">全部三段</option>' + ''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources = json.dumps({str(s['number']): {'webm': s['video_webm'], 'mp4': s['video']} for s in manifest['episodes']} | {'all': {'webm': 'wilor_four_anchor_v6_all.webm', 'mp4': 'wilor_four_anchor_v6_all.mp4'}})
    links = ''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["detail"]}">局部四面板</a>：{s["selection"]}</li>' for s in cases)
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WiLoR V5 / V6 · 开合切换帧冻结位姿</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1600px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:85vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}img{max-width:100%}</style><main>
<h1>V5 ／ V6：夹爪切换时保持前一帧位姿</h1>
<p>左列为V5，右列为V6；上行为原始轨迹，下行为平滑轨迹。V6仅在夹爪0/1切换的那一帧复制前一帧V5的XYZ和完整旋转；下一帧立即恢复原V5轨迹。其他帧、时间戳和夹爪命令均不变，不新增平滑。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="wilor_four_anchor_v6_all.mp4" download>下载 MP4</a><a id="download-webm" href="wilor_four_anchor_v6_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="wilor_four_anchor_v6_all.webm" aria-label="V5与V6原始和平滑夹爪位姿对比"></video>
<div class="note">橙色V5，青色V6；白点为轨迹中心，红／绿／蓝轴为X／Y／Z。切换帧标记HOLD，下一帧标记REJOIN。画面open=0闭合、open=1张开；动作末列grasp_state方向相反（1闭合、0张开）。</div>
<p>V6的切换帧位姿步长为零，但下一帧恢复V5时可能出现更大步长；这是把局部位姿变化延后一帧，没有消除整个开合过程的变化。下方曲线显示原始版位移步长、旋转步长和未改变的二值开合；平滑版本也按同一规则冻结一个已有平滑位姿。</p>
<p>骨架为当前帧原始四锚点融合参考，所以冻结帧夹爪可以偏离当前骨架。每段采用固定裁剪，局部四面板采用同一局部裁剪。三段362帧按15fps回放，数值曲线使用原始时间戳。虚拟夹爪宽度仅用于显示，仍未标定真实夹爪TCP。</p>
<p><a href="wilor_four_anchor_v6_paths.png">轨迹与位姿变化图</a> · <a href="wilor_four_anchor_v6_switch_rejoin.png">切换帧／恢复帧数值对照</a> · <a href="switch_rejoin_metrics.json">事件数值</a> · <a href="contact_sheet.jpg">18个代表帧</a> · <a href="manifest.json">完整解码验证</a> · <a href="cases.json">案例记录</a></p><ul>CASES</ul></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;document.getElementById('download-webm').href=sources[c.value].webm;v.load()}c.onchange=loadClip;v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);if(format!=='webm')loadClip();</script></html>'''
    (out / 'index.html').write_text(page.replace('OPTIONS', options).replace('SOURCES', sources).replace('CASES', links), encoding='utf8')


def encode_webm(out, manifest, ffmpeg):
    for ep in manifest['episodes']:
        source = out / ep['video']; target = source.with_suffix('.webm')
        subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source), '-an', '-c:v', 'libvpx-vp9', '-deadline', 'good', '-cpu-used', '4', '-row-mt', '1', '-tile-columns', '2', '-threads', '8', '-b:v', '0', '-crf', '28', '-pix_fmt', 'yuv420p', str(target)], check=True)
        ep['video_webm'] = target.name; ep['webm_validation'] = validate_video(target, ep['frames'], ffmpeg)
    playlist = out / 'concat_webm.txt'; playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    target = out / 'wilor_four_anchor_v6_all.webm'
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy', str(target)], check=True)
    manifest['combined_webm_validation'] = validate_video(target, manifest['total_frames'], ffmpeg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data'); parser.add_argument('--input-root', type=Path)
    parser.add_argument('--output', type=Path); parser.add_argument('--ffmpeg', default=str(ROOT / 'preours/.env/bin/ffmpeg')); parser.add_argument('--cases-only', action='store_true')
    args = parser.parse_args(); inputs = args.input_root or args.data_root / 'wilor_four_anchor_v6'; out = args.output or inputs / 'preview'; out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / 'cfg/preprocess/base/VisualKpts.yaml').read_text()); episodes = sorted(inputs.glob('episode_*/comparison.npz'))
    if not episodes: raise ValueError(f'No V6 comparisons in {inputs}')
    summaries, cases, contact = [], [], []
    for number, path in enumerate(episodes, 1):
        ep = path.parent; d, records = load_episode(ep, args.data_root); raw_ep = args.data_root / ep.name
        crop = choose_crop(d, cfg); metrics = metrics_for(d); chosen = select_cases(d, number, metrics)
        video = out / f'episode_{number:02d}_wilor_four_anchor_v6.mp4'; proc = None
        if not args.cases_only:
            proc = subprocess.Popen([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)], stdin=subprocess.PIPE)
        try:
            for row, record in enumerate(records):
                matching = [c for c in chosen if c['row_index'] == row]
                poster = number == 1 and row == int(np.flatnonzero(d['gripper_switch'])[0])
                if args.cases_only and not matching and not poster: continue
                with np.load(raw_ep / record['file'], allow_pickle=False) as z: rgb = cv2.cvtColor(z['zed_left_rgb'], cv2.COLOR_RGB2BGR)
                frame = render_panels(rgb, d, row, number, crop, cfg, metrics)
                if proc: proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if poster: cv2.imwrite(str(out / 'poster.jpg'), frame)
                for case in matching:
                    canvas = np.full((HEIGHT + 62, WIDTH, 3), BG, np.uint8); canvas[:HEIGHT] = frame
                    text(canvas, 'CASE: ' + case['selection'], (14, HEIGHT + 25), .47, WHITE)
                    text(canvas, 'Exact one-frame hold; pose changes can reappear at the rejoin frame.', (14, HEIGHT + 50), .46, MUTED)
                    cv2.imwrite(str(out / case['image']), canvas)
                    local_crop = choose_crop(d, cfg, row)
                    detail = render_panels(rgb, d, row, number, local_crop, cfg, metrics, False, True)
                    cv2.imwrite(str(out / case['detail']), detail)
                    case['detail_crop_xywh'] = local_crop.tolist()
                    case['detail_panel_size_wh'] = [PW, PH]
                    case['detail_panel_origin_xy'] = [[0, 62], [PW, 62], [0, BLOCK + 62], [PW, BLOCK + 62]]
                    case['detail_scale_xy'] = (np.array([PW, PH]) / local_crop[2:]).tolist()
                    case['detail_centers_camera_m'] = {key: d[f'{key}_xyz_m'][row].tolist() for key, _, _ in METHODS}
                    case['detail_centers_rgb_uv'] = {key: project(d[f'{key}_xyz_m'][row:row + 1], d['camera_matrix'])[0].tolist() for key, _, _ in METHODS}
                    case['detail_center_colors_bgr'] = {key: list(WHITE) for key, _, _ in METHODS}
                    case['detail_gripper_colors_bgr'] = {key: list(color) for key, _, color in METHODS}
                    case['detail_rotations_camera'] = {key: d[f'{key}_rotation_matrix'][row].tolist() for key, _, _ in METHODS}
                    case['image_sha256'] = hashlib.sha256((out / case['image']).read_bytes()).hexdigest()
                    case['detail_sha256'] = hashlib.sha256((out / case['detail']).read_bytes()).hexdigest()
                    contact.append(cv2.resize(detail, (600, round(detail.shape[0] * 600 / WIDTH)), interpolation=cv2.INTER_AREA))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait() != 0: raise RuntimeError('ffmpeg encoding failed')
        if hashlib.sha256(path.read_bytes()).hexdigest() != d['_source_sha256']: raise RuntimeError(f'Input changed: {path}')
        summary = {'number': number, 'episode': ep.name, 'frames': len(records), 'video': video.name, 'fixed_rgb_crop_xywh': crop.tolist(),
                   'valid_counts': {key: int(np.asarray(d[f'{key}_action_valid']).sum()) for key, _, _ in METHODS}, 'source_sha256': d['_source_sha256'],
                   'switch_count': int(d['gripper_switch'].sum()), 'events': event_metrics(d)}
        if not args.cases_only: summary['validation'] = validate_video(video, len(records), args.ffmpeg)
        summaries.append(summary); cases.extend(dict(case, episode=ep.name) for case in chosen)
        print(f'{ep.name}: ' + ('cases saved' if args.cases_only else f'{len(records)} frames rendered'), flush=True)
    if contact:
        while len(contact) % 3: contact.append(np.full_like(contact[0], BG))
        cv2.imwrite(str(out / 'contact_sheet.jpg'), np.vstack([np.hstack(contact[i:i + 3]) for i in range(0, len(contact), 3)]))
    (out / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    if args.cases_only: return
    playlist = out / 'concat.txt'; playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries)); combined = out / 'wilor_four_anchor_v6_all.mp4'
    subprocess.run([args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(combined)], check=True)
    total = sum(s['frames'] for s in summaries)
    manifest = {'total_frames': total, 'playback_fps': FPS, 'episodes': summaries, 'combined_validation': validate_video(combined, total, args.ffmpeg),
                'note': 'V6 copies previous V5 XYZ and rotation only at binary gripper-switch frames; next frame resumes V5. Unchanged binary gripper commands. One-frame hold delays changes and may enlarge rejoin jumps.'}
    encode_webm(out, manifest, args.ffmpeg)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for name in ('wilor_four_anchor_v6_paths.png', 'wilor_four_anchor_v6_paths.pdf', 'wilor_four_anchor_v6_switch_rejoin.png', 'wilor_four_anchor_v6_switch_rejoin.pdf', 'switch_rejoin_metrics.json'):
        if (inputs / name).exists(): shutil.copy2(inputs / name, out / name)
    write_page(out, manifest, cases)
    (out / 'README.md').write_text('''# WiLoR V5 / V6：开合切换帧冻结位姿

左列V5，右列V6；上原始，下平滑。每个方法独立读取其保存的XYZ和rotation_matrix，不能用V5的旋转绘制V6。V6仅在grasp_state二值改变帧i，复制对应stage的V5[i−1]位置及姿态；下一帧恢复原V5。时间戳、有效掩码与二值开合不变，不重新平滑。

open=0闭合、1张开；动作末列grasp_state=1闭合、0张开。每段两个事件，共6个事件。案例覆盖每个事件i−1/i/i+1共18帧，局部图采用同一紧裁剪，对照完整夹爪及XYZ轴；所有面板的骨架仍为当前帧原始融合参考。HOLD标识冻结帧，REJOIN标识恢复帧。

冻结帧步长为零，但下一帧可能出现更大的位移及旋转步长，因此该规则仅延后局部位姿变化；不承诺消除开合过程的抖动。数值图和switch_rejoin_metrics.json记录切换／恢复帧的毫米位移及SO(3)角度。

全362帧按15fps展示，曲线用原时间戳。ZED左相机坐标米；虚拟夹爪5–18cm仅作显示，仍未标定实际机器人TCP。分段与合并MP4/WebM均完整解码计帧，manifest记录比较源SHA256、固定裁剪、有效帧数与事件数值。
''', encoding='utf8')
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__': main()
