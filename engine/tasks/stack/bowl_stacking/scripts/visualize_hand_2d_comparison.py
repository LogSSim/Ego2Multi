#!/usr/bin/env python3
"""Compare independent hand 2D models against saved WiLoR projections.

All panels use the same RGB frame and WiLoR detector box for display only.
The reported distances are model disagreement, never ground-truth errors.
This script only renders saved predictions and never changes action files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
FPS, PANEL, HEIGHT = 15, 480, 930
BG, WHITE, MUTED = (24, 22, 18), (245, 243, 237), (173, 169, 155)
THUMB, INDEX, GRAY = (70, 170, 255), (235, 160, 60), (155, 155, 155)
MP_TO_MPS = [4, 8, 12, 16, 20, 0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
METHODS = [('WiLoR projection', None), ('ViTPose++-H', 'hand_pose_vitpose2d.npz'),
           ('Sapiens2-1B', 'hand_pose_sapiens2.npz')]
DEPTH_FILES = ('wilor_depth_fused_actions.npz', 'vitpose2d_depth_fused_actions.npz',
               'sapiens2_depth_fused_actions.npz')
DEPTH_COLORS = ((180,180,180), (223,157,221), (91,220,219))


def text(img, value, xy, scale=.55, color=WHITE, width=1):
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, width, cv2.LINE_AA)


def point(img, p, color, radius=4, hollow=False):
    if np.isfinite(p).all() and np.max(np.abs(p)) < 10000:
        cv2.circle(img, tuple(np.rint(p).astype(int)), radius, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.rint(p).astype(int)), radius-1, color, 1 if hollow else -1, cv2.LINE_AA)


def line(img, a, b, color, width=2):
    if np.isfinite([a, b]).all() and np.max(np.abs([a, b])) < 10000:
        a, b = tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int))
        cv2.line(img, a, b, (18, 18, 18), width+2, cv2.LINE_AA)
        cv2.line(img, a, b, color, width, cv2.LINE_AA)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_percentile(values, quantile):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, quantile)) if len(finite) else None


def load_episode(ep, allow_missing=False):
    records = [json.loads(row) for row in (ep/'frames.jsonl').read_text().splitlines() if row.strip()]
    with np.load(ep/'hand_pose_wilor_official.npz', allow_pickle=False) as z:
        source = {k:z[k] for k in ('keypoints_projection_px', 'frame_index', 'zed_image_timestamp_ns',
                                   'output_present', 'hand_bbox', 'camera_matrix')}
    n = len(records)
    np.testing.assert_array_equal(source['frame_index'], [r['index'] for r in records])
    np.testing.assert_array_equal(source['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    uv = np.full((n, 21, 2), np.nan)
    uv[:, MP_TO_MPS] = source['keypoints_projection_px'][:, 1, :20]
    valid = np.isfinite(uv).all(-1) & source['output_present'][:, 1, None]
    methods = [dict(name=METHODS[0][0], uv=uv, valid=valid, scores=None,
                    filename='hand_pose_wilor_official.npz', metadata={})]
    for name, filename in METHODS[1:]:
        path = ep/filename
        if not path.is_file() and allow_missing:
            methods.append(dict(name=name, missing=True, uv=np.full((n,21,2),np.nan),
                                valid=np.zeros((n,21),bool), scores=None, filename=filename, metadata={}))
            continue
        with np.load(path, allow_pickle=False) as z:
            d = {k:z[k] for k in z.files}
        for k in ('frame_index', 'zed_image_timestamp_ns'):
            np.testing.assert_array_equal(d[k], source[k])
        np.testing.assert_allclose(d['camera_matrix'], source['camera_matrix'])
        if str(d['hand']) != 'right' or str(d['camera_name']) != 'zed_left':
            raise ValueError(f'{path}: only ZED-left right-hand predictions are supported')
        if d['keypoints_2d_px'].shape != (n,21,2) or d['keypoint_scores'].shape != (n,21) or d['keypoint_valid'].shape != (n,21):
            raise ValueError(f'{path}: unexpected keypoint shape')
        metadata = json.loads(str(d['metadata_json'])) if 'metadata_json' in d else {}
        methods.append(dict(name=name, filename=filename, uv=d['keypoints_2d_px'], scores=d['keypoint_scores'],
                            valid=d['keypoint_valid'].astype(bool) & np.isfinite(d['keypoints_2d_px']).all(-1), metadata=metadata))
    for method,depth_filename in zip(methods,DEPTH_FILES):
        delta = np.linalg.norm(method['uv'][:, [4,8]]-uv[:, [4,8]], axis=-1)
        delta[~(method['valid'][:, [4,8]] & valid[:, [4,8]])] = np.nan
        method['tip_disagreement_px'] = delta
        depth_path = ep/depth_filename
        if depth_path.is_file():
            with np.load(depth_path,allow_pickle=False) as z:
                depth = {k:z[k] for k in ('frame_index','zed_image_timestamp_ns','T_camera_gripper',
                         'position_source','fused_valid','depth_support_count','grasp_state')}
            np.testing.assert_array_equal(depth['frame_index'],source['frame_index'])
            np.testing.assert_array_equal(depth['zed_image_timestamp_ns'],source['zed_image_timestamp_ns'])
            method['depth']=depth
            method['depth_filename']=depth_filename
    time_s = (source['zed_image_timestamp_ns']-source['zed_image_timestamp_ns'][0])/1e9
    return records, source, methods, time_s


def crop_from_box(box, image_shape):
    h, w = image_shape[:2]
    if not np.isfinite(box).all():
        return np.array([(w-h)/2, 0, h, h], dtype=float)
    x0,y0,x1,y1 = box
    side = min(float(h), float(w), max(330., 1.55*max(x1-x0,y1-y0)))
    center = np.array([(x0+x1)/2, (y0+y1)/2])
    xy = np.clip(center-side/2, [0,0], [w-side,h-side])
    return np.array([*xy,side,side])


def draw_skeleton(panel, uv, valid, crop):
    p = (uv-crop[:2])*(PANEL/crop[2])
    # Standard thumb CMC has no saved WiLoR counterpart. The shared colored
    # thumb chain therefore begins at MCP; extra CMC is shown only in gray.
    chains = [((0,9,10,11,12),GRAY), ((0,13,14,15,16),GRAY), ((0,17,18,19,20),GRAY),
              ((0,1,2),GRAY), ((0,2,3,4),THUMB), ((0,5,6,7,8),INDEX)]
    for chain,color in chains:
        for a,b in zip(chain,chain[1:]):
            if valid[a] and valid[b]:
                line(panel,p[a],p[b],color,2 if color != GRAY else 1)
        for j in chain:
            if valid[j]:
                point(panel,p[j],color,7 if j in (4,8) else 4)
    for j in np.flatnonzero(~valid & np.isfinite(uv).all(-1)):
        point(panel,p[j],GRAY,4,True)
    for j,label,col in ((4,'T',THUMB),(8,'I',INDEX)):
        if valid[j] and np.all((p[j] >= 0) & (p[j] < PANEL-18)):
            text(panel,label,tuple(np.rint(p[j]+[9,-7]).astype(int)),.5,col,2)


def draw_chart(canvas, values, frame, x, y):
    x0,y0,w,h = x+47,y+28,413,136
    finite = values[np.isfinite(values)]
    high = max(10., float(np.max(finite))*1.08) if len(finite) else 10.
    text(canvas,'Tip disagreement vs WiLoR [px]',(x+15,y+13),.48,MUTED)
    for fraction in (0,.5,1.):
        yy = round(y0+fraction*h)
        cv2.line(canvas,(x0,yy),(x0+w,yy),(65,58,49),1)
        text(canvas,f'{high*(1-fraction):.0f}',(x+7,yy+4),.38,MUTED)
    for j,col in enumerate((THUMB,INDEX)):
        xx = x0+np.arange(len(values))/max(1,len(values)-1)*w
        yy = y0+h-values[:,j]/high*h
        pts = np.column_stack((xx,yy))
        for a,b in zip(pts,pts[1:]):
            if np.isfinite([a,b]).all():
                cv2.line(canvas,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),col,2,cv2.LINE_AA)
        point(canvas,pts[frame],col,4)
    cursor = round(x0+frame/max(1,len(values)-1)*w)
    cv2.line(canvas,(cursor,y0-3),(cursor,y0+h+4),WHITE,1)
    text(canvas,'0',(x0,y0+h+20),.4,MUTED)
    text(canvas,f'frame {len(values)-1}',(x0+w-94,y0+h+20),.4,MUTED)


def draw_depth(canvas, methods, frame):
    y = 947
    cv2.line(canvas,(15,y-19),(1905,y-19),(75,65,55),1)
    text(canvas,'WiLoR rotation + 2D / depth position',(15,y+3),.57,WHITE,2)
    for i,(method,color) in enumerate(zip(methods,DEPTH_COLORS)):
        d=method['depth']
        source=str(d['position_source'][frame])
        support=int(d['depth_support_count'][frame])
        text(canvas,method['name'],(18,y+38+i*60),.52,color)
        text(canvas,f'{source} | support {support}',(18,y+61+i*60),.45,MUTED)
    text(canvas,'Fallback = original WiLoR translation.',(18,y+225),.48,MUTED)
    text(canvas,'R and gripper state unchanged.',(18,y+248),.48,MUTED)
    for axis in range(3):
        x=(axis+1)*PANEL
        values=[m['depth']['T_camera_gripper'][:,axis,3] for m in methods]
        finite=np.concatenate(values)
        finite=finite[np.isfinite(finite)]
        lo,hi=(float(finite.min()),float(finite.max())) if len(finite) else (0.,1.)
        pad=max(.01,(hi-lo)*.08);lo-=pad;hi+=pad
        x0,y0,w,h=x+62,y+36,395,174
        text(canvas,'XYZ'[axis]+' [m], ZED camera frame',(x+16,y+7),.53,MUTED)
        for frac in (0,.5,1.):
            yy=round(y0+frac*h)
            cv2.line(canvas,(x0,yy),(x0+w,yy),(65,58,49),1)
            text(canvas,f'{hi-frac*(hi-lo):.2f}',(x+7,yy+4),.40,MUTED)
        for method,v,color in zip(methods,values,DEPTH_COLORS):
            xx=x0+np.arange(len(v))/max(1,len(v)-1)*w
            yy=y0+(hi-v)/(hi-lo)*h
            pts=np.column_stack((xx,yy))
            for a,b in zip(pts,pts[1:]):
                if np.isfinite([a,b]).all():
                    cv2.line(canvas,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),color,2,cv2.LINE_AA)
            point(canvas,pts[frame],color,5,hollow=not bool(method['depth']['fused_valid'][frame]))
        cursor=round(x0+frame/max(1,len(values[0])-1)*w)
        cv2.line(canvas,(cursor,y0-3),(cursor,y0+h+4),WHITE,1)
        text(canvas,'0',(x0,y0+h+20),.40,MUTED)
        text(canvas,f'frame {len(values[0])-1}',(x0+w-94,y0+h+20),.40,MUTED)


def render(image, source, methods, time_s, frame, episode_no, include_depth=False):
    canvas = np.full((HEIGHT+290 if include_depth else HEIGHT,4*PANEL,3),BG,np.uint8)
    crop = crop_from_box(source['hand_bbox'][frame,1], image.shape)
    matrix = np.array([[PANEL/crop[2],0,-crop[0]*PANEL/crop[2]],
                       [0,PANEL/crop[3],-crop[1]*PANEL/crop[3]]],np.float32)
    panel = cv2.warpAffine(image,matrix,(PANEL,PANEL))
    text(canvas,'ZED LEFT | SAME FRAME, SAME DISPLAY CROP',(18,29),.73,WHITE,2)
    text(canvas,f'EP {episode_no:02d} | frame {frame:03d}/{len(time_s)-1:03d} | t={time_s[frame]:.3f}s',
         (1280,29),.6,MUTED)
    text(canvas,'RGB reference',(18,68),.68,WHITE,2)
    canvas[86:566,:PANEL] = panel
    thumb = cv2.resize(image,(PANEL,270),interpolation=cv2.INTER_AREA)
    x,y,w,h = crop*PANEL/image.shape[1]
    cv2.rectangle(thumb,(round(x),round(y)),(round(x+w),round(y+h)),WHITE,1)
    canvas[601:871,:PANEL] = thumb
    text(canvas,'Original full frame + common display crop',(15,591),.48,MUTED)
    for m,method in enumerate(methods,1):
        x=m*PANEL
        text(canvas,method['name'],(x+16,68),.68,WHITE,2)
        canvas[86:566,x:x+PANEL] = panel
        target=canvas[86:566,x:x+PANEL]
        draw_skeleton(target,method['uv'][frame],method['valid'][frame],crop)
        if method.get('missing'):
            text(target,'NO SAVED PREDICTION',(58,245),.75,WHITE,2)
        if m == 1:
            text(canvas,'3D model projected to RGB',(x+16,591),.55,MUTED)
            text(canvas,'No per-joint 2D confidence',(x+16,620),.49,MUTED)
            text(canvas,'Same thumb / index colors in all panels',(x+16,660),.48,MUTED)
            text(canvas,'T: thumb tip  |  I: index tip',(x+16,690),.54,WHITE)
            text(canvas,'Gray: other fingers / extra thumb CMC',(x+16,724),.48,MUTED)
            text(canvas,'Hollow gray: excluded by model threshold',(x+16,754),.45,MUTED)
            text(canvas,'WiLoR has no saved thumb CMC point.',(x+16,800),.49,MUTED)
            text(canvas,'Only matching joints are compared.',(x+16,829),.49,MUTED)
        else:
            scores=method['scores']
            msg='Missing predictions' if scores is None else f'T / I score: {scores[frame,4]:.3f} / {scores[frame,8]:.3f}'
            text(canvas,msg,(x+16,591),.50,MUTED)
            v=method['valid'][frame]
            text(canvas,f'Usable points {int(v.sum())}/21 | tips {int(v[4])+int(v[8])}/2',
                 (x+16,620),.49,MUTED)
            draw_chart(canvas,method['tip_disagreement_px'],frame,x,645)
            deltas=method['tip_disagreement_px'][frame]
            s=['n/a' if not np.isfinite(t) else f'{t:.1f}' for t in deltas]
            text(canvas,f'T / I disagreement: {s[0]} / {s[1]} px',(x+16,861),.49,MUTED)
        cv2.line(canvas,(x,43),(x,881),(72,65,55),1)
    text(canvas,'Model disagreement is not accuracy. Occluded keypoints may fall on object depth; scores are not calibrated across models.',
         (18,905),.56,MUTED)
    if include_depth:
        draw_depth(canvas,methods,frame)
    return canvas


def write_page(out, summaries):
    options='<option value="all">全部片段</option>'+''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in summaries)
    sources=json.dumps({str(s['number']):s['video'] for s in summaries}|{'all':'hand_2d_comparison_all.mp4'})
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>手部 2D 骨架对比</title><style>
body{margin:0;background:#12191f;color:#eef2f5;font:16px/1.65 system-ui}main{max-width:1700px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac8d1}video{width:100%;max-height:78vh;background:#000}button,select,a{font:inherit}button,select{color:#eef2f5;background:#2b414e;border:1px solid #496577;border-radius:6px;padding:8px 14px;margin:4px}a{color:#97cfff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#24343c;border-radius:8px}.t{color:#ffab46}.i{color:#60a3ed}</style><main>
<h1>独立 2D 手部骨架：ViTPose++-H / Sapiens2-1B 对比 WiLoR 投影</h1>
<p>从左到右：原始 RGB、WiLoR 的 3D 投影、ViTPose++-H 独立 2D、Sapiens2-1B 独立 2D。ViTPose++-H 和 Sapiens2-1B 均使用公开的 WholeBody 权重，提取其中的右手 21 点子集；本次并非手部专项微调模型。四列使用同一帧和同一显示裁剪；<span class="t">橙色为拇指</span>，<span class="i">蓝色为食指</span>，其他手指用灰色显示。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option></select><a id="download" href="hand_2d_comparison_all.mp4" download>下载视频</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="hand_2d_comparison_all.mp4" aria-label="手部2D模型对照视频"></video>
<div class="note">曲线表示新模型指尖位置与 WiLoR 投影的像素距离，不是真值误差，不能据此进行准确率排名。有效性使用各模型的阈值；分数不能跨模型直接比较，也不能当作手指可见性。被物体遮挡的关节点即使推测位置正确，该像素的深度也可能属于物体。</div>
<p>WiLoR 保存的骨架没有标准 21 点中的拇指 CMC，因此该点留空；共同主链按手腕→拇指 MCP→IP→指尖绘制，额外 CMC 使用灰色显示。下方小图给出原始完整视野。</p>
<p>若视频包含最下方 XYZ 曲线，则分别展示三种 2D 来源与 ZED 深度融合的位置，旋转和夹爪开合沿用 WiLoR。tip_depth / palm_depth 为两指尖 / 掌部深度支持，wilor_fallback 为回退原 WiLoR 位置；支持点数与回退比例仅反映当前融合规则的接受情况，不代表真实精度。</p>
<p><a href="contact_sheet.jpg">多帧静态对比</a> · <a href="diagnostics.html">各片段最大指尖分歧帧</a> · <a href="comparison_metrics.json">模型差异与有效点统计</a> · <a href="manifest.json">来源及视频检查记录</a> · <a href="README.md">模型及数据说明</a></p></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed');c.onchange=()=>{v.src=sources[c.value];document.getElementById('download').href=v.src;v.load()};v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);</script></html>'''
    (out/'index.html').write_text(page.replace('OPTIONS',options).replace('SOURCES',sources),encoding='utf8')


def select_diagnostics(methods, frame_index, episode_no):
    selected=[]
    for model_id,method in zip(('vitpose2d','sapiens2'),methods[1:]):
        delta=method['tip_disagreement_px']
        if not np.isfinite(delta).any():
            continue
        row,tip=np.unravel_index(np.nanargmax(delta),delta.shape)
        joint=(4,8)[tip]
        name=('thumb','index')[tip]
        selected.append(dict(model=model_id,model_label=method['name'],episode_number=episode_no,
            row_index=int(row),frame_index=int(frame_index[row]),joint=name,joint_index=joint,
            disagreement_px=float(delta[row,tip]),model_score=float(method['scores'][row,joint]),
            model_uv_px=method['uv'][row,joint].astype(float).tolist(),
            wilor_projection_uv_px=methods[0]['uv'][row,joint].astype(float).tolist(),
            image=f'diagnostic_{model_id}_ep{episode_no:02d}_frame{int(frame_index[row]):03d}_{name}.jpg',
            selection='Maximum pixel distance among finite fingertip pairs marked valid by both sources; model disagreement, not ground-truth error'))
    return selected


def save_diagnostic(out, frame, diagnostic):
    height,width=frame.shape[:2]
    image=np.full((height+78,width,3),BG,np.uint8)
    image[:height]=frame
    text(image,f'DIAGNOSTIC | {diagnostic["model_label"]} | maximum valid fingertip disagreement: {diagnostic["disagreement_px"]:.1f} px ({diagnostic["joint"]})',
         (18,height+28),.65,WHITE,2)
    text(image,'Selected by model disagreement, NOT maximum error. A high model score does not establish ground-truth accuracy.',
         (18,height+59),.57,MUTED)
    cv2.imwrite(str(out/diagnostic['image']),image)


def write_diagnostics(out, entries):
    rows=''.join(f'<article><h2>第 {d["episode_number"]} 段 · {d["model_label"]} · 帧 {d["frame_index"]}</h2>'
                 f'<p>{"拇指尖" if d["joint"]=="thumb" else "食指尖"}与 WiLoR 投影分歧 {d["disagreement_px"]:.1f} px，模型分数 {d["model_score"]:.3f}。'
                 f'这是该段有效指尖对中的最大分歧，不是最大真值误差。</p><a href="{d["image"]}"><img src="{d["image"]}" loading="lazy"></a></article>'
                 for d in entries)
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>最大指尖分歧诊断</title><style>
body{background:#12191f;color:#edf2f5;font:16px/1.65 system-ui;margin:0}main{max-width:1700px;padding:24px;margin:auto}h1{font-size:28px}h2{font-size:21px;margin-top:32px}p{color:#bac8d1}a{color:#97cfff}img{width:100%;height:auto;background:#000;border:1px solid #43525e}</style>
<main><h1>最大指尖分歧帧：用于检查模型是否高分偏点</h1><p>每个模型、每段分别选择与 WiLoR 投影像素距离最大的一个有效拇指尖或食指尖。两者均须标记有效。WiLoR 也可能预测错误，因此这些图不能作为误差排名，模型分数也不是真值可信度。</p><p><a href="index.html">返回完整逐帧视频</a> · <a href="diagnostics_contact_sheet.jpg">六帧精简对照图</a> · <a href="diagnostics.json">选择记录</a></p>ROWS</main></html>'''
    (out/'diagnostics.html').write_text(html.replace('ROWS',rows),encoding='utf8')
    (out/'diagnostics.json').write_text(json.dumps(dict(note='Largest model disagreement, not largest error; primary video/contact selections are unchanged.',frames=entries),indent=2)+'\n')
    thumbnails=[]
    for entry in entries:
        image=cv2.imread(str(out/entry['image']))
        if image is None:
            raise ValueError(f'Missing diagnostic image: {entry["image"]}')
        thumbnails.append(cv2.resize(np.vstack((image[:566],image[-78:])),(1440,483),interpolation=cv2.INTER_AREA))
    if thumbnails:
        cv2.imwrite(str(out/'diagnostics_contact_sheet.jpg'),np.vstack(thumbnails))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--ffmpeg',default=str(ROOT/'preours/.env/bin/ffmpeg'))
    parser.add_argument('--allow-missing',action='store_true',help='Explicitly label missing model predictions, for layout preview only')
    parser.add_argument('--no-depth',action='store_true',help='Render only 2D comparison even if depth outputs exist')
    args=parser.parse_args()
    out=args.output or args.data_root/'hand_2d_comparison_preview'
    out.mkdir(parents=True,exist_ok=True)
    summaries,posters,metrics,diagnostics=[],[],[],[]
    episodes=sorted(p for p in args.data_root.glob('episode_*') if p.is_dir())
    include_depth=not args.no_depth and all((ep/f).is_file() for ep in episodes for f in DEPTH_FILES)
    for number,ep in enumerate(episodes,1):
        records,source,methods,time_s=load_episode(ep,args.allow_missing)
        n=len(records)
        path=out/f'episode_{number:02d}_hand_2d.mp4'
        proc=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24',
            '-video_size',f'{4*PANEL}x{HEIGHT+290 if include_depth else HEIGHT}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4',
            '-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
        with np.load(ep/'wilor_robot_actions.npz',allow_pickle=False) as z:
            closed=np.flatnonzero(z['grasp_state']==1)
        representative=int(closed[len(closed)//2]) if len(closed) else n//2
        sample_frames={0,representative,n-1}
        episode_diagnostics=select_diagnostics(methods,source['frame_index'],number)
        try:
            for i,record in enumerate(records):
                with np.load(ep/record['file'],allow_pickle=False) as z:
                    rgb=z['zed_left_rgb']
                frame=render(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),source,methods,time_s,i,number,include_depth)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if i in sample_frames:
                    cv2.imwrite(str(out/f'ep{number:02d}_frame_{i:03d}.jpg'),frame)
                    posters.append(cv2.resize(frame,(1440,round(frame.shape[0]*.75)),interpolation=cv2.INTER_AREA))
                    if number==1 and i==representative:
                        cv2.imwrite(str(out/'poster.jpg'),frame)
                for diagnostic in episode_diagnostics:
                    if i==diagnostic['row_index']:
                        save_diagnostic(out,frame,diagnostic)
        finally:
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError('ffmpeg encoding failed')
        provenance={m['filename']:sha256(ep/m['filename']) for m in methods if not m.get('missing')}
        if include_depth:
            provenance.update({m['depth_filename']:sha256(ep/m['depth_filename']) for m in methods})
        summaries.append(dict(number=number,episode=ep.name,frames=n,video=path.name,source_sha256=provenance,
                              validation=validate_video(path,n,args.ffmpeg)))
        by_model={}
        for m in methods:
            by_model[m['name']]=dict(missing=bool(m.get('missing')),valid_tip_frames=int(m['valid'][:,[4,8]].all(1).sum()),
                valid_tip_fraction=float(m['valid'][:,[4,8]].all(1).mean()),
                thumb_disagreement_px_p50=safe_percentile(m['tip_disagreement_px'][:,0],50),
                thumb_disagreement_px_p95=safe_percentile(m['tip_disagreement_px'][:,0],95),
                index_disagreement_px_p50=safe_percentile(m['tip_disagreement_px'][:,1],50),
                index_disagreement_px_p95=safe_percentile(m['tip_disagreement_px'][:,1],95),metadata=m['metadata'])
            if include_depth:
                d=m['depth']
                by_model[m['name']]['depth_position_source_counts']={str(s):int(np.sum(d['position_source']==s)) for s in np.unique(d['position_source'])}
                by_model[m['name']]['depth_supported_frames']=int(d['fused_valid'].sum())
        metrics.append(dict(episode=ep.name,frames=n,models=by_model))
        diagnostics.extend(dict(d,episode=ep.name) for d in episode_diagnostics)
        print(f'{ep.name}: {n} frames rendered',flush=True)
    cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack(posters))
    (out/'concat.txt').write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined=out/'hand_2d_comparison_all.mp4'
    subprocess.run([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(out/'concat.txt'),
                    '-c','copy','-movflags','+faststart',str(combined)],check=True)
    total=sum(s['frames'] for s in summaries)
    manifest=dict(total_frames=total,playback_fps=FPS,episodes=summaries,camera='zed_left',hand='right',depth_comparison=include_depth,
                  notes='Common crop is for display only. Model disagreement is not a ground-truth error.',
                  combined_validation=validate_video(combined,total,args.ffmpeg))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'comparison_metrics.json').write_text(json.dumps(dict(note='Pixel distances are disagreement with WiLoR, not accuracy.',
                                                             episodes=metrics),indent=2)+'\n')
    write_page(out,summaries)
    write_diagnostics(out,diagnostics)
    readme=args.data_root/'hand_2d_comparison_README.md'
    if readme.is_file():
        (out/'README.md').write_text(readme.read_text(),encoding='utf8')
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    main()
