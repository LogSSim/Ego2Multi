#!/usr/bin/env python3
"""Render saved V2/V3 gripper attitudes without estimating or changing them."""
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

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, PW, PH, BLOCK, FPS = 1600, 1430, 800, 450, 560, 15
BG, WHITE, MUTED = (26, 22, 18), (243, 244, 242), (180, 174, 159)
V2, V3, BAD = (65, 170, 251), (204, 223, 61), (85, 85, 248)
METHODS = [('v2_raw', 'V2 | palm frame | raw', V2),
           ('v3_raw', 'V3 | thumb IP / index DIP attitude mean | raw', V3),
           ('v2_smoothed', 'V2 | palm frame | smoothed', V2),
           ('v3_smoothed', 'V3 | thumb IP / index DIP attitude mean | smoothed', V3)]


def crop_with_padding(points,padding,min_width):
    """Allow black margins so virtual geometry outside the RGB is not clipped."""
    points=np.asarray(points).reshape(-1,2)
    points=points[np.isfinite(points).all(axis=1)]
    if not len(points):raise ValueError('No finite projected crop points')
    lo,hi=points.min(axis=0)-padding,points.max(axis=0)+padding
    width=max(float(min_width),hi[0]-lo[0],(hi[1]-lo[1])*PW/PH)
    height=width*PH/PW
    return np.r_[(lo+hi)/2-[width/2,height/2],width,height]


def angle_deg(a, b):
    relative = np.swapaxes(a, -1, -2) @ b
    return np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1)-1)/2,-1,1)))


def steps_deg(a):
    return np.r_[np.nan, angle_deg(a[:-1],a[1:])]


def metrics_for(d):
    diff = {s:angle_deg(d[f'v2_{s}_rotation_matrix'],d[f'v3_{s}_rotation_matrix']) for s in ('raw','smoothed')}
    steps = {m:steps_deg(d[f'{m}_rotation_matrix']) for m,_,_ in METHODS}
    pair = angle_deg(d['thumb_ip_common_gripper_rotation_camera'],d['index_dip_common_gripper_rotation_camera'])
    def upper(values):
        a=np.concatenate([np.asarray(v).ravel() for v in values]);a=a[np.isfinite(a)]
        return max(1., float(a.max())*1.08) if len(a) else 1.
    return dict(diff=diff,steps=steps,pair=pair,diff_hi=upper(diff.values()),
                steps_hi=upper(steps.values()),pair_hi=upper([pair]))


def draw_bones(panel,d,row,crop,labels=False):
    uv=pixel(project(d['fused_selected_joints_camera_m'][row],d['camera_matrix']),crop)
    for a,b in ((0,1),(2,3)):
        line(panel,uv[a],uv[b],(194,188,180),1)
    for j,p in enumerate(uv):
        marker(panel,p,(194,188,180),3,True)
        if labels and np.isfinite(p).all() and np.max(np.abs(p))<10000:
            text(panel,('T-tip','T-IP','I-tip','I-DIP')[j],tuple(np.rint(p+[6,-8]).astype(int)),.42,WHITE,2)


def draw_axes(panel,xyz,R,K,crop,length=.045,labels=True,thickness=2):
    uv=pixel(project(np.vstack([xyz,xyz+length*R.T]),K),crop)
    for j,color in enumerate(AXIS_COLORS,1):
        line(panel,uv[0],uv[j],color,thickness)
        if labels and np.isfinite(uv[j]).all() and np.max(np.abs(uv[j]))<10000:
            text(panel,'XYZ'[j-1],tuple(np.rint(uv[j]+[4,-4]).astype(int)),.4,color,2)
    marker(panel,uv[0],WHITE,4)


def draw_pose(panel,d,row,key,crop,color,cfg):
    xyz,R=d[f'{key}_xyz_m'][row],d[f'{key}_rotation_matrix'][row]
    stage='raw' if key.endswith('_raw') else 'smoothed'
    opening=d[f'gripper_open_{stage}'][row]
    if not d[f'{key}_action_valid'][row] or not (np.isfinite(xyz).all() and np.isfinite(R).all() and np.isfinite(opening)):
        text(panel,'NO VALID ACTION',(18,35),.6,BAD,2)
        return
    T=np.eye(4);T[:3,:3],T[:3,3]=R,xyz
    width=cfg['visualkpts_gripper_width_min']+float(opening)*(cfg['visualkpts_gripper_width_max']-cfg['visualkpts_gripper_width_min'])
    uv=pixel(project(geometry(T,width,cfg),d['camera_matrix']),crop)
    for a,b in ((4,2),(4,3),(2,0),(3,1)):
        line(panel,uv[a],uv[b],color,3)
    for p in uv:
        marker(panel,p,color,3)
    draw_axes(panel,xyz,R,d['camera_matrix'],crop)


def choose_crops(d,shape,cfg):
    hand=project(d['fused_selected_joints_camera_m'].reshape(-1,3),d['camera_matrix'])
    points=[hand]
    for key,_,_ in METHODS:
        for xyz,R in zip(d[f'{key}_xyz_m'],d[f'{key}_rotation_matrix']):
            if not np.isfinite(xyz).all() or not np.isfinite(R).all():continue
            T=np.eye(4);T[:3,:3],T[:3,3]=R,xyz
            uv=project(geometry(T,cfg['visualkpts_gripper_width_max'],cfg),d['camera_matrix'])
            if np.isfinite(uv).all() and np.max(np.abs(uv))<5000:points.append(uv)
    return crop_with_padding(np.concatenate(points),60,800)


def render(rgb,d,row,number,crop,cfg,metrics):
    canvas=np.full((HEIGHT,WIDTH,3),BG,np.uint8);base=warp(rgb,crop)
    for i,(key,label,color) in enumerate(METHODS):
        x,y=(i%2)*PW,(i//2)*BLOCK
        text(canvas,label,(x+14,y+28),.57,color,2)
        text(canvas,f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s',(x+14,y+51),.43,MUTED)
        target=canvas[y+62:y+62+PH,x:x+PW];target[:]=base
        draw_bones(target,d,row,crop);draw_pose(target,d,row,key,crop,color,cfg)
        xyz=d[f'{key}_xyz_m'][row];stage='raw' if key.endswith('_raw') else 'smoothed'
        text(canvas,f'XYZ [m] {xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f} | open={d[f"gripper_open_{stage}"][row]:.3f}',(x+14,y+538),.49,WHITE)
    text(canvas,'Same row: identical XYZ + continuous opening. Attitude differs. Axes: red X / green Y / blue Z. Thin gray bones: raw fused reference.',(14,1138),.44,WHITE)
    chart(canvas,[(metrics['diff']['raw'],WHITE),(metrics['diff']['smoothed'],(230,150,220))],row,d['time_s'],(6,1151,524,231),'V3 vs V2 angle [deg] | white raw / pink smooth',0.,metrics['diff_hi'])
    chart(canvas,[(metrics['steps']['v2_raw'],V2),(metrics['steps']['v3_raw'],V3)],row,d['time_s'],(535,1151,524,231),'Raw attitude step [deg] | orange V2 / cyan V3',0.,metrics['steps_hi'])
    chart(canvas,[(metrics['pair'],(188,167,235))],row,d['time_s'],(1065,1151,524,231),'Thumb-IP vs index-DIP common-frame angle [deg]',0.,metrics['pair_hi'])
    text(canvas,'V3 uses a shortest-geodesic SO(3) midpoint of two MANO joint attitudes in one common rest gripper basis; no Euler-angle averaging.',(14,1400),.43,MUTED)
    text(canvas,'Virtual gripper only; no calibrated hardware TCP or attitude truth. A smaller angle or smoother curve does not demonstrate better accuracy.',(14,1420),.43,MUTED)
    return canvas


def load_episode(ep,data_root):
    source=ep/'orientation_comparison.npz'
    with np.load(source,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    d['_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    # A single constant map is also supported when both MANO joints use the
    # same rest basis; the actual maps are saved by the extractor.
    for name in ('thumb_ip','index_dip'):
        key=f'{name}_common_gripper_rotation_camera'
        if key not in d:
            d[key]=d[f'{name}_global_rotation_camera']@d['mano_rest_to_gripper_rotation']
    records=[json.loads(row) for row in (data_root/ep.name/'frames.jsonl').read_text().splitlines() if row.strip()]
    n=len(records)
    np.testing.assert_array_equal(d['frame_index'],[r['index'] for r in records])
    np.testing.assert_array_equal(d['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
    np.testing.assert_array_equal(d['selected_joint_ids'],[0,7,1,10])
    for key,_,_ in METHODS:
        assert d[f'{key}_xyz_m'].shape==(n,3)
        assert d[f'{key}_rotation_matrix'].shape==(n,3,3)
    for stage in ('raw','smoothed'):
        np.testing.assert_array_equal(d[f'v2_{stage}_xyz_m'],d[f'v3_{stage}_xyz_m'])
    assert d['fused_selected_joints_camera_m'].shape==(n,4,3)
    return d,records


def select_cases(d,number,metrics):
    chosen={}
    for values,label in ((metrics['diff']['raw'],'maximum raw V2/V3 attitude difference'),
                         (metrics['steps']['v3_raw'],'maximum raw V3 attitude step'),
                         (d['gripper_open_raw'],'maximum continuous opening')):
        finite=np.flatnonzero(np.isfinite(values))
        if len(finite):chosen.setdefault(int(finite[np.argmax(values[finite])]),[]).append(label)
    finite=np.flatnonzero(np.isfinite(d['gripper_open_raw']))
    if len(finite):chosen.setdefault(int(finite[np.argmin(d['gripper_open_raw'][finite])]),[]).append('minimum continuous opening')
    return [dict(episode_number=number,row_index=row,frame_index=int(d['frame_index'][row]),time_s=float(d['time_s'][row]),selection='; '.join(labels),
                 raw_v3_v2_angle_deg=float(metrics['diff']['raw'][row]),raw_pair_angle_deg=float(metrics['pair'][row]),
                 image=f'case_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg',detail=f'detail_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg') for row,labels in sorted(chosen.items())]


def save_detail(out,case,rgb,d,row,cfg):
    # An independent raw-only view exposes each source joint attitude and the
    # two competing end-effector attitudes, with no raw/smoothed ambiguity.
    points=[d['fused_selected_joints_camera_m'][row]]
    for name,j in (('thumb_ip',1),('index_dip',3)):
        xyz=d['fused_selected_joints_camera_m'][row,j]
        R=d[f'{name}_common_gripper_rotation_camera'][row]
        points.append(np.vstack([xyz,xyz+.05*R.T]))
    for key in ('v2_raw','v3_raw'):
        T=np.eye(4);T[:3,:3],T[:3,3]=d[f'{key}_rotation_matrix'][row],d[f'{key}_xyz_m'][row]
        points.append(geometry(T,cfg['visualkpts_gripper_width_max'],cfg))
    crop=crop_with_padding(project(np.concatenate(points),d['camera_matrix']),35,360)
    canvas=np.full((1210,WIDTH,3),BG,np.uint8);base=warp(rgb,crop)
    labels=['Thumb IP | converted to common gripper rest basis','Index DIP | converted to common gripper rest basis','V2 raw | palm-derived gripper attitude','V3 raw | two-joint attitude midpoint']
    for i,label in enumerate(labels):
        x,y=(i%2)*PW,(i//2)*555
        text(canvas,label,(x+14,y+27),.57,WHITE if i<2 else (V2 if i==2 else V3),2)
        target=canvas[y+45:y+45+PH,x:x+PW];target[:]=base
        draw_bones(target,d,row,crop,True)
        if i<2:
            name,j=(('thumb_ip',1),('index_dip',3))[i]
            draw_axes(target,d['fused_selected_joints_camera_m'][row,j],d[f'{name}_common_gripper_rotation_camera'][row],d['camera_matrix'],crop,length=.05,thickness=3)
        else:draw_pose(target,d,row,'v2_raw' if i==2 else 'v3_raw',crop,V2 if i==2 else V3,cfg)
        text(canvas,'Joint frame origin: actual fused joint XYZ' if i<2 else 'Shared V2/V3 distal-segment center; identical opening',(x+14,y+524),.44,MUTED)
    text(canvas,f'EP {case["episode_number"]:02d} frame {case["frame_index"]:03d} | V3 vs V2 = {case["raw_v3_v2_angle_deg"]:.2f} deg | two-joint separation = {case["raw_pair_angle_deg"]:.2f} deg',(14,1135),.59,WHITE,2)
    text(canvas,'All panels share one local RGB crop. Red/green/blue are X/Y/Z. Top: raw source joint frames after fixed rest-basis conversion.',(14,1165),.46,MUTED)
    text(canvas,'Bottom: saved raw gripper attitudes. Joint frame conversion is a convention, not robot TCP calibration or an accuracy measurement.',(14,1195),.46,MUTED)
    cv2.imwrite(str(out/case['detail']),canvas)
    return crop


def write_page(out,manifest,cases):
    options='<option value="all">全部三段</option>'+''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources=json.dumps({str(s['number']):{'webm':s['video_webm'],'mp4':s['video']} for s in manifest['episodes']}|{'all':{'webm':'wilor_four_anchor_v3_all.webm','mp4':'wilor_four_anchor_v3_all.mp4'}})
    links=''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["detail"]}">两个关节姿态与V2／V3局部对比</a>：{s["selection"]}</li>' for s in cases)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WiLoR V2 / V3 · 两指末关节姿态</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1600px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:85vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}img{max-width:100%}</style><main>
<h1>V2 ／ V3：位置和开合一致，对比夹爪姿态</h1>
<p>左列V2沿用手掌骨架构造的夹爪姿态；右列V3采用WiLoR MANO拇指IP、食指DIP两个关节的整体姿态，转到共同的静止夹爪坐标约定后，计算最短旋转路径上的中点。姿态中点在SO(3)上计算，不直接平均欧拉角。上行为原始轨迹，下行为平滑轨迹。相同行的XYZ与连续开合完全一致，每段所有帧共用同一固定RGB裁剪。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="wilor_four_anchor_v3_all.mp4" download>下载 MP4</a><a id="download-webm" href="wilor_four_anchor_v3_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="wilor_four_anchor_v3_all.webm" aria-label="V2与V3夹爪姿态原始和平滑对比"></video>
<div class="note">橙色夹爪为V2，青色为V3；红／绿／蓝轴分别为X／Y／Z。细灰线是相同的原始融合末节骨架，仅作参考。下方显示V2／V3姿态角差、原始逐帧旋转量和两个末关节在共同坐标约定中的角差。角差是方案之间的差异，并非姿态误差。裁剪超出原始RGB图像边界的部分采用黑色留白，使虚拟夹爪完整显示。</div>
<p>局部案例上行单独显示拇指IP与食指DIP的原始整体姿态（经过固定静止坐标转换），坐标轴原点在各自关节；下行显示V2与V3的原始夹爪姿态，原点在同一个末节中心。手指弯曲可能使两关节朝向分离，两指旋转的中点是实验定义，未必等于实际夹爪接触面方向。</p>
<p>位置沿用V2四锚点深度融合，ZED左相机系、单位米；全362帧按15fps回放，曲线采用原始时间戳。图示夹爪使用5–18cm宽度，仅作显示。尚未标定真实夹爪TCP、接触垫及相机到机器人变换，没有姿态真值，不能据此判定V3更准确。</p>
<p><a href="contact_sheet.jpg">代表案例</a> · <a href="wilor_four_anchor_v3_attitude.png">姿态角差与旋转步长图</a> · <a href="manifest.json">来源及完整解码验证</a> · <a href="cases.json">案例选择记录</a> · <a href="README.md">说明</a></p><ul>CASES</ul></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;document.getElementById('download-webm').href=sources[c.value].webm;v.load()}c.onchange=loadClip;v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);if(format!=='webm')loadClip();</script></html>'''
    (out/'index.html').write_text(page.replace('OPTIONS',options).replace('SOURCES',sources).replace('CASES',links),encoding='utf8')


def encode_webm(out,manifest,ffmpeg):
    for ep in manifest['episodes']:
        source=out/ep['video'];target=source.with_suffix('.webm')
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(source),'-an','-c:v','libvpx-vp9','-deadline','good','-cpu-used','4','-row-mt','1','-tile-columns','2','-threads','8','-b:v','0','-crf','28','-pix_fmt','yuv420p',str(target)],check=True)
        ep['video_webm']=target.name;ep['webm_validation']=validate_video(target,ep['frames'],ffmpeg)
    playlist=out/'concat_webm.txt';playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    target=out/'wilor_four_anchor_v3_all.webm'
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy',str(target)],check=True)
    manifest['combined_webm_validation']=validate_video(target,manifest['total_frames'],ffmpeg)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'new_data');p.add_argument('--input-root',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--ffmpeg',default=str(ROOT/'preours/.env/bin/ffmpeg'));p.add_argument('--cases-only',action='store_true')
    args=p.parse_args();inputs=args.input_root or args.data_root/'wilor_four_anchor_v3';out=args.output or inputs/'preview';out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'cfg/preprocess/base/VisualKpts.yaml').read_text());episodes=sorted(inputs.glob('episode_*/orientation_comparison.npz'))
    if not episodes:raise ValueError(f'No V3 comparisons in {inputs}')
    summaries,cases,contact=[],[],[]
    for number,path in enumerate(episodes,1):
        ep=path.parent;d,records=load_episode(ep,args.data_root);raw_ep=args.data_root/ep.name
        with np.load(raw_ep/records[0]['file'],allow_pickle=False) as z:crop=choose_crops(d,z['zed_left_rgb'].shape,cfg)
        metrics=metrics_for(d);chosen=select_cases(d,number,metrics);video=out/f'episode_{number:02d}_wilor_four_anchor_v3.mp4';proc=None
        if not args.cases_only:
            proc=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        try:
            for row,record in enumerate(records):
                matching=[c for c in chosen if c['row_index']==row];poster=number==1 and row==len(records)//2
                if args.cases_only and not matching and not poster:continue
                with np.load(raw_ep/record['file'],allow_pickle=False) as z:rgb=cv2.cvtColor(z['zed_left_rgb'],cv2.COLOR_RGB2BGR)
                frame=render(rgb,d,row,number,crop,cfg,metrics)
                if proc:proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if poster:cv2.imwrite(str(out/'poster.jpg'),frame)
                for case in matching:
                    canvas=np.full((HEIGHT+62,WIDTH,3),BG,np.uint8);canvas[:HEIGHT]=frame
                    text(canvas,'CASE: '+case['selection'],(14,HEIGHT+25),.47,WHITE)
                    text(canvas,'Attitude difference is between definitions; no measured pose error or contact truth.',(14,HEIGHT+50),.46,MUTED)
                    cv2.imwrite(str(out/case['image']),canvas)
                    case['detail_crop_xywh']=save_detail(out,case,rgb,d,row,cfg).tolist()
                    contact.append(cv2.resize(canvas,(800,round(canvas.shape[0]*.5)),interpolation=cv2.INTER_AREA))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait()!=0:raise RuntimeError('ffmpeg encoding failed')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=d['_source_sha256']:raise RuntimeError(f'Input changed during rendering: {path}')
        summary=dict(number=number,episode=ep.name,frames=len(records),video=video.name,fixed_rgb_crop_xywh=crop.tolist(),valid_counts={key:int(np.asarray(d[f'{key}_action_valid']).sum()) for key,_,_ in METHODS},source_sha256=d['_source_sha256'])
        if not args.cases_only:summary['validation']=validate_video(video,len(records),args.ffmpeg)
        summaries.append(summary);cases.extend(dict(case,episode=ep.name) for case in chosen)
        print(f'{ep.name}: '+('cases saved' if args.cases_only else f'{len(records)} frames rendered'),flush=True)
    if contact:
        if len(contact)%2:contact.append(np.full_like(contact[0],BG))
        cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack([np.hstack(contact[i:i+2]) for i in range(0,len(contact),2)]))
    (out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    if args.cases_only:return
    playlist=out/'concat.txt';playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries));combined=out/'wilor_four_anchor_v3_all.mp4'
    subprocess.run([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy','-movflags','+faststart',str(combined)],check=True)
    total=sum(s['frames'] for s in summaries);manifest=dict(total_frames=total,playback_fps=FPS,episodes=summaries,note='V2 palm-derived attitude vs V3 MANO thumb-IP/index-DIP attitude geodesic midpoint after common rest-basis conversion. Same-stage XYZ and opening identical. No calibrated robot TCP or attitude truth.',combined_validation=validate_video(combined,total,args.ffmpeg))
    encode_webm(out,manifest,args.ffmpeg);(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for suffix in ('.png','.pdf'):
        scientific=inputs/('wilor_four_anchor_v3_attitude'+suffix)
        if scientific.exists():shutil.copy2(scientific,out/scientific.name)
    write_page(out,manifest,cases)
    (out/'README.md').write_text('''# WiLoR V2 / V3 姿态对照

四面板左列V2手掌骨架构造姿态，右列V3拇指IP/食指DIP整体姿态中点；上原始，下平滑。同一行XYZ与连续开合完全一致，全部来自保存的轨迹，不在可视化中重估或修改。

V3先将两个MANO关节整体旋转转到共同静止夹爪坐标约定，再在SO(3)最短旋转路径上取中点，不平均欧拉角。转换不是实际机器人TCP标定。每段固定RGB裁剪，超出原图边界采用黑色留白以完整显示虚拟夹爪；细灰线为原始融合骨架，仅参考，平滑中心可与原始骨架不重合。

局部图上行分别显示两个原始关节在共同夹爪坐标约定中的姿态，原点在各自融合关节XYZ；下行显示相同中心的V2/V3原始姿态。RGB轴对应X/Y/Z。夹爪5–18cm仅用于显示，无实际TCP、接触垫或姿态真值，方案角差不是误差或准确率。

362帧按15fps显示，曲线采用原始时间戳；分段与合并MP4/WebM完整解码计帧。manifest记录源NPZ SHA256、固定裁剪、四套有效帧数。每段案例选择最大V2/V3原始角差、最大V3原始旋转步长、开合极值，均非接触真值。
''',encoding='utf8');print(f'Completed: {out}',flush=True)


if __name__=='__main__':main()
