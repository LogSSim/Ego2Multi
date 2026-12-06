#!/usr/bin/env python3
"""Render saved V4/V5 gripper centers with shared joint-midpoint attitudes."""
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
from visualize_wilor_four_anchor_v2 import warp, pixel, marker, chart, depth_image
from visualize_wilor_four_anchor_v3 import crop_with_padding

ROOT=Path(__file__).resolve().parents[1]
WIDTH,HEIGHT,PW,PH,BLOCK,FPS=1600,1430,800,450,560,15
BG,WHITE,MUTED=(26,22,18),(243,244,242),(180,174,159)
V4,V5,BAD=(65,170,251),(204,223,61),(85,85,248)
METHODS=[('v4_raw','V4 | thumb IP / index DIP center | raw',V4),
         ('v5_raw','V5 | thumb-tip / index-tip center | raw',V5),
         ('v4_smoothed','V4 | thumb IP / index DIP center | smoothed',V4),
         ('v5_smoothed','V5 | thumb-tip / index-tip center | smoothed',V5)]
JOINT_LABELS=('T-tip (0)','T-IP (7)','I-tip (1)','I-DIP (10)')
JOINT_COLORS=((235,138,226),(194,100,188),(252,190,91),(188,129,45))


def stage_for(key):return 'raw' if key.endswith('_raw') else 'smoothed'


def steps(xyz):return np.r_[np.nan,np.linalg.norm(np.diff(xyz,axis=0),axis=1)*1000]


def metrics_for(d):
    z=[d[f'{key}_xyz_m'][:,2] for key,_,_ in METHODS]
    zfinite=np.concatenate(z);zfinite=zfinite[np.isfinite(zfinite)]
    delta={s:np.linalg.norm(d[f'v5_{s}_xyz_m']-d[f'v4_{s}_xyz_m'],axis=1)*1000 for s in ('raw','smoothed')}
    step={key:steps(d[f'{key}_xyz_m']) for key,_,_ in METHODS}
    def upper(values):
        a=np.concatenate([np.asarray(v).ravel() for v in values]);a=a[np.isfinite(a)]
        return max(1.,float(a.max())*1.08) if len(a) else 1.
    return dict(z=z,zrange=(float(zfinite.min())-.025,float(zfinite.max())+.025),delta=delta,step=step,delta_hi=upper(delta.values()),step_hi=upper(step.values()))


def draw_bones(panel,d,row,crop,labels=False):
    uv=pixel(project(d['fused_reference_joints_camera_m'][row],d['camera_matrix']),crop)
    for a,b in ((0,1),(2,3)):line(panel,uv[a],uv[b],JOINT_COLORS[a],2)
    # Highlight the two selected joints and connect their 3D midpoint reference.
    line(panel,uv[0],uv[2],(175,175,175),1)
    for j,p in enumerate(uv):
        marker(panel,p,JOINT_COLORS[j],5 if j in (0,2) else 4,True)
        if labels and np.isfinite(p).all() and np.max(np.abs(p))<10000:
            # Keep endpoint labels apart as each distal bone changes direction.
            a,b=(0,1) if j<2 else (2,3)
            near_vertical=abs(uv[a,1]-uv[b,1])>abs(uv[a,0]-uv[b,0])
            above=(uv[j,1]<uv[b if j==a else a,1])
            shift=[7,-12 if above else 24] if near_vertical else ([7,24] if j%2==0 else [7,-12])
            text(panel,JOINT_LABELS[j],tuple(np.rint(p+shift).astype(int)),.49,JOINT_COLORS[j],2)


def draw_pose(panel,d,row,key,crop,color,cfg):
    xyz=d[f'{key}_xyz_m'][row];stage=stage_for(key)
    R,opening=d[f'{stage}_rotation_matrix'][row],d[f'gripper_open_{stage}'][row]
    if not d[f'{stage}_action_valid'][row] or not (np.isfinite(xyz).all() and np.isfinite(R).all() and np.isfinite(opening)):
        text(panel,'NO VALID ACTION',(18,35),.6,BAD,2);return
    T=np.eye(4);T[:3,:3],T[:3,3]=R,xyz
    width=cfg['visualkpts_gripper_width_min']+float(opening)*(cfg['visualkpts_gripper_width_max']-cfg['visualkpts_gripper_width_min'])
    uv=pixel(project(geometry(T,width,cfg),d['camera_matrix']),crop)
    for a,b in ((4,2),(4,3),(2,0),(3,1)):line(panel,uv[a],uv[b],color,3)
    for p in uv:marker(panel,p,color,3)
    uv=pixel(project(np.vstack([xyz,xyz+.045*R.T]),d['camera_matrix']),crop)
    for j,color_axis in enumerate(AXIS_COLORS,1):
        line(panel,uv[0],uv[j],color_axis,2)
        if np.isfinite(uv[j]).all() and np.max(np.abs(uv[j]))<10000:
            text(panel,'XYZ'[j-1],tuple(np.rint(uv[j]+[4,-4]).astype(int)),.4,color_axis,2)
    marker(panel,uv[0],WHITE,5)


def choose_crop(d,cfg):
    points=[project(d['fused_reference_joints_camera_m'].reshape(-1,3),d['camera_matrix'])]
    for key,_,_ in METHODS:
        stage=stage_for(key)
        for xyz,R in zip(d[f'{key}_xyz_m'],d[f'{stage}_rotation_matrix']):
            if not np.isfinite(xyz).all() or not np.isfinite(R).all():continue
            T=np.eye(4);T[:3,:3],T[:3,3]=R,xyz
            uv=project(geometry(T,cfg['visualkpts_gripper_width_max'],cfg),d['camera_matrix'])
            if np.isfinite(uv).all() and np.max(np.abs(uv))<5000:points.append(uv)
    return crop_with_padding(np.concatenate(points),60,800)


def render(rgb,d,row,number,crop,cfg,metrics):
    canvas=np.full((HEIGHT,WIDTH,3),BG,np.uint8);base=warp(rgb,crop)
    for i,(key,label,color) in enumerate(METHODS):
        x,y=(i%2)*PW,(i//2)*BLOCK
        text(canvas,label,(x+14,y+28),.59,color,2)
        text(canvas,f'EP {number:02d} | frame {int(d["frame_index"][row]):03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][row]:.3f}s',(x+14,y+51),.43,MUTED)
        target=canvas[y+62:y+62+PH,x:x+PW];target[:]=base
        draw_bones(target,d,row,crop);draw_pose(target,d,row,key,crop,color,cfg)
        xyz=d[f'{key}_xyz_m'][row];stage=stage_for(key)
        text(canvas,f'XYZ [m] {xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f} | open={d[f"gripper_open_{stage}"][row]:.0f}',(x+14,y+538),.49,WHITE)
    text(canvas,'Same row: identical joint-midpoint attitude + binary opening. Raw fused bones are the shared reference. Axes: red X / green Y / blue Z.',(14,1138),.44,WHITE)
    chart(canvas,[(metrics['z'][0],V4),(metrics['z'][1],V5)],row,d['time_s'],(6,1151,524,231),'Raw center Z [m] | orange V4 / cyan V5',*metrics['zrange'])
    chart(canvas,[(metrics['delta']['raw'],WHITE),(metrics['delta']['smoothed'],(230,150,220))],row,d['time_s'],(535,1151,524,231),'V5 - V4 distance [mm] | white raw / pink smooth',0.,metrics['delta_hi'])
    chart(canvas,[(metrics['step']['v4_raw'],V4),(metrics['step']['v5_raw'],V5)],row,d['time_s'],(1065,1151,524,231),'Raw position step [mm] | orange V4 / cyan V5',0.,metrics['step_hi'])
    text(canvas,'V4 = mean(thumb IP, index DIP). V5 = mean(thumb tip, index tip). Same four-anchor depth translation.',(14,1400),.44,MUTED)
    text(canvas,'Centers are 3D averages before projection. Virtual gripper only; no calibrated hardware TCP, pad thickness or 3D truth.',(14,1420),.44,MUTED)
    return canvas


def load_episode(ep,data_root):
    source=ep/'center_comparison.npz'
    with np.load(source,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    d['_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    records=[json.loads(row) for row in (data_root/ep.name/'frames.jsonl').read_text().splitlines() if row.strip()]
    n=len(records)
    np.testing.assert_array_equal(d['frame_index'],[r['index'] for r in records])
    np.testing.assert_array_equal(d['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
    np.testing.assert_array_equal(d['selected_joint_ids'],[0,1])
    np.testing.assert_array_equal(d['reference_joint_ids'],[0,7,1,10])
    assert d['fused_selected_joints_camera_m'].shape==(n,2,3)
    for stage in ('raw','smoothed'):
        if f'{stage}_rotation_matrix' not in d:d[f'{stage}_rotation_matrix']=d[f'v5_{stage}_rotation_matrix']
        if f'{stage}_action_valid' not in d:d[f'{stage}_action_valid']=d[f'v5_{stage}_action_valid']
        if f'v4_{stage}_rotation_matrix' in d:
            np.testing.assert_array_equal(d[f'v4_{stage}_rotation_matrix'],d[f'v5_{stage}_rotation_matrix'])
        assert set(np.unique(d[f'gripper_open_{stage}'])).issubset({0,1})
        np.testing.assert_array_equal(d[f'gripper_open_{stage}'],1-d[f'grasp_state_{stage}'])
        assert d[f'{stage}_rotation_matrix'].shape==(n,3,3)
    np.testing.assert_array_equal(d['gripper_open_raw'],d['gripper_open_smoothed'])
    for key,_,_ in METHODS:assert d[f'{key}_xyz_m'].shape==(n,3)
    assert d['fused_reference_joints_camera_m'].shape==(n,4,3)
    return d,records


def select_cases(d,number,metrics):
    chosen={}
    for values,fn,label in ((metrics['delta']['raw'],np.argmax,'maximum raw V5/V4 center difference'),
                           (metrics['step']['v5_raw'],np.argmax,'maximum raw V5 position step'),
                           (d['gripper_open_raw'],np.argmax,'maximum binary opening'),
                           (d['gripper_open_raw'],np.argmin,'minimum binary opening')):
        finite=np.flatnonzero(np.isfinite(values))
        if len(finite):chosen.setdefault(int(finite[fn(values[finite])]),[]).append(label)
    transitions=np.flatnonzero(np.diff(d['gripper_open_raw'])!=0)+1
    if len(transitions):chosen.setdefault(int(transitions[0]),[]).append('first binary opening transition')
    return [dict(episode_number=number,row_index=row,frame_index=int(d['frame_index'][row]),time_s=float(d['time_s'][row]),selection='; '.join(labels),raw_v5_v4_shift_mm=float(metrics['delta']['raw'][row]),raw_v5_step_mm=float(metrics['step']['v5_raw'][row]) if np.isfinite(metrics['step']['v5_raw'][row]) else None,image=f'case_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg',detail=f'detail_ep{number:02d}_frame{int(d["frame_index"][row]):03d}.jpg') for row,labels in sorted(chosen.items())]


def save_detail(out,case,rgb,depth,d,row):
    points=np.vstack([d['fused_reference_joints_camera_m'][row],d['v4_raw_xyz_m'][row],d['v5_raw_xyz_m'][row]])
    crop=crop_with_padding(project(points,d['camera_matrix']),50,300)
    canvas=np.full((630,WIDTH,3),BG,np.uint8)
    for col,image in enumerate((rgb,depth_image(depth))):
        panel=warp(image,crop);draw_bones(panel,d,row,crop,True)
        for key,color,label in (('v4_raw',V4,'V4'),('v5_raw',V5,'V5')):
            p=pixel(project(d[f'{key}_xyz_m'][row:row+1],d['camera_matrix'])[0],crop)
            marker(panel,p,color,8)
            if np.isfinite(p).all() and np.max(np.abs(p))<10000:
                shift=[-40,25] if key=='v4_raw' else [12,-12]
                text(panel,label,tuple(np.rint(p+shift).astype(int)),.6,color,2)
        canvas[75:525,col*PW:(col+1)*PW]=panel
    text(canvas,f'EP {case["episode_number"]:02d} frame {case["frame_index"]:03d} | raw centers + selected joints',(14,30),.61,WHITE,2)
    text(canvas,'Same local crop | aligned depth reference',(PW+14,30),.50,WHITE,2)
    text(canvas,'T / I = thumb / index. Rings: tip / IP / DIP. Gray line: two selected joints.',(14,60),.46,MUTED)
    delta=d['v5_raw_xyz_m'][row]-d['v4_raw_xyz_m'][row]
    text(canvas,f'V5 - V4 [mm]: X {delta[0]*1000:+.2f}  Y {delta[1]*1000:+.2f}  Z {delta[2]*1000:+.2f} | distance {np.linalg.norm(delta)*1000:.2f}',(14,554),.58,WHITE,2)
    text(canvas,'Orange V4: 3D midpoint of IP (7) / DIP (10). Cyan V5: 3D midpoint of thumb tip (0) / index tip (1).',(14,584),.50,MUTED)
    text(canvas,'Same fused translation; bones are model projections. Black depth = missing. Center shift is not measured accuracy.',(14,614),.47,MUTED)
    cv2.imwrite(str(out/case['detail']),canvas)
    case['detail_panel_size_wh']=[PW,PH]
    case['detail_panel_origin_xy']=[[0,75],[PW,75]]
    case['detail_scale_xy']=(np.array([PW,PH])/crop[2:]).tolist()
    case['detail_centers_camera_m']={key:d[f'{key}_xyz_m'][row].tolist() for key in ('v4_raw','v5_raw')}
    case['detail_centers_rgb_uv']={key:project(d[f'{key}_xyz_m'][row:row+1],d['camera_matrix'])[0].tolist() for key in ('v4_raw','v5_raw')}
    case['detail_center_colors_bgr']={'v4_raw':list(V4),'v5_raw':list(V5)}
    return crop


def write_page(out,manifest,cases):
    options='<option value="all">全部三段</option>'+''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in manifest['episodes'])
    sources=json.dumps({str(s['number']):{'webm':s['video_webm'],'mp4':s['video']} for s in manifest['episodes']}|{'all':{'webm':'wilor_four_anchor_v5_all.webm','mp4':'wilor_four_anchor_v5_all.mp4'}})
    links=''.join(f'<li><a href="{s["image"]}">第{s["episode_number"]}段 帧{s["frame_index"]}</a> · <a href="{s["detail"]}">关节与中心局部放大</a>：{s["selection"]}</li>' for s in cases)
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WiLoR V4 / V5 · 两指尖中心</title><style>body{margin:0;background:#141a20;color:#eef3f5;font:16px/1.65 system-ui}main{max-width:1600px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#bac9d1}video{width:100%;max-height:85vh;background:#000}button,select,a{font:inherit}button,select{background:#2c404c;color:#eef3f5;border:1px solid #506475;border-radius:6px;padding:8px 13px;margin:4px}a{color:#9fd1ff}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.note{padding:12px 18px;background:#253641;border-radius:8px}img{max-width:100%}</style><main>
<h1>V4 ／ V5：姿态和开合一致，对比夹爪中心</h1>
<p>左列V4的位置是拇指IP与食指DIP的3D中点；右列V5改为拇指尖与食指尖的3D中点。上行为原始轨迹，下行为平滑轨迹。相同行的姿态与二值开合完全一致，显示open=0为闭合、open=1为张开；实际动作末列grasp_state方向相反（1闭合、0张开）。沿用V4两关节姿态中点。指尖没有独立MANO旋转，其姿态继承各自末节IP／DIP关节，因此V5姿态和V4完全一致。每段所有帧共用同一固定RGB裁剪。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select><a id="download" href="wilor_four_anchor_v5_all.mp4" download>下载 MP4</a><a id="download-webm" href="wilor_four_anchor_v5_all.webm" download>下载 WebM</a></div>
<video id="video" controls playsinline preload="metadata" poster="poster.jpg" src="wilor_four_anchor_v5_all.webm" aria-label="V4与V5夹爪中心原始和平滑对比"></video>
<div class="note">橙色夹爪为V4，青色为V5；白点为轨迹中心，红／绿／蓝轴分别为X／Y／Z。骨架圆环标注T-tip(0)、T-IP(7)、I-tip(1)、I-DIP(10)，编号为当前保存的WiLoR骨架编号，从0开始。细灰线连接两个选中的指尖，所有面板显示同一原始融合骨架作为参考。</div>
<p>V5保留原四掌部锚点深度融合的整体平移，先在3D中求两指尖中点，再投影到RGB显示；没有在2D中求中点后采深度。平滑版XYZ从V5原始轨迹重新计算，姿态和开合沿用V4相应版本。下方曲线为原始中心Z、两版中心距离及原始位置逐帧步长。</p>
<p>局部放大图左侧RGB、右侧对齐深度，橙色V4与青色V5中心同时显示。深度只作为参考，骨架是融合模型的投影，不代表各指尖和关节直接有深度测量。黑色深度表示缺失，显示范围0.2–1.2m。坐标为ZED左相机系、单位米；362帧按15fps回放，曲线采用原始时间戳。</p>
<p>虚拟夹爪使用5–18cm宽度，仅作显示。V5定义的指尖中点并未标定为真实夹爪TCP或接触面中心；没有3D真值，中心偏移、步长变化与画面贴合程度均不能作为准确率。</p>
<p><a href="contact_sheet.jpg">代表案例</a> · <a href="wilor_four_anchor_v5_paths.png">3D路径、XYZ偏移与步长图</a> · <a href="manifest.json">来源及完整解码验证</a> · <a href="cases.json">案例选择记录</a> · <a href="README.md">说明</a></p><ul>CASES</ul></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'),format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';function loadClip(){v.src=sources[c.value][format];document.getElementById('download').href=sources[c.value].mp4;document.getElementById('download-webm').href=sources[c.value].webm;v.load()}c.onchange=loadClip;v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),f=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(f+.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);if(format!=='webm')loadClip();</script></html>'''
    (out/'index.html').write_text(page.replace('OPTIONS',options).replace('SOURCES',sources).replace('CASES',links),encoding='utf8')


def encode_webm(out,manifest,ffmpeg):
    for ep in manifest['episodes']:
        source=out/ep['video'];target=source.with_suffix('.webm')
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(source),'-an','-c:v','libvpx-vp9','-deadline','good','-cpu-used','4','-row-mt','1','-tile-columns','2','-threads','8','-b:v','0','-crf','28','-pix_fmt','yuv420p',str(target)],check=True)
        ep['video_webm']=target.name;ep['webm_validation']=validate_video(target,ep['frames'],ffmpeg)
    playlist=out/'concat_webm.txt';playlist.write_text(''.join(f"file '{s['video_webm']}'\n" for s in manifest['episodes']))
    target=out/'wilor_four_anchor_v5_all.webm'
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy',str(target)],check=True)
    manifest['combined_webm_validation']=validate_video(target,manifest['total_frames'],ffmpeg)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'new_data');p.add_argument('--input-root',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--ffmpeg',default=str(ROOT/'preours/.env/bin/ffmpeg'));p.add_argument('--cases-only',action='store_true')
    args=p.parse_args();inputs=args.input_root or args.data_root/'wilor_four_anchor_v5';out=args.output or inputs/'preview';out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'cfg/preprocess/base/VisualKpts.yaml').read_text());episodes=sorted(inputs.glob('episode_*/center_comparison.npz'))
    if not episodes:raise ValueError(f'No V5 comparisons in {inputs}')
    summaries,cases,contact=[],[],[]
    for number,path in enumerate(episodes,1):
        ep=path.parent;d,records=load_episode(ep,args.data_root);raw_ep=args.data_root/ep.name
        crop=choose_crop(d,cfg);metrics=metrics_for(d);chosen=select_cases(d,number,metrics);video=out/f'episode_{number:02d}_wilor_four_anchor_v5.mp4';proc=None
        if not args.cases_only:
            proc=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        try:
            for row,record in enumerate(records):
                matching=[c for c in chosen if c['row_index']==row];poster=number==1 and row==len(records)//2
                if args.cases_only and not matching and not poster:continue
                with np.load(raw_ep/record['file'],allow_pickle=False) as z:rgb=cv2.cvtColor(z['zed_left_rgb'],cv2.COLOR_RGB2BGR);depth=z['zed_depth_m']
                frame=render(rgb,d,row,number,crop,cfg,metrics)
                if proc:proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if poster:cv2.imwrite(str(out/'poster.jpg'),frame)
                for case in matching:
                    canvas=np.full((HEIGHT+62,WIDTH,3),BG,np.uint8);canvas[:HEIGHT]=frame
                    text(canvas,'CASE: '+case['selection'],(14,HEIGHT+25),.47,WHITE)
                    text(canvas,'Center shift is a definition difference; no measured 3D error or contact truth.',(14,HEIGHT+50),.46,MUTED)
                    cv2.imwrite(str(out/case['image']),canvas)
                    case['detail_crop_xywh']=save_detail(out,case,rgb,depth,d,row).tolist()
                    contact.append(cv2.resize(canvas,(800,round(canvas.shape[0]*.5)),interpolation=cv2.INTER_AREA))
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait()!=0:raise RuntimeError('ffmpeg encoding failed')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=d['_source_sha256']:raise RuntimeError(f'Input changed during rendering: {path}')
        summary=dict(number=number,episode=ep.name,frames=len(records),video=video.name,fixed_rgb_crop_xywh=crop.tolist(),valid_counts={key:int(np.asarray(d[f'{stage_for(key)}_action_valid']).sum()) for key,_,_ in METHODS},source_sha256=d['_source_sha256'])
        if not args.cases_only:summary['validation']=validate_video(video,len(records),args.ffmpeg)
        summaries.append(summary);cases.extend(dict(case,episode=ep.name) for case in chosen)
        print(f'{ep.name}: '+('cases saved' if args.cases_only else f'{len(records)} frames rendered'),flush=True)
    if contact:
        if len(contact)%2:contact.append(np.full_like(contact[0],BG))
        cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack([np.hstack(contact[i:i+2]) for i in range(0,len(contact),2)]))
    (out/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    if args.cases_only:return
    playlist=out/'concat.txt';playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries));combined=out/'wilor_four_anchor_v5_all.mp4'
    subprocess.run([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy','-movflags','+faststart',str(combined)],check=True)
    total=sum(s['frames'] for s in summaries);manifest=dict(total_frames=total,playback_fps=FPS,episodes=summaries,note='V4 thumb-IP/index-DIP center vs V5 thumb-tip/index-tip 3D midpoint. Same-stage rotation and binary opening are identical; original four-anchor depth translation retained. No calibrated robot TCP or 3D truth.',combined_validation=validate_video(combined,total,args.ffmpeg))
    encode_webm(out,manifest,args.ffmpeg);(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for suffix in ('.png','.pdf'):
        scientific=inputs/('wilor_four_anchor_v5_paths'+suffix)
        if scientific.exists():shutil.copy2(scientific,out/scientific.name)
    write_page(out,manifest,cases)
    (out/'README.md').write_text('''# WiLoR V4 / V5 中心对照

四面板左列V4拇指IP与食指DIP中点，右列V5拇指尖与食指尖的3D中点；上原始，下平滑。同一行姿态和二值开合完全一致，全部来自保存轨迹，不在可视化中重估或修改。

V5 = mean(WiLoR MPS21 joint 0, joint 1) + 原四锚点depth fuse平移。先在3D中求平均，再投影到RGB；不是2D中点采深度。V4对应关节[7,10]的3D中点。指尖没有独立MANO旋转，继承各自末节IP／DIP关节姿态，所以V5姿态与V4完全一致。XYZ从V5原始轨迹重新平滑，姿态/开合沿用V4各自阶段。

全部面板显示同一原始融合末节骨架作为参考。T/I为拇指/食指，圆环和编号分别标注两指尖及IP/DIP，细灰线连接0和1；白点为各轨迹中心。平滑中心可与原始骨架不同。每段采用固定RGB裁剪，超出原图边界采用黑色留白以完整显示虚拟夹爪。

局部图RGB和对齐深度共用紧裁剪，橙V4/青V5同时显示，关节标签从0开始。深度色域0.2–1.2m，黑为缺失。骨架是融合模型投影，不代表各点直接测得深度。

ZED左相机坐标，米。夹爪5–18cm仅显示，无实际TCP、接触垫或3D真值，方案距离不是精度误差。362帧按15fps显示，曲线用原始时间戳；分段与合并MP4/WebM完整解码计帧。manifest记录源NPZ SHA256、固定裁剪与四套有效帧数。每段案例选择最大原始中心距离、最大V5原始位置步长、二值张开／闭合状态及首个状态切换。
''',encoding='utf8');print(f'Completed: {out}',flush=True)


if __name__=='__main__':main()
