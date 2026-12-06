#!/usr/bin/env python3
"""Display HumanEgo virtual end-effector pose and binary gripper commands.

The virtual gripper geometry follows cfg/preprocess/base/VisualKpts.yaml.
No robot SDK, IK, hardware commands, inpainting, or pose filtering is used.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import yaml

from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT, FPS = 1280, 852, 15
BG, WHITE, MUTED = (24, 22, 18), (240, 241, 242), (171, 164, 150)
OPEN, CLOSED = (60, 185, 255), (236, 180, 110)
THUMB, INDEX = (70, 170, 255), (235, 160, 60)


def text(img, msg, xy, scale=.6, color=WHITE, thick=1):
    cv2.putText(img, msg, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def project(points, K):
    p = np.asarray(points) @ K.T
    with np.errstate(invalid='ignore', divide='ignore'):
        uv = p[..., :2] / p[..., 2:3]
    uv[np.asarray(points)[..., 2] <= 0] = np.nan
    return uv


def segments(T, close, cfg):
    width = cfg['visualkpts_gripper_width_min' if close else 'visualkpts_gripper_width_max']
    fl, rd = cfg['visualkpts_gripper_finger_len'], cfg['visualkpts_gripper_root_depth']
    local = np.array([[-width/2, 0, 0], [width/2, 0, 0],
                      [-width/2, -fl, 0], [width/2, -fl, 0], [0, -fl-rd, 0]])
    return local @ T[:3, :3].T + T[:3, 3]


def crop_from(points, w, h):
    p = points[np.isfinite(points).all(1)]
    if not len(p):
        return (0, 0, w, h)
    lo, hi = p.min(0), p.max(0)
    cw = min(float(w), float(h)*4/3, max(440., float(hi[0]-lo[0])+120, (float(hi[1]-lo[1])+120)*4/3))
    ch = cw*3/4
    center = (lo+hi)/2
    xy = np.clip(center-np.array([cw,ch])/2, [0, 0], [w-cw, h-ch])
    return (*xy, cw, ch)


def local_pixels(uv, crop):
    return (uv - crop[:2]) * (np.array([640, 480])/crop[2:])


def line(img, a, b, color, thickness=2):
    if not np.isfinite([a, b]).all():
        return
    a, b = tuple(np.clip(np.rint(a), -10000, 10000).astype(int)), tuple(np.clip(np.rint(b), -10000, 10000).astype(int))
    cv2.line(img, a, b, (15, 15, 15), thickness+2, cv2.LINE_AA)
    cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def render(image, d, source, i, ep_no, K, cfg):
    T = d['T_camera_gripper'][i]
    closed = bool(d['grasp_state'][i])
    color = CLOSED if closed else OPEN
    xyz = source['keypoints_camera_m'][i, 1]
    hand_uv = project(xyz, K)
    verts = segments(T, closed, cfg)
    grip_uv = project(verts, K)
    crop = np.array(crop_from(np.vstack([hand_uv[[0,1,5,6,7,8,9,10]], grip_uv]), image.shape[1], image.shape[0]))
    x,y,cw,ch = crop
    M = np.array([[640/cw, 0, -x*640/cw],[0, 480/ch, -y*480/ch]], np.float32)
    panel = cv2.warpAffine(image, M, (640,480))
    canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    canvas[80:560,:640] = panel
    canvas[80:560,640:] = panel
    left,right = canvas[80:560,:640],canvas[80:560,640:]
    # Only two fingers shown on the source side.
    puv = local_pixels(hand_uv,crop)
    for chain,col in (((5,6,7,0),THUMB),((5,8,9,10,1),INDEX)):
        for a,b in zip(chain,chain[1:]):
            line(left,puv[a],puv[b],col)
        for j in chain:
            if np.isfinite(puv[j]).all():
                cv2.circle(left, tuple(np.rint(puv[j]).astype(int)), 5 if j in (0,1) else 3, col, -1, cv2.LINE_AA)
    guv = local_pixels(grip_uv,crop)
    for a,b in ((4,2),(4,3),(2,0),(3,1)):
        line(right,guv[a],guv[b],color,4)
    for p in guv:
        if np.isfinite(p).all():
            cv2.circle(right,tuple(np.rint(p).astype(int)),5,WHITE,-1,cv2.LINE_AA)
    axes = np.vstack([T[:3,3], T[:3,3] + .05*T[:3,:3].T])
    auv = local_pixels(project(axes,K),crop)
    for j,col in enumerate(((75,75,245),(100,225,100),(245,150,65)),1):
        line(right,auv[0],auv[j],col,2)
        if np.isfinite(auv[j]).all():
            text(right,'XYZ'[j-1],tuple(np.rint(auv[j]+[3,-4]).astype(int)),.45,col)
    history=local_pixels(project(d['T_camera_gripper'][max(0,i-20):i+1,:3,3],K),crop)
    for a,b in zip(history,history[1:]):
        line(right,a,b,(190,190,190),1)
    text(canvas,'WiLoR ViT-H/16 | thumb + index', (18,32),.75,WHITE,2)
    text(canvas,'HumanEgo | virtual end-effector', (660,32),.75,WHITE,2)
    text(canvas,f'EP {ep_no:02d} | frame {i:03d}/{len(d["frame_index"])-1:03d} | t={d["time_s"][i]:.3f}s', (18,63),.55,MUTED)
    text(canvas,f'GRIPPER: {"CLOSE (1)" if closed else "OPEN (0)"}',(660,63),.65,color,2)
    position=T[:3,3]
    angles=np.degrees(d['action_camera_xyz_rpy_grasp'][i,3:6])
    text(canvas,f'XYZ [m]   {position[0]:+.3f}    {position[1]:+.3f}    {position[2]:+.3f}',(20,591),.65)
    text(canvas,f'RPY [deg] {angles[0]:+.1f}    {angles[1]:+.1f}    {angles[2]:+.1f}',(660,591),.65)
    gap=np.linalg.norm(xyz[0]-xyz[1]); palm=np.linalg.norm(xyz[11]-xyz[5])
    text(canvas,f'Tip distance {gap*1000:.1f} mm | palm {palm*1000:.1f} mm | ratio {gap/palm:.2f}',(20,626),.58,MUTED)
    text(canvas,'ZED camera frame | robot-base calibration pending',(660,626),.5,MUTED)
    text(canvas,'OPEN', (20,686),.45,OPEN)
    text(canvas,'CLOSE', (20,714),.45,CLOSED)
    g=d['grasp_state']; start,end=100,1256
    for j in range(len(g)):
        a=round(start+(end-start)*j/len(g)); b=round(start+(end-start)*(j+1)/len(g))
        cv2.rectangle(canvas,(a,668),(b,720),CLOSED if g[j] else OPEN,-1)
    cursor=round(start+(end-start)*(i+.5)/len(g))
    cv2.line(canvas,(cursor,656),(cursor,734),WHITE,3)
    text(canvas,'HumanEgo grasp: 0=open, 1=closed | ratio threshold 1.0, then temporal filtering',(20,765),.56,MUTED)
    text(canvas,'Drawn width follows VisualKpts.yaml (display only); it is not a measured robot jaw width.',(20,801),.51,MUTED)
    text(canvas,'Pose is the fingertip midpoint + MCP/wrist axes. No robot motion has been commanded.',(20,831),.51,MUTED)
    cv2.line(canvas,(640,0),(640,560),(80,80,80),1)
    return canvas


def write_page(out, summaries):
    options='<option value="all">全部片段</option>'+''.join(f'<option value="{s["number"]}">第 {s["number"]} 段 · {s["frames"]} 帧</option>' for s in summaries)
    sources=json.dumps({str(s['number']):s['video'] for s in summaries}|{'all':'robot_actions_all.mp4'})
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WiLoR → HumanEgo 末端姿态与夹爪</title><style>
body{margin:0;background:#121a20;color:#eff3f5;font:16px/1.65 system-ui}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:28px;margin-bottom:8px}p{color:#b9c8d1}video{width:100%;max-height:74vh;background:#000}select,button,a{font:inherit;color:#eff3f5}select,button{background:#2b414e;border:1px solid #496577;border-radius:6px;padding:8px 14px;margin:4px}a{color:#8bc5f6}.toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.note{padding:12px 18px;background:#202c34;border-radius:8px}</style>
<main><h1>WiLoR → HumanEgo：末端姿态与夹爪开合</h1>
<p>左侧：拇指和食指。右侧：双指中点构成的虚拟机械臂末端，随姿态运动，并显示夹爪张开或闭合。</p>
<div class="toolbar"><select id="clip" aria-label="选择片段">OPTIONS</select><button id="back">上一帧</button><button id="next">下一帧</button><select id="speed" aria-label="播放速度"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option></select><a id="download" href="robot_actions_all.mp4" download>下载视频</a></div>
<video id="video" aria-label="末端姿态与夹爪开合视频" controls playsinline preload="metadata" poster="poster.jpg" src="robot_actions_all.mp4"></video>
<div class="note">位姿：两指尖中点 + 指根/手腕定义的三个轴；开合：沿用 HumanEgo WiLoR 的掌长比例判断及去抖，0=张开、1=闭合。夹爪画法使用项目 VisualKpts 尺寸，图示开口宽度不是实机标定值。</div>
<p>当前为 ZED 相机坐标系、位置单位米。转换为实际机械臂基座下的 TCP，需要相机—基座和夹持点—TCP 标定；本次仅生成离线动作文件。若相机移动，还需要逐帧相机位姿。</p>
<p><a href="contact_sheet.jpg">动作预览</a> · <a href="manifest.json">视频检查记录</a></p></main>
<script>const sources=SOURCES,v=document.getElementById('video'),c=document.getElementById('clip'),sp=document.getElementById('speed'); c.onchange=()=>{v.src=sources[c.value];document.getElementById('download').href=v.src;v.load();};v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(sp.value)});sp.onchange=()=>{v.playbackRate=Number(sp.value)};function step(d){v.pause();if(!Number.isFinite(v.duration))return;const last=Math.max(0,Math.round(v.duration*15)-1),frame=Math.max(0,Math.min(last,Math.floor(v.currentTime*15+1e-4)+d));v.currentTime=(frame+0.25)/15;}document.getElementById('back').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);</script></html>'''
    (out/'index.html').write_text(html.replace('OPTIONS',options).replace('SOURCES',sources),encoding='utf8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    ap.add_argument('--ffmpeg',default=str(ROOT/'preours/.env/bin/ffmpeg'))
    args=ap.parse_args()
    out=args.data_root/'wilor_robot_actions_preview';out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'cfg/preprocess/base/VisualKpts.yaml').read_text())
    episodes=sorted(p for p in args.data_root.glob('episode_*') if p.is_dir())
    summaries=[];posters=[]
    for num,ep in enumerate(episodes,1):
        with np.load(ep/'wilor_robot_actions.npz') as z:d={k:z[k] for k in z.files}
        with np.load(ep/'hand_pose_wilor_official.npz') as z:source={k:z[k] for k in ('keypoints_camera_m','camera_matrix','frame_index')}
        records=[json.loads(l) for l in (ep/'frames.jsonl').read_text().splitlines() if l.strip()]
        np.testing.assert_array_equal(d['frame_index'],source['frame_index'])
        if not d['valid'].all():raise ValueError('This preview requires valid actions; handle gaps before rendering')
        path=out/f'episode_{num:02d}_robot_actions.mp4'
        proc=subprocess.Popen([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
        closed=np.flatnonzero(d['grasp_state']==1)
        representative=int(closed[len(closed)//2]) if len(closed) else len(records)//2
        try:
            for i,r in enumerate(records):
                with np.load(ep/r['file']) as z:image=cv2.cvtColor(z['zed_left_rgb'],cv2.COLOR_RGB2BGR)
                frame=render(image,d,source,i,num,source['camera_matrix'],cfg)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if i in (0,representative):
                    cv2.imwrite(str(out/f'ep{num:02d}_frame_{i:03d}.jpg'),frame)
                    posters.append(frame.copy())
                    if num==1 and i==representative:cv2.imwrite(str(out/'poster.jpg'),frame)
        finally:
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError('ffmpeg encoding failed')
        info=validate_video(path,len(records),args.ffmpeg)
        summaries.append(dict(number=num,episode=ep.name,frames=len(records),video=path.name,validation=info))
        print(f'{ep.name}: {len(records)} frames rendered',flush=True)
    cv2.imwrite(str(out/'contact_sheet.jpg'),np.vstack([cv2.resize(x,(960,639)) for x in posters]))
    playlist=out/'concat.txt';playlist.write_text(''.join(f"file '{s['video']}'\n" for s in summaries))
    combined=out/'robot_actions_all.mp4'
    subprocess.run([args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy','-movflags','+faststart',str(combined)],check=True)
    manifest=dict(episodes=summaries,total_frames=sum(x['frames'] for x in summaries),playback_fps=FPS,
                  camera='zed_left',robot_base_calibrated=False,
                  gripper_geometry_source='cfg/preprocess/base/VisualKpts.yaml; display only',
                  combined_validation=validate_video(combined,sum(x['frames'] for x in summaries),args.ffmpeg))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    write_page(out,summaries)
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':main()
