#!/usr/bin/env python3
"""Render all saved frames of the three Oct19 replay episodes. No inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261019'
OUT = BATCH / 'replay_preview'
FFMPEG = str(ROOT / 'preours/.env/bin/ffmpeg')
FPS, WIDTH, HEIGHT = 15, 1600, 1080
BG, WHITE, MUTED = (24, 22, 20), (243, 243, 240), (180, 182, 183)
THUMB, INDEX, OTHER = (0, 190, 255), (255, 215, 40), (85, 225, 100)
EPISODES = (
    'episode_20261019_173445_436125_02687f',
    'episode_20261019_173531_368467_4b76c3',
    'episode_20261019_173404_234685_bf288b',
)
S_CHAINS = [(0,1,2,3,4), (0,5,6,7,8), (0,9,10,11,12), (0,13,14,15,16), (0,17,18,19,20)]
M_CHAINS = [(5,6,7,0), (5,8,9,10,1), (5,11,12,13,2), (5,14,15,16,3), (5,17,18,19,4)]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(im, value, xy, scale=.58, color=WHITE, thick=1):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def project(xyz, K):
    xyz = np.asarray(xyz, float)
    result = np.full(xyz.shape[:-1] + (2,), np.nan)
    good = np.isfinite(xyz).all(-1) & (xyz[...,2] > 0)
    uvw = xyz[good] @ K.T
    result[good] = uvw[:,:2] / uvw[:,2:]
    return result


def fixed_crop(w, s, fused_uv):
    points = np.concatenate([w['keypoints_projection_px'][:,0].reshape(-1,2),
        s['keypoints_2d_px'][s['keypoint_valid']], fused_uv.reshape(-1,2)])
    points = points[np.isfinite(points).all(-1)]
    assert len(points)
    lo, hi = points.min(0)-48, points.max(0)+48
    center = (lo+hi)/2
    width = max(float(hi[0]-lo[0]), float(hi[1]-lo[1])*16/9, 480.)
    return np.r_[center-[width/2,width*9/32], [width,width*9/16]]


def affine(crop):
    x,y,w,h = crop
    return np.array([[800/w,0,-x*800/w],[0,450/h,-y*450/h]])


def transform(uv, crop):
    return (np.asarray(uv)-crop[:2]) * np.array([800/crop[2],450/crop[3]])


def draw_bones(im, uv, valid, chains, tips):
    valid = np.asarray(valid) & np.isfinite(uv).all(-1) & (np.abs(uv).max(-1)<10000)
    for finger, chain in enumerate(chains):
        color = THUMB if finger==0 else INDEX if finger==1 else OTHER
        for a,b in zip(chain[:-1],chain[1:]):
            if valid[a] and valid[b]:
                pa,pb = tuple(np.rint(uv[a]).astype(int)),tuple(np.rint(uv[b]).astype(int))
                cv2.line(im,pa,pb,(18,18,18),6,cv2.LINE_AA)
                cv2.line(im,pa,pb,color,3,cv2.LINE_AA)
        for j in chain:
            if valid[j]:
                p = tuple(np.rint(uv[j]).astype(int))
                radius = 6 if j in tips else 4
                cv2.circle(im,p,radius+2,(18,18,18),-1,cv2.LINE_AA)
                cv2.circle(im,p,radius,color,-1,cv2.LINE_AA)
    for j,label,col in [(tips[0],'T',THUMB),(tips[1],'I',INDEX)]:
        if valid[j]:
            p = np.rint(uv[j]).astype(int)
            put(im,label,tuple(p+[9,-8]),.53,col,2)


def render(rgb, w, s, f, v, fused_uv, row, number, crop):
    canvas = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    n = len(v['frame_index'])
    state = int(v['grasp_state'][row])
    label = 'OPEN (0)' if state==0 else 'CLOSED (1)' if state==1 else 'INVALID'
    put(canvas,f'OCT19 | REPLAY {number}/3 | LEFT HAND | frame {int(v["frame_index"][row]):03d}/{n-1:03d}',(16,28),.73,WHITE,2)
    put(canvas,f't = {float(v["time_s"][row]):.3f} s  |  15 fps  |  grasp: {label}  |  {str(f["position_source"][row])}',(16,57),.58,MUTED)
    if v['pose_held_for_gripper_switch'][row]:
        put(canvas,'SWITCH: V6 pose held from previous frame',(900,54),.63,THUMB,2)
    top, bottom = 110, 594
    overview = cv2.resize(rgb,(800,450),interpolation=cv2.INTER_AREA)
    x,y,cw,ch = crop
    a,b = tuple(np.rint(np.array([x,y])*[.625,.625]).astype(int)),tuple(np.rint(np.array([x+cw,y+ch])*[.625,.625]).astype(int))
    cv2.rectangle(overview,a,b,(80,200,255),2,cv2.LINE_AA)
    clean = cv2.warpAffine(rgb,affine(crop),(800,450),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=BG)
    canvas[top:top+450,:800] = overview
    canvas[top:top+450,800:] = clean
    left, right = clean.copy(),clean.copy()
    suv = transform(s['keypoints_2d_px'][row],crop)
    draw_bones(left,suv,s['keypoint_valid'][row],S_CHAINS,(4,8))
    muv = transform(fused_uv[row],crop)
    draw_bones(right,muv,np.full(21,bool(f['valid'][row])),M_CHAINS,(0,1))
    # Axes come from the exact uploaded smoothed V6 camera pose; the skeleton remains at the current frame.
    if v['action_valid'][row]:
        T = v['T_camera_gripper'][row]
        xyz = np.vstack([T[:3,3], T[:3,3] + .04*T[:3,:3].T])
        uv = transform(project(xyz,v['camera_matrix']),crop)
        if np.isfinite(uv).all():
            p = tuple(np.rint(uv[0]).astype(int))
            for j,col in enumerate([(55,55,255),(70,245,70),(255,100,65)],1):
                q = tuple(np.rint(uv[j]).astype(int))
                cv2.arrowedLine(right,p,q,col,2,cv2.LINE_AA,tipLength=.15)
                put(right,'XYZ'[j-1],tuple(np.array(q)+[5,-4]),.43,col,2)
            cv2.circle(right,p,7,(15,15,15),-1,cv2.LINE_AA)
            cv2.circle(right,p,4,(255,255,255),-1,cv2.LINE_AA)
    canvas[bottom:bottom+450,:800] = left
    canvas[bottom:bottom+450,800:] = right
    for title,xx,yy in [('ZED RGB | full frame',12,96),('RGB | fixed hand-region crop',812,96),
                         ('Sapiens2-1B | saved 2D skeleton',12,581),('WiLoR + depth | 3D projection + V6 pose axes',812,581)]:
        put(canvas,title,(xx,yy),.61,WHITE,2)
    put(canvas,f'Thumb: orange | index: cyan | other fingers: green | 2D accepted: {int(s["keypoint_valid"][row].sum())}/21',
        (14,1069),.48,MUTED)
    # Progress under the header. Video preserves every source frame, with no transitions or frame selection.
    cv2.line(canvas,(16,73),(1584,73),(60,60,60),3)
    cv2.line(canvas,(16,73),(16+int(1568*(row+1)/n),73),(80,200,255),3)
    return canvas


def page(manifest):
    options = '<option value="all">全部 3 段 · 329 帧</option>' + ''.join(
        f'<option value="{e["number"]}">第 {e["number"]} 段 · {e["frames"]} 帧 · {e["episode"].split("_")[2]}</option>' for e in manifest['episodes'])
    sources = {'all':{'mp4':'all_skeletons.mp4','webm':'all_skeletons.webm','poster':'poster.jpg','frames':manifest['total_frames']}}
    sources.update({str(e['number']):dict(mp4=e['mp4'],webm=e['webm'],poster=e['poster'],frames=e['frames']) for e in manifest['episodes']})
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>10月19日 · 三段完整手部骨架视频</title><style>
*{box-sizing:border-box}body{margin:0;background:#10171e;color:#eef3f6;font:16px/1.6 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:24px}
h1{font-size:25px;margin:0 0 8px}p{color:#b5c5d2;margin:8px 0 16px}.bar{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:14px 0}
button,select,a{font:inherit}button,select{border:1px solid #46596b;background:#233342;color:#f1f5f8;padding:8px 12px;border-radius:6px;cursor:pointer}
a{color:#a8d7ff}video{display:block;width:100%;max-height:78vh;background:#000;border-radius:8px}.note{border:1px solid #34495a;padding:12px 16px;border-radius:8px;margin-top:16px}
.orange{color:#ffbe00}.cyan{color:#2ed6ff}.green{color:#64df68}#status{font-variant-numeric:tabular-nums;color:#b5c5d2}</style>
<main><h1>上传的 3 段轨迹：完整 ZED 视频与手部骨架</h1>
<p>与远程 trajectory_01 / 02 / 03 一一对应，全部 329 帧，约 21.93 秒。上排：原始全景和手部放大；下排：Sapiens2 二维骨架和 WiLoR 深度融合三维骨架投影。</p>
<div class="bar"><select id="clip" aria-label="选择视频">OPTIONS</select><button id="prev">上一帧 ←</button><button id="next">下一帧 →</button>
<select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select>
<a id="download" download href="all_skeletons.mp4">下载完整 MP4</a><span id="status"></span></div>
<video id="v" controls playsinline preload="metadata" poster="poster.jpg"></video>
<div class="note"><span class="orange">橙色：拇指</span>　<span class="cyan">青色：食指</span>　<span class="green">绿色：其他手指</span>。右下白点和 XYZ 轴为已上传的 V6 平滑指尖中点位姿，红X／绿Y／蓝Z。grasp 0=开，1=关。</div>
<p>骨架显示各帧已有模型结果，未额外平滑；右下骨架由深度锚点计算的平移修正 WiLoR 整体骨架，并非每个关节分别测得深度。姿态轴来自保存的 V6 平滑轨迹。V6 切换帧会保持上一帧位姿，因此可能偏离当前骨架。Sapiens2 被有效性规则拒绝的点不画；被物体遮住的关节仍可能是模型推测，叠图不能当作精度真值。放大区域每段固定，不随手移动。</p>
<p><a href="manifest.json">来源与逐帧视频验证</a></p></main><script>
const sources=SOURCES,v=document.getElementById('v'),clip=document.getElementById('clip'),speed=document.getElementById('speed'),status=document.getElementById('status');
const format=v.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';
function load(){const s=sources[clip.value];v.pause();v.src=s[format];v.poster=s.poster;document.getElementById('download').href=s.mp4;v.load();}
v.addEventListener('loadedmetadata',()=>{v.playbackRate=Number(speed.value)});speed.onchange=()=>v.playbackRate=Number(speed.value);clip.onchange=load;
function step(delta){v.pause();const n=sources[clip.value].frames,f=Math.max(0,Math.min(n-1,Math.floor(v.currentTime*15+.001)+delta));v.currentTime=(f+.1)/15;}
document.getElementById('prev').onclick=()=>step(-1);document.getElementById('next').onclick=()=>step(1);
v.addEventListener('timeupdate',()=>{status.textContent=`${Math.min(sources[clip.value].frames,Math.floor(v.currentTime*15)+1)} / ${sources[clip.value].frames} 帧`});
document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}});load();
</script></html>'''
    (OUT/'index.html').write_text(html.replace('OPTIONS',options).replace('SOURCES',json.dumps(sources,ensure_ascii=False)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = dict(schema_version=1,total_frames=0,source_fps=FPS,all_source_frames_included=True,additional_smoothing=False,episodes=[])
    for number, episode in enumerate(EPISODES,1):
        raw = BATCH/'policy_data'/episode
        cache = BATCH/'work_v6/episodes'/episode
        paths = [cache/'hand_pose_wilor_official.npz',cache/'hand_pose_sapiens2.npz',cache/'sapiens2_depth_fused_actions.npz',
                 BATCH/'processed_v6/trajectories'/episode/'wilor_v6_smoothed.npz']
        w,s,f,v = map(load,paths)
        records = [json.loads(line) for line in (raw/'frames.jsonl').read_text().splitlines() if line.strip()]
        n = len(records)
        assert str(w['operation_hand'])==str(s['hand'])==str(f['hand'])=='left'
        assert not w['output_present'][:,1].any()
        for data in (w,s,f,v):
            np.testing.assert_array_equal(data['frame_index'],[r['index'] for r in records])
            np.testing.assert_array_equal(data['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
            np.testing.assert_array_equal(data['camera_matrix'],w['camera_matrix'])
        fused_uv = project(f['keypoints_fused_camera_m'],w['camera_matrix'])
        np.testing.assert_allclose(project(w['keypoints_camera_m'][:,0],w['camera_matrix']),
                                   w['keypoints_projection_px'][:,0],atol=.0002,rtol=0)
        crop = fixed_crop(w,s,fused_uv)
        mp4,webm = f'episode_{number:02d}_skeletons.mp4',f'episode_{number:02d}_skeletons.webm'
        proc = subprocess.Popen([FFMPEG,'-v','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}',
            '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/mp4)],stdin=subprocess.PIPE)
        snapshots = {0,n//2,n-1,*np.flatnonzero(v['gripper_switch']).tolist()}
        try:
            for row,record in enumerate(records):
                with np.load(raw/record['file'],allow_pickle=False) as archive:
                    rgb = cv2.cvtColor(archive['zed_left_rgb'],cv2.COLOR_RGB2BGR)
                frame = render(rgb,w,s,f,v,fused_uv,row,number,crop)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if row in snapshots:
                    cv2.imwrite(str(OUT/f'ep{number:02d}_frame_{row:03d}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,94])
                if row==n//2:
                    cv2.imwrite(str(OUT/f'poster_{number:02d}.jpg'),frame)
                    if number==1:cv2.imwrite(str(OUT/'poster.jpg'),frame)
        finally:
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError('Video encoding failed')
        valid_mp4 = validate_video(OUT/mp4,n,FFMPEG)
        subprocess.run([FFMPEG,'-v','error','-y','-i',str(OUT/mp4),'-an','-c:v','libvpx-vp9','-deadline','good',
            '-cpu-used','4','-row-mt','1','-threads','6','-b:v','0','-crf','28','-pix_fmt','yuv420p',str(OUT/webm)],check=True)
        valid_webm = validate_video(OUT/webm,n,FFMPEG)
        manifest['episodes'].append(dict(number=number,episode=episode,frames=n,mp4=mp4,webm=webm,poster=f'poster_{number:02d}.jpg',
            fixed_crop_xywh=crop.tolist(),source_hashes={str(p.relative_to(BATCH)):sha(p) for p in paths},
            mp4_validation=valid_mp4,webm_validation=valid_webm))
        manifest['total_frames'] += n
        print(f'Episode {number} complete: {n} frames',flush=True)
    for extension in ('mp4','webm'):
        playlist = OUT/f'concat_{extension}.txt'
        playlist.write_text(''.join(f"file '{e[extension]}'\n" for e in manifest['episodes']))
        target = OUT/f'all_skeletons.{extension}'
        subprocess.run([FFMPEG,'-v','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy',str(target)],check=True)
        manifest[f'combined_{extension}_validation'] = validate_video(target,manifest['total_frames'],FFMPEG)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    page(manifest)
    print(json.dumps(dict(status='complete',frames=manifest['total_frames'],output=str(OUT)),indent=2))


if __name__=='__main__':
    main()
