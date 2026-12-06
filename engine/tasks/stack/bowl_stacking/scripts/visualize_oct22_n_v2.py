#!/usr/bin/env python3
"""Render every Oct22 source frame with saved hand results and n_v2 pose."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess

import cv2
import numpy as np

from visualize_oct19_replay_skeletons import (
    affine, draw_bones, fixed_crop, load, project, transform,
    S_CHAINS, M_CHAINS, THUMB, INDEX, OTHER,
)
from visualize_wilor_thumb_index import validate_video as validate_video_decode

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261022'
OUT = BATCH / 'replay_preview'
FFMPEG = str(ROOT / 'preours/.env/bin/ffmpeg')
FPS, WIDTH, HEIGHT = 15, 1600, 1120
BG, WHITE, MUTED = (24, 22, 20), (243, 243, 240), (180, 182, 183)
RAW_COLOR = (225, 100, 225)
EPISODES = (
    'episode_20261022_114108_396046_9dc3d2',
    'episode_20261022_114120_292045_c032b4',
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_video(path, expected, ffmpeg):
    info = validate_video_decode(path, expected, ffmpeg)
    probe = subprocess.run([str(Path(ffmpeg).with_name('ffprobe')),'-v','error','-select_streams','v:0',
        '-show_entries','stream=r_frame_rate,avg_frame_rate','-of','json',str(path)],
        capture_output=True,text=True,check=True)
    timing = json.loads(probe.stdout)['streams'][0]
    assert Fraction(timing['r_frame_rate'])==FPS
    assert Fraction(timing['avg_frame_rate'])==FPS
    assert info['width']==WIDTH and info['height']==HEIGHT
    return dict(info,**timing,validated_duration_s=expected/FPS)


def put(im, value, xy, scale=.58, color=WHITE, thick=1):
    cv2.putText(im, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def trace(im, points, row, crop, color, thickness):
    uv = transform(points[max(0, row-14):row+1], crop)
    for a,b in zip(uv[:-1], uv[1:]):
        if np.isfinite([a,b]).all() and np.abs([a,b]).max() < 10000:
            cv2.line(im,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),color,thickness,cv2.LINE_AA)


def render(rgb, s, f, v, robot, fused_uv, raw_uv, smooth_uv, row, number, crop):
    canvas = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    n = len(v['frame_index'])
    state = int(v['grasp_state'][row])
    label = 'OPEN (0)' if state==0 else 'CLOSED (1)' if state==1 else 'INVALID'
    source = str(f['position_source'][row])
    source_color = (80,130,255) if source=='wilor_fallback' else MUTED
    put(canvas,f'OCT22 | EPISODE {number}/2 | LEFT HAND | n_v2 | frame {int(v["frame_index"][row]):03d}/{n-1:03d}',(16,27),.70,WHITE,2)
    source_label = 'MONOCULAR FALLBACK' if source=='wilor_fallback' else source
    put(canvas,f't = {float(v["time_s"][row]):.3f} s | 15 fps | grasp: {label} | depth: {source_label}',(16,54),.56,source_color,2 if source=='wilor_fallback' else 1)
    if bool(v['pose_replaced_with_next_frame'][row]):
        source_frame = int(v['pose_hold_source_index'][row])
        put(canvas,f'SWITCH: n_v2 pose from NEXT frame {source_frame:03d}',(910,54),.60,THUMB,2)
    cv2.line(canvas,(16,70),(1584,70),(60,60,60),3)
    cv2.line(canvas,(16,70),(16+int(1568*(row+1)/n),70),(80,200,255),3)
    top, bottom = 110, 596
    overview = cv2.resize(rgb,(800,450),interpolation=cv2.INTER_AREA)
    x,y,cw,ch = crop
    a,b = tuple(np.rint(np.array([x,y])*[.625,.625]).astype(int)),tuple(np.rint(np.array([x+cw,y+ch])*[.625,.625]).astype(int))
    cv2.rectangle(overview,a,b,(80,200,255),2,cv2.LINE_AA)
    clean = cv2.warpAffine(rgb,affine(crop),(800,450),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=BG)
    canvas[top:top+450,:800] = overview
    canvas[top:top+450,800:] = clean
    left, right = clean.copy(),clean.copy()
    draw_bones(left,transform(s['keypoints_2d_px'][row],crop),s['keypoint_valid'][row],S_CHAINS,(4,8))
    draw_bones(right,transform(fused_uv[row],crop),np.full(21,bool(f['valid'][row])),M_CHAINS,(0,1))
    # These show the saved raw and smoothed n_v2 centers, without any visualization smoothing.
    trace(right,raw_uv,row,crop,RAW_COLOR,2)
    trace(right,smooth_uv,row,crop,(235,235,235),2)
    rawp = transform(raw_uv[row],crop)
    if np.isfinite(rawp).all() and np.abs(rawp).max()<10000:
        cv2.circle(right,tuple(np.rint(rawp).astype(int)),9,RAW_COLOR,2,cv2.LINE_AA)
    # Draw axes from the exact saved n_v2 camera pose, not reconstructed skeleton joints.
    if v['action_valid'][row]:
        T = v['T_camera_gripper'][row]
        xyz = np.vstack([T[:3,3], T[:3,3]+.04*T[:3,:3].T])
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
            ('Sapiens2-1B | saved 2D skeleton',12,582),('WiLoR + depth | estimated 3D projection + n_v2 axes',812,582)]:
        put(canvas,title,(xx,yy),.57,WHITE,2)
    put(canvas,f'Thumb orange | index cyan | other fingers green | accepted 2D: {int(s["keypoint_valid"][row].sum())}/21',(14,1071),.48,MUTED)
    put(canvas,'Raw n_v2 center: magenta ring/trace | saved smoothed center: white/XYZ axes | trace: last 15 frames',(14,1098),.48,MUTED)
    xyz = robot['position_base_m'][row]*1000
    put(canvas,f'Flange/base mm: X {xyz[0]:.1f}  Y {xyz[1]:.1f}  Z {xyz[2]:.1f} | OCT22 calibration',(855,1071),.46,MUTED)
    return canvas


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = dict(schema_version=2,date='2026-10-22',version='n_v2',total_frames=0,source_fps=FPS,
        video_width=WIDTH,video_height=HEIGHT,all_source_frames_included=True,additional_smoothing=False,
        gripper_definition={'0':'open','1':'closed'},gripper_switch_pose='next frame in both directions',
        skeleton='saved WiLoR joints plus saved global depth-fusion translation; projected with saved K',
        pose_axes='exact saved n_v2 smoothed T_camera_gripper',episodes=[])
    all_hashes = {}
    for number,episode in enumerate(EPISODES,1):
        raw = BATCH/'policy_data'/episode
        cache = BATCH/'work_v6/episodes'/episode
        paths = [cache/'hand_pose_wilor_official.npz',cache/'hand_pose_sapiens2.npz',cache/'sapiens2_depth_fused_actions.npz',
            BATCH/'n_v2/camera_trajectories'/episode/'wilor_n_v2_smoothed.npz',
            BATCH/'n_v2/robot_trajectories'/episode/'robot_n_v2_smoothed.npz',
            BATCH/'n_v2/camera_trajectories'/episode/'wilor_n_v2_raw.npz']
        w,s,f,v,robot,vraw = map(load,paths)
        record_path = raw/'frames.jsonl'
        records = [json.loads(line) for line in record_path.read_text().splitlines() if line.strip()]
        n = len(records)
        assert str(w['operation_hand'])==str(s['hand'])==str(f['hand'])=='left'
        assert not w['output_present'][:,1].any()
        for data in (w,s,f,v,robot,vraw):
            np.testing.assert_array_equal(data['frame_index'],[r['index'] for r in records])
            np.testing.assert_array_equal(data['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
            np.testing.assert_array_equal(data['camera_matrix'],w['camera_matrix'])
        np.testing.assert_array_equal(v['T_camera_gripper'],robot['T_camera_gripper'])
        switch_rows = np.flatnonzero(v['gripper_switch'])
        np.testing.assert_array_equal(v['pose_hold_source_index'][switch_rows],switch_rows+1)
        assert np.all(v['pose_source_side'][switch_rows]=='next')
        fused_uv = project(f['keypoints_fused_camera_m'],w['camera_matrix'])
        np.testing.assert_allclose(project(w['keypoints_camera_m'][:,0],w['camera_matrix']),w['keypoints_projection_px'][:,0],atol=.0002,rtol=0)
        crop = fixed_crop(w,s,fused_uv)
        raw_uv = project(vraw['T_camera_gripper'][:,:3,3],w['camera_matrix'])
        smooth_uv = project(v['T_camera_gripper'][:,:3,3],w['camera_matrix'])
        source_paths = paths+[record_path]+[raw/r['file'] for r in records]
        source_hashes = {str(p.relative_to(BATCH)):sha(p) for p in source_paths}
        all_hashes.update(source_hashes)
        mp4,webm = f'episode_{number:02d}_skeletons.mp4',f'episode_{number:02d}_skeletons.webm'
        proc = subprocess.Popen([FFMPEG,'-v','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{WIDTH}x{HEIGHT}',
            '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/mp4)],stdin=subprocess.PIPE)
        # Explicitly keep fallbacks and early raw jumps visible in snapshots as well as the full video.
        fallback_rows = np.flatnonzero(f['position_source']=='wilor_fallback')
        rawjump_rows = np.flatnonzero(np.nan_to_num(vraw['translation_step_m'])>.05)
        snapshots = {0,n//2,n-1,*switch_rows.tolist(),*fallback_rows.tolist(),*rawjump_rows[:10].tolist()}
        try:
            for row,record in enumerate(records):
                with np.load(raw/record['file'],allow_pickle=False) as archive:
                    rgb = cv2.cvtColor(archive['zed_left_rgb'],cv2.COLOR_RGB2BGR)
                frame = render(rgb,s,f,v,robot,fused_uv,raw_uv,smooth_uv,row,number,crop)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                if row in snapshots:
                    cv2.imwrite(str(OUT/f'ep{number:02d}_frame_{row:03d}.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,94])
                    if row==0: print(f'FIRST_SNAPSHOT {OUT/f"ep{number:02d}_frame_{row:03d}.jpg"}',flush=True)
                if row==n//2:
                    cv2.imwrite(str(OUT/f'poster_{number:02d}.jpg'),frame)
                    if number==1: cv2.imwrite(str(OUT/'poster.jpg'),frame)
        finally:
            proc.stdin.close()
            if proc.wait()!=0: raise RuntimeError('Video encoding failed')
        valid_mp4 = validate_video(OUT/mp4,n,FFMPEG)
        subprocess.run([FFMPEG,'-v','error','-y','-i',str(OUT/mp4),'-an','-c:v','libvpx-vp9','-deadline','good',
            '-cpu-used','4','-row-mt','1','-threads','6','-b:v','0','-crf','28','-pix_fmt','yuv420p',str(OUT/webm)],check=True)
        valid_webm = validate_video(OUT/webm,n,FFMPEG)
        manifest['episodes'].append(dict(number=number,episode=episode,frames=n,mp4=mp4,webm=webm,poster=f'poster_{number:02d}.jpg',
            duration_s=n/FPS,fixed_crop_xywh=crop.tolist(),gripper_switch_frames=switch_rows.tolist(),
            switch_pose_source_frames=v['pose_hold_source_index'][switch_rows].tolist(),depth_fallback_frames=fallback_rows.tolist(),
            depth_source_counts={str(k):int(c) for k,c in zip(*np.unique(f['position_source'],return_counts=True))},
            raw_over_50mm_rows=rawjump_rows.tolist(),snapshot_frames=sorted(snapshots),
            source_hashes=source_hashes,frame_identity_and_timestamps_verified=True,
            mp4_validation=valid_mp4,webm_validation=valid_webm))
        manifest['total_frames']+=n
        print(f'Episode {number} complete: {n} frames',flush=True)
    for extension in ('mp4','webm'):
        playlist=OUT/f'concat_{extension}.txt'
        playlist.write_text(''.join(f"file '{e[extension]}'\n" for e in manifest['episodes']))
        target=OUT/f'all_skeletons.{extension}'
        subprocess.run([FFMPEG,'-v','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy',str(target)],check=True)
        manifest[f'combined_{extension}_validation']=validate_video(target,manifest['total_frames'],FFMPEG)
    for relative,digest in all_hashes.items():
        assert sha(BATCH/relative)==digest,relative
    manifest['source_files_unchanged_after_render']=True
    manifest['total_gripper_switches']=sum(len(e['gripper_switch_frames']) for e in manifest['episodes'])
    manifest['total_depth_fallback_frames']=sum(len(e['depth_fallback_frames']) for e in manifest['episodes'])
    manifest['combined']={'mp4':'all_skeletons.mp4','webm':'all_skeletons.webm','poster':'poster.jpg','frames':manifest['total_frames']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(status='complete',frames=manifest['total_frames'],output=str(OUT)),indent=2),flush=True)


if __name__=='__main__':
    main()
