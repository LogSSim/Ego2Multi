"""Compare the original HEAD RGB against the exact fixed-lower 240 ms replay."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fixed_lower_replay import BOUNDS, DESTINATION
from new_skill_1118_remote_runtime import plain, read, sha, write
from palm_follow_replay import CALIBRATION, RUN
from render_failed_240_pointcloud import BASE, SWEEP, frame_selection, orientation_degrees, stage
from render_head_sync_replay import DATA, Review, movie_frame, write_image
from replay import BowlRig
from scene import BowlScene


OUT = DESTINATION/'failure_240ms_rgb'
FOCUS = ('104244','105530','103906')
WIDTH, HEIGHT = 640,360
TITLE = '240 ms 闭爪 · 真实采集与仿真回放'
WINDOWS = {'104244':(74,109), '105530':(124,150),'103906':(117,149)}
STILL_NOTE = {'104244':'闭爪后 · 仿真上碗仍在桌面',
              '105530':'松爪前 · 仿真上碗已经掉回桌面',
              '103906':'松爪前 · 仿真两碗中心水平相距约 89 mm'}


def project(point, camera, K):
    point = (point-camera[:3,3])@camera[:3,:3]
    if point[2]<=.03:
        return None
    return (K@point)[:2]/point[2]


def shared_crop(uv, width=430):
    points=np.asarray([p for p in uv if p is not None],dtype=float).reshape(-1,2)
    if not len(points):
        return [0,0,WIDTH,HEIGHT]
    points=np.clip(points,[0,0],[WIDTH-1,HEIGHT-1])
    center=(points.min(axis=0)+points.max(axis=0))/2
    extent=points.max(axis=0)-points.min(axis=0)
    width=int(np.clip(max(width,extent[0]+96,(extent[1]+72)*16/9),width,WIDTH))
    height=int(round(width*9/16))
    corner=np.rint(np.clip(center-np.array([width,height])/2,[0,0],[WIDTH-width,HEIGHT-height])).astype(int)
    return [*corner,width,height]


def encode(pair):
    ok, encoded=cv2.imencode('.webp',cv2.cvtColor(pair,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_WEBP_QUALITY,83])
    assert ok
    return base64.b64encode(encoded).decode('ascii')


class RgbReview(Review):
    def __init__(self, folder):
        self.rig=BowlRig(folder,CALIBRATION,BOUNDS,scene=BowlScene(folder,width=WIDTH))
        self.rig.table.display(self.rig.table.texture_for(np.eye(4)))
        self.rig.scene.data=mujoco.MjData(self.rig.model)
        model=self.rig.model
        self.upper=int(model.joint('upper_bowl_free').qposadr[0])
        self.lower=int(model.joint('lower_bowl_free').qposadr[0])
        self.detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))

    def rgb_clip(self, row):
        name=row['episode']; short=name.split('_')[2]; result=row['result']
        trace_path=SWEEP/BASE/'physical_replay'/f'{name}.npz'
        trace=read(trace_path)
        qpos=trace['qpos']; source_frames=trace['frame_index']; times=trace['source_head_image_timestamp_ns']
        phase=trace['source_grasp_state']; n=len(times)
        assert (result['first_source_row'],result['exclusive_stop_row'])==(0,n)
        assert qpos.shape==(n,self.rig.model.nq) and np.isfinite(qpos).all()
        assert sha(DESTINATION/'actions'/name/'actions_marker_ours.npz')==result['source_actions_sha256']
        np.testing.assert_array_equal(source_frames,np.arange(n))
        heights=1000*(qpos[:,self.upper+2]-qpos[0,self.upper+2])
        markers,focus,_,keys=frame_selection(trace,heights,row,short)
        if short=='104312':
            focus=markers['after']
        full=short in FOCUS
        frames=list(range(n)) if full else sorted(keys|{focus})
        meta=dict(id=short,episode=name,label=stage(row),source_frames=n,full=full,focus=focus,
                  markers=markers,lifted=result['lifted'],source_actions_sha256=result['source_actions_sha256'],
                  replay_trace_sha256=sha(trace_path),max_lift_mm=result['max_lift_mm'],
                  width=WIDTH,height=HEIGHT)
        state=self.rig.scene.data
        self.rig.scene.set_distractors(result['distractors'],data=state)
        with h5py.File(DATA/name/'episode.hdf5','r') as raw,h5py.File(RUN/'observations'/f'{name}.h5','r') as obs:
            metadata=json.loads(raw.attrs['metadata_json'])
            native=np.asarray(metadata['cameras']['head']['left']['K'])
            rgb=raw['data/head_left_rgb']
            assert rgb.shape[1:]==(720,1280,3)
            native_rows=[json.loads(r) for r in raw['frames']]
            np.testing.assert_array_equal([r['index'] for r in native_rows],source_frames)
            np.testing.assert_array_equal([r['head']['image_timestamp_ns'] for r in native_rows],times)
            np.testing.assert_array_equal(obs['head_image_timestamp_ns'][:],times)
            np.testing.assert_array_equal(obs['frame_index'][:],source_frames)
            assert obs.attrs['source_camera']=='head'
            policy=obs['K'][:]
            np.testing.assert_allclose(policy,np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1.]])@native,rtol=0.,atol=1e-9)
            cameras=obs['T_marker_head'][:]
            geom=read(RUN/'baseline/episodes'/name/'head/geometry.npz')
            np.testing.assert_allclose(cameras,np.linalg.inv(geom['T_head_marker']),rtol=0.,atol=1e-9)
            K=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])@native
            for i in frames:
                src=rgb[i]
                if i in keys or i==focus:
                    np.testing.assert_array_equal(cv2.resize(src,(320,180),interpolation=cv2.INTER_AREA),obs['rgb_raw'][i])
                left=cv2.resize(src,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
                state.qpos[:]=qpos[i]
                self.rig.set_moving_head(cameras[i],native,policy)
                right=self.rig.scene.rgb('head')
                assert left.shape==right.shape==(HEIGHT,WIDTH,3)
                upper=qpos[i,self.upper:self.upper+3]; lower=qpos[i,self.lower:self.lower+3]
                uv=dict(target=project(trace['source_T_marker_grasp'][i,:3,3],cameras[i],K),
                        executed=project(self.rig.hand_pose(state)[:3,3],cameras[i],K),
                        upper=project(upper,cameras[i],K),lower=project(lower,cameras[i],K))
                include_lower=i>=markers['open']-12 and result['lifted']
                crop=shared_crop([uv['target'],uv['upper'],uv['lower'] if include_lower else None])
                tags=self.marker_error(left,right) if i in keys or i==focus else {}
                record=dict(i=i,time_s=(times[i]-times[0])/1e9,closed=bool(phase[i]),lift_mm=heights[i],
                            tilt_deg=orientation_degrees(qpos[i,self.upper+3:self.upper+7]),
                            offset_mm=1000*np.linalg.norm((upper-lower)[:2]),uv=uv,crop=crop,
                            tag_center_error_px=tags)
                yield meta,record,np.concatenate((left,right),axis=1)


def overview(images,font):
    canvas=Image.new('RGB',(1376,1320),'#09111c')
    draw=ImageDraw.Draw(canvas)
    def text(x,y,value,size,color='#edf5ff'):
        draw.text((x,y),value,fill=color,font=ImageFont.truetype(str(font),size),anchor='lt')
    text(32,20,TITLE,34)
    text(32,64,'真实 HEAD 左目 · 原始 RGB',20,'#dcecff')
    text(693,64,'MuJoCo · 同帧 HEAD 相机位姿',20,'#97edd3')
    for index,short in enumerate(FOCUS):
        meta,record,pair=images[short]
        y=111+400*index
        text(32,y,f'{short} · 源帧 {record["i"]} · {STILL_NOTE[short]}',20,'#c7dff4')
        x0,y0,width,height=record['crop']
        for side in (0,1):
            pane=pair[y0:y0+height,side*WIDTH+x0:side*WIDTH+x0+width]
            image=Image.fromarray(pane).resize((649,365),Image.Resampling.LANCZOS)
            canvas.paste(image,(32+661*side,y+31))
    write_image(OUT/'overview.jpg',canvas)


def main(font):
    assert OUT.resolve()==OUT
    (OUT/'data').mkdir(parents=True,exist_ok=True)
    summary_path=SWEEP/BASE/'summary.json'
    report=json.loads(summary_path.read_text())
    assert report['episodes']==50 and report['close_ramp_ms']==240 and report['success']==27 and report['lifted']==45
    scene=SWEEP/BASE/'scene'
    assert sha(scene/'scene.xml')==report['scene_sha256']
    failures={r['episode'].split('_')[2]:r for r in report['rows'] if not r['result']['success']}
    order=[*FOCUS,'104312',*(key for key in sorted(failures) if key not in (*FOCUS,'104312'))]
    assert len(order)==23
    render=RgbReview(scene)
    stills,clips = {},[]
    font_face=ImageFont.truetype(str(font),19)
    video=OUT/'key_clips.mp4'
    temp_movie=video.with_suffix('.partial.mp4')
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size','960x366','-framerate','15',
             '-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temp_movie)]
    movie_frames=0
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
            try:
                for short in order:
                    frames=[]
                    for meta,frame,pair in render.rgb_clip(failures[short]):
                        if short in FOCUS and frame['i']==meta['focus']:
                            stills[short]=(meta,frame,pair)
                        if short in WINDOWS and WINDOWS[short][0]<=frame['i']<=WINDOWS[short][1]:
                            rendered=movie_frame(pair,meta,frame,font_face)
                            process.stdin.write(rendered)
                            process.stdin.write(rendered)
                            movie_frames+=2
                        frames.append(dict(**frame,image=encode(pair)))
                    assert frames
                    dest=OUT/'data'/f'{short}.json'
                    temp=dest.with_suffix('.partial')
                    temp.write_text(json.dumps(plain(dict(**meta,frames=frames)),ensure_ascii=False,separators=(',',':'),allow_nan=False))
                    temp.replace(dest)
                    print(json.dumps(dict(id=short,rgb_frames=len(frames),focus=int(meta['focus'])),ensure_ascii=False),flush=True)
                    clips.append(dict(**meta,visualized_frames=len(frames),sha256=sha(dest)))
                    if short==FOCUS[-1]:
                        overview(stills,font)
            finally:
                process.stdin.close()
            assert process.wait(timeout=30)==0
        temp_movie.replace(video)
        manifest=dict(status='passed',camera='head',close_ramp_ms=240,original_failed=23,source_report_sha256=sha(summary_path),
                      source_frame_camera_and_timestamps_verified=True,image_size_per_pane=[WIDTH,HEIGHT],
                      preview_hash=sha(OUT/'overview.jpg'),movie_sha256=sha(video),movie_frames=movie_frames,clips=clips)
        write(OUT/'manifest.json',manifest)
        print(json.dumps(dict(clips=len(clips),full_clips=sum(x['full'] for x in clips),
                              frame_pairs=sum(x['visualized_frames'] for x in clips),movie_frames=movie_frames)),flush=True)
    finally:
        render.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path,required=True)
    main(parser.parse_args().font)
