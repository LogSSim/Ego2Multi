"""Render fixed-lower replay in the actual HEAD view of each source frame."""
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
from replay import BowlRig

DATA = Path('/opt/ego2multi/workspace/data/humanego/stack_bowls_20261130')
OUT = DESTINATION/'head_sync_review'
SAMPLES = ('103906','103125','103348')
LABELS = dict(zip(SAMPLES,('抬起后未叠稳','闭爪后未抬起','稳定套叠')))


class Review:
    def __init__(self, scene):
        self.rig = BowlRig(scene,CALIBRATION,BOUNDS)
        self.rig.table.display(self.rig.table.texture_for(np.eye(4)))
        self.rig.scene.data = mujoco.MjData(self.rig.model)
        self.upper = int(self.rig.model.joint('upper_bowl_free').qposadr[0])
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))

    def clip(self, item, *, full=False, overview=False):
        name = item['episode']
        short = name.split('_')[2]
        result = item['fixed']
        inputs_sha = sha(DESTINATION/'actions'/name/'actions_marker_ours.npz')
        assert inputs_sha==result['source_actions_sha256']
        trace_path = DESTINATION/'physical_replay'/f'{name}.npz'
        path = read(trace_path)
        source_frames = path['frame_index']
        times = path['source_head_image_timestamp_ns']
        n = len(times)
        qpos = path['qpos']
        assert (result['first_source_row'],result['exclusive_stop_row'])==(0,n)
        assert qpos.shape==(n,self.rig.model.nq) and np.isfinite(qpos).all()
        action = path['source_grasp_state']
        close, = np.flatnonzero((action[1:]==1)&(action[:-1]==0))+1
        opened, = np.flatnonzero((action[1:]==0)&(action[:-1]==1))+1
        lift = 1000*(qpos[:,self.upper+2]-qpos[0,self.upper+2])
        lifted = np.flatnonzero((lift>=30)&(np.arange(n)>close)&(np.arange(n)<opened))
        highest = int(np.argmax(lift))
        rise = int(lifted[0]) if result['lifted'] and len(lifted) else highest
        focus = ({'103906':int(opened),'103125':int(close)+3,'103348':n-1}.get(
            short,int(opened) if result['lifted'] else min(n-1,int(close)+3)))
        stages = {'approach':0, 'close':int(close), 'lift':rise, 'open':int(opened), 'end':n-1}
        rows = ([focus] if overview else
                (list(range(n)) if full else sorted({focus,*stages.values(), min(int(close)+3,n-1)})))
        label = '稳定套叠' if result['success'] else ('抬起后未叠稳' if result['lifted'] else '未稳定抬起')
        self.rig.scene.set_distractors(result['distractors'],data=self.rig.scene.data)
        with h5py.File(DATA/name/'episode.hdf5','r') as raw, h5py.File(RUN/'observations'/f'{name}.h5','r') as obs:
            metadata = json.loads(raw.attrs['metadata_json'])
            native_K = np.asarray(metadata['cameras']['head']['left']['K'])
            raw_rows = [json.loads(row) for row in raw['frames']]
            np.testing.assert_array_equal(source_frames,[frame['index'] for frame in raw_rows])
            np.testing.assert_array_equal(times,[frame['head']['image_timestamp_ns'] for frame in raw_rows])
            np.testing.assert_array_equal(times,obs['head_image_timestamp_ns'][:])
            np.testing.assert_array_equal(source_frames,obs['frame_index'][:])
            assert obs.attrs['source_camera']=='head'
            np.testing.assert_allclose(obs['K'][:],np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1]])@native_K,
                                       rtol=0,atol=1e-9)
            cam = obs['T_marker_head'][:]
            geom = read(RUN/'baseline/episodes'/name/'head/geometry.npz')
            np.testing.assert_allclose(cam,np.linalg.inv(geom['T_head_marker']),rtol=0,atol=1e-9)
            reference_real = cv2.resize(raw['data/head_left_rgb'][focus],(320,180),interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(reference_real,obs['rgb_raw'][focus])
            for row in rows:
                self.rig.scene.data.qpos[:] = qpos[row]
                self.rig.set_moving_head(cam[row],native_K,obs['K'][:])
                real = obs['rgb_raw'][row]
                simulated = self.rig.scene.rgb('head')
                assert real.shape==simulated.shape==(180,320,3)
                pair = np.concatenate((real,simulated),axis=1)
                offset = self.marker_error(real,simulated)
                record = dict(i=int(source_frames[row]),time_s=float((times[row]-times[0])/1e9),
                              closed=bool(action[row]),lift_mm=float(lift[row]),tag_center_error_px=offset)
                details = dict(id=short,episode=name, label=label, focus=int(source_frames[focus]), full=full,
                               source_frames=n, markers={key:int(source_frames[i]) for key,i in stages.items()},
                               lifted=bool(result['lifted']),success=bool(result['success']),
                               max_lift_mm=float(result['max_lift_mm']),source_actions_sha256=inputs_sha,
                               replay_trace_sha256=sha(trace_path) if row==rows[0] else None)
                yield details, record, pair

    def marker_centers(self, image):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))
        if ids is None:
            return {}
        return {int(tag):point.reshape(4,2).mean(0) for point,tag in zip(corners,ids.ravel())}

    def marker_error(self, real, simulated):
        a,b = self.marker_centers(real),self.marker_centers(simulated)
        shared = sorted(a.keys() & b.keys())
        return {str(tag):float(np.linalg.norm(a[tag]-b[tag])) for tag in shared if tag in (0,1)}

    def close(self):
        self.rig.close()


def font_at(font, size):
    return ImageFont.truetype(str(font),size)


def jpeg(pair):
    ok, buffer = cv2.imencode('.jpg',cv2.cvtColor(pair,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
    assert ok
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer).decode('ascii')


def write_image(out, image):
    temp = out.with_suffix('.partial')
    image.save(temp,format='JPEG',quality=95,subsampling=0)
    temp.replace(out)


def overview(render, examples, font):
    image = Image.new('RGB',(1376,1386),'#09111c')
    draw = ImageDraw.Draw(image)
    def text(x,y,value,size,color='#edf5ff'):
        draw.text((x,y),value,fill=color,font=font_at(font,size),anchor='lt')
    text(32,23,'叠碗 replay · 真实 HEAD 与仿真同视角对照',34)
    text(32,73,'手掌跟随 · 固定下碗 · 50 段中 20 段稳定叠碗',20,'#b7cbe1')
    text(33,109,'真实 HEAD 左目',20,'#dcecff')
    text(695,109,'按同帧 HEAD 相机位姿渲染的 MuJoCo',20,'#97edd3')
    for index,example in enumerate(examples):
        info,frame,pair = next(render.clip(example,overview=True))
        x,y = 31,146+401*index
        text(x,y,f'{info["id"]}  ·  {LABELS[info["id"]]}  ·  第 {frame["i"]} 帧  /  {frame["time_s"]:.2f} s',
             20,'#c7dff4')
        image.paste(Image.fromarray(pair[:,:320]).resize((649,365),Image.Resampling.LANCZOS),(x,y+31))
        image.paste(Image.fromarray(pair[:,320:]).resize((649,365),Image.Resampling.LANCZOS),(x+661,y+31))
    write_image(OUT/'head_sync_replay_overview.jpg',image)


def movie_frame(pair, meta, frame, font):
    canvas = Image.new('RGB',(960,366),'#122033')
    draw = ImageDraw.Draw(canvas)
    draw.text((12,8),f'{meta["id"]} · {meta["label"]} · 源帧 {frame["i"]} / {meta["source_frames"]-1} · '
              f'{frame["time_s"]:.2f} s',fill='#edf5ff',font=font)
    draw.text((12,37),'真实 HEAD 左目',fill='#e3edf9',font=font)
    draw.text((489,37),'同帧相机位姿 · MuJoCo',fill='#97edd3',font=font)
    image = Image.fromarray(pair).resize((960,270),Image.Resampling.LANCZOS)
    canvas.paste(image,(0,62))
    state = '闭合' if frame['closed'] else '打开'
    draw.text((12,338),f'回放指令 {state} · 仿真上碗抬升 {frame["lift_mm"]:.1f} mm',fill='#b7cbe1',font=font)
    return canvas.tobytes()


def gallery(render, rows, font, template):
    payload = []
    file = OUT/'head_sync_replay_samples.mp4'
    movie_tmp = file.with_suffix('.partial.mp4')
    command = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size','960x366',
               '-framerate','15','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast',
               '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(movie_tmp)]
    face = font_at(font,19)
    movie_frames = 0
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        try:
            for entry in rows:
                full = entry['episode'].split('_')[2] in SAMPLES
                frames = []
                meta = None
                for updated,frame,pair in render.clip(entry,full=full):
                    if meta is None:
                        meta=updated
                    if full:
                        process.stdin.write(movie_frame(pair,meta,frame,face))
                        movie_frames += 1
                    frames.append(dict(**frame,image=jpeg(pair)))
                assert meta is not None and frames
                meta['frames']=frames
                payload.append(meta)
                print(f'Paired {meta["id"]} {len(frames)}/{meta["source_frames"]}',flush=True)
        finally:
            process.stdin.close()
        assert process.wait(timeout=25)==0
    movie_tmp.replace(file)
    start,end = template.read_text().split('HEAD_REPLAY_REVIEW_DATA')
    html=OUT/'head_sync_replay_review.html'
    partial = html.with_suffix('.partial')
    with partial.open('w') as f:
        f.write(start)
        json.dump(plain(payload),f,separators=(',',':'),ensure_ascii=False,allow_nan=False)
        f.write(end)
    partial.replace(html)
    return dict(clips=len(payload),source_frames=sum(m['source_frames'] for m in payload),
                visualized_source_frames=sum(len(m['frames']) for m in payload),
                complete_clips=sum(m['full'] for m in payload),movie_frames=movie_frames,
                per_clip=[{k:v for k,v in info.items() if k!='frames'} for info in payload],
                marker_pixel_error_summary={str(tag):summarize_tags(payload,str(tag)) for tag in (0,1)})


def summarize_tags(clips, key):
    values = [f['tag_center_error_px'][key] for m in clips for f in m['frames'] if key in f['tag_center_error_px']]
    return dict(common_frames=len(values),median_px=float(np.median(values)) if values else None,
                p90_px=float(np.quantile(values,.9)) if values else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font',required=True,type=Path)
    p.add_argument('--template',type=Path)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT
    source=DESTINATION/'comparison.json'
    report=json.loads(source.read_text())
    scene=DESTINATION/'scene'
    assert report['episodes']==50 and report['fixed']['success']==20
    assert report['fixed_scene_sha256']==sha(scene/'scene.xml')
    index={row['episode'].split('_')[2]:row for row in report['rows']}
    examples=[index[name] for name in SAMPLES]
    render=Review(scene)
    try:
        if args.template is None:
            overview(render,examples,args.font)
            print(OUT/'head_sync_replay_overview.jpg',flush=True)
            return
        keys=(*SAMPLES,*(key for key in sorted(index) if key not in SAMPLES))
        summary=gallery(render,[index[key] for key in keys],args.font,args.template)
        filenames=('head_sync_replay_overview.jpg','head_sync_replay_samples.mp4','head_sync_replay_review.html')
        write(OUT/'head_sync_replay_validation.json',dict(status='passed',camera='head',
              run='palm_follow_fixed_lower',replay_report_sha256=sha(source),
              exact_input_frame_timestamps_verified=True,files={k:sha(OUT/k) for k in filenames},**summary))
        print(json.dumps({k:v for k,v in summary.items() if k!='per_clip'}),flush=True)
    finally:
        render.close()


if __name__=='__main__':
    main()
