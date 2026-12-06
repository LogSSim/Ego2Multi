"""Show the recorded HEAD, original replay and yaw-adjusted replay at exact source frames."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_stack_bowls_inward import ORIGINAL, OUT, PROFILES
from new_skill_1118_remote_runtime import read, sha, write
from palm_follow_replay import RUN
from render_failed_240_rgb import DATA, WIDTH, HEIGHT, RgbReview, project, shared_crop, write_image


REVIEW=OUT/'review'
PANE=(488,274)
CANVAS_WIDTH=1496
TITLES={'rim05':'径向校正 ≤ 5°','rim10':'径向校正 ≤ 10°','rim15':'径向校正 ≤ 15°','tip10':'夹爪前向朝碗心 ≤ 10°'}
TITLES.update({f'early_rim{cap:02d}':f'提前径向校正 ≤ {cap}°' for cap in (5,10,15)})
TITLES.update({f'early_full{cap:02d}':f'提前径向校正 ≤ {cap}°' for cap in (5,10,15)})


class CompareRgb:
    def __init__(self, font):
        self.viewer=RgbReview(ORIGINAL/'scene')
        self.fonts={n:ImageFont.truetype(str(font),n) for n in (15,17,19,23,32)}

    def load(self, old, row, profile):
        self.id=row['episode'].split('_')[2]
        self.profile=profile
        self.row=row
        self.old_report=old['result']
        name=row['episode']
        path=Path('physical_replay')/f'{name}.npz'
        clips=[read(folder/path) for folder in (ORIGINAL,OUT/profile)]
        self.clips=clips
        for name_field in ('frame_index','source_head_image_timestamp_ns','source_grasp_state','initial_objects'):
            np.testing.assert_array_equal(clips[0][name_field],clips[1][name_field])
        np.testing.assert_array_equal(clips[0]['source_T_marker_grasp'][:,:3,3],clips[1]['source_T_marker_grasp'][:,:3,3])
        self.qpos=[x['qpos'] for x in clips]
        self.raw=h5py.File(DATA/name/'episode.hdf5','r')
        with h5py.File(RUN/'observations'/f'{name}.h5','r') as obs:
            assert obs.attrs['source_camera']=='head'
            np.testing.assert_array_equal(obs['head_image_timestamp_ns'][:],clips[0]['source_head_image_timestamp_ns'])
            np.testing.assert_array_equal(obs['frame_index'][:],clips[0]['frame_index'])
            self.cameras=obs['T_marker_head'][:]
            self.policy=obs['K'][:]
        metadata=json.loads(self.raw.attrs['metadata_json'])
        self.native=np.asarray(metadata['cameras']['head']['left']['K'])
        self.half=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])@self.native
        np.testing.assert_allclose(self.policy,np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1.]])@self.native,atol=1e-9,rtol=0.)
        self.viewer.rig.scene.set_distractors(self.old_report['distractors'],data=self.viewer.rig.scene.data)

    def pane(self,i):
        rgb=self.raw['data/head_left_rgb'][i]
        original_frame=json.loads(self.raw['frames'][i])
        assert original_frame['index']==i and original_frame['head']['image_timestamp_ns']==self.clips[0]['source_head_image_timestamp_ns'][i]
        left=cv2.resize(rgb,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
        rig=self.viewer.rig
        upper=self.viewer.upper
        lower=self.viewer.lower
        frames=[left]
        centers=[self.clips[0]['source_T_marker_grasp'][i,:3,3]]
        measurements=[]
        for q in self.qpos:
            rig.scene.data.qpos[:]=q[i]
            rig.set_moving_head(self.cameras[i],self.native,self.policy)
            img=rig.scene.rgb('head')
            frames.append(img)
            centers.extend((q[i,upper:upper+3],q[i,lower:lower+3]))
            measurements.append((1000*np.linalg.norm(q[i,upper:upper+2]-q[0,upper:upper+2]),
                                 (q[i,upper+2]-q[0,upper+2])*1000))
        x,y,w,h=shared_crop([project(point,self.cameras[i],self.half) for point in centers],width=345)
        return [Image.fromarray(f[y:y+h,x:x+w]).resize(PANE,Image.Resampling.LANCZOS) for f in frames], measurements

    def draw(self,image, y, i, caption):
        paint=ImageDraw.Draw(image)
        def text(x,dy,value,size,color='#edf5ff'):
            paint.text((x,y+dy),value,fill=color,font=self.fonts[size],anchor='lt')
        parts, measures=self.pane(i)
        t=(self.clips[0]['source_head_image_timestamp_ns'][i]-self.clips[0]['source_head_image_timestamp_ns'][0])/1e9
        text(10,4,f'{self.id} · 源帧 {i} · {t:.3f} s · {caption}',23)
        labels=('真实 HEAD', '原 240 ms 夹爪', TITLES[self.profile])
        for pos, (label,part) in enumerate(zip(labels,parts)):
            x=10+pos*494
            text(x,37,label,19,'#a6efd0' if pos==2 else '#d1e4f7')
            image.paste(part,(x,y+65))
            if pos:
                d,z=measures[pos-1]
                text(x,346,f'上碗横移 {d:.1f} mm · 高度变化 {z:.1f} mm',15,'#b9cfe5')

    def finish_clip(self):
        self.raw.close()


def run(font):
    REVIEW.mkdir(exist_ok=True)
    assert REVIEW.resolve()==REVIEW
    original=json.loads((ORIGINAL/'summary.json').read_text())
    old={r['episode'].split('_')[2]:r for r in original['rows']}
    turns={key:json.loads((OUT/key/'summary.json').read_text()) for key in TITLES}
    assert all(v['baseline_sha256']==sha(ORIGINAL/'summary.json') for v in turns.values())
    trial={k:{r['episode'].split('_')[2]:r for r in report['rows']} for k,report in turns.items()}
    best=max((p for p in turns if turns[p]['episodes']==50),key=lambda p:(turns[p]['success'],turns[p]['lifted'],-PROFILES[p][1]))
    probe=min(TITLES,key=lambda p:(not trial[p]['104244']['result']['lifted'],
                                 not trial[p]['104244']['result']['success'],
                                 trial[p]['104244']['test_position']['preclose_upper_sim_head_gap_mm']))
    rescued=[key for key in old if key!='104244' and not old[key]['result']['success'] and trial[best][key]['result']['success']]
    substantial=[key for key in rescued if abs(trial[best][key]['settings']['max_yaw_deg'])>=4.5]
    candidates=substantial or rescued
    secondary=min(candidates,key=lambda key:old[key]['result']['max_lift_mm']) if candidates else '103906'
    options=(('104244',probe),(secondary,best))
    compare=CompareRgb(font)
    overview=Image.new('RGB',(CANVAS_WIDTH,1182),'#09111c')
    ImageDraw.Draw(overview).text((10,14),'叠碗 replay · 朝内转前后',fill='#edf5ff',font=compare.fonts[32],anchor='lt')
    try:
        compare.load(old['104244'],trial[probe]['104244'],probe)
        before=trial[probe]['104244']['close_frame']-1
        compare.draw(overview,54,0,'开场位置')
        compare.draw(overview,428,before,'闭爪前')
        compare.finish_clip()
        compare.load(old[secondary],trial[best][secondary],best)
        final=len(compare.qpos[0])-1
        compare.draw(overview,802,final,'回放结束')
        compare.finish_clip()
        write_image(REVIEW/'overview.jpg',overview)
        video=REVIEW/'comparison.mp4'
        pending=video.with_suffix('.partial.mp4')
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{CANVAS_WIDTH}x370','-framerate','15',
             '-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(pending)]
        count=0
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for short,profile in options:
                    row=trial[profile][short]
                    compare.load(old[short],row,profile)
                    try:
                        c=row['close_frame']
                        n=len(compare.qpos[0])
                        opened=int(np.flatnonzero((compare.clips[0]['source_grasp_state'][1:]==0)&(compare.clips[0]['source_grasp_state'][:-1]==1))[0])+1
                        approach_frames=39 if short=='104244' else 10
                        for i in list(range(max(0,c-approach_frames),min(n,c+28)))+list(range(max(c+28,opened-9),min(n,opened+24))):
                            frame=Image.new('RGB',(CANVAS_WIDTH,370),'#09111c')
                            caption='接近' if i<c else '抓取' if i<opened-9 else '放置'
                            compare.draw(frame,0,i,caption)
                            pixels=frame.tobytes()
                            proc.stdin.write(pixels); proc.stdin.write(pixels)
                            count+=2
                    finally:
                        compare.finish_clip()
            finally:
                proc.stdin.close()
            assert proc.wait(timeout=30)==0
        pending.replace(video)
        result=dict(status='passed',baseline_sha256=sha(ORIGINAL/'summary.json'),best_yaw_profile=best,
                    cases=[dict(id=id,profile=p,yaw_deg=trial[p][id]['settings']['max_yaw_deg'],
                                baseline_success=old[id]['result']['success'],tested_success=trial[p][id]['result']['success']) for id,p in options],
                    verified_same_HEAD_timestamps=True, video_frames=count,
                    files={file:sha(REVIEW/file) for file in ('overview.jpg','comparison.mp4')})
        write(REVIEW/'receipt.json',result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        compare.viewer.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path,required=True)
    run(parser.parse_args().font)
