"""Render the peak early bowl tilt for the three paired grasp tests."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fixed_lower_replay import BOUNDS, DESTINATION
from grasp_wrist_control import angle_to_up, rotation_matrices, transitions
from new_skill_1118_remote_runtime import read, sha, write
from palm_follow_replay import CALIBRATION, SCENE
from replay import BowlRig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('font',type=Path)
    args = parser.parse_args()
    episode = 'episode_20261130_103125_373818_d74eca'
    reaction = DESTINATION/'grasp_wrist_control'
    rim = DESTINATION/'rim_grasp_control'
    selected = [next(r for r in json.loads((p/'comparison.json').read_text())['rows'] if r['episode']==episode)
                for p in (reaction,rim)]
    paths = (DESTINATION/'physical_replay'/f'{episode}.npz',reaction/'physical_replay'/f'{episode}.npz',
             rim/f'{episode}.npz')
    states = [read(path) for path in paths]
    version = (('原轨迹', selected[0]['original_tilt'], selected[0]['original']),
               ('闭爪时锁腕', selected[0]['wrist_control_tilt'], selected[0]['wrist_control']),
               ('沿碗沿内外夹取', selected[1]['rim_control_tilt'], selected[1]['rim_control']))
    env=BowlRig(SCENE,CALIBRATION,BOUNDS)
    try:
        scene=env.scene
        scene.data=mujoco.MjData(env.model)
        scene.set_distractors(version[0][2]['distractors'],data=scene.data)
        upper=int(env.model.joint('upper_bowl_free').qposadr[0])
        t=env.cameras[0]
        center=t[:3,:3].T@(states[0]['qpos'][0,upper:upper+3]-t[:3,3])
        uv=tuple((env.all_k[0]@center)[:2]/center[2])
        image=Image.new('RGB',(1352,415),'#09111c')
        draw=ImageDraw.Draw(image)
        def text(x,y,value,size,color='#edf5ff'):
            draw.text((x,y),value,fill=color,font=ImageFont.truetype(str(args.font),size),anchor='lt')
        text(24,23,'103125  ·  闭爪后 200 ms 内的上碗最大倾斜',30)
        text(24,65,'同一初始摆放和 MuJoCo 相机',17,'#a8c0d9')
        for i,(state,(title,metrics,outcome)) in enumerate(zip(states,version)):
            q=state['qpos']
            if i<2:
                gripper=state['source_grasp_state']
                times=state['source_head_image_timestamp_ns']
            else:
                gripper=state['grasp']
                times=np.rint(np.arange(len(gripper))*1e9/15.).astype('i8')
            close,_=transitions(gripper)
            early=np.flatnonzero((np.arange(len(q))>=close)&(times-times[close]<=200_000_000))
            tilt=angle_to_up(rotation_matrices(q[:,upper+3:upper+7]))
            peak=early[int(np.argmax(tilt[early]))]
            np.testing.assert_allclose(tilt[peak],metrics['peak_bowl_tilt_in_first_200ms_deg'],rtol=0,atol=1e-9)
            scene.data.qpos[:]=q[peak]
            mujoco.mj_forward(env.model,scene.data)
            raw=scene.rgb('head')
            patch=cv2.getRectSubPix(raw,(166,94),uv)
            photo=cv2.resize(patch,(422,238),interpolation=cv2.INTER_LINEAR)
            x=24+i*440
            text(x,100,title,21,'#7bf5ba' if i==2 else '#dcecff')
            image.paste(Image.fromarray(photo),(x,132))
            state_text='后续稳定抬起' if outcome['lifted'] else '未能稳定抬起'
            text(x+2,383,f'上碗倾斜 {tilt[peak]:.1f}°  ·  {state_text}',17,'#b7cbe1')
        output=DESTINATION/'103125_grasp_tilt_review.jpg'
        temporary=output.with_suffix('.partial')
        image.save(temporary,format='JPEG',quality=94,subsampling=0)
        temporary.replace(output)
        write(DESTINATION/'grasp_tilt_image_validation.json',dict(episode=episode,sha256=sha(output)))
    finally:
        env.close()


if __name__=='__main__':
    main()
