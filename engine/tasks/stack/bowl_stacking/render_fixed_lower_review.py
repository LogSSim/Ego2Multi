"""Show final physics states for the same stack-bowls replay under three conditions."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fixed_lower_replay import BOUNDS, DESTINATION
from new_skill_1118_remote_runtime import read, sha, write
from palm_follow_replay import CALIBRATION, OUTPUT, SCENE
from replay import BowlRig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',required=True,type=Path)
    args = parser.parse_args()
    name = 'episode_20261130_103906_095321_246152'
    pair = json.loads((DESTINATION/'comparison.json').read_text())
    place = json.loads((DESTINATION/'aligned_release/comparison.json').read_text())
    ab = next(row for row in pair['rows'] if row['episode']==name)
    placement = next(row for row in place['rows'] if row['episode']==name)
    assert place['fixed_comparison_sha256']==sha(DESTINATION/'comparison.json')
    assert placement['intervention'] and placement['aligned']['success']
    paths = (OUTPUT/'physical_replay'/f'{name}.npz',
             DESTINATION/'physical_replay'/f'{name}.npz',
             DESTINATION/'aligned_release/traces'/f'{name}.npz')
    a,b,c = [read(p) for p in paths]
    frames = [a['executed_qpos'][-1],b['executed_qpos'][-1],c['qpos'][-1]]
    rig = BowlRig(SCENE,CALIBRATION,BOUNDS)
    try:
        scene = rig.scene
        scene.data = mujoco.MjData(rig.model)
        scene.set_distractors(ab['free']['distractors'],data=scene.data)
        image = Image.new('RGB',(1352,423),'#09111c')
        draw = ImageDraw.Draw(image)
        def text(x,y,value,size,color='#edf5ff'):
            draw.text((x,y),value,fill=color,font=ImageFont.truetype(str(args.font),size),anchor='lt')
        text(25,24,'103906  ·  三种条件下的回放结束状态',29)
        text(25,66,'同一 MuJoCo 相机 · 同一段 HEAD 抓取轨迹',18,'#a8c0d9')
        captions = (
            ('下碗自由',f'下碗最多移动 {ab["free_lower"]["peak_xy_mm"]:.0f} mm · 未叠稳'),
            ('下碗固定','原放置动作 · 未叠稳'),
            ('下碗固定＋对中摆正','对中并对齐碗口法向，再松爪 · 稳定叠碗'),
        )
        for side,(qpos,(title,caption)) in enumerate(zip(frames,captions)):
            left = 24+440*side
            scene.data.qpos[:] = qpos
            mujoco.mj_forward(rig.model,scene.data)
            rgb = cv2.resize(scene.rgb('head'),(422,238),interpolation=cv2.INTER_LINEAR)
            text(left,102,title,21,'#7bf5ba' if side==2 else '#dcecff')
            image.paste(Image.fromarray(rgb),(left,135))
            text(left,387,caption,15,'#b7cbe1')
        out = DESTINATION/'103906_fixed_lower_review.jpg'
        temporary = out.with_suffix('.partial')
        image.save(temporary,format='JPEG',quality=95,subsampling=0)
        temporary.replace(out)
        write(DESTINATION/'image_validation.json',dict(episode=name,sha256=sha(out),
              input_traces={str(p):sha(p) for p in paths}))
    finally:
        rig.close()


if __name__=='__main__':
    main()
