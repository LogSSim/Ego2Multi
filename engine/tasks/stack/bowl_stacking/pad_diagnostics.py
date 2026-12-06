"""Isolate physical pad geometry from the source waypoints on four corrected resets."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from simulation import BowlRig
from replay import replay_one
from new_skill_1118_remote_runtime import sha,write


stage = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
fixture = stage/'calibration120_with_distractors/scene'
audit = stage/'trajectory_audit'
source = audit/'lower_fixed'
cases = {
    'centered_pad': dict(z=0.,y=-.018,depth=.046,half_width=.016),
    'centered_narrow_pad': dict(z=0.,y=-.018,depth=.046,half_width=.008),
    'smaller_contact_pad': dict(z=0.,y=-.003,depth=.016,half_width=.008),
}
rows = []
for name,settings in cases.items():
    out = audit/'contact_diagnostics'/name
    target = out/'scene'
    target.mkdir(parents=True,exist_ok=True)
    links = ((out/'actions',stage/'actions'),(out/'object_tracks',source/'object_tracks'),
             (target/'assets',fixture/'assets'),(target/'reconstruction.json',fixture/'reconstruction.json'))
    for link,right in links:
        if not link.exists():
            link.symlink_to(right,target_is_directory=right.is_dir())
    xml = ET.parse(fixture/'scene.xml')
    for finger in ('left_finger','right_finger'):
        geometry=xml.find(f'.//geom[@name="{finger}"]')
        geometry.set('pos','0 {} {}'.format(settings['y'],settings['z']))
        geometry.set('size','0.0045 {} {}'.format(settings['depth'],settings['half_width']))
    xml.write(target/'scene.xml',encoding='utf-8')
    env = BowlRig(target,stage/'calibration.simulation.json',np.array([[-.43,.18],[-.20,.40]]))
    try:
        results = []
        for i,track in enumerate(sorted((source/'object_tracks').glob('episode_*.npz'))):
            row,_ = replay_one(env,out,track.stem,i,sha(target/'scene.xml'))
            result={k:row[k] for k in ('episode','success','lifted','max_lift_mm','stable_release_s','complete_grasp_cycle')}
            results.append(result)
            print(name,result,flush=True)
        rows.append(dict(variant=name,pad_parameters=settings,results=results))
    finally:
        env.close()
write(audit/'contact_diagnostics/summary.json',dict(same_source_actions=True,correct_lower_bowl=True,profiles=rows))
