"""Verify and replay near-5 mm bowls on the frozen wall-thickness comparison recordings."""
import json
from pathlib import Path
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np

from bowls import LOWER, UPPER, initial_bowls
from compare_bowl_wall import ROOT, STOCK, WALL, BOUNDS, CALIBRATION, abridged, element_signature, vertices
from new_skill_1118_remote_runtime import read, sha, write
from replay import replay_one
from scripted import scripted_trial
from simulation import BowlRig


def verify(out, desired):
    old=STOCK/'scene'
    new=out/'scene'
    model0=ET.parse(old/'scene.xml').getroot()
    model=ET.parse(new/'scene.xml').getroot()
    custom=model.find('custom')
    numerics=[entry for entry in custom if entry.get('name','').endswith('wall_thickness_m')]
    for entry in numerics:
        custom.remove(entry)
    if not len(custom):
        model.remove(custom)
    expected_numerics=(desired[0],) if desired[0]==desired[1] else desired
    np.testing.assert_allclose([float(entry.get('data')) for entry in numerics],expected_numerics,atol=0,rtol=0)
    assert element_signature(model)==element_signature(model0)
    meta0,meta=[json.loads((p/'reconstruction.json').read_text()) for p in (old,new)]
    assert meta0['distractors']==meta['distractors'] and meta0['gripper_profile']==meta['gripper_profile']
    assert meta['bowl_collision_parameters']['base_m']==.010
    non_bowl_files={p.relative_to(old) for p in (old/'assets').rglob('*') if p.is_file()
                    and not p.name.startswith(('lower_bowl_','upper_bowl_'))}
    assert all(sha(old/p)==sha(new/p) for p in non_bowl_files)
    for obj,wall in zip(('lower_bowl','upper_bowl'),desired):
        mesh=f'assets/{obj}_visual.obj'
        a,b=[vertices(folder/mesh) for folder in (old,new)]
        np.testing.assert_array_equal(a[:320],b[:320])
        radial=np.linalg.norm(b[256:320,:2],axis=1)-np.linalg.norm(b[320:384,:2],axis=1)
        np.testing.assert_allclose(radial,wall,atol=2e-8)
        for path in (old/'assets').glob(f'{obj}_*.obj'):
            assert (sha(path)==sha(new/'assets'/path.name)) == (wall==.003)
    pilot=json.loads((out/'pilot.json').read_text())
    assert pilot['gravity_nesting_control']['pass_500ms']
    return dict(lower_wall_mm=desired[0]*1000,upper_wall_mm=desired[1]*1000,
            same_outer_geometry=True,non_bowl_assets_identical=True,scene_xml_sha256=sha(new/'scene.xml'),
            gravity_nesting_control=pilot['gravity_nesting_control'])


def run():
    name=sys.argv[1]
    modes={'calibration120_upper5mm':(.003,.005), 'calibration120_wall4p5mm':(.0045,.0045)}
    out=ROOT/name
    comparison=verify(out,modes[name])
    for filename in ('actions','object_tracks','training_dataset'):
        target=out/filename
        if not target.is_symlink():
            target.symlink_to(ROOT/filename,target_is_directory=True)
        assert target.resolve()==ROOT/filename
    base=json.loads((WALL/'paired_grip_report.json').read_text())
    ready=[r['episode'] for r in base['recordings']]
    split=json.loads((ROOT/'training_dataset/split.json').read_text())
    all_names=split['train']+split['validation']
    records=[]
    env=BowlRig(out/'scene',CALIBRATION,BOUNDS)
    try:
        for before in base['recordings']:
            episode=before['episode']
            sim,_=replay_one(env,out,episode,all_names.index(episode),comparison['scene_xml_sha256'])
            metrics=abridged(sim)
            for key in ('source_actions_sha256','object_track_sha256','complete_grasp_cycle'):
                assert metrics[key]==before['replay']['wall3'][key]
            path=ROOT/'object_tracks'/f'{episode}.npz'
            objects=read(path)
            props=json.loads(path.with_suffix('.json').read_text())['distractors']
            pose=initial_bowls(objects['T_marker_object'],objects['object_valid'])
            env.lower_xy=pose[LOWER,:2,3]
            env.distractor_layout=props
            try:
                control=scripted_trial(env,ready.index(episode),pose[UPPER,:2,3]).report(env)
            except ValueError as error:
                control=dict(success=False,lifted=False,error=str(error))
            row=dict(episode=episode,replay=metrics,scripted=control)
            records.append(row)
            print(episode[17:23],metrics['lifted'],metrics['success'],control['lifted'],control['success'],flush=True)
    finally:
        env.close()
    counts={p:{k:sum(r[p][k] for r in records) for k in ('success','lifted')} for p in ('replay','scripted')}
    counts['jaws_touch_at_finish_of_complete_lift']=sum(
        r['replay']['lifted'] and r['replay']['complete_grasp_cycle'] and r['replay']['gripper_still_touching_at_finish']
        for r in records)
    write(out/'paired_grip_report.json',dict(episodes=len(records),coverage=ready,geometry=comparison,
                                           counts=counts,recordings=records))
    with tarfile.open(out/'scene.tar.gz','w:gz') as bundle:
        bundle.add(out/'scene',arcname='scene')
    print(json.dumps(dict(desired_wall_mm=modes[name],counts=counts)),flush=True)


if __name__=='__main__':
    run()

