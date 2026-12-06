"""Compare wall meshes and replay the same verified HEAD waypoints in both 120 mm scenes."""
import json
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import numpy as np

from bowls import LOWER, UPPER, initial_bowls
from new_skill_1118_remote_runtime import read, sha, write
from replay import replay_one
from scripted import scripted_trial
from simulation import BowlRig

ROOT = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
STOCK = ROOT / 'calibration120_with_distractors'
WALL = ROOT / 'calibration120_wall5mm'
CALIBRATION = ROOT / 'calibration.simulation.json'
BOUNDS = np.array([[-.43, .18], [-.20, .40]])


def element_signature(node):
    return (node.tag, node.attrib, (node.text or '').strip(), [element_signature(child) for child in node])


def vertices(path):
    return np.array([[float(number) for number in line.split()[1:4]]
                     for line in path.read_text().splitlines() if line.startswith('v ')])


def verify_geometry():
    old, new = [root/'scene' for root in (STOCK, WALL)]
    r0, r1 = [ET.parse(root/'scene.xml').getroot() for root in (old, new)]
    tag = r1.find('./custom/numeric[@name="bowl_wall_thickness_m"]')
    assert tag is not None and float(tag.get('data'))==.005
    r1.find('custom').remove(tag)
    if not len(r1.find('custom')):
        r1.remove(r1.find('custom'))
    assert element_signature(r0) == element_signature(r1), 'XML differs beyond the thickness metadata'

    a, b = [json.loads((root/'reconstruction.json').read_text()) for root in (old,new)]
    assert a['bowl_collision_parameters']['wall_m']==.003 and b['bowl_collision_parameters']['wall_m']==.005
    assert a['bowl_collision_parameters']['base_m']==b['bowl_collision_parameters']['base_m']==.010
    a.pop('bowl_collision_parameters')
    b.pop('bowl_collision_parameters')
    assert a==b
    old_files={path.relative_to(old) for path in (old/'assets').rglob('*') if path.is_file()}
    new_files={path.relative_to(new) for path in (new/'assets').rglob('*') if path.is_file()}
    assert old_files == new_files
    changed = set()
    for path in sorted(old_files):
        if sha(old/path)!=sha(new/path):
            changed.add(path)
    expected = {p for p in old_files if p.name.startswith(('upper_bowl_', 'lower_bowl_'))}
    assert changed == expected and len(changed)==162
    geometry = {}
    for name in ('lower_bowl','upper_bowl'):
        base, replacement=[vertices(root/f'assets/{name}_visual.obj') for root in (old,new)]
        # The first five 64-point rings are the outer shell of the tapered bowl.
        np.testing.assert_array_equal(base[:320],replacement[:320])
        outer = np.linalg.norm(replacement[256:320,:2],axis=1)
        inner = np.linalg.norm(replacement[320:384,:2],axis=1)
        np.testing.assert_allclose(outer-inner,.005,atol=2e-8)
        geometry[name] = dict(outside_diameter_mm=float(np.median(outer)*2000),
            overall_height_mm=float(1000*np.ptp(replacement[:,2])),
            inside_diameter_mm=float(np.median(inner)*2000),
            rim_wall_mm=float(1000*np.median(outer-inner)))
    gravity=json.loads((WALL/'pilot.json').read_text())['gravity_nesting_control']
    assert gravity['pass_500ms']
    values = dict(scene_xml_sha256={key:sha(root/'scene.xml') for key,root in [('wall3',old),('wall5',new)]},
                  all_non_bowl_assets_byte_identical=True, identical_xml_besides_thickness=True,
                  raw_colors_camera_and_gripper_identical=True, changed_bowl_meshes=len(changed),
                  geometry=geometry, ground_and_right_camera_preserved=True, static_nesting=gravity)
    write(WALL/'geometry_check.json',values)
    print(json.dumps(values),flush=True)
    return values


def abridged(row):
    keys=('success','lifted','two_finger_contact','max_lift_mm','complete_grasp_cycle',
          'stable_release_s','scene_xml_sha256','source_actions_sha256','object_track_sha256')
    return {k:row[k] for k in keys} | dict(gripper_still_touching_at_finish=row['final_stack']['either_gripper_contact'],
        final_offset_mm=1000*row['final_stack']['horizontal_offset_m'],
        final_tilt_deg=row['final_stack']['relative_tilt_deg'])


def comparison():
    geometry=verify_geometry()
    for name in ('actions','object_tracks','training_dataset'):
        alias = WALL/name
        if not alias.is_symlink():
            alias.symlink_to(ROOT/name,target_is_directory=True)
        assert alias.resolve()==ROOT/name
    split=json.loads((ROOT/'training_dataset/split.json').read_text())
    all_names=split['train']+split['validation']
    ready=[name for name in all_names
           if (ROOT/'observations'/f'{name}.h5').is_file()
           and (ROOT/'actions'/name/'receipt.json').is_file()
           and (ROOT/'object_tracks'/f'{name}.json').is_file()
           and json.loads((ROOT/'object_tracks'/f'{name}.json').read_text())['estimator_version']==2]
    write(WALL/'comparison_episodes.json',ready)
    records=[]
    rigs=[BowlRig(folder/'scene',CALIBRATION,BOUNDS) for folder in (STOCK,WALL)]
    stock_control_path=ROOT/'trajectory_audit/grip_hold/matched_scripted_rim.json'
    stock_control={r['episode']:r for r in json.loads(stock_control_path.read_text())['rows']}
    try:
        for name in ready:
            index=all_names.index(name)
            paired={}
            control={}
            for key, rig, output in zip(('wall3','wall5'),rigs,(ROOT,WALL)):
                summary,_=replay_one(rig,output,name,index,geometry['scene_xml_sha256'][key])
                paired[key]=abridged(summary)
                objects=read(ROOT/'object_tracks'/f'{name}.npz')
                props=json.loads((ROOT/'object_tracks'/f'{name}.json').read_text())
                init=initial_bowls(objects['T_marker_object'],objects['object_valid'])
                rig.lower_xy=init[LOWER,:2,3]
                rig.distractor_layout=props['distractors']
                if key=='wall3' and name in stock_control:
                    pose=stock_control[name]
                else:
                    try:
                        pose=scripted_trial(rig,ready.index(name),init[UPPER,:2,3]).report(rig)
                    except ValueError as error:
                        pose=dict(success=False,lifted=False,error=str(error))
                control[key]={name:pose[name] for name in ('success','lifted','stable_release_s','error') if name in pose}
            for field in ('complete_grasp_cycle','source_actions_sha256','object_track_sha256'):
                assert paired['wall3'][field]==paired['wall5'][field]
            row=dict(episode=name,replay=paired,scripted=control)
            records.append(row)
            print(name[17:23],
                  'replay',[(r['lifted'],r['success'],round(r['max_lift_mm'],1)) for r in paired.values()],
                  'scripted',[(r['lifted'],r['success']) for r in control.values()],flush=True)
    finally:
        for env in rigs:
            env.close()
    result={
        method: {key: {stat: sum(r[method][key].get(stat,False) for r in records)
                       for stat in ('lifted','success','complete_grasp_cycle','two_finger_contact')}
                 for key in ('wall3','wall5')}
        for method in ('replay','scripted')
    }
    result['replay_jaw_contact_after_completed_cycle']={
        key: sum(r['replay'][key]['complete_grasp_cycle'] and r['replay'][key]['lifted']
                 and r['replay'][key]['gripper_still_touching_at_finish'] for r in records)
        for key in ('wall3','wall5')
    }
    write(WALL/'paired_grip_report.json',dict(episodes=len(records), cameras=['head'], geometry=geometry,
          processing_and_recorded_pose_identical=True, comparisons=result, recordings=records))
    with tarfile.open(WALL/'scene.tar.gz','w:gz') as file:
        file.add(WALL/'scene',arcname='scene')
    print(json.dumps(dict(episodes=len(records),**result)),flush=True)


if __name__=='__main__':
    comparison()

