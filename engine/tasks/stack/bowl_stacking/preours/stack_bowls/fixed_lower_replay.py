"""Pair the exact HEAD palm-follow replay with a lower bowl welded at its settled pose."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from new_skill_1118_remote_runtime import plain, read, sha, write
from palm_follow_replay import CALIBRATION, OUTPUT, SCENE
from replay import BowlRig, replay_one

DESTINATION = OUTPUT / 'fixed_lower'
BOUNDS = np.array([[-.43, .18], [-.20, .40]])
PIN = 'adhesive_lower_bowl'
PREVIEW = {'103125', '103718', '103906', '104338'}


def fixed_scene():
    scene = DESTINATION / 'scene'
    scene.mkdir(parents=True, exist_ok=True)
    assets = scene / 'assets'
    if not assets.is_symlink():
        assets.symlink_to(SCENE / 'assets', target_is_directory=True)
    assert assets.resolve() == (SCENE / 'assets').resolve()
    tree = ElementTree.parse(SCENE / 'scene.xml')
    equality = tree.getroot().find('equality')
    ElementTree.SubElement(equality, 'weld', dict(
        name=PIN, body1='world', body2='lower_bowl_body', active='false',
        anchor='0 0 0', relpose='0 0 0 1 0 0 0',
        solref='.004 1', solimp='.999 .9999 .0001 .5 2', torquescale='.1'))
    filename = scene / 'scene.xml'
    temporary = filename.with_suffix('.partial')
    tree.write(temporary, encoding='utf-8', xml_declaration=True)
    temporary.replace(filename)
    meta = json.loads((SCENE / 'reconstruction.json').read_text())
    meta['lower_bowl_attachment'] = dict(type='mujoco_weld', body='lower_bowl_body',
                                         target='settled pose after 300ms original replay reset')
    write(scene / 'reconstruction.json', meta)
    return scene


class FixedLowerRig(BowlRig):
    """Activate the adhesive after the same settling period as the free-bowl replay."""

    def __init__(self, scene):
        super().__init__(scene, CALIBRATION, BOUNDS)
        self.pin = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, PIN)
        assert self.pin >= 0 and not self.model.eq_active0[self.pin]
        assert self.model.eq_obj1id[self.pin] == 0
        assert self.model.eq_obj2id[self.pin] == self.model.body('lower_bowl_body').id

    def contact(self, data):
        if not data.eq_active[self.pin]:
            assert abs(data.time - .3) < self.dt / 2
            pose = data.joint('lower_bowl_free').qpos
            self.model.eq_data[self.pin, 3:10] = pose
            data.eq_active[self.pin] = True
        return super().contact(data)


def displacement(trace, offset):
    q = trace[:, offset:offset+7]
    delta = np.linalg.norm(q[:, :2]-q[0, :2], axis=1)
    angles = 2*np.degrees(np.arccos(np.clip(np.abs(q[:, 3:] @ q[0, 3:]), 0, 1)))
    return dict(peak_xy_mm=float(1000*delta.max()), final_xy_mm=float(1000*delta[-1]),
                peak_rotation_deg=float(angles.max()))


def run(preview):
    assert DESTINATION.resolve()==DESTINATION
    source = OUTPUT / 'comparison.json'
    report = json.loads(source.read_text())
    assert report['total'] == 50 and report['scene_sha256'] == sha(SCENE/'scene.xml')
    scene = fixed_scene()
    scene_hash = sha(scene / 'scene.xml')
    for name in ('actions', 'object_tracks'):
        alias = DESTINATION / name
        if not alias.is_symlink():
            alias.symlink_to((OUTPUT / name).resolve(), target_is_directory=True)
        assert alias.resolve() == (OUTPUT / name).resolve()
    rig = FixedLowerRig(scene)
    rows = []
    lower_id = rig.model.body('lower_bowl_body').id
    joint_offset = int(rig.model.joint('lower_bowl_free').qposadr[0])
    try:
        for entry in report['per_episode']:
            name = entry['episode']
            if preview and name.split('_')[2] not in PREVIEW:
                continue
            old = entry['candidate']
            new, trial = replay_one(rig, DESTINATION, name, old['trial'], scene_hash)
            for key in ('trial', 'source_actions_sha256', 'object_track_sha256', 'first_source_row',
                        'exclusive_stop_row', 'initial_upper_xy_m', 'initial_lower_xy_m', 'distractors'):
                assert plain(new[key]) == old[key], (name, key)
            a,b = [read(parent/'physical_replay'/f'{name}.npz') for parent in (OUTPUT,DESTINATION)]
            check = ('initial_objects','source_T_marker_grasp','source_grasp_state',
                     'source_head_image_timestamp_ns','commands')
            for key in check:
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a['executed_qpos'][0], b['executed_qpos'][0])
            drift_a = displacement(a['executed_qpos'], joint_offset)
            drift_b = displacement(b['executed_qpos'], joint_offset)
            data = rig.scene.data if trial is None else trial.data
            if trial is None:
                data.eq_active[rig.pin] = True
                rig.model.eq_data[rig.pin, 3:10] = b['executed_qpos'][0, joint_offset:joint_offset+7]
                data.qpos[:] = b['executed_qpos'][-1]
                mujoco.mj_forward(rig.model, data)
            support = rig.support
            grounded = any((point.geom1 == support and rig.model.geom_bodyid[point.geom2] == lower_id) or
                           (point.geom2 == support and rig.model.geom_bodyid[point.geom1] == lower_id)
                           for point in data.contact)
            row = dict(episode=name, free=old, fixed=new, free_lower=drift_a,
                       fixed_lower=drift_b, lower_bowl_ground_contact_at_end=grounded)
            rows.append(row)
            print(json.dumps(dict(id=name.split('_')[2], free_success=old['success'], fixed_success=new['success'],
                                  free_drift_mm=round(drift_a['peak_xy_mm'],3),
                                  fixed_drift_mm=round(drift_b['peak_xy_mm'],3),
                                  fixed_support_contact=grounded)), flush=True)
    finally:
        rig.close()
    result = dict(episodes=len(rows), source_report_sha256=sha(source),
                  original_scene_sha256=report['scene_sha256'], fixed_scene_sha256=scene_hash,
                  anchor='exact same settled 6D pose before frame 0',
                  source_actions_and_initial_simulation_state_verified=True, rows=rows)
    for variant in ('free','fixed'):
        result[variant] = {k:sum(r[variant][k] for r in rows) for k in ('success','lifted','complete_grasp_cycle')}
        peaks = [r[f'{variant}_lower']['peak_xy_mm'] for r in rows]
        result[variant].update(median_lower_peak_xy_mm=float(np.median(peaks)),
                               maximum_lower_peak_xy_mm=float(max(peaks)))
    write(DESTINATION/('preflight.json' if preview else 'comparison.json'), result)
    print(json.dumps({key:v for key,v in result.items() if key!='rows'}), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    run(parser.parse_args().preview)
