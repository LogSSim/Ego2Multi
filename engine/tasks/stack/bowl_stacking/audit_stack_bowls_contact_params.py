"""Compare gripper contact dynamics on identical HEAD waypoints and MuJoCo scoring."""
import argparse
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from fixed_lower_replay import DESTINATION, FixedLowerRig
from new_skill_1118_remote_runtime import plain, read, sha, write
from replay import replay_one


PILOT = {'102933', '103125', '103757', '104455', '105331', '103906', '103019', '103348', '104601'}
PRESETS = {
    'baseline': {},
    'close_ramp_80ms': {'close_ramp_s': .080},
    'reduced_force': {'finger_kp': 300., 'force_limit_n': 12.},
    'soft_pad_contact': {'pad_pair_solref': [.022, 1.]},
    'moderate_close': {'close_ramp_s': .040, 'finger_kp': 400., 'force_limit_n': 16.},
}
JAW_NAMES = ('left_finger', 'right_finger')
DRIVE_NAMES = ('left_drive', 'right_drive')


def try_scene(output, settings):
    stock = DESTINATION/'scene'
    target = output/'scene'
    target.mkdir()
    assets = (stock/'assets').resolve(strict=True)
    assert assets.is_relative_to(Path('/opt/ego2multi/workspace/others/humanego'))
    (target/'assets').symlink_to(assets, target_is_directory=True)
    shutil.copyfile(stock/'reconstruction.json', target/'reconstruction.json')
    if 'finger_kp' not in settings and 'pad_pair_solref' not in settings:
        shutil.copyfile(stock/'scene.xml', target/'scene.xml')
        return target
    tree = ET.parse(stock/'scene.xml')
    root = tree.getroot()
    if 'finger_kp' in settings:
        for name in DRIVE_NAMES:
            actuator = root.find(f"actuator/position[@name='{name}']")
            limit = settings['force_limit_n']
            actuator.set('kp', f"{settings['finger_kp']:g}")
            actuator.set('forcerange', f'{-limit:g} {limit:g}')
    if 'pad_pair_solref' in settings:
        # Match the stock mixed friction, dimensionality and impedance. Change
        # the time constant only on the finger-to-upper-bowl contact pairs.
        normal_response = ' '.join(str(x) for x in settings['pad_pair_solref'])
        bowl = root.find("worldbody/body[@name='upper_bowl_body']")
        pair_section = root.find('contact')
        for geom in bowl.findall('geom'):
            if geom.get('contype') == '0':
                continue
            for name in JAW_NAMES:
                ET.SubElement(pair_section, 'pair', geom1=name, geom2=geom.get('name'), condim='6',
                              friction='.95 .95 .008 .0012 .0012', solref=normal_response,
                              solimp='.9 .95 .001 .5 2', margin='0', gap='0')
    tree.write(target/'scene.xml', encoding='utf-8', xml_declaration=True)
    return target


class ContactAuditRig(FixedLowerRig):
    def __init__(self, scene, settings):
        super().__init__(scene)
        self.close_ramp_s = settings.get('close_ramp_s', 0.)
        self.pad_ids = [self.model.geom(name).id for name in JAW_NAMES]
        self.upper_adr = self.model.joint('upper_bowl_free').qposadr[0]
        self.hand_adr = self.model.joint('gripper_free').qposadr[0]

    def reset_fruit(self, data, xy, initial_pose):
        self.close_time = None
        self.before_close = None
        self.early = []
        return super().reset_fruit(data, xy, initial_pose)

    def snapshot(self, data):
        upper = data.qpos[self.upper_adr+3:self.upper_adr+7].copy()
        hand = data.qpos[self.hand_adr+3:self.hand_adr+7].copy()
        return np.r_[upper, hand]

    def begin_hand_motion(self, data, goal, quaternion, closed):
        if self.close_time is None and closed:
            self.close_time = data.time
            self.before_close = self.snapshot(data)
        if not (closed and self.close_ramp_s):
            super().begin_hand_motion(data, goal, quaternion, closed)
            return False
        return True

    def set_hand_target(self, data, position, quaternion, fraction, ramp):
        super().set_hand_target(data, position, quaternion, fraction, ramp)
        if ramp:
            data.ctrl[:] = np.maximum(self.closed_positions, data.ctrl + self.closed_positions*self.dt/self.close_ramp_s)

    def contact(self, data):
        upper, table_hit = super().contact(data)
        if self.close_time is None:
            return upper, table_hit
        elapsed = data.time-self.close_time
        if elapsed <= .20000001 and (not self.early or elapsed>self.early[-1][0]):
            self.early.append((elapsed, *(pad in upper for pad in self.pad_ids), *self.snapshot(data)))
        return upper, table_hit

    def metrics(self):
        elapsed, left, right, *poses = np.asarray(self.early).T
        quats = np.vstack((self.before_close, np.asarray(poses).T))
        bowl = Rotation.from_quat(quats[:, [1,2,3,0]])
        hand = Rotation.from_quat(quats[:, [5,6,7,4]])
        normal = bowl.as_matrix()[:, :, 2]
        local_normal = hand.inv().apply(normal)
        tilt = np.rad2deg(np.arccos(np.clip(normal[:,2], -1., 1.)))
        tilt_in_hand = np.rad2deg(np.arccos(np.clip(local_normal[1:] @ local_normal[0], -1., 1.)))
        wrist = np.rad2deg((hand[0].inv()*hand[1:]).magnitude())
        first_touch = np.flatnonzero(left.astype(bool) | right.astype(bool))
        both = np.flatnonzero(left.astype(bool) & right.astype(bool))
        contact_side = None
        if len(first_touch):
            l, r = left[first_touch[0]], right[first_touch[0]]
            contact_side = 'both' if l and r else ('left' if l else 'right')
        return dict(tilt_before_close_deg=float(tilt[0]), peak_tilt_first_200ms_deg=float(tilt[1:].max()),
                    peak_normal_change_relative_to_hand_deg=float(tilt_in_hand.max()),
                    peak_wrist_rotation_deg=float(wrist.max()), first_touch_side=contact_side,
                    first_touch_ms=None if not len(first_touch) else float(elapsed[first_touch[0]]*1000),
                    first_bilateral_ms=None if not len(both) else float(elapsed[both[0]]*1000),
                    peak_tilt_before_first_bilateral_deg=float(tilt[:both[0]+2].max() if len(both) else tilt.max()))


def run(profile_name, scope):
    comparison_path = DESTINATION/'comparison.json'
    comparison = json.loads(comparison_path.read_text())
    assert comparison['episodes']==50 and comparison['fixed_scene_sha256']==sha(DESTINATION/'scene'/'scene.xml')
    output = DESTINATION/'contact_parameter_audit'/scope/profile_name
    output.mkdir(parents=True, exist_ok=False)
    assert output.resolve() == output
    for name in ('actions', 'object_tracks'):
        target = (DESTINATION/name).resolve(strict=True)
        assert target.is_relative_to(Path('/opt/ego2multi/workspace/others/humanego'))
        (output/name).symlink_to(target, target_is_directory=True)
    settings = PRESETS[profile_name]
    scene = try_scene(output, settings)
    scene_hash = sha(scene/'scene.xml')
    sim = ContactAuditRig(scene, settings)
    rows = []
    try:
        for entry in comparison['rows']:
            name, expected = entry['episode'], entry['fixed']
            short = name.split('_')[2]
            if scope == 'pilot' and short not in PILOT:
                continue
            result, _ = replay_one(sim, output, name, expected['trial'], scene_hash)
            for key in ('trial', 'source_actions_sha256', 'object_track_sha256', 'first_source_row',
                        'exclusive_stop_row', 'initial_upper_xy_m', 'initial_lower_xy_m', 'distractors'):
                assert plain(result[key])==expected[key], (name,key)
            stock, current = [read(path/'physical_replay'/f'{name}.npz') for path in (DESTINATION, output)]
            for k in ('initial_objects', 'source_T_marker_grasp', 'source_grasp_state',
                      'source_head_image_timestamp_ns', 'frame_index', 'commands'):
                np.testing.assert_array_equal(stock[k], current[k])
            if profile_name == 'baseline':
                np.testing.assert_array_equal(stock['executed_qpos'], current['executed_qpos'])
                assert plain(result)==expected, name
            metrics = sim.metrics()
            rows.append(dict(episode=name, baseline_lift=expected['lifted'], baseline_success=expected['success'],
                             result=result, early=metrics))
            print(json.dumps(dict(clip=short, lifted=result['lifted'], success=result['success'],
                                  tilt=round(metrics['peak_tilt_first_200ms_deg'],1))), flush=True)
    finally:
        sim.close()
    summary = dict(profile=profile_name, parameters=settings, scope=scope, episodes=len(rows),
                   source_comparison_sha256=sha(comparison_path), scene_sha256=scene_hash,
                   lifted=sum(r['result']['lifted'] for r in rows), success=sum(r['result']['success'] for r in rows),
                   median_early_tilt_deg=float(np.median([r['early']['peak_tilt_first_200ms_deg'] for r in rows])),
                   rows=rows)
    write(output/'summary.json', summary)
    print(json.dumps({key:value for key,value in summary.items() if key!='rows'}), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=tuple(PRESETS))
    parser.add_argument('--scope', choices=('pilot','full'), required=True)
    args = parser.parse_args()
    run(args.profile,args.scope)
