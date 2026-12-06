"""Measure where exact 1118 bowl replay loses a grasp or misses nesting."""
from collections import Counter
import json
from pathlib import Path

import mujoco
import numpy as np

from bowls import LOWER, UPPER, initial_bowls
from new_skill_1118_remote_runtime import read, sha, write
from replay import action_span
from simulation import BowlRig, BowlTrial

ROOT = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
DEST = ROOT / 'trajectory_audit/grip_hold'
SCENE = ROOT / 'calibration120_with_distractors/scene'
CALIBRATION = ROOT / 'calibration.simulation.json'
BOUNDS = np.array([[-.43, .18], [-.20, .40]])
FIELDS = ('time_s', 'source_row', 'closed', 'left_contact', 'right_contact', 'left_normal_n',
          'right_normal_n', 'upper_contacts_table', 'upper_contacts_lower', 'gripper_contacts_table',
          'gripper_touches_prop', 'bowl_touches_prop', 'lift_mm', 'jaw_gap_mm', 'bowl_dx_tcp_mm',
          'bowl_dy_tcp_mm', 'bowl_dz_tcp_mm', 'bowl_xy_to_lower_mm', 'bowl_tilt_deg', 'stable_stack')


def spans(flag):
    edges = np.flatnonzero(np.diff(np.r_[False, flag, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def first_row(data, i):
    return dict(time_s=float(data['time_s'][i]), source_row=int(data['source_row'][i]),
                lift_mm=float(data['lift_mm'][i]), jaw_gap_mm=float(data['jaw_gap_mm'][i]),
                left_normal_n=float(data['left_normal_n'][i]), right_normal_n=float(data['right_normal_n'][i]),
                xy_to_lower_mm=float(data['bowl_xy_to_lower_mm'][i]), tilt_deg=float(data['bowl_tilt_deg'][i]))


def measure(rig, name, index, variant, scene_sha):
    source = ROOT / 'actions' / name / 'actions_marker_ours.npz'
    track_path = ROOT / 'object_tracks' / f'{name}.npz'
    provenance = json.loads(track_path.with_suffix('.json').read_text())
    assert provenance['track_sha256'] == sha(track_path)
    track, actions = read(track_path), read(source)
    np.testing.assert_array_equal(track['head_image_timestamp_ns'], actions['head_image_timestamp_ns'])
    initial = initial_bowls(track['T_marker_object'], track['object_valid'])
    rig.distractor_layout = provenance['distractors']
    rig.lower_xy = initial[LOWER, :2, 3]
    initial[UPPER, 2, 3] = rig.shapes[UPPER]['height_m'] + .001
    start, stop, complete = action_span(actions)
    pose, command = actions['T_marker_grasp'], actions['grasp_state']
    times = actions['head_image_timestamp_ns']
    ticks = np.rint((times - times[start]) / (1e9 * rig.dt)).astype(int)
    trial = BowlTrial(rig, index, initial[UPPER, :2, 3], pose[start], 251125,
                      initial_lemon_pose=initial[UPPER])
    data, model = trial.data, rig.model
    origin = data.time
    left, right = [model.geom(k + '_finger').id for k in ('left', 'right')]
    left_slide, right_slide = [model.jnt_qposadr[model.joint(k + '_slide').id] for k in ('left', 'right')]
    lower, upper = data.body('lower_bowl_body'), data.body('upper_bowl_body')
    palm = data.body('gripper')
    slide_geoms = [model.geom(side).id for side in ('left_finger', 'right_finger')]
    gripper_open_gap = (abs(model.body('right_jaw').pos[0] - model.body('left_jaw').pos[0])
                        - model.geom_size[slide_geoms, 0].sum())
    lower_geoms = set(np.flatnonzero(model.geom_bodyid == lower.id))
    prop_geoms = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith('prop_')}
    result = []
    existing_contact = rig.contact
    row = start
    force = np.zeros(6)

    def sample(d):
        contacts, hit_support = existing_contact(d)
        elapsed = d.time - origin
        if result and elapsed <= result[-1][0]:
            return contacts, hit_support
        padding = [0., 0.]
        props_hit = False
        for i, point in enumerate(d.contact):
            a, b = int(point.geom1), int(point.geom2)
            other = b if a in rig.upper_geoms else a if b in rig.upper_geoms else -1
            if other == left or other == right:
                mujoco.mj_contactForce(model, d, i, force)
                padding[int(other == right)] += force[0]
            props_hit |= (a in prop_geoms and b in rig.hand_geoms) or (b in prop_geoms and a in rig.hand_geoms)
        relative = 1000 * (palm.xmat.reshape(3, 3).T @ (upper.xpos - palm.xpos))
        theta = upper.xmat.reshape(3, 3)[2, 2]
        result.append((elapsed, row, trial.grasp, left in contacts, right in contacts, *padding,
                       rig.support in contacts, bool(lower_geoms & contacts), hit_support,
                       props_hit, bool(prop_geoms & contacts), 1000 * (trial.fruit.qpos[2] - trial.settled[2]),
                       1000 * (gripper_open_gap + d.qpos[left_slide] + d.qpos[right_slide]),
                       *relative, 1000 * np.linalg.norm(upper.xpos[:2] - lower.xpos[:2]),
                       np.rad2deg(np.arccos(np.clip(theta, -1., 1.))), False))
        return contacts, hit_support

    rig.contact = sample
    try:
        sample(data)
        for row in range(start + 1, stop):
            next_pose = pose[row]
            trial.advance(rig, next_pose[:3, 3], next_pose[:3, :3], command[row],
                          steps=int(ticks[row] - ticks[row - 1]), limit_motion=False, measure_table_force=True)
            if trial.release_streak > 0:
                result[-1] = (*result[-1][:-1], True)
        for _ in range(8):
            pose0 = pose[stop - 1]
            trial.advance(rig, pose0[:3, 3], pose0[:3, :3], command[stop - 1], limit_motion=False,
                          measure_table_force=True)
            if trial.release_streak > 0:
                result[-1] = (*result[-1][:-1], True)
    finally:
        rig.contact = existing_contact
    report = trial.report(rig)
    if variant == 'lemon':
        receipt = ROOT / 'physical_replay' / f'{name}.json'
        trace = ROOT / 'physical_replay' / f'{name}.npz'
        if receipt.is_file() and trace.is_file():
            expected = json.loads(receipt.read_text())
            assert expected['source_actions_sha256'] == sha(source)
            assert expected['object_track_sha256'] == sha(track_path)
            assert expected['scene_xml_sha256'] == scene_sha
            np.testing.assert_array_equal(read(trace)['executed_qpos'], trial.pose_trace)
            for metric in ('success', 'lifted', 'two_finger_contact', 'max_lift_mm', 'stable_release_s'):
                assert expected[metric] == report[metric], (name, metric)

    data = dict(zip(FIELDS, np.asarray(result, float).T))
    data['source_row'] = data['source_row'].astype(int)
    left_hit, right_hit = data['left_contact'] > 0, data['right_contact'] > 0
    both = left_hit & right_hit
    zero_finger = ~left_hit & ~right_hit
    lift = data['lift_mm'] >= 30.
    z, floor = data['lift_mm'], data['upper_contacts_table'] > 0
    closed = data['closed'] > 0
    first_both = np.flatnonzero(both)
    closed_force = both & closed & (z > 5)
    closed_steps = np.flatnonzero(closed)
    episodes = spans(closed)
    lift_spans = spans(closed & both & lift)
    durable_lifts = [(i, j) for i, j in lift_spans if (j - i) * rig.dt + 1e-9 >= .10]
    lower_hits = np.flatnonzero(data['upper_contacts_lower'])
    longest_lift = max(durable_lifts, key=lambda x: x[1] - x[0], default=None)
    close, release, slip, last_both, after_open = None, None, None, None, None
    if episodes:
        if longest_lift is None:
            close, release = max(episodes, key=lambda x: x[1] - x[0])
        else:
            close, release = next((a, b) for a, b in episodes if a <= longest_lift[0] < b)
        if release < len(z):
            after_open = release
        last = np.flatnonzero(both[close:release])
        last_both = int(close + last[-1]) if len(last) else None
        if longest_lift is not None and after_open is not None:
            lose = np.flatnonzero(((floor | (z < 8.)) & zero_finger)[last_both+1:release])
            if len(lose) and (release-(last_both+1+lose[0])) * rig.dt >= .08:
                slip = int(last_both+1+lose[0])
    if report['success']:
        stage = 'success'
    elif not complete:
        stage = 'truncated_capture_waypoints'
    elif not report['two_finger_contact']:
        stage = 'no_two_finger_contact'
    elif not report['lifted']:
        stage = 'two_fingers_without_sustained_lift'
    elif slip is not None:
        stage = 'dropped_before_reopening'
    else:
        stage = 'lifted_without_stable_nesting'

    key = (actions['grasp_state'] == 1)
    gap = actions['orientation_tip_gap_m']
    cv = closed & (data['jaw_gap_mm'] <= 5.4)
    result = dict(episode=name, variant=variant, stage=stage, first_frame=int(start), last_frame=int(stop-1),
                  full_capture_frames=len(command), complete_grasp_cycle=complete,
                  num_source_closed_frames=int(key.sum()), closed_tip_below_15mm_frames=int((key & (gap<.015)).sum()),
                  closed_invalid_frames=int((key & ~actions['action_valid']).sum()),
                  valid_closed_in_replay=int(((command[start:stop] == 1) & actions['action_valid'][start:stop]).sum()),
                  peak_sim_normal_total_n=float((data['left_normal_n'] + data['right_normal_n']).max()),
                  airborne_bilateral_force_n=None if not closed_force.any() else [
                      float(np.median(data[k][closed_force])) for k in ('left_normal_n', 'right_normal_n')],
                  longest_any_two_finger_s=max(((j-i)*rig.dt for i,j in spans(both)), default=0.),
                  actual_min_closed_gap_mm=float(data['jaw_gap_mm'][closed].min()) if closed.any() else None,
                  tight_gap_share_closed=float(cv.sum()/closed_steps.size) if closed_steps.size else None,
                  gripper_prop_contact_s=float(data['gripper_touches_prop'].sum()*rig.dt),
                  bowl_prop_contact_s=float(data['bowl_touches_prop'].sum()*rig.dt),
                  gripper_table_contact_s=trial.table_contact_s,
                  max_hand_table_force_n=trial.peak_table_force_n, scene_sha256=scene_sha,
                  close=None if close is None else first_row(data, close),
                  two_fingers=None if not len(first_both) else first_row(data, first_both[0]),
                  last_two_fingers_closed=None if last_both is None else first_row(data, last_both),
                  first_lower_contact=None if not len(lower_hits) else first_row(data, lower_hits[0]),
                  maximum_lift=first_row(data, np.argmax(z)),
                  dropped=None if slip is None else first_row(data, slip),
                  seconds_dropped_before_open=None if slip is None else float(data['time_s'][after_open]-data['time_s'][slip]),
                  open=None if after_open is None else first_row(data, after_open))
    result.update({k: report[k] for k in ('success', 'lifted', 'max_lift_mm', 'two_finger_contact',
                                         'lift_with_two_fingers_s', 'stable_release_s', 'final_stack')})
    where = DEST / variant / f'{name}.npz'
    where.parent.mkdir(parents=True, exist_ok=True)
    partial = where.with_suffix('.partial.npz')
    np.savez_compressed(partial, **data)
    partial.replace(where)
    write(where.with_suffix('.json'), result)
    print(json.dumps({k: result[k] for k in ('episode', 'variant', 'stage', 'max_lift_mm',
                                              'seconds_dropped_before_open', 'actual_min_closed_gap_mm')}), flush=True)
    return result


def run():
    scene_sha = sha(SCENE / 'scene.xml')
    names = json.loads((ROOT / 'training_dataset/split.json').read_text())
    all_names = names['train'] + names['validation']
    ready = [name for name in all_names
             if (ROOT / 'actions' / name / 'receipt.json').is_file()
             and (ROOT / 'object_tracks' / f'{name}.json').is_file()
             and json.loads((ROOT / 'object_tracks' / f'{name}.json').read_text())['estimator_version'] == 2]
    rig = BowlRig(SCENE, CALIBRATION, BOUNDS)
    rows = {}
    sides = ('left', 'right')
    armature = {'slide_travel_limits': [list(rig.model.joint(side+'_slide').range) for side in sides],
                 'position_command_limits': [list(rig.model.actuator(side+'_drive').ctrlrange) for side in sides],
                 'wall_thickness_mm': 3., 'stock_no_contact_inner_gap_mm': 5.,
                 'reduced_no_contact_inner_gap_mm': 1.}
    write(DEST / 'ready.json', ready)
    try:
        for variant in ('lemon', 'one_mm_minimum_gap'):
            if variant == 'one_mm_minimum_gap':
                for side in sides:
                    rig.model.joint(side + '_slide').range[0] = -.042
                    rig.model.actuator(side + '_drive').ctrlrange[0] = -.042
                rig.closed_positions[:] = -.042
            rows[variant] = [measure(rig, name, all_names.index(name), variant, scene_sha) for name in ready]
            write(DEST / f'{variant}.json', dict(episodes=len(ready), setup=armature,
                  counts=dict(Counter(row['stage'] for row in rows[variant])), rows=rows[variant]))
    finally:
        rig.close()
    out = dict(episodes=len(ready), setup=armature,
               by_variant={v: dict(stages=dict(Counter(row['stage'] for row in entries)),
                  successes=sum(row['success'] for row in entries),
                  lifted=sum(row['lifted'] for row in entries),
                  two_finger_contact=sum(row['two_finger_contact'] for row in entries),
                  complete_grasp_cycles=sum(row['complete_grasp_cycle'] for row in entries),
                  gripper_prop_contacts=sum(row['gripper_prop_contact_s']>0 for row in entries),
                  bowl_prop_contacts=sum(row['bowl_prop_contact_s']>0 for row in entries))
                 for v,entries in rows.items()})
    write(DEST / 'summary.json', dict(**out, runs=rows))
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    run()

