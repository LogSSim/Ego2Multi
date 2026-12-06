"""Audit the exact palm-follow replay at the MuJoCo integration timestep."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_grip_hold import spans
from bowls import LOWER, UPPER, initial_bowls
from new_skill_1118_remote_runtime import read, sha, write
from palm_follow_replay import CALIBRATION, OUTPUT, RUN, SCENE
from replay import BowlRig, BowlTrial, action_span

DEST = OUTPUT / 'failure_audit'
FIELDS = ('time_s','source_row','closed','left_pad','right_pad','hand_contact','upper_on_table',
          'upper_lower_contact','hand_on_table','upper_prop_contact','hand_prop_contact',
          'lift_mm','jaw_gap_mm','upper_x_m','upper_y_m','upper_z_m',
          'lower_x_m','lower_y_m','lower_z_m','upper_lower_axis_dot',
          'upper_gripper_x_m','upper_gripper_y_m','upper_gripper_z_m',
          'actual_tcp_x_m','actual_tcp_y_m','actual_tcp_z_m')


def event(data, row):
    if row is None:
        return None
    return {k:data[k][row] for k in ('time_s','source_row','lift_mm','jaw_gap_mm','horizontal_offset_mm',
                                      'rim_height_mm','relative_tilt_deg','left_pad','right_pad',
                                      'hand_contact','upper_on_table','upper_lower_contact')}


def longest(mask, dt):
    return max(((end-begin)*dt for begin,end in spans(mask)), default=0.)


def distribution(values):
    if not len(values):
        return None
    a = np.asarray(values,float)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()))


def audit_trial(rig, index, name, expected, scene_hash):
    model = rig.model
    path = OUTPUT / 'actions' / name / 'actions_marker_ours.npz'
    replay = OUTPUT / 'physical_replay' / f'{name}.npz'
    objects = RUN / 'object_tracks' / f'{name}.npz'
    assert sha(path) == expected['source_actions_sha256']
    assert sha(objects) == expected['object_track_sha256']
    assert scene_hash == expected['scene_xml_sha256']
    origin, cached, track = read(path), read(replay), read(objects)
    np.testing.assert_array_equal(track['head_image_timestamp_ns'],origin['head_image_timestamp_ns'])
    initial = initial_bowls(track['T_marker_object'],track['object_valid'])
    initial[UPPER,2,3] = rig.shapes[UPPER]['height_m'] + .001
    np.testing.assert_array_equal(initial,cached['initial_objects'])
    rig.distractor_layout = expected['distractors']
    rig.lower_xy = initial[LOWER,:2,3]
    start, stop, complete = action_span(origin)
    assert (start,stop,complete) == (expected['first_source_row'],expected['exclusive_stop_row'],True)
    pose, command = origin['T_marker_grasp'],origin['grasp_state']
    timestamps = origin['head_image_timestamp_ns']
    ticks = np.rint((timestamps-timestamps[start])/(1e9*rig.dt)).astype(int)
    trial = BowlTrial(rig,index,initial[UPPER,:2,3],pose[start],251125,initial_lemon_pose=initial[UPPER])
    d = trial.data
    t0 = d.time
    upper,lower,hand = (d.body(n) for n in ('upper_bowl_body','lower_bowl_body','gripper'))
    left,right = (model.geom(f'{side}_finger').id for side in ('left','right'))
    slides = [model.joint(f'{side}_slide').qposadr[0] for side in ('left','right')]
    off_gap = (abs(model.body('right_jaw').pos[0]-model.body('left_jaw').pos[0])
               - model.geom_size[[left,right],0].sum())
    lower_geoms = set(np.flatnonzero(model.geom_bodyid==lower.id))
    prop_geoms = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith('prop_')}
    samples = []
    source_row = start

    def record(data, upper_contacts):
        hand_table,hand_prop = False,False
        for contact in data.contact:
            a,b = int(contact.geom1),int(contact.geom2)
            if b in rig.hand_geoms:
                hand_table |= a == rig.support
                hand_prop |= a in prop_geoms
            if a in rig.hand_geoms:
                hand_table |= b == rig.support
                hand_prop |= b in prop_geoms
        center = upper.xpos
        base = lower.xpos
        tcp = hand.xpos
        local = hand.xmat.reshape(3,3).T@(center-tcp)
        axis_dot = upper.xmat[2::3]@lower.xmat[2::3]
        lift = trial.fruit.qpos[2]-trial.settled[2]
        gap = off_gap + data.qpos[slides[0]] + data.qpos[slides[1]]
        samples.append((data.time-t0,source_row,trial.grasp,left in upper_contacts,right in upper_contacts,
                        bool(rig.hand_geoms & upper_contacts),rig.support in upper_contacts,
                        bool(lower_geoms & upper_contacts),hand_table,bool(prop_geoms & upper_contacts),hand_prop,
                        1000*lift,1000*gap,*center,*base,axis_dot,*local,*tcp))

    original_contact = rig.contact

    def observed_contact(data):
        contacts, support = original_contact(data)
        if not samples or data.time-t0 > samples[-1][0]:
            record(data,contacts)
        return contacts,support

    rig.contact = observed_contact
    try:
        observed_contact(d)
        for source_row in range(start+1,stop):
            next_pose = pose[source_row]
            trial.advance(rig,next_pose[:3,3],next_pose[:3,:3],command[source_row],
                          steps=int(ticks[source_row]-ticks[source_row-1]),limit_motion=False,
                          measure_table_force=True)
        for _ in range(8):
            trial.advance(rig,pose[stop-1,:3,3],pose[stop-1,:3,:3],command[stop-1],limit_motion=False)
    finally:
        rig.contact = original_contact
    np.testing.assert_array_equal(trial.pose_trace,cached['executed_qpos'])
    measured = trial.report(rig)
    for metric in ('success','lifted','two_finger_contact','max_lift_mm','stable_release_s','final_stack'):
        assert measured[metric] == expected[metric],(name,metric,measured[metric],expected[metric])
    data = dict(zip(FIELDS,np.asarray(samples).T))
    data['source_row'] = data['source_row'].astype('i4')
    for key in FIELDS[2:11]:
        data[key] = data[key].astype(bool)
    data['horizontal_offset_mm'] = 1000*np.hypot(data['upper_x_m']-data['lower_x_m'],
                                                 data['upper_y_m']-data['lower_y_m'])
    data['rim_height_mm'] = 1000*(data['upper_z_m']-data['lower_z_m'])
    data['relative_tilt_deg'] = np.rad2deg(np.arccos(np.clip(data['upper_lower_axis_dot'],-1,1)))
    result = summarize(rig, name, expected, trial, data)
    trace = DEST/'traces'/f'{name}.npz'
    partial = trace.with_suffix('.partial.npz')
    np.savez_compressed(partial, **data)
    partial.replace(trace)
    return result


def summarize(rig,name,replay,trial,data):
    dt = rig.dt
    size = len(data['time_s'])
    closed = data['closed']
    both = data['left_pad'] & data['right_pad']
    hand = data['hand_contact']
    lifted = data['lift_mm'] >= 30.
    contact_lower = data['upper_lower_contact']
    intervals = spans(closed)
    strong = [(a,b) for a,b in spans(both & lifted) if (b-a)*dt+1e-9 >= .10]
    overlap = [(max(a,x),min(b,y)) for a,b in intervals for x,y in strong
               if min(b,y)>max(a,x)]
    last_lift = max((a for a,_ in overlap), default=None)
    begin, end = (next((a,b) for a,b in intervals if a<=last_lift<b)
                  if last_lift is not None else max(intervals,key=lambda p:p[1]-p[0]))
    window = int(round(.10/dt))
    pre_open = slice(max(begin,end-window),end)
    first_contact = np.flatnonzero(both[begin:end])+begin
    first_touch = np.flatnonzero(hand[begin:end])+begin
    after = np.arange(size)>=end
    detached = next((a for a,b in spans(after & ~hand) if (b-a)*dt >= .05-1e-10),None)
    lower_touch = next((a for a,b in spans(after & contact_lower) if b>a),None)
    returned = data['upper_on_table'] | (data['lift_mm']<8.)
    lost_just_before_open = (end<size and longest((~hand&returned)[begin:end],dt)>=.08-1e-10
                             and np.all((~hand&returned)[max(begin,end-int(round(.08/dt))):end]))
    pre_drop = bool(replay['lifted'] and lost_just_before_open and last_lift is not None)
    contact_after_open_s = float(np.count_nonzero(after & hand)*dt)
    max_jaw_opening = float(data['jaw_gap_mm'][end:].max(initial=0.))
    final = replay['final_stack']
    if replay['success']:
        phase = 'success'
    elif not replay['lifted']:
        phase = 'no_sustained_lift'
    elif pre_drop:
        phase = 'dropped_before_open'
    elif final['either_gripper_contact']:
        phase = 'gripper_contact_at_end'
    elif final['nested_contact']:
        phase = 'resting_against_lower_bowl_without_stable_nesting'
    elif lower_touch is not None:
        phase = 'hit_lower_bowl_then_separated'
    else:
        phase = 'missed_lower_bowl'
    last = (int(first_contact[-1]) if len(first_contact) else None)
    velocities = trial.fruit.qvel
    return dict(episode=name,classification=phase,
                result={k:replay[k] for k in ('success','lifted','two_finger_contact','max_lift_mm',
                                              'lift_with_two_fingers_s','stable_release_s','final_stack')},
                close_command=event(data,begin),first_closed_contact=event(data,int(first_touch[0]) if len(first_touch) else None),
                first_closed_bilateral=event(data,int(first_contact[0]) if len(first_contact) else None),
                last_closed_bilateral=event(data,last),max_lift=event(data,int(np.argmax(data['lift_mm']))),
                open_command=event(data,end) if end<size else None,
                before_open=event(data,end-1) if end<size else None,
                detach_from_gripper=event(data,detached),first_lower_contact_after_open=event(data,lower_touch),
                last_100ms_bilateral_fraction=float(both[pre_open].mean()),
                last_100ms_any_grip_fraction=float(hand[pre_open].mean()),
                last_100ms_lift_floor_mm=float(data['lift_mm'][pre_open].min()),
                dropped_before_open=pre_drop,closed_bilateral_s=longest((closed&both)[begin:end],dt),
                max_jaw_opening_after_open_mm=max_jaw_opening,upper_gripper_contact_after_open_s=contact_after_open_s,
                elapsed_s_from_open_to_detach=None if detached is None else float(data['time_s'][detached]-data['time_s'][end]),
                final_jaw_gap_mm=float(data['jaw_gap_mm'][-1]),
                minimum_actual_jaw_gap_closed_mm=float(data['jaw_gap_mm'][closed].min()),
                upper_prop_contact_s=float(data['upper_prop_contact'].sum()*dt),
                hand_prop_contact_s=float(data['hand_prop_contact'].sum()*dt),
                hand_table_contact_s=float(data['hand_on_table'].sum()*dt),
                peak_hand_table_force_n=trial.peak_table_force_n,
                final_upper_translation_speed_m_s=float(np.linalg.norm(velocities[:3])),
                final_upper_angular_speed_rad_s=float(np.linalg.norm(velocities[3:])),
                source_actions_sha256=replay['source_actions_sha256'])


def run():
    assert OUTPUT.resolve()==OUTPUT
    DEST.mkdir(exist_ok=True)
    (DEST/'traces').mkdir(exist_ok=True)
    report_path = OUTPUT/'comparison.json'
    comparison = json.loads(report_path.read_text())
    scene = sha(SCENE/'scene.xml')
    assert comparison['scene_sha256']==scene and comparison['total']==50
    placed = comparison['per_episode']
    sim = BowlRig(SCENE,CALIBRATION,np.array([[-.43,.18],[-.20,.40]]))
    audit = []
    try:
        for row in placed:
            before = row['candidate']
            entry = audit_trial(sim,before['trial'],row['episode'],before,scene)
            audit.append(entry)
            print(json.dumps(dict(episode=row['episode'], stage=entry['classification'],
                                  open_xy_mm=None if entry['before_open'] is None else
                                  round(entry['before_open']['horizontal_offset_mm'],1))), flush=True)
    finally:
        sim.close()
    result = dict(status='complete',episodes=len(audit),scene_xml_sha256=scene,
                  reproduction_verified=True,replay_report_sha256=sha(report_path),sample_period_s=sim.dt,
                  stage_counts=dict(Counter(row['classification'] for row in audit)),rows=audit)
    write(DEST/'failure_analysis.json', result)
    print(json.dumps(dict(episodes=len(audit),counts=result['stage_counts'])),flush=True)


if __name__=='__main__':
    run()
