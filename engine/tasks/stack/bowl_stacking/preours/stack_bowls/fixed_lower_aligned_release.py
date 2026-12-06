"""Measure bowl-pose-guided placement after fixed-lower HEAD replay grasps."""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from bowls import LOWER, UPPER, initial_bowls
from fixed_lower_replay import DESTINATION, FixedLowerRig
from new_skill_1118_remote_runtime import read, sha, write
from palm_follow_replay import RUN
from replay import BowlTrial, action_span

OUT = DESTINATION / 'aligned_release'
PREVIEW = {'103125', '103348', '103546', '103739', '103906'}
XY_GATE_M = .015
TILT_GATE_DEG = 15.
RELEASE_CLEARANCE_M = .009


def recorded_grasp(rig, pair):
    """Reproduce the exact fixed-bowl state immediately before recorded opening."""
    name = pair['episode']
    expected = pair['fixed']
    action_path = DESTINATION / 'actions' / name / 'actions_marker_ours.npz'
    objects_path = RUN / 'object_tracks' / f'{name}.npz'
    assert sha(action_path) == expected['source_actions_sha256']
    assert sha(objects_path) == expected['object_track_sha256']
    actions, track = read(action_path), read(objects_path)
    start, stop, complete = action_span(actions)
    assert (start,stop,complete)==(expected['first_source_row'],expected['exclusive_stop_row'],True)
    grasp, poses, stamps = (actions[k] for k in ('grasp_state','T_marker_grasp','head_image_timestamp_ns'))
    open_rows = np.flatnonzero((grasp[start:stop-1]==1)&(grasp[start+1:stop]==0))+start+1
    assert len(open_rows)>0
    opened = int(open_rows[-1])
    initial = initial_bowls(track['T_marker_object'],track['object_valid'])
    rig.distractor_layout = expected['distractors']
    rig.lower_xy = initial[LOWER,:2,3]
    initial[UPPER,2,3] = rig.shapes[UPPER]['height_m']+.001
    ticks = np.rint((stamps-stamps[start])/(1e9*rig.dt)).astype(int)
    trial = BowlTrial(rig,expected['trial'],initial[UPPER,:2,3],poses[start],251125,initial_lemon_pose=initial[UPPER])
    for row in range(start+1,opened):
        pose = poses[row]
        trial.advance(rig,pose[:3,3],pose[:3,:3],grasp[row],limit_motion=False,
                      steps=int(ticks[row]-ticks[row-1]),measure_table_force=True)
    cached = read(DESTINATION/'physical_replay'/f'{name}.npz')
    np.testing.assert_array_equal(trial.pose_trace,cached['executed_qpos'][:opened-start])
    return trial, opened


def move(rig, trial, goal_position, goal_rotation, closed):
    data = trial.data
    start_position = data.mocap_pos[0].copy()
    start_rotation = Rotation.from_quat(data.mocap_quat[0,[1,2,3,0]])
    position_delta = np.asarray(goal_position)-start_position
    angle_delta = (start_rotation.inv()*Rotation.from_matrix(goal_rotation)).as_rotvec()
    frames = max(1,int(np.ceil(np.linalg.norm(position_delta)/.004)),
                 int(np.ceil(np.linalg.norm(angle_delta)/np.deg2rad(3.))))
    for fraction in np.arange(1,frames+1)/frames:
        point = start_position+fraction*position_delta
        rotation = (start_rotation*Rotation.from_rotvec(fraction*angle_delta)).as_matrix()
        trial.advance(rig,point,rotation,closed,measure_table_force=True)
    for _ in range(3):
        trial.advance(rig,goal_position,goal_rotation,closed,measure_table_force=True)


def bowl_target(rig,trial,position,orient):
    """Move the held bowl by commanding its measured rigid offset from the hand."""
    data = trial.data
    top = data.body('upper_bowl_body')
    lower = data.body('lower_bowl_body')
    hand = rig.hand_pose(data)
    offset = hand[:3,:3].T @ (top.xpos-hand[:3,3])
    orientation = hand[:3,:3].copy()
    if orient:
        current_axis = top.xmat.reshape(3,3)[:,2]
        target_axis = lower.xmat.reshape(3,3)[:,2]
        relative, _ = Rotation.align_vectors(target_axis[None],current_axis[None])
        orientation = relative.as_matrix() @ orientation
    move(rig,trial,np.asarray(position)-orientation@offset,orientation,True)


def place(rig,trial):
    data = trial.data
    top, lower = (data.body(name) for name in ('upper_bowl_body','lower_bowl_body'))
    safe = max(top.xpos[2]+.010,lower.xpos[2]+rig.shapes[UPPER]['height_m']+.055)
    elevated = np.r_[top.xpos[:2],safe]
    bowl_target(rig,trial,elevated,orient=False)
    stages = {'after_lift':rig.stack(data,trial.settled[2])}

    def has_bowl():
        contacts, _ = rig.contact(data)
        return bool(contacts & rig.jaws) and rig.support not in contacts

    if has_bowl():
        for _ in range(2):
            bowl_target(rig,trial,np.r_[lower.xpos[:2],safe],orient=True)
            if not has_bowl():
                break
        stages['after_alignment'] = rig.stack(data,trial.settled[2])
    if has_bowl():
        target = lower.xpos + np.array([0.,0.,rig.shapes[UPPER]['height_m']+RELEASE_CLEARANCE_M])
        bowl_target(rig,trial,target,orient=True)
    stages['before_corrected_release'] = rig.stack(data,trial.settled[2])
    point = data.mocap_pos[0].copy()
    rotation = Rotation.from_quat(data.mocap_quat[0,[1,2,3,0]]).as_matrix()
    for _ in range(6):
        trial.advance(rig,point,rotation,False,measure_table_force=True)
    move(rig,trial,point+[0.,0.,.08],rotation,False)
    for _ in range(18):
        trial.advance(rig,point+[0.,0.,.08],rotation,False,measure_table_force=True)
    return stages


def run(preview):
    source = DESTINATION/'comparison.json'
    report = json.loads(source.read_text())
    scene = DESTINATION/'scene'
    assert report['episodes']==50 and report['fixed_scene_sha256']==sha(scene/'scene.xml')
    assert OUT.resolve()==OUT
    OUT.mkdir(exist_ok=True)
    traces = OUT/'traces'
    traces.mkdir(exist_ok=True)
    results = []
    rig = FixedLowerRig(scene)
    try:
        for pair in report['rows']:
            name = pair['episode']
            if preview and name.split('_')[2] not in PREVIEW:
                continue
            trial, open_frame = recorded_grasp(rig,pair)
            before = rig.stack(trial.data,trial.settled[2])
            physically_lifted = trial.lift_best+1e-9>=.10
            out_of_alignment = (before['horizontal_offset_m']>XY_GATE_M or
                                before['relative_tilt_deg']>TILT_GATE_DEG)
            eligible = physically_lifted and before['both_fingers'] and out_of_alignment
            original = pair['fixed']
            if eligible:
                stages = place(rig,trial)
                chosen = trial.report(rig)
                target = traces/f'{name}.npz'
                temporary = target.with_suffix('.partial.npz')
                np.savez_compressed(temporary,qpos=trial.pose_trace,commands=trial.actions,
                                    recorded_first_open_row=open_frame,
                                    lower_weld_target=rig.model.eq_data[rig.pin,3:10].copy())
                temporary.replace(target)
            else:
                stages = None
                chosen = original
            result = dict(episode=name,fixed=original,aligned=chosen,intervention=bool(eligible),
                          recorded_open_row=open_frame,original_preopen=before,stages=stages)
            results.append(result)
            print(json.dumps(dict(id=name.split('_')[2],fixed_success=original['success'],
                                  aligned_success=chosen['success'],alignment=bool(eligible),
                                  corrected_preopen=None if stages is None else stages['before_corrected_release'])),
                  flush=True)
    finally:
        rig.close()
    label = 'preflight.json' if preview else 'comparison.json'
    summary = dict(episodes=len(results),fixed_comparison_sha256=sha(source),
                   pose_input='MuJoCo measured simulation body poses during carry and place',
                   change='Move the held upper bowl clear, align its normal and center to the fixed lower bowl, then open',
                   trigger=dict(minimum_two_pad_lift_s=.10,xy_gate_m=XY_GATE_M,tilt_gate_deg=TILT_GATE_DEG),
                   triggered=sum(r['intervention'] for r in results),rows=results)
    for side in ('fixed','aligned'):
        summary[side] = {key:sum(r[side][key] for r in results) for key in ('success','lifted')}
    write(OUT/label,summary)
    print(json.dumps({key:value for key,value in summary.items() if key!='rows'}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    run(parser.parse_args().preview)
