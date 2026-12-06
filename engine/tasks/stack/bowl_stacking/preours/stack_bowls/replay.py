"""Replay pointwise 1118 HEAD actions on the same hollow-bowl contact scene."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from geometry import ROOT
sys.path.insert(0,str(ROOT))
from new_skill_1118_remote_runtime import read, sha, write

from bowls import LOWER, UPPER, initial_bowls
from simulation import BowlRig,BowlTrial,quat
from eval_rollout import write_preview


def action_span(actions):
    valid = actions['action_valid']
    timestamps = actions['head_image_timestamp_ns']
    edges = np.nonzero(np.diff(np.r_[0,valid.astype(int),0]))[0]
    ranges = np.split(np.arange(len(valid)),np.flatnonzero(np.diff(timestamps)>.12e9)+1)
    intervals = []
    for start,stop in zip(edges[::2],edges[1::2]):
        for group in ranges:
            a,b=max(start,group[0]),min(stop,group[-1]+1)
            g=actions['grasp_state'][a:b]
            first_open=np.flatnonzero(g==0)
            if not len(first_open):
                continue
            a+=int(first_open[0])
            g=actions['grasp_state'][a:b]
            if len(g)>1:
                intervals.append((a,b,bool(g[-1]==0 and g.max()==1)))
    if not intervals:
        raise ValueError('No contiguous valid waypoints beginning with the open gripper')
    return max(intervals,key=lambda interval:(interval[2],interval[1]-interval[0]))


def replay_one(env, out, name, index, scene_sha):
    phases = out/'physical_replay'
    phases.mkdir(exist_ok=True)
    trace = phases/f'{name}.npz'
    receipt_path = phases/f'{name}.json'
    source_path = out/'actions'/name/'actions_marker_ours.npz'
    source_sha = sha(source_path)
    track_path = out/'object_tracks'/f'{name}.npz'
    track_sha = sha(track_path)
    if trace.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if (receipt.get('scene_xml_sha256')==scene_sha and receipt.get('source_actions_sha256')==source_sha
                and receipt.get('object_track_sha256')==track_sha):
            return receipt,None
    capture = read(track_path)
    actions = read(source_path)
    np.testing.assert_array_equal(capture['frame_index'],actions['frame_index'])
    np.testing.assert_array_equal(capture['head_image_timestamp_ns'],actions['head_image_timestamp_ns'])
    initial = initial_bowls(capture['T_marker_object'],capture['object_valid'])
    props = json.loads((out/'object_tracks'/f'{name}.json').read_text()).get('distractors',{})
    env.distractor_layout = props
    env.lower_xy = initial[LOWER,:2,3]
    initial[UPPER,2,3] = env.shapes[UPPER]['height_m']+.001
    start,stop,complete_cycle = action_span(actions)
    poses = actions['T_marker_grasp']
    grasp = actions['grasp_state']
    reference = actions['head_image_timestamp_ns']
    ticks = np.rint((reference-reference[start])/(1e9*env.dt)).astype(int)
    trial = BowlTrial(env,index,initial[UPPER,:2,3],poses[start],251125,
                       initial_lemon_pose=initial[UPPER])
    trial.distractor_layout = props
    translation_error,rotation_error = 0.,0.
    for row in range(start+1,stop):
        pose = poses[row]
        trial.advance(env,pose[:3,3],pose[:3,:3],grasp[row],steps=int(ticks[row]-ticks[row-1]),
                      limit_motion=False,measure_table_force=True)
        translation_error=max(translation_error,float(np.linalg.norm(trial.data.mocap_pos[0]-pose[:3,3])))
        dot=abs(trial.data.mocap_quat[0]@quat(pose[:3,:3]))
        rotation_error=max(rotation_error,float(2*np.rad2deg(np.arccos(np.clip(dot,0,1)))))
    for _ in range(8):
        pose=poses[stop-1]
        trial.advance(env,pose[:3,3],pose[:3,:3],grasp[stop-1],limit_motion=False)
    np.testing.assert_array_equal(np.array(trial.actions)[:stop-start-1,-1],grasp[start+1:stop])
    if translation_error>1.e-9 or rotation_error>.001:
        raise RuntimeError('Exact recorded waypoints changed during replay')
    summary = trial.report(env)
    summary.update(episode=name,included_frame_count=int(stop-start),source_frame_count=len(poses),
                   first_source_row=int(start),exclusive_stop_row=int(stop),complete_grasp_cycle=complete_cycle,
                   initial_lower_xy_m=initial[LOWER,:2,3],source_target_translation_error_m=translation_error,
                   source_target_rotation_error_deg=rotation_error,table_force_peak_n=trial.peak_table_force_n,
                   scene_xml_sha256=scene_sha,source_actions_sha256=source_sha,
                   object_track_sha256=track_sha,distractors=props)
    qpos = np.full((len(poses),env.model.nq),np.nan)
    qpos[start:stop] = np.array(trial.pose_trace[:stop-start])
    temporary = trace.with_suffix('.partial.npz')
    np.savez_compressed(temporary,qpos=qpos,executed_qpos=trial.pose_trace, commands=trial.actions,
        frame_index=actions['frame_index'],source_head_image_timestamp_ns=reference,
        source_T_marker_grasp=poses,source_grasp_state=grasp,initial_objects=initial)
    temporary.replace(trace)
    write(receipt_path,summary)
    return summary,trial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--episode',action='append')
    a=p.parse_args()
    index=json.loads((a.out/'training_dataset/split.json').read_text())
    all_names=index['train']+index['validation']
    names=a.episode or all_names
    bounds=np.array([[-.43,.18],[-.20,.40]])
    env=BowlRig(a.scene,a.calibration,bounds)
    scene_sha=sha(a.scene/'scene.xml')
    replay_rows,trials,errors=[],[],{}
    try:
        for name in names:
            try:
                row,trial = replay_one(env,a.out,name,all_names.index(name),scene_sha)
                if trial is not None:
                    trials.append(trial)
                replay_rows.append(row)
                print(json.dumps(dict(episode=name,success=row['success'],lifted=row['lifted'],
                                      max_lift_mm=row['max_lift_mm'])),flush=True)
            except ValueError as error:
                errors[name]=str(error)
                print(f'{name}: {error}',flush=True)
        directory=a.out/'physical_replay'
        if trials:
            def setup(scene, data, trial):
                scene.set_distractors(trial.distractor_layout,data=data)
            write_preview(env,trials,directory/('pilot.mp4' if a.episode else 'replay.mp4'),setup_trial=setup)
        complete_cycles=[row for row in replay_rows if row.get('complete_grasp_cycle')]
        write(directory/('pilot_summary.json' if a.episode else 'summary.json'),dict(cameras=['head'],
               successes=sum(r['success'] for r in replay_rows),lifted=sum(r['lifted'] for r in replay_rows),
               total=len(names),complete_grasp_cycles=len(complete_cycles),
               complete_cycle_successes=sum(r['success'] for r in complete_cycles),
               executed_source_frames=sum(r['included_frame_count'] for r in replay_rows),
               source_frames_in_replayed_recordings=sum(r['source_frame_count'] for r in replay_rows),
               per_episode=replay_rows,errors=errors))
    finally:
        env.close()
    if errors:
        raise RuntimeError('Physical replay was incomplete')


if __name__=='__main__':
    main()
