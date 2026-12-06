"""Choose a native reference approach on training layouts before checking frozen resets."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
from red_replay import *
from native_red import HOME
from replay_block import BlockTrial,FPS
from settings import OUT as RUN,write

CANDIDATES=[(a,z,t) for a in (0,90,-90,180,45,-45) for z,t in ((0,0),(.004,0),(0,18))]
DEST=RUN/'replay/red_calibrated'
def trajectory(env,index,params):
    angle,height,tilt=params
    tr=BlockTrial(env,index,HOME)
    yaw=env.meta['red_yaw_rad']+np.deg2rad(angle)
    rot=Rotation.from_euler('z',yaw).as_matrix()@HOME[:3,:3]@Rotation.from_euler('x',tilt,degrees=True).as_matrix()
    p=tr.settled+[0,0,height]-rot@env.offset
    def visit(target,closed,seconds):
        start=tr.data.mocap_pos[0].copy();r=Rotation.from_quat(tr.data.mocap_quat[0][[1,2,3,0]])
        delta=(r.inv()*Rotation.from_matrix(rot)).as_rotvec();n=round(seconds*FPS)
        for fraction in np.arange(1,n+1)/n:
            f=fraction**2*(3-2*fraction)
            tr.advance(env,start+(target-start)*f,(r*Rotation.from_rotvec(delta*f)).as_matrix(),closed)
    hover=p+[0,0,.12]
    visit(hover,False,1.6);visit(p,False,1.6);visit(p,True,1.1)
    visit(p+[0,0,.035],True,.65);visit(hover,True,1.2)
    offset=env.hand_pose(tr.data)[:3,3]-tr.fruit.qpos[:3]
    target=np.r_[env.ring,env.height+.035]+offset
    visit(target+[0,0,.045],True,2.5);visit(target,True,.9)
    visit(target,False,.9);visit(target+[0,0,.075],False,1.2);visit(target+[0,0,.075],False,.8)
    return tr
def calibration_trials(params):
    arm='aloha2'
    folder=locate(RED_OLD,RED_NEW,read(CAL/'geometry.json')['scene_episode'])
    data=RED_DATA/'replays_scale_matched'
    rows=[r for r in read(data/'receipts.json').values() if r['role']=='train' and r['kind']=='physical_replay_retarget' and r['initial_red_xyz_m'][2]<.04]
    # Cover the training support along its principal reach axis without consulting test outcomes.
    rows.sort(key=lambda r:r['initial_red_xyz_m'][1])
    chosen=[rows[i] for i in np.linspace(0,len(rows)-1,14).astype(int)]
    env=NativeRedRig(folder,arm,MENAGERIE,read(CAL/'geometry.json')['offset_m'],reset_q=np.array(read(CAL/(arm+'.json'))['reset_joints']))
    scores=[]
    try:
        for r in chosen:
            env.set_scene(r['initial_red_xyz_m'][:2],r['initial_bowl_xyz_m'][:2])
            try:
                tr=trajectory(env,len(scores),params)
            except ValueError as exc:
                if 'Unstable spawn' not in str(exc):raise
                scores.append(False);continue
            scores.append(bool(tr.report(env)['success'] and not tr.data.warning.number.any()))
            env.controller.commanded_joints.pop(id(tr.data),None)
    finally:env.close()
    print('training approach',params,sum(scores),len(scores),flush=True)
    return dict(params=params,scores=scores,layouts=[r['name'] for r in chosen])
def verify(case):
    arm='aloha2';selection=read(DEST/'training_selection.json')
    cache=read(NATIVE/'resets.json')['robots'][arm][case['id']]
    env=NativeRedRig(locate(RED_OLD,RED_NEW,case['source_episode']),arm,MENAGERIE,read(CAL/'geometry.json')['offset_m'],
                     model_path=Path(cache['model']),reset_q=np.array(read(CAL/(arm+'.json'))['reset_joints']))
    try:
        env.set_scene(case['red_spawn_xy_m'],case['bowl_spawn_xy_m'])
        tr=trajectory(env,case['index'],selection['params']);score=tr.report(env)
        np.testing.assert_allclose(tr.settled,cache['red'],atol=1e-9,rtol=0)
        file=DEST/arm/(case['id']+'.npz');file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(file,qpos=tr.pose_trace,commands=tr.actions)
        return dict(id=case['id'],robot=arm,success=bool(score['success'] and not tr.data.warning.number.any()),
                    lift_mm=score['max_lift_mm'],stable_seconds=score['stable_release_s'],trace_sha256=digest(file))
    finally:env.close()
if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    if not (DEST/'training_selection.json').exists():
        with ProcessPoolExecutor(18) as pool: rows=list(pool.map(calibration_trials,CANDIDATES))
        chosen=max(rows,key=lambda r:sum(r['scores']))
        write(DEST/'training_selection.json',dict(params=chosen['params'],all_candidates=rows,selection='maximum training successes, then preset order'))
    ref=read(OUT/'summary.json')
    with ProcessPoolExecutor(24) as pool: rows=list(pool.map(verify,read(RED_BANK)['placements']))
    records=[r for r in ref['records'] if r['robot']!='aloha2']+rows
    totals={k:sum(r['success'] for r in records if r['robot']==k) for k in ref['successes_of_100']}
    write(DEST/'summary.json',dict(placements_sha256=ref['placements_sha256'],records=records,successes_of_100=totals,passed=min(totals.values())>=85))
    print(totals,flush=True)
