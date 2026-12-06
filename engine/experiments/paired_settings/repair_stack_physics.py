"""Repair failed training replays with a reachable initial posture and identical XY goals."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from stack_data import *
def repair(job):
    robot,ep,old=job
    rig=make_rig(ep,robot)
    initial=initial_pose(RUN/'replay'/ep);actions=source_actions(RUN/'actions'/ep/'actions_marker_ours.npz')
    course=source_course(actions)
    seeds=[r for r in read(ROOT/'pre_repair.json') if r['robot']==robot and r['role']=='train' and r['success']]
    seeds=sorted(seeds,key=lambda r:r['id'])[::max(1,len(seeds)//4)][:4]
    postures=[]; starts=[]
    for seed in seeds:
        with np.load(ROOT/'physics'/(seed['id']+'.npz')) as trace:
            state=trace['qpos'][0]
        rig.set_qpos(state); postures.append(state[rig.controller.qpos].copy()); starts.append(rig.hand_pose(rig.data).copy())
    records=[]
    try:
        for row in old:
            name=row['id'];stamp=ROOT/'physics'/(name+'.json');row=read(stamp)
            if row['success'] and row.get('training_repair',{}).get('seed_source'):records.append(row);continue
            row=dict(next(x for x in old if x['id']==name))
            case={k:row[k] for k in ('index','red_spawn_xy_m','green_spawn_xy_m')}
            found=False
            for i in range(14):
                rig.controller.reset_q=postures[i%len(postures)].copy()
                start=initial.copy()
                if i>=len(postures):start=starts[i%len(starts)].copy()
                yaw=(0,0,0,.12,-.12,.25,-.25)[i%7]
                try:
                    tr=retarget(rig,case,start,OFFSET,course,yaw_delta=yaw,dwell=12,short_course=True)
                    score=row_from_trial(rig,tr)
                except (ValueError,RuntimeError):continue
                if score['success']:
                    write_trace=ROOT/'physics'/(name+'.npz')
                    np.savez_compressed(write_trace,qpos=tr.pose_trace,commands=tr.actions)
                    row.update(success=True,trace_sha256=sha(write_trace),lift_mm=score['max_lift_mm'],stable_release_s=score['stable_release_s'],
                               training_repair=dict(attempt=i,initial=start.tolist(),yaw_delta=yaw,seed_source=seeds[i%len(seeds)]['id']))
                    write(stamp,row);found=True;break
            print(robot,name,'recovered',found,flush=True);records.append(row)
    finally:rig.close()
    return records
if __name__=='__main__':
    old=read(ROOT/'pre_repair.json') if (ROOT/'pre_repair.json').exists() else read(ROOT/'replays.json');write(ROOT/'pre_repair.json',old);groups=defaultdict(list)
    for r in old:
        if not r['success']:groups[r['robot'],r['source_episode']].append(r)
    repaired={}
    with ProcessPoolExecutor(16) as pool:
        for rows in pool.map(repair,[(*k,v) for k,v in groups.items()]):
            repaired.update((r['id'],r) for r in rows)
    write(ROOT/'pre_repair.json',old)
    rows=[repaired.get(r['id'],r) for r in old]
    write(ROOT/'replays.json',rows);print('valid',sum(r['success'] for r in rows),len(rows))
