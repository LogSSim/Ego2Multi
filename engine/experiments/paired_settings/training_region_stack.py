"""Prepare a geometric sensitivity test inside the range of measured training placements."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
import mujoco
import numpy as np
from native_stack import NativeStackRig,known_pose_trial
from settings import ARMS,BANK_LEMON,DATA,OUT,PRIOR,SCENE,base,read,sha,write
ORIGINAL=PRIOR/'stack_blocks/native_evaluation/placements.json'
SOURCE=PRIOR/'stack_blocks/run'
DIAG=OUT/'lemon_stack_diagnosis_20261203'
BOX=DIAG/'training_region'
BANK=BOX/'stack100.json'


def bounds(points):
    p=np.asarray(points);return np.array((p.min(0),p.max(0)))
def inside(points,b):
    p=np.asarray(points);return np.all((p>=b[0]-1e-9)&(p<=b[1]+1e-9),axis=-1)
def report_bounds(train,test):
    train=np.asarray(train);test=np.asarray(test);b=bounds(train)
    return dict(training_count=len(train),test_count=len(test),training_bounds_m=b.tolist(),test_bounds_m=bounds(test).tolist(),
                training_median_m=np.median(train,axis=0).tolist(),test_median_m=np.median(test,axis=0).tolist(),
                inside=int(inside(test,b).sum()),max_dist_outside_mm=float(np.maximum(np.maximum(b[0]-test,test-b[1]),0).max()*1000))
def plan():
    original=read(ORIGINAL)
    measured=[r for r in read(SOURCE/'ours_input/receipts.json').values() if r['role']=='train' and r['measured']]
    raw_lemon=[r['initial_xy_m'] for r in read(base('lemon','free')/'replays.json') if r['role']=='train' and r['kind']=='recorded_verified']
    assert len(raw_lemon)==49 and len(measured)==44
    raw={k:np.array([r['initial_'+k+'_xyz_m'][:2] for r in measured]) for k in ('red','green')}
    geometry={'lemon':report_bounds(raw_lemon,read(BANK_LEMON)['positions_m']),
              'ring_center_m':read(SCENE/'reconstruction.json')['ring']['center_marker_xy_m']}
    for k in raw:geometry[k]=report_bounds(raw[k],[r[k+'_spawn_xy_m'] for r in original['placements']])
    write(BOX/'training_geometry.json',geometry)
    eligible=[all(inside(r[k+'_spawn_xy_m'],bounds(raw[k])) for k in ('red','green')) for r in original['placements']]
    assert sum(eligible)==67
    points=lambda r:np.r_[r['red_spawn_xy_m'],r['green_spawn_xy_m']]
    all_training=np.array([np.r_[r['initial_red_xyz_m'][:2],r['initial_green_xyz_m'][:2]] for r in read(SOURCE/'ours_input/receipts.json').values()])
    used=[points(r) for r in original['placements']]
    seed=original['seed']+1;rng=np.random.default_rng(seed);dist=original['minimum_pair_distance_m']
    b=deepcopy(original);changed=[]
    for i,(r,ok) in enumerate(zip(b['placements'],eligible,strict=True)):
        if ok:continue
        assert inside(r['red_spawn_xy_m'],bounds(raw['red']))
        prev=np.array(r['green_spawn_xy_m']);edge=bounds(raw['green'])
        assert edge[0,0]<=prev[0]<=edge[1,0] and prev[1]>edge[1,1]
        measured_source=read(SOURCE/'replay'/r['source_episode']/'reconstruction.json')['green_xyz_m'][1]
        lo=max(edge[0,1],measured_source-.018);hi=min(edge[1,1],measured_source+.018)
        assert lo<hi
        for j in range(10000):
            green=np.array([prev[0],rng.uniform(lo,hi)])
            x=np.r_[r['red_spawn_xy_m'],green];d0=float(np.linalg.norm(all_training-x,axis=1).min())
            if d0>=dist and np.min(np.linalg.norm(np.asarray(used)-x,axis=1))>=dist:break
        else:raise ValueError(r['id'])
        used.append(x);r.update(parent_id=r['id'],id=f'stackbox_{i:03}',green_spawn_xy_m=green.tolist(),
                                parent_green_xy_m=prev.tolist(),nearest_training_pair_mm=d0*1000)
        del r['initial_by_robot'];changed.append(i)
    for group in b['native_models'].values():
        for setup in group.values():setup['native_model']=str((ORIGINAL.parent/setup['native_model']).resolve())
    b.update(parent_bank_sha256=sha(ORIGINAL),changed_indices=changed,retained_originals=100-len(changed),
             supplemental_region_seed=seed,region_rule='training-only axis-aligned min/max of measured block centers. Retain original held-out source, red XY, green X, marker seed and policy seed. For out-of-range green Y use the original held-out-source +/-18mm perturbation truncated to the measured training envelope. Keep original 4mm pair separation.')
    for k in raw:assert all(inside(r[k+'_spawn_xy_m'],bounds(raw[k])) for r in b['placements'])
    write(BOX/'stack_plan.json',b)
    return b


def reference(job):
    robot,episode,setup,rows=job
    path=Path(setup['native_model']);assert sha(path)==setup['native_model_sha256']
    rig=NativeStackRig(SOURCE/'replay'/episode,robot,mujoco.MjModel.from_binary_path(str(path)))
    rig.controller.reset_q=np.array(setup['reset_q']);rig.controller.reference_ik_score=setup['reference_ik_score']
    initial,offset=np.asarray(setup['initial']),np.asarray(setup['source_offset_tcp_m'])
    result=[]
    try:
        for r in rows:
            t=known_pose_trial(rig,r,initial,offset);v=t.report(rig)
            assert not t.data.warning.number.any()
            g=int(rig.model.joint('green_free').qposadr[0]);q=t.pose_trace[0]
            measured=dict(red_settled_xyz_m=t.settled.tolist(),green_settled_xyz_m=q[g:g+3].tolist())
            result.append((robot,r['index'],measured,dict(success=bool(v['success']),lift=float(v['max_lift_mm']),stable_s=float(v['stable_release_s']))))
            rig.controller.commanded_joints.pop(id(t.data),None)
    finally:rig.close()
    return result


def main():
    b=plan();idx=b['changed_indices'];jobs=[]
    for arm in ARMS:
        for ep,setup in b['native_models'][arm].items():
            cases=[b['placements'][i] for i in idx if b['placements'][i]['source_episode']==ep]
            if cases:jobs.append((arm,ep,setup,cases))
    prior=read(PRIOR/'stack_blocks/native_reference/summary.json')
    assert prior['placements_sha256']==sha(ORIGINAL)
    old={(r['robot'],r['episode']):r['success'] for r in prior['results']}
    scores={arm:{} for arm in ARMS}
    for arm in ARMS:
        for i,r in enumerate(b['placements']):
            if i not in idx:scores[arm][r['id']]=dict(success=old[arm,r['id']],retained=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for records in pool.map(reference,jobs):
            for arm,i,measured,score in records:
                r=b['placements'][i];r.setdefault('initial_by_robot',{})[arm]=measured;scores[arm][r['id']]=score
    for r in b['placements']:assert set(r['initial_by_robot'])==set(ARMS)
    counts={arm:sum(r['success'] for r in group.values()) for arm,group in scores.items()}
    write(BOX/'reference.json',dict(per_100=counts,records=scores,passed=min(counts.values())>=85))
    assert min(counts.values())>=85,counts
    write(BANK,b)
    print('frozen bank',len(idx),'replacements',counts,flush=True)


if __name__=='__main__':main()

