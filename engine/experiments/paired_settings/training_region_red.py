"""Freeze red-block/bowl starts with out-of-range bowl coordinates relocated within the measured training envelope."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import numpy as np
from settings import ARMS,OUT,read,write,sha
from setting49 import RED_DATA,RED_OLD,RED_NEW,RED_BANK,RED_OUT,MENAGERIE
from native_red import NativeRedRig,red_plan,HOME
from probe_native_red import locate
from red_calibration import trajectory
from red100_placements import initial_hand,set_spawn
from replay_block import BlockScene,BlockTrial

BOX=OUT/'lemon_stack_diagnosis_20261203/training_region/red'
CAL=RED_OUT/'native_four_20261201/control'
MODELS=RED_DATA/'native_four_20261201/models'
BANK=BOX/'red100.json'
def plan():
    original=read(RED_BANK);b=deepcopy(original)
    recorded=[v for v in read(RED_DATA/'replays_scale_matched/receipts.json').values() if v['role']=='train' and v['kind']=='recorded']
    assert len(recorded)==40 and not set(r['episode'] for r in recorded)&set(b['source_captures'])
    meta={v['episode']:read(locate(RED_OLD,RED_NEW,v['episode'])/'reconstruction.json') for v in recorded}
    held={ep:read(locate(RED_OLD,RED_NEW,ep)/'reconstruction.json') for ep in b['source_captures']}
    geo={};bounds={}
    for k in ('red','bowl'):
        a=np.array([m[k+'_xyz_m'][:2] for m in meta.values()]);z=np.array([r[k+'_spawn_xy_m'] for r in original['placements']]);lo=a.min(0);hi=a.max(0);bounds[k]=lo,hi
        outside=(z<lo-1e-9)|(z>hi+1e-9)
        geo[k]=dict(training_count=len(a),test_count=len(z),training_bounds_m=[lo.tolist(),hi.tolist()],test_bounds_m=[z.min(0).tolist(),z.max(0).tolist()],
                    inside=int((~outside.any(1)).sum()),outside_by_axis=outside.sum(0).tolist(),max_dist_outside_mm=float(np.maximum(np.maximum(z-hi,lo-z),0).max()*1000))
    seed=b['seed']+1;rng=np.random.default_rng(seed);changed=[];lo,hi=bounds['bowl'];half=b['bowl_shift_halfwidth_mm']*.001
    for i,r in enumerate(b['placements']):
        xy=np.asarray(r['bowl_spawn_xy_m']);bad=np.flatnonzero((xy<lo-1e-9)|(xy>hi+1e-9))
        if not len(bad):continue
        new=xy.copy();center=held[r['source_episode']]['bowl_xyz_m']
        for axis in bad:
            low=max(lo[axis],center[axis]-half);high=min(hi[axis],center[axis]+half)
            assert low<high
            new[axis]=rng.uniform(low,high)
        r.update(parent_id=r['id'],id=f'redbox_{i:03}',parent_bowl_xy_m=xy.tolist(),bowl_spawn_xy_m=new.tolist())
        changed.append(i)
    assert geo['red']['inside']==100 and len(changed)==29
    for ep in b['source_captures']:
        cases=[b['placements'][i] for i in changed if b['placements'][i]['source_episode']==ep]
        if not cases:continue
        folder=locate(RED_OLD,RED_NEW,ep);env=BlockScene(folder)
        try:
            initial=initial_hand(env,folder)
            for r in cases:
                set_spawn(env,r['red_spawn_xy_m'],r['bowl_spawn_xy_m']);t=BlockTrial(env,r['index'],initial)
                r['red_settled_xyz_m']=t.settled.tolist();r['bowl_settled_xyz_m']=t.data.body('bowl_body').xpos.tolist()
                assert not t.data.warning.number.any()
        finally:env.close()
    b.update(parent_bank_sha256=sha(RED_BANK),changed_indices=changed,retained_originals=100-len(changed),supplemental_region_seed=seed,
             region_rule='original red XY, capture, seeds and in-range bowl coordinates retained. For out-of-range bowl axes sample the original held-out-source +/-18mm interval truncated to bounds of the 40 measured training source centers.')
    write(BOX/'training_geometry.json',geo);write(BOX/'red_plan.json',b)
    return b

def verify_worker(job):
    a,ep,rows,old=job;data={};ref={};folder=locate(RED_OLD,RED_NEW,ep)
    source=old[rows[0]['parent_id']]
    rig=NativeRedRig(folder,a,MENAGERIE,read(CAL/'geometry.json')['offset_m'],model_path=Path(source['model']),reset_q=np.array(read(CAL/(a+'.json'))['reset_joints']))
    params=read(OUT/'replay/red_calibrated/training_selection.json')['params'] if a=='aloha2' else None
    try:
        for r in rows:
            rig.set_scene(r['red_spawn_xy_m'],r['bowl_spawn_xy_m'])
            t=BlockTrial(rig,r['index'],HOME)
            start=dict(red=t.settled.tolist(),bowl=t.data.body('bowl_body').xpos.tolist())
            rig.controller.commanded_joints.pop(id(t.data),None)
            t=trajectory(rig,r['index'],params) if params is not None else red_plan(rig,r['index'])
            m=t.report(rig);assert not t.data.warning.number.any()
            data[r['id']]=dict(old[r['parent_id']],**start)
            ref[r['id']]=dict(success=bool(m['success']),lift_mm=m['max_lift_mm'],stable_release_s=m['stable_release_s'])
            rig.controller.commanded_joints.pop(id(t.data),None)
    finally:rig.close()
    return a,data,ref

def main():
    b=plan();old=read(MODELS/'resets.json');prior=read(OUT/'replay/red_calibrated/summary.json')
    assert prior['placements_sha256']==sha(RED_BANK)==old['placements_sha256'];scores={(v['robot'],v['id']):v['success'] for v in prior['records']}
    cache={a:{} for a in ARMS};ref={a:{} for a in ARMS};jobs=[]
    for a in ARMS:
        for i,r in enumerate(b['placements']):
            if i not in b['changed_indices']:
                cache[a][r['id']]=old['robots'][a][r['id']];ref[a][r['id']]=dict(success=scores[a,r['id']],retained=True)
        for ep in b['source_captures']:
            rows=[b['placements'][i] for i in b['changed_indices'] if b['placements'][i]['source_episode']==ep]
            if rows:jobs.append((a,ep,rows,old['robots'][a]))
    with ProcessPoolExecutor(max_workers=12) as pool:
        for a,values,replays in pool.map(verify_worker,jobs):cache[a].update(values);ref[a].update(replays)
    assert all(len(v)==100 for v in cache.values())
    rates={a:sum(x['success'] for x in g.values()) for a,g in ref.items()};write(BOX/'reference.json',dict(per_100=rates,records=ref,passed=min(rates.values())>=85))
    assert min(rates.values())>=85,rates
    write(BANK,b);write(BOX/'models/resets.json',dict(old,robots=cache,placements_sha256=sha(BANK)))
    write(BOX/'ready.json',dict(placements_sha256=sha(BANK),models_sha256=sha(BOX/'models/resets.json')))
    print(rates,flush=True)
if __name__=='__main__':main()

