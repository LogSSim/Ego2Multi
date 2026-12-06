"""Audit the full four-task benchmark after relocating the held-out goals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np
from settings import ARMS,CONDITIONS,METHODS,OUT,PRIOR,base,read,sha,write
from audit_training_region import BOX,DEST,DIAG,KEY,OLD,SETTINGS,TASKS,originals,result_path,save_csv,verify_trace,weights

FINAL=BOX/'final'
LEMON=BOX/'lemon'
def output(key):
    t,s,a,m,c=key
    return FINAL/'cells'/t/s/a/m/(c+'.json')

@lru_cache
def lemon_bank():
    p=LEMON/'lemon100.json'
    return read(p),sha(p)

def check_sources(row,t):
    events=side=0
    for obs in row['observations']:
        if t=='stack':
            sources=[{'front':0,'side':1,'missing':-1}[obs['pose_sources'][k]] for k in ('green','red')]
            views=[obs['view_valid'][k] for k in ('front','side')]
        else:
            sources,views=obs['source_ids'],obs['view_valid']
        assert sources==[0 if a else 1 if b else -1 for a,b in zip(*views,strict=True)]
        side+=int(1 in sources);events+=1
    return events,side


def audit(key):
    f=output(key)
    if f.exists():return True
    t,s,a,m,c=key
    if t=='drawer':
        write(f,dict(originals()[key],new=0,retained=100));return True
    if t in ('stack','red'):
        src=result_path(key)
        if not src.is_file():return False
        r=read(src);r.pop('episodes')
        if m=='ours':
            d=(BOX if t=='stack' else BOX/'red')/'replacements'/s/a/m/c
            rows=read(d/'trials.json');counts=[check_sources(row,t) for row in rows]
            r['new_observation_updates']=sum(x for x,_ in counts);r['new_updates_using_side']=sum(y for _,y in counts)
        write(f,r);return True
    d=LEMON/'replacements'/s/a/m/c
    stamp=d/'diagnostic.json'
    if not stamp.exists():return False
    p=read(stamp);rows=read(d/'trials.json');sm=read(d/'summary.json')
    bank,banksha=lemon_bank();prior=originals()[key]
    assert p['checkpoint_sha256']==sm['checkpoint_sha256']==prior['checkpoint_sha256']==weights()[t,s]['humanego_weights' if m=='humanego' else 'marker_weights']
    assert len(rows)==p['count']==sm['trials']==100 and sm['successes']==p['successes']==sum(r['success'] for r in rows)
    assert sm['scene_sha256']==bank['scene_xml_sha256'] and sm['ring_center_m']==bank['ring_xy_m'] and p['placements_sha256']==sm['placements_sha256']==banksha
    expected_xy=bank['positions_m'];traces=hashlib.sha256();events=side=0
    for i,r in enumerate(rows):
        assert r['trial']==i and r['initial_xy_m']==expected_xy[i]
        traces.update(bytes.fromhex(verify_trace(d/f'trace_{i:02}.npz',r,10 if m=='humanego' else 15)))
        if r['success']:
            assert r['two_finger_contact'] and r['lifted'] and r['placed_stable']
            assert r['lift_with_two_fingers_s']>=.1-1e-8 and r['stable_release_s']>=.5-1e-8 and r['final_inner_clearance_mm']>=-1e-8
        if m=='ours':
            n,k=check_sources(r,t);events+=n;side+=k
    write(f,dict(zip(KEY,key))|dict(trials=100,successes=p['successes'],new=100,retained=0,placements_sha256=banksha,
        checkpoint_sha256=p['checkpoint_sha256'],traces_digest=traces.hexdigest(),trials_sha256=sha(d/'trials.json'),
        initial_configuration_sha256=sm['initial_configuration_sha256'],new_observation_updates=events,new_updates_using_side=side))
    return True


def aggregate(cells):
    lookup={tuple(r[k] for k in KEY):r for r in cells}
    out=[]
    for t,s,m,c in itertools.product(TASKS,SETTINGS,METHODS,CONDITIONS):
        four=[lookup.get((t,s,a,m,c)) for a in ARMS]
        if None in four:continue
        assert len({r['checkpoint_sha256'] for r in four})==len({r['placements_sha256'] for r in four})==1
        assert all(r['trials']==100 for r in four)
        count=sum(r['successes'] for r in four)
        out.append(dict(task=t,setting=s,method=m,condition=c,successes=count,trials=400,success_pct=count/4))
    return out


def lemon_diagnosis():
    from diagnose_episode_metrics import summary,paired
    from diagnose_close_profile import profile,summary as action_summary
    result={};all_rows={};profiles={}
    for s in SETTINGS:
        all_rows[s]=[];profiles[s]=[]
        for a in ARMS:
            d=LEMON/'replacements'/s/a/'ours/fixed'
            rr=read(d/'trials.json')
            result[s+'/'+a]=summary(rr,'lemon')
            all_rows[s].extend(rr);profiles[s]+=[profile(d/f'trace_{i:02}.npz',r) for i,r in enumerate(rr)]
        result[s+'/all']=summary(all_rows[s],'lemon')
        result[s+'/issued_commands']=action_summary(profiles[s])
    result['paired_initialization']=paired(all_rows['free'],all_rows['four'],'lemon')
    source=LEMON/'lemon_free_execution/ours/fixed/diagnostic.json'
    if source.exists():
        proof=read(source);assert proof['placements_sha256']==lemon_bank()[1] and proof['checkpoint_sha256']==weights()['lemon','free']['marker_weights']
        result['source_free_gripper']=proof
    write(FINAL/'lemon_diagnosis.json',result)


def main():
    keys=list(itertools.product(TASKS,SETTINGS,ARMS,METHODS,CONDITIONS));todo=set(keys);rows={}
    FINAL.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        while todo:
            active=sorted(todo);flags=list(pool.map(audit,active))
            for k,ok in zip(active,flags,strict=True):
                if ok:rows[k]=read(output(k));todo.remove(k)
            groups=aggregate(rows.values())
            write(FINAL/'progress.json',dict(complete_cells=len(rows),total_cells=len(keys),verified_new=sum(r['new'] for r in rows.values()),
                  complete_by_task={t:sum(k[0]==t for k in rows) for t in TASKS},
                  pooled_groups=len(groups),pooled=groups))
            if todo:time.sleep(5)
    assert len(rows)==384 and len(groups)==96
    assert sum(r['trials'] for r in rows.values())==38400 and sum(r['new'] for r in rows.values())==15552 and sum(r['retained'] for r in rows.values())==22848
    records=[rows[k] for k in keys]
    save_csv(FINAL/'per_body.csv',records,[*KEY,'successes','trials','new','retained'])
    save_csv(FINAL/'pooled.csv',groups,list(groups[0]))
    write(FINAL/'results.json',dict(complete=True,trials=38400,new=15552,retained=22848,pooled=groups,cells=records))
    lemon_diagnosis()
    print('Verified all 38400 paired-condition trials.',flush=True)
if __name__=='__main__':main()
