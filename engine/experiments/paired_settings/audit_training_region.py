"""Reconcile each revised placement against its source trial and the frozen policy receipts."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from settings import ARMS, CONDITIONS, METHODS, OUT, PRIOR, base, read, sha, write

DIAG = OUT / 'lemon_stack_diagnosis_20261203'
BOX = DIAG / 'training_region'
DEST = BOX / 'audit'
OLD = OUT / 'audit'
TASKS = ('lemon', 'red', 'stack', 'drawer')
SETTINGS = ('free', 'four')
HYBRIDS = ('two_rgb_pose', 'one_rgbd_pose')
KEY = ('task', 'setting', 'robot', 'method', 'condition')


def product(task, setting, arms, methods, conditions):
    return list(itertools.product((task,), (setting,), arms, methods, conditions))


def folder(task):
    return BOX / 'red' if task == 'red' else BOX


def bank_path(task):
    return folder(task) / (task + '100.json')


@lru_cache
def geometry(task):
    f = bank_path(task)
    return read(f), sha(f)


@lru_cache
def red_resets():
    return read(BOX / 'red/models/resets.json')['robots']


@lru_cache
def originals():
    results = read(OLD / 'results.json')
    assert results['complete'] and results['verified_rollouts'] == 38400
    return {tuple(r[k] for k in KEY):r for r in results['cells']}


@lru_cache
def weights():
    return {(r['task'],r['setting']):r for r in read(OLD/'training.json')}


def source_path(t,s,a,m,c):
    if m in HYBRIDS:
        return DIAG/'stack_inputs'/m/a/c
    if (t,s) == ('stack','free'):
        return PRIOR/'stack_blocks/native_evaluation/evaluation'/a/('single_fix' if m=='marker_single' else m)/c
    return OUT/'evaluation'/t/s/a/m/c/'000-100'


def result_path(key):
    t,s,a,m,c = key
    return DEST/'cells'/t/s/a/m/(c+'.json')


def same_position(a,b):
    return np.allclose(a,b,rtol=0,atol=1e-7)


def verify_trace(f,row,fps):
    digest = sha(f)
    if 'trace_sha256' in row:
        assert digest == row['trace_sha256'], f
    with np.load(f,allow_pickle=False) as log:
        q,cmd = log['qpos'],log['commands']
        if cmd.ndim==1 and not len(cmd):cmd=cmd.reshape(0,8)
        assert len(q)==len(cmd)+1 and cmd.shape==(len(cmd),8) and (len(cmd)>0 or not row['success']), (f,q.shape,cmd.shape)
        assert np.isfinite(q).all() and np.isfinite(cmd).all() and float(log['fps'])==fps, f
    return digest


def compact(row):
    obs = row.get('observations',[])
    first = obs[0] if obs else {}
    return dict(success=bool(row['success']),lift=bool(row['lifted']),contact=bool(row['two_finger_contact']),
                closed=bool(row['closed_at_least_once']),center_mm=first.get('cube_center_error_mm'),
                side=any('side' in frame.get('pose_sources',{}).values() for frame in obs),
                source_updates=sum(bool(frame.get('pose_sources')) for frame in obs))


def inspect(key):
    t,s,a,m,c = key
    path = result_path(key)
    if path.is_file():
        return True
    target = folder(t)/'replacements'/s/a/m/c
    marker = target/'diagnostic.json'
    origin = source_path(*key)
    if not marker.is_file() or (m in HYBRIDS and not (origin/'diagnostic.json').is_file()):
        return False
    frozen, bank_hash = geometry(t)
    changed = set(frozen['changed_indices'])
    proof = read(marker)
    info = read(target/'summary.json')
    ckpt = weights()[t,s]['humanego_weights' if m=='humanego' else 'marker_weights']
    assert proof['placements_sha256']==bank_hash and proof['checkpoint_sha256']==ckpt, (key,proof)
    assert proof['count']==len(changed) and info['trials']==len(changed), key
    assert (proof['setting'],proof['robot'],proof['view'],proof['condition']) == (s,a,m,c), key
    assert info['checkpoint_sha256']==ckpt and info['placements_sha256']==bank_hash, key
    old = read(origin/'trials.json')
    new = read(target/'trials.json')
    if m in HYBRIDS:
        prior = read(origin/'diagnostic.json')
    else:
        prior = originals()[key]
    assert len(old)==100 and sum(r['success'] for r in old)==prior['successes'], key
    assert prior['placements_sha256']==frozen['parent_bank_sha256'] and prior['checkpoint_sha256']==ckpt, key
    assert len(new)==len(changed) and proof['successes']==info['successes']==sum(r['success'] for r in new), key
    by_id = {r['episode']:r for r in new}
    assert set(by_id)=={frozen['placements'][i]['id'] for i in changed}, key
    rows=[]
    traces=hashlib.sha256()
    for i,layout in enumerate(frozen['placements']):
        original=old[i]
        assert i==layout['index']==original['trial'] and original['episode']==layout.get('parent_id',layout['id']), (key,i)
        updated=i in changed
        row=by_id[layout['id']] if updated else original
        reset=row['reset']
        assert row['episode']==layout['id'] and i==row['trial'] and reset['source_episode']==layout['source_episode'], (key,i)
        second='green' if t=='stack' else 'bowl'
        for obj in ('red',second):
            xyz=layout['initial_by_robot'][a][obj+'_settled_xyz_m'] if t=='stack' else red_resets()[a][layout['id']][obj]
            assert same_position(reset[obj+'_initial_xyz_m'],xyz), (key,i,obj)
        if updated:
            for label in ('board_true','board_est','tag_ids'):
                assert reset[label]==original['reset'][label], (key,i,label)
            f=target/(row['episode']+'.npz')
            traces.update(bytes.fromhex(verify_trace(f,row,10 if m=='humanego' else 15)))
        if row['success']:
            assert row['two_finger_contact'] and row['lifted'] and row['placed_stable'] and row['stable_release_s']>=.5-1e-8, (key,i)
            assert row['resting_on_green' if t=='stack' else 'resting_in_bowl'], (key,i)
        rows.append(compact(row))
    assert len(rows)==100 and len(set(r['id'] for r in frozen['placements']))==100,key
    write(path, {**dict(zip(KEY,key)), 'trials':100, 'successes':sum(r['success'] for r in rows), 'new':len(changed),
                 'retained':100-len(changed), 'placements_sha256':bank_hash, 'parent_bank_sha256':frozen['parent_bank_sha256'],
                 'checkpoint_sha256':ckpt,'source_trials_sha256':sha(origin/'trials.json'),
                 'replacement_trials_sha256':sha(target/'trials.json'),'replacement_traces_digest':traces.hexdigest(),
                 'episodes':rows})
    return True


def save_csv(path, rows, fields):
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path.write_text(data.getvalue())


def summarize_stack():
    data={}
    for c in CONDITIONS:
        views=(*METHODS,*HYBRIDS) if c in ('fixed','moved') else METHODS
        for a in (*ARMS,'all'):
            source=ARMS if a=='all' else (a,)
            per={}
            for m in views:
                rows=[r for robot in source for r in read(result_path(('stack','four',robot,m,c)))['episodes']]
                per[m]=rows
            entry={}
            for m,rows in per.items():
                entry[m]={k:sum(r[k] for r in rows) for k in ('success','contact','lift','side','source_updates')}
            pair=list(zip(per['marker_single'],per['ours'],strict=True))
            centers=[(x['center_mm'],y['center_mm']) for x,y in pair if x['center_mm'] is not None and y['center_mm'] is not None]
            entry['paired']=dict(single_only=sum(x['success'] and not y['success'] for x,y in pair),
                                 dual_only=sum(y['success'] and not x['success'] for x,y in pair),
                                 both=sum(x['success'] and y['success'] for x,y in pair),
                                 valid_first_centers=len(centers),
                                 initial_center_error_mm=np.median(centers,axis=0).tolist() if centers else [])
            data[c+'/'+a]=entry
    write(DEST/'stack_diagnosis.json',data)


def combine(official):
    data=[]
    for key,prior in originals().items():
        if key[0] in ('lemon','drawer'):
            data.append(dict(prior,new=0,retained=100))
        else:
            r=read(result_path(key))
            data.append({k:v for k,v in r.items() if k!='episodes'})
    assert len(official)==192 and len(data)==384 and sum(r['new'] for r in data)==5952
    assert sum(r['retained'] for r in data)==32448 and all(r['trials']==100 for r in data)
    groups=[]
    for t,s,m,c in itertools.product(TASKS,SETTINGS,METHODS,CONDITIONS):
        rows=[r for r in data if (r['task'],r['setting'],r['method'],r['condition'])==(t,s,m,c)]
        assert len(rows)==4 and {r['robot'] for r in rows}==set(ARMS)
        assert len({r['checkpoint_sha256'] for r in rows})==1 and len({r['placements_sha256'] for r in rows})==1
        wins=sum(r['successes'] for r in rows)
        groups.append(dict(task=t,setting=s,method=m,condition=c,successes=wins,trials=400,success_pct=wins/4))
    assert len(groups)==96
    save_csv(DEST/'per_body.csv',data,[*KEY,'successes','trials','new','retained'])
    save_csv(DEST/'pooled.csv',groups,list(groups[0]))
    write(DEST/'results.json',dict(verified_rollouts=38400,new=5952,retained=32448,cells=data,pooled=groups,complete=True))


def ring_centers():
    raw=Path('/opt/ego2multi/workspace/others/humanego/1112_50_head_ICT_49train1val_20261119/dataset/sessions')
    sources=[r['source_episode'] for r in read(base('lemon','free')/'replays.json') if r['role']=='train' and r['kind']=='recorded_verified']
    vals=[]
    for ep in sources:
        with np.load(raw/ep/'object_poses.npz',allow_pickle=False) as v:
            ix=np.flatnonzero(v['object_valid2'][:,1])[:8]
            if len(ix):
                vals.append(np.median(v['T_marker_object'][ix,1,:2,3],axis=0))
    assert len(sources)==len(set(sources))==49 and vals
    lo,hi=np.min(vals,axis=0),np.max(vals,axis=0)
    xy=np.array(read(BOX/'training_geometry.json')['ring_center_m'])
    write(DEST/'ring_geometry.json',dict(available=len(vals),source_count=len(sources),bounds_m=[lo.tolist(),hi.tolist()],median_m=np.median(vals,axis=0).tolist(),simulation_center_m=xy.tolist(),within=bool(((xy>=lo)&(xy<=hi)).all())))


def main(args):
    official=[k for t,s in itertools.product(('red','stack'),SETTINGS) for k in product(t,s,ARMS,METHODS,CONDITIONS)]
    supplement=product('stack','four',ARMS,HYBRIDS,('fixed','moved'))
    pending=set(official+supplement)
    DEST.mkdir(parents=True,exist_ok=True)
    ring_centers()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending:
            tasks=sorted(pending)
            flags=list(pool.map(inspect,tasks))
            pending-={k for k,ok in zip(tasks,flags,strict=True) if ok}
            write(DEST/'progress.json',dict(official=192-len(pending.intersection(official)),official_total=192,
                  ablation=16-len(pending.intersection(supplement)),ablation_total=16))
            if not pending.intersection(official) and not (DEST/'results.json').is_file():
                combine(official)
            if pending:
                if args.once:return
                time.sleep(5)
    if not (DEST/'results.json').is_file():combine(official)
    summarize_stack()
    print('All revised and carried-forward trials verified.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--once',action='store_true')
    main(parser.parse_args())
