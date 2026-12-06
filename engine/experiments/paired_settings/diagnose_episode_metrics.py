"""Summarize paired trial outcomes and observed failure stages without selecting placements."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from settings import ARMS,CONDITIONS,OUT,read,write
D=OUT/'lemon_stack_diagnosis_20261203'
def median(x):
    vals=[float(v) for v in x if v is not None and np.isfinite(v)]
    return round(float(np.median(vals)),3) if vals else None
def stage(r):
    if r['success']:return 'success'
    if r['lifted']:return 'lifted_not_placed'
    if r['two_finger_contact']:return 'contact_not_lifted'
    if r['closed_at_least_once']:return 'closed_no_bilateral'
    return 'never_closed'
def summary(rows,task):
    d=dict(trials=len(rows),success=sum(r['success'] for r in rows),lift=sum(r['lifted'] for r in rows),
           contact=sum(r['two_finger_contact'] for r in rows),table=sum(r['gripper_table_contact'] for r in rows),
           closed=sum(r['closed_at_least_once'] for r in rows),calibrated=sum(r.get('calibrated',True) for r in rows),
           stages=dict(Counter(stage(r) for r in rows)))
    delta='tcp_minus_'+('lemon' if task=='lemon' else 'block')+'_at_first_close_mm'
    for key,sub in [('all',rows),('successful_grasp',[r for r in rows if r['success']]),('no_lift',[r for r in rows if not r['lifted']])]:
        off=np.array([r[delta] for r in sub if r.get(delta) is not None]).reshape(-1,3)
        d[key]=dict(closed_with_offset=len(off),xy_mm=median(np.linalg.norm(off[:,:2],axis=1)),z_mm=median(off[:,2]),
                    tracking_peak_mm=median([r['max_gripper_tracking_error_mm'] for r in sub]),
                    incontact_s=median([r['longest_bilateral_s'] for r in sub]),
                    maximum_lift_mm=median([r['max_lift_mm'] for r in sub]))
    error='lemon_error_mm' if task=='lemon' else 'cube_center_error_mm'
    first=[r['observations'][0] for r in rows if r.get('observations')]
    errors=[o[error] for o in first if o.get(error) is not None]
    d['initial_center_error_mm']=median(errors);d['initial_center_measured']=len(errors)
    if task=='stack':
        choices=[o for r in rows for o in r.get('observations',[]) if o.get('pose_sources')]
        d['side_events']={k:sum(o['pose_sources'][k]=='side' for o in choices) for k in ('red','green')}
        d['updates_with_sources']=len(choices)
        d['initial_red_sources']=dict(Counter(o['pose_sources']['red'] for o in first if o.get('pose_sources')))
        d['trials_using_side']=sum(any(any(v=='side' for v in o.get('pose_sources',{}).values()) for o in r.get('observations',[])) for r in rows)
    return d
def read_rows(task,setting,arm,method,cond):
    rows=read(OUT/'evaluation'/task/setting/arm/method/cond/'000-100/trials.json')
    assert len(rows)==100
    return rows
def paired(a,b,task):
    assert len(a)==len(b)
    for x,y in zip(a,b,strict=True):
        if task=='stack':assert x['episode']==y['episode'] and x['reset']['source_episode']==y['reset']['source_episode']
        else:assert x['trial']==y['trial'] and x['initial_xy_m']==y['initial_xy_m']
    won=[x for x,y in zip(a,b,strict=True) if x['success'] and not y['success']]
    won_other=[y for x,y in zip(a,b,strict=True) if y['success'] and not x['success']]
    lost=[x for x,y in zip(a,b,strict=True) if y['success'] and not x['success']]
    lost_other=[y for x,y in zip(a,b,strict=True) if x['success'] and not y['success']]
    d=dict(both=sum(x['success'] and y['success'] for x,y in zip(a,b,strict=True)),first_only=len(won),second_only=len(won_other),
           first_only_second_fails=dict(Counter(stage(x) for x in lost_other)),second_only_first_fails=dict(Counter(stage(x) for x in lost)))
    if task=='stack':
        observations=[(x['observations'][0],y['observations'][0]) for x,y in zip(a,b,strict=True) if x['observations'] and y['observations']]
        pairs=[(x['cube_center_error_mm'],y['cube_center_error_mm']) for x,y in observations if x.get('cube_center_error_mm') is not None and y.get('cube_center_error_mm') is not None]
        d['paired_valid_centers']=len(pairs);d['paired_initial_center_mm']=[median(x) for x in zip(*pairs)] if pairs else []
        for key,sub in [('single_only',lost_other),('dual_only',won_other)]:
            d[key+'_dual_ever_used_side']=sum(any(any(p=='side' for p in o.get('pose_sources',{}).values()) for o in r['observations']) for r in sub)
    elif all('lemon_error_mm' in r['observations'][0] for r in a+b if r['observations']):
        left=[r['observations'][0].get('lemon_error_mm') if r['observations'] else None for r in a]
        right=[r['observations'][0].get('lemon_error_mm') if r['observations'] else None for r in b]
        finite=[abs(x-y) for x,y in zip(left,right) if x is not None and y is not None]
        d['same_initial_validity']=sum((x is None)==(y is None) for x,y in zip(left,right))
        d['largest_initial_error_change_mm']=max(finite,default=None)
    if len(a)==400:
        per_layout=np.array([int(y['success'])-int(x['success']) for x,y in zip(a,b)]).reshape(4,100).mean(0)
        idx=np.random.default_rng(739134).integers(0,100,(20000,100))
        d['second_minus_first_pct_point_cluster_ci95']=np.round(np.quantile(per_layout[idx].mean(1)*100,[.025,.975]),2).tolist()
    return d
def go():
    d={}
    for t in ('lemon','stack'):
        for c in CONDITIONS:
            for m in ('ours','marker_single','humanego'):
                for s in (('free','four') if t=='lemon' else ('four',)):
                    rows=[]
                    for arm in ARMS:
                        rr=read_rows(t,s,arm,m,c);d['/'.join((t,s,arm,m,c))]=summary(rr,t);rows+=rr
                    d['/'.join((t,s,'all',m,c))]=summary(rows,t)
            for m in (('ours','marker_single','humanego') if t=='lemon' else ('marker_pair',)):
                left=[];right=[]
                for arm in ARMS:
                    a,b=(read_rows(t,'free',arm,m,c),read_rows(t,'four',arm,m,c)) if t=='lemon' else (read_rows(t,'four',arm,'marker_single',c),read_rows(t,'four',arm,'ours',c))
                    d['/'.join((t,'paired',arm,m,c))]=paired(a,b,t)
                    left+=a;right+=b
                d['/'.join((t,'paired','all',m,c))]=paired(left,right,t)
    write(D/'diagnostic_metrics.json',d)
if __name__=='__main__':go()

