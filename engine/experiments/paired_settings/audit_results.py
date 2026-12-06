"""Audit frozen placements, sensor choices, physical traces, and cell denominators on H20."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from settings import *
RED_DATA=Path('/opt/ego2multi/workspace/data/humanego/red_block_bowl_flowmatching_20261130')
BANKS=dict(lemon=BANK_LEMON,red=RED_DATA/'sr100_20261201/placements.json',
           stack=PRIOR/'stack_blocks/native_evaluation/placements.json',
           drawer=Path('/opt/ego2multi/workspace/data/humanego/stack_drawer_new_demos_20261202/front_priority_conditions/drawer/placements.json'))
B={k:read(v) for k,v in BANKS.items()}
B_HASH={k:sha(v) for k,v in BANKS.items()}
RED_RESET=read(RED_DATA/'native_four_20261201/models/resets.json')['robots']
AUD=OUT/'audit';AUD.mkdir(exist_ok=True)
AUDIT_VERSION=2
def ensure(test,why):
    if not test:raise ValueError(why)
def compare_sources(src,views):
    views=np.asarray(views,bool)
    expected=np.where(views[0],0,np.where(views[1],1,-1))
    np.testing.assert_array_equal(src,expected)
    return sum(v==1 for v in src)
def trace_digest(file):
    with np.load(file,allow_pickle=False) as tr:
        qpos,commands=tr['qpos'],tr['commands']
        if commands.ndim==1 and len(commands)==0:commands=commands.reshape(0,8)
        ensure(qpos.ndim==2 and commands.ndim==2 and commands.shape[-1]==8 and len(qpos)==len(commands)+1,'Trace shape '+str(file))
        ensure(np.isfinite(qpos).all() and np.isfinite(commands).all(),'Nonfinite trace '+str(file))
    return sha(file)
def audit_cell(receipt_file):
    r=read(receipt_file);task=r['task'];setting=r['setting'];arm=r['robot'];condition=r['condition'];method=r['method']
    stamp=AUD/task/setting/arm/method/(condition+'.json')
    if stamp.is_file():
        prior=read(stamp)
        if prior.get('audit_version')==AUDIT_VERSION and prior['receipt_sha256']==sha(receipt_file):return prior
    d=receipt_file.parent;s=read(d/'summary.json');rows=read(d/'trials.json')
    ensure(r['first']==0 and r['stop']==100 and r['trials']==100 and len(rows)==100,'Incomplete cell '+str(d))
    ensure(r['summary_sha256']==sha(d/'summary.json') and s.get('placements_sha256',s.get('placement_sha256'))==B_HASH[task],'Protocol or summary hash '+str(d))
    ensure(r['successes']==sum(x['success'] for x in rows),'Success total '+str(d))
    proofs=[];frames=switches=switch_objects=reset_fails=0
    for i,row in enumerate(rows):
        expected=B[task]
        if row['success']:
            if task=='drawer':
                ensure(row['first_finger_contact_s'] is not None and row['fingertip_contact_s']>0,
                       'Drawer success without fingertip contact')
                ensure(row['final_mm']<=5+1e-8 and row['final_unloaded_closed_seconds']>=.5-1e-8,
                       'Drawer success without a stable unloaded closure')
            else:
                ensure(row['two_finger_contact'] and row['lifted'] and row['placed_stable']
                       and row['lift_with_two_fingers_s']>=.1-1e-8 and row['stable_release_s']>=.5-1e-8,
                       'Grasp success without required sustained lift/release')
                supported={'red':'resting_in_bowl','stack':'resting_on_green'}.get(task)
                if supported:ensure(row[supported],'Missing final support contact')
                if task=='lemon':ensure(row['final_inner_clearance_mm']>=-1e-8,'Fruit outside ring')
        if task=='lemon':
            identity=f'{i:03}';assert row['trial']==i
            np.testing.assert_array_equal(row['initial_xy_m'],expected['positions_m'][i])
            file=d/f'trace_{i:02}.npz'
        elif task=='drawer':
            case=expected['test'][i];identity=case['name']
            for key in ('source','name','cabinet','opening_m','initial_tcp'):ensure(row[key]==case[key],'Different drawer start')
            if row.get('reset_failure'):
                ensure(not row['success'],'Unreachable start counted as success')
                reset_fails+=1;proofs.append(identity+'/reset_failure');continue
            file=d/identity/'trace.npz'
            for selected,seen in zip(row.get('pose_sources',[]),row.get('rgbd_view_visibility',[]),strict=True):
                src=[{'front':0,'side':1,'missing':-1}[selected[k]] for k in ('cabinet','knob')]
                n=compare_sources(src,seen);frames+=1;switches+=int(n>0);switch_objects+=n
        else:
            case=expected['placements'][i];identity=case['id'];ensure(row['episode']==identity,'Different block placement')
            reset=row['reset'];ensure(reset['source_episode']==case['source_episode'],'Different captured scene')
            if task=='red':
                for k in ('red','bowl'):
                    np.testing.assert_array_equal(reset['planned_'+k+'_xy_m'],case[k+'_spawn_xy_m'])
                    np.testing.assert_allclose(reset[k+'_initial_xyz_m'],RED_RESET[arm][identity][k],atol=1e-9,rtol=0)
            else:
                for k in ('green','red'):
                    np.testing.assert_allclose(reset[k+'_initial_xyz_m'],case['initial_by_robot'][arm][k+'_settled_xyz_m'],atol=1e-9,rtol=0)
            file=d/(identity+'.npz')
        if method=='ours' and task!='drawer':
            for obs in row['observations']:
                if task=='stack':
                    src=[{'front':0,'side':1,'missing':-1}[obs['pose_sources'][k]] for k in ('green','red')]
                    seen=[obs['view_valid'][k] for k in ('front','side')]
                else:src=obs['source_ids'];seen=obs['view_valid']
                n=compare_sources(src,seen);frames+=1;switches+=int(n>0);switch_objects+=n
        h=trace_digest(file)
        if 'trace_sha256' in row:ensure(h==row['trace_sha256'],'Trace digest '+str(file))
        proofs.append(identity+'/'+h)
    if method=='ours':ensure(frames>0,'Missing front-priority observation history')
    result=dict(task=task,setting=setting,robot=arm,method=method,condition=condition,successes=r['successes'],trials=100,audit_version=AUDIT_VERSION,
                checkpoint_sha256=r['checkpoint_sha256'],placements_sha256=B_HASH[task],receipt_sha256=sha(receipt_file),
                trace_set_sha256=hashlib.sha256('\n'.join(proofs).encode()).hexdigest(),trace_count=len(rows)-reset_fails,
                reset_failures=reset_fails,observations=frames,updates_using_side=int(switches),objects_using_side=int(switch_objects))
    if task=='drawer' and method=='humanego':
        ensure(s['humanego_init_frames']==10,'Drawer initialization differs from the camera-frame protocol')
        result['humanego_init_frames']=10
    write(stamp,result);return result
def export():
    prior=read(PRIOR/'results.json')
    old_audit=PRIOR/'stack_blocks/native_evaluation/audit.json'
    archived=read(old_audit)
    ensure(archived['status']=='verified' and archived['groups']==48 and archived['rollouts']==4800,'Incomplete prior Stack Blocks audit')
    ensure(archived['placements_sha256']==B_HASH['stack'],'Prior Stack Blocks placement hash')
    ensure(archived['checkpoints']['ours']==archived['checkpoints']['single_fix'],'Archived Marker weights differ across views')
    archived_counts={(r['robot'],r['method'],r['condition']):r['successes'] for r in archived['by_body']}
    ensure(archived_counts=={(r['robot'],r['method'],r['condition']):r['successes'] for r in prior['stack_by_body']},'Archived count discrepancy')
    cells=[dict(task='stack',setting='free',robot=r['robot'],method='marker_single' if r['method']=='single_fix' else r['method'],
                condition=r['condition'],trials=r['trials'],successes=r['successes'],placements_sha256=B_HASH['stack'],
                checkpoint_sha256=archived['checkpoints'][r['method']],prior_audit_sha256=sha(old_audit)) for r in prior['stack_by_body']]
    cells+=list(r for task in BANKS for r in (read(x) for x in (AUD/task).glob('*/*/*/*.json')))
    cells=[r for r in cells if (r['task'],r['method'])!=('drawer','humanego') or r.get('humanego_init_frames')==10]
    uniq={(v['task'],v['setting'],v['robot'],v['method'],v['condition']) for v in cells}
    ensure(len(uniq)==len(cells),'Duplicate audited cell')
    expected={(t,s,a,m,c) for t in BANKS for s in ('free','four') for a in ARMS for m in METHODS for c in CONDITIONS}
    ensure(uniq<=expected,'Unexpected official cell')
    weights=read(AUD/'training.json') if (AUD/'training.json').exists() else []
    by_setting={(r['task'],r['setting']):r for r in weights}
    for row in cells:
        fit=by_setting.get((row['task'],row['setting']))
        if fit:
            key='humanego_weights' if row['method']=='humanego' else 'marker_weights'
            ensure(row['checkpoint_sha256']==fit[key],'Evaluated weights differ from matched training')
    if len(cells)==len(expected):ensure(len(weights)==8,'Training receipts missing')
    counts=Counter()
    for r in cells:counts[(r['task'],r['setting'],r['method'],r['condition'])]+=1
    pooled=[]
    for keys,n in sorted(counts.items()):
        if n!=4:continue
        rows=[r for r in cells if (r['task'],r['setting'],r['method'],r['condition'])==keys]
        ensure({r['robot'] for r in rows}==set(ARMS),'Unbalanced robot set')
        if all('checkpoint_sha256' in r for r in rows):ensure(len({r['checkpoint_sha256'] for r in rows})==1,'Weights changed across robots')
        total=sum(r['successes'] for r in rows);pooled.append(dict(task=keys[0],setting=keys[1],method=keys[2],condition=keys[3],successes=total,trials=400,success_pct=total/4))
    write(AUD/'results.json',dict(cells=cells,pooled=pooled,complete=len(cells)==384,verified_rollouts=len(cells)*100))
    for name,records,fields in [('per_body.csv',cells,['task','setting','robot','method','condition','successes','trials']),
                                 ('pooled.csv',pooled,['task','setting','method','condition','successes','trials','success_pct'])]:
        path=AUD/name;tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
        with tmp.open('w') as f:
            writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
        tmp.replace(path)
    print('audited',len(cells),'of 384 cells,',len(pooled),'of 96 four-robot rates',flush=True)
if __name__=='__main__':
    paths=sorted((OUT/'evaluation').glob('*/*/*/*/*/000-100/receipt.json'))
    paths.extend(sorted((OUT/'drawer_reset10').glob('*/*/*/*/*/000-100/receipt.json')))
    paths=[p for p in paths if not ('drawer' in p.parts and 'humanego' in p.parts[-4:-2])
           or read(p.parent/'summary.json').get('humanego_init_frames')==10]
    with ThreadPoolExecutor(8) as pool:list(pool.map(audit_cell,paths))
    export()
