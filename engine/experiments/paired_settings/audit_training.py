"""Check the physical/replay split, image channels, view selection, and matched optimizer budgets."""
from pathlib import Path
import h5py,numpy as np
from settings import *
DROOT=Path('/opt/ego2multi/workspace/data/humanego')
def paths(t,s):
    directory=base(t,s)
    if (t,s)==('stack','free'):
        run=PRIOR/'stack_blocks/run';source=run/'ours_input'
        return source,DROOT/'stack_drawer_new_demos_20261202/stack_blocks_humanego',run/'ours_training',run/'humanego_training'
    if (t,s)==('drawer','free'):
        run=PRIOR/'drawer/run';d=DROOT/'stack_drawer_new_demos_20261202/front_priority_conditions/drawer'
        # The previous run used the matching, augmented HumanEgo image/target archive.
        return d/'marker',DROOT/'stack_drawer_new_demos_20261202/drawer_humanego',run/'training_marker',run/'training_humanego'
    run=OUT/t/s;return directory/'marker',directory/'paper',run/'marker',run/'paper'
def collect(t,s):
    src,pack,marker,human=paths(t,s)
    actual=[marker/'policy.pt',human/'latest.pt']
    if not all(f.exists() for f in actual) or not all((r/'status.json').exists() for r in (marker,human)):return
    stamp=OUT/'audit/training'/t/(s+'.json')
    if stamp.is_file():return read(stamp)
    m=read(src/'manifest.json')
    a,b=read(marker/'status.json'),read(human/'status.json')
    if not all(v.get('state')=='complete' for v in (a,b)):return
    assert a['epoch']==b['epoch']==48 and a['steps']==b['steps'],(t,s,a,b)
    pm=read(pack/'dataset.json')
    window={k:sum(m['counts'][n] for n in group) for k,group in m['splits'].items()}
    assert {k:set(v) for k,v in m['splits'].items()}=={k:set(v) for k,v in pm['splits'].items()}
    assert window==pm['total_windows']
    assert a['train_windows']==b['train_windows']==window['train'] and a['validation_windows']==b['validation_windows']==window['validation']
    assert not set(m['splits']['train'])&set(m['splits']['validation'])
    robots={};verify_count=0
    for k,group in m['splits'].items():
        robots[k]={}
        for n in group:
            with h5py.File(src/(n+'.h5')) as f,h5py.File(pack/(n+'.h5')) as g:
                nobs=m['counts'][n];assert nobs==pm['counts'][n]
                frames=f['frames'][:] if 'frames' in f else np.arange(0,len(f['commands']),3)
                np.testing.assert_array_equal(frames,g['frames'][:]);assert len(frames)==nobs
                assert f['rgb'].shape[-1]==3 and f['rgb'].shape[1]==2 and g['rgb'].shape[-1]==3
                robot=str(f.attrs.get('robot','free_gripper'))
                robots[k][robot]=robots[k].get(robot,0)+1
                if 'view_valid' in f and 'pose_source' in f:
                    seen=f['view_valid'][:,1:];source=f['pose_source'][:,1:]
                    np.testing.assert_array_equal(source,np.where(seen[:,:,0,:],0,np.where(seen[:,:,1,:],1,-1)))
                    verify_count+=seen.shape[0]*seen.shape[1]*seen.shape[3]
    if s=='four':
        for k in robots:
            assert set(robots[k])==set(ARMS) and len(set(robots[k].values()))==1
    else:
        assert all(set(counts)=={'free_gripper'} for counts in robots.values())
    result=dict(task=t,setting=s,replays={k:len(v) for k,v in m['splits'].items()},windows=window,epochs=48,
                batch=32 if t=='drawer' else 64,optimizer_steps=a['steps'],robot_counts=robots,training_source_choices_checked=verify_count,
                marker_weights=sha(actual[0]),humanego_weights=sha(actual[1]),marker_manifest=sha(src/'manifest.json'),humanego_manifest=sha(pack/'dataset.json'),
                pose_source='per object front RGB-D if valid, else side RGB-D if valid, else masked',depth_input='object tokens only',
                paths=dict(marker_data=str(src),humanego_data=str(pack),marker_checkpoint=str(actual[0]),humanego_checkpoint=str(actual[1])))
    write(stamp,result);return result
if __name__=='__main__':
    results=[]
    for t in ('lemon','red','stack','drawer'):
        for s in ('free','four'):
            value=collect(t,s)
            if value:results.append(value)
    write(OUT/'audit/training.json',results);print('matched fits',len(results),'of 8')
    joint_file=base('lemon','four')/'replays.json'
    if not joint_file.exists():
        print('native lemon physics is being rebuilt',flush=True)
        raise SystemExit(0)
    free=read(base('lemon','free')/'replays.json');joint={r['id']:r for r in read(joint_file)}
    training_sources={r['source_episode'] for r in free if r['role']=='train'}
    validation_sources={r['source_episode'] for r in free if r['role']=='validation'}
    assert len(training_sources)==49 and len(validation_sources)==1 and not training_sources&validation_sources
    assert all(r['template_partition']=='train' and r['template_episode'] in training_sources and r['success'] for r in joint.values())
    test=np.asarray(read(BANK_LEMON)['positions_m']);dist={}
    for r in free:
        np.testing.assert_array_equal(r['initial_xy_m'],joint[r['id']]['initial_xy_m'])
        closest=np.linalg.norm(test-r['initial_xy_m'],axis=1).min()
        assert closest>1e-8
        dist.setdefault(r['kind'],[]).append(float(closest))
    write(OUT/'audit/lemon_layout_separation.json',dict(training_validation_paired=len(free),distinct_test_starts=len(np.unique(test,axis=0)),
                                                        verified_training_only_templates=len(joint),
                                                        training_template_demos=len({r['template_episode'] for r in joint.values()}),
                                                        direct_training_template_replays=sum(r['role']=='train' and r['template_episode']==r['source_episode'] for r in joint.values()),
                                                        min_distance_mm={k:1000*min(v) for k,v in dist.items()}))
