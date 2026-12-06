"""Qualify the native training trajectories by adjusting fingertip path and release phase."""
from drawer_native import *
from shutil import copyfile
def repair(job):
    record,row=job;robot=record['robot'];fixed=read(OUT/'replay/drawer/calibration.json')[robot];root=OUT/'replay/drawer'
    # A single predeclared list is applied to every failed training layout without altering the native fixture.
    for idx,(drive,roll,lateral,mode) in enumerate([(d,r,y,g) for d in (.036,.052,.018,.065) for r in (0,25,-25) for y,g in ((0.,1),(.018,1),(-.018,1),(0.,2),(0.,0))]):
        params=[fixed[0],drive,roll,lateral,mode,*fixed[5:]]
        out=root/'training_repair'/str(idx)
        result=replay_one((robot,row,params,out))
        if result['success']:
            target=root/'train'/robot/row['name']
            trace=target.with_suffix('.npz')
            copyfile(out/robot/(row['name']+'.npz'),trace)
            result['training_repair']=idx;write(target.with_suffix('.json'),result)
            print(robot,row['name'],'recovered',idx,flush=True)
            return result
    print(robot,row['name'],'unable to recover',flush=True)
    return record
if __name__=='__main__':
    root=OUT/'replay/drawer';original=read(root/'train.json')
    if not (root/'train_original.json').exists():write(root/'train_original.json',original)
    rows={r['name']:r for r in read(DSET/'placements.json')['train_and_val']}
    jobs=[(r,rows[r['id']]) for r in original['records'] if not r['success']]
    updated={}
    with ProcessPoolExecutor(20) as pool:
        for r in pool.map(repair,jobs):updated[r['robot'],r['id']]=r
    records=[updated.get((r['robot'],r['id']),r) for r in original['records']]
    counts={a:sum(r['success'] for r in records if r['robot']==a) for a in ARMS}
    write(root/'train.json',dict(original,records=records,successes=counts,passed=min(counts.values())>=.85*len(rows)))
    print(counts)
