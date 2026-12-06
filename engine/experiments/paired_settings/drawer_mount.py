"""Select UR5e base placement and symmetric wrist calibration on training resets."""
from drawer_native import *
if __name__=='__main__':
    dst=OUT/'replay/drawer'
    bank=read(DSET/'placements.json')
    train=[r for r in bank['train_and_val'] if r['partition']=='train']
    rows=[train[k] for k in np.linspace(0,len(train)-1,6).astype(int)]
    opt=[(x,.027,0.,0.,1,y,roll) for x in (-.22,-.12,0.,.12,.22) for y in (-.14,.12) for roll in (0,180)]
    jobs=[('ur5e',r,v,dst/'mount_calibration'/str(k)) for k,v in enumerate(opt) for r in rows]
    allrows=[]
    with ProcessPoolExecutor(20) as pool:
        for f in as_completed([pool.submit(replay_one,j) for j in jobs]):allrows.append(f.result())
    scores=[sum(r['success'] for r in allrows if tuple(r['params'])==v) for v in opt]
    print(list(zip(opt,scores)),flush=True)
    winner=opt[int(np.argmax(scores))];c=read(dst/'calibration.json');c['ur5e']=winner
    write(dst/'mount_grid.json',allrows);write(dst/'calibration.json',c)
