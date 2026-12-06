"""Schedule the frozen training-region sensitivities on H20 with separate logs and result paths."""
import fcntl,os,subprocess,time
from pathlib import Path
from settings import ARMS,CODE,CONDITIONS,OUT,read,write
DIAG=OUT/'lemon_stack_diagnosis_20261203';BOX=DIAG/'training_region'
def run():
    tasks=[]
    for c in CONDITIONS:
        for a in ARMS:
            for s in ('four','free'):
                for view in ('marker_single','ours','humanego'):
                    tasks.append((s,view,a,c))
            if c in ('fixed','moved'):
                for view in ('two_rgb_pose','one_rgbd_pose'):tasks.append(('four',view,a,c))
    assert len(tasks)==112
    while not (BOX/'stack100.json').is_file():time.sleep(5)
    assert read(BOX/'reference.json')['passed']
    live={};failed={}
    while True:
        for t,(p,g) in list(live.items()):
            rc=p.poll()
            if rc is not None:
                del live[t]
                if rc:failed[t]=rc
        done={t for t in tasks if (BOX/'replacements'/t[0]/t[2]/t[1]/t[3]/'diagnostic.json').is_file()}
        cap=8 if len(list(DIAG.glob('stack_inputs/*/*/*/diagnostic.json')))==18 else 5
        counts=[sum(g==k for _,g in live.values()) for k in range(4)]
        for t in tasks:
            if t in done or t in live or t in failed:continue
            g=min(range(4),key=counts.__getitem__)
            if counts[g]>=cap:break
            mode='stack_paper' if t[1]=='humanego' else 'stack'
            label='box_'+'_'.join(t);logfile=OUT/'logs'/('diag_'+label+'.log')
            with logfile.open('a') as log:
                p=subprocess.Popen(['python3',str(CODE/'env_run.py'),mode,str(g),'eval_training_region_stack.py',*t],
                                   cwd=CODE,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            live[t]=(p,g);counts[g]+=1
        for t in list(failed):
            retry=BOX/'retry'/('_'.join(t))
            if retry.exists():retry.unlink();del failed[t]
        write(BOX/'campaign.json',dict(completed=len(done),total=len(tasks),running=len(live),
              failed={'_'.join(k):v for k,v in failed.items()}))
        if len(done)==len(tasks) and not live:return
        time.sleep(8)
if __name__=='__main__':
    BOX.mkdir(parents=True,exist_ok=True)
    with (BOX/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()

