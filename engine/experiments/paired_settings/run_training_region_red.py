"""Run the independent red-block region checks in parallel across four H20s."""
import os,subprocess,time,fcntl
from settings import ARMS,CODE,CONDITIONS,OUT,read,write
DIAG=OUT/'lemon_stack_diagnosis_20261203';BOX=DIAG/'training_region/red'
def main():
    jobs=[(s,m,a,c) for c in CONDITIONS for a in ARMS for s in ('four','free') for m in ('ours','humanego','marker_single')]
    while not (BOX/'ready.json').is_file():time.sleep(2)
    live={};failed={}
    while True:
        for t,(p,g) in list(live.items()):
            rc=p.poll()
            if rc is not None:
                del live[t]
                if rc:failed[t]=rc
        for t in list(failed):
            f=BOX/'retry'/('_'.join(t))
            if f.exists():f.unlink();del failed[t]
        done={t for t in jobs if (BOX/'replacements'/t[0]/t[2]/t[1]/t[3]/'diagnostic.json').is_file()}
        active=[sum(k==g for _,k in live.values()) for g in range(4)]
        # Peak job RSS is below 5 GiB. Reserve headroom while the stack jobs drain.
        other=read(BOX.parent/'campaign.json')['running']
        cap=10 if other>15 else 12
        for t in jobs:
            if t in live or t in failed or t in done:continue
            g=min(range(4),key=active.__getitem__)
            if active[g]>=cap:break
            usage=int(open('/sys/fs/cgroup/memory/memory.usage_in_bytes').read())
            if usage>440*1024**3:break
            mode='red_paper' if t[1]=='humanego' else 'red'
            with (OUT/'logs'/('diag_redbox_'+'_'.join(t)+'.log')).open('a') as log:
                p=subprocess.Popen(['python3',str(CODE/'env_run.py'),mode,str(g),'eval_training_region_red.py',*t],cwd=CODE,
                                   stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            live[t]=(p,g);active[g]+=1
        write(BOX/'campaign.json',dict(completed=len(done),total=len(jobs),running=len(live),failed={'_'.join(k):v for k,v in failed.items()}))
        if len(done)==len(jobs) and not live:return
        time.sleep(5)
if __name__=='__main__':
    BOX.mkdir(parents=True,exist_ok=True)
    with (BOX/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()

