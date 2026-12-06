"""Run all lemon cells with the same 100-case inference batching as the baseline."""
import fcntl,subprocess,time
from settings import ARMS,CODE,CONDITIONS,METHODS,OUT,read,write
BOX=OUT/'lemon_stack_diagnosis_20261203/training_region'
ROOT=BOX/'lemon'
def run():
    jobs=[(s,m,a,c) for c in CONDITIONS for m in ('ours','marker_single','humanego') for a in ARMS for s in ('free','four')]
    while not (ROOT/'reference.json').is_file():time.sleep(2)
    assert read(ROOT/'reference.json')['passed']
    live={};failed={}
    while True:
        for tag,(proc,g) in list(live.items()):
            rc=proc.poll()
            if rc is not None:
                del live[tag]
                if rc:failed[tag]=rc
        for t in list(failed):
            file=ROOT/'retry'/('_'.join(t))
            if file.is_file():file.unlink();del failed[t]
        done={t for t in jobs if (ROOT/'replacements'/t[0]/t[2]/t[1]/t[3]/'diagnostic.json').is_file()}
        active=[sum(k==g for _,k in live.values()) for g in range(4)]
        others=sum(read(d/'campaign.json')['running'] for d in (BOX,BOX/'red'))
        cap=max(5,min(16,(72-others)//4))
        extra=ROOT/'max_per_gpu'
        if extra.exists():cap=int(extra.read_text())
        usage=int(open('/sys/fs/cgroup/memory/memory.usage_in_bytes').read())
        allowance=max(0,(442*1024**3-usage)//(4*1024**3))
        for t in jobs:
            if t in done or t in live or t in failed:continue
            g=min(range(4),key=active.__getitem__)
            if active[g]>=cap or allowance<=0:break
            mode='lemon_paper' if t[1]=='humanego' else 'lemon'
            log=OUT/'logs'/('diag_ring_'+'_'.join(t)+'.log')
            with log.open('a') as stream:
                proc=subprocess.Popen(['python3',str(CODE/'env_run.py'),mode,str(g),'eval_training_region_lemon.py',*t],cwd=CODE,
                      stdout=stream,stderr=stream,stdin=subprocess.DEVNULL)
            live[t]=(proc,g);active[g]+=1;allowance-=1
        write(ROOT/'campaign.json',dict(completed=len(done),total=96,running=len(live),cap=cap,failed={'_'.join(k):v for k,v in failed.items()}))
        if len(done)==96 and not live:return
        time.sleep(4)
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'launch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
