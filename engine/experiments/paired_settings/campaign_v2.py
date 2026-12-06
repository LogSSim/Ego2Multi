"""Balance H20 training and rollouts across the seven missing task/settings; adopt live jobs."""
import fcntl,json,os,sys,time,subprocess
from pathlib import Path
from campaign import gate,marker,result_path,start
from settings import *
class Existing:
    def __init__(self,pid,birth,target):
        self.pid,self.birth,self.target=pid,birth,Path(target)
    def poll(self):
        file=Path('/proc')/str(self.pid)/'stat'
        if file.exists():
            try:
                stat=file.read_text().split(') ',1)[1].split()
                if stat[0]!='Z' and stat[19]==self.birth:return None
            except FileNotFoundError:pass
        return 0 if self.target.exists() else 1
def plan():
    groups=[(t,s) for t in ('red','lemon','stack','drawer') for s in ('free','four') if (t,s)!=('stack','free')]
    lookup={}
    for i,(t,s) in enumerate(groups):
        folder=base(t,s)
        entry=lambda k,target,cmd,mode,stage,weight=0:lookup.update({k:dict(target=str(target),cmd=cmd,mode=mode,stage=stage,group=(t,s),weight=weight)})
        if t!='red' and (t,s)!=('drawer','free'):
            entry(f'{t}_{s}_pack',folder/'paper/dataset.json',['train_stage.py',t,s,'pack','6'],t+'_paper','pack')
            for m in ('paper','marker'):
                entry(f'{t}_{s}_fit_{m}',result_path(t,s,'humanego' if m=='paper' else 'ours'),['train_stage.py',t,s,m],t+('_paper' if m=='paper' else '')+'_train','train')
        for j,m in enumerate(METHODS):
            mode=t+('_paper' if m=='humanego' else '')
            command=['eval_pair.py',t,s];pilot=f'{t}_{s}_{m}_pilot'
            entry(pilot,OUT/'pilots'/t/s/'xarm7'/m/'fixed_black/000-002/receipt.json',command+['xarm7',m,'fixed_black','--stop','2','--pilot'],mode,'pilot',j)
            for k,c in enumerate(CONDITIONS):
                for a,arm in enumerate(ARMS):
                    key=f'{t}_{s}_{arm}_{m}_{c}'
                    entry(key,OUT/'evaluation'/t/s/arm/m/c/'000-100/receipt.json',command+[arm,m,c],mode,'eval',k*12+a*3+j)
    return lookup
def ready(info):
    t,s=info['group'];stage=info['stage'];args=info['cmd']
    if stage=='pack':return marker(t,s).exists()
    if stage=='train':
        return (base(t,s)/'paper/dataset.json' if args[-1]=='paper' else marker(t,s)).exists()
    m=args[4]
    if not result_path(t,s,m).is_file():return False
    if stage=='pilot':return True
    return (OUT/'pilots'/t/s/'xarm7'/m/'fixed_black/000-002/receipt.json').is_file()
def main():
    jobs=plan();live={};failed={};done=set();adopt=OUT/'adopt.json'
    if adopt.exists():
        for name,r in read(adopt).items():
            if name in jobs:
                live[name]=(Existing(r['pid'],r['birth'],jobs[name]['target']),r['gpu'],jobs[name]['stage'])
    stats_path=OUT/'campaign_status.json'
    while True:
        limit=read(OUT/'limits.json')
        gates={t:gate(t) for t in ('red','lemon','stack','drawer')}
        for k,(job,_,_) in list(live.items()):
            rc=job.poll()
            if rc is None:continue
            del live[k]
            if rc or not Path(jobs[k]['target']).exists():
                failed[k]=time.time();print('failed',k,rc,flush=True)
            else:done.add(k)
        for k in list(failed):
            flag=OUT/'retry'/k
            if flag.exists():flag.unlink();del failed[k]
        for k,v in jobs.items():
            if k not in done and Path(v['target']).is_file():done.add(k);failed.pop(k,None)
        running={kind:[0]*4 for kind in ('pack','train','eval','pilot')}
        activity={}
        for k,(_,g,kind) in live.items():
            running[kind][g]+=1
            if kind=='eval':
                group=jobs[k]['group'];activity[group]=activity.get(group,0)+1
        group_done={}
        for k in done:
            if jobs[k]['stage']=='eval':
                group=jobs[k]['group'];group_done[group]=group_done.get(group,0)+1
        candidates=[k for k,v in jobs.items() if gates[v['group'][0]] and k not in live and k not in failed and k not in done and ready(v)]
        for kind in ('train','pack','pilot','eval'):
            picks=[k for k in candidates if jobs[k]['stage']==kind]
            while picks:
                gpu=min(range(4),key=lambda g:(running[kind][g],running['eval'][g]+running['pilot'][g],running['train'][g]))
                if running[kind][gpu]>=limit[kind]:break
                name=min(picks,key=lambda k:(activity.get(jobs[k]['group'],0) if kind=='eval' else 0,group_done.get(jobs[k]['group'],0),jobs[k]['weight'],k))
                picks.remove(name);v=jobs[name]
                proc=start(name,v['cmd'],gpu,v['mode'])
                live[name]=(proc,gpu,kind);running[kind][gpu]+=1
                if kind=='eval':
                    group=v['group'];activity[group]=activity.get(group,0)+1
                print('started',name,'GPU',gpu,'PID',proc.pid,flush=True)
        official=[k for k in done if jobs[k]['stage']=='eval']
        write(stats_path,dict(evaluated_cells=len(official),expected_cells=336,by_group={'/'.join(k):v for k,v in group_done.items()},live={k:dict(pid=v[0].pid,gpu=v[1],stage=v[2]) for k,v in live.items()},failed=failed))
        if len(official)==336 and not live:return
        time.sleep(8)
if __name__=='__main__':
    with (OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
