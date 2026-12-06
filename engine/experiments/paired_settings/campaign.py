"""Dispatch verified, resumable training and evaluation stages across the four H20 GPUs."""
import argparse,fcntl,os,subprocess,sys,time
from settings import *
def result_path(task,setting,method):
    if task=='drawer' and setting=='free':
        return PRIOR/'drawer/run'/('training_humanego/latest.pt' if method=='humanego' else 'training_marker/policy.pt')
    return OUT/task/setting/('paper/latest.pt' if method=='humanego' else 'marker/policy.pt')
def gate(task):
    if task=='red':return read(OUT/'replay/red_calibrated/summary.json')['passed']
    if task=='lemon':return read(OUT/'replay/lemon/summary.json')['passed']
    if task=='stack':return min(x['successes'] for x in read(PRIOR/'stack_blocks/native_reference/summary.json')['by_robot'].values())>=85
    f=OUT/'replay/drawer/test.json';return f.exists() and read(f)['passed']
def marker(task,setting):return base(task,setting)/'marker/manifest.json'
def start(name,command,gpu,mode):
    log=OUT/'logs'/(name+'.log')
    with log.open('a') as stream:
        return subprocess.Popen([sys.executable,str(CODE/'env_run.py'),mode,str(gpu),*command],stdout=stream,stderr=stream,stdin=subprocess.DEVNULL)
def run():
    tasks=[(task,setting) for task in ('red','lemon','stack','drawer') for setting in ('free','four') if (task,setting)!=('stack','free')]
    live={};failed={};last=0; completed=set()
    while True:
        for k,(job,gpu,kind) in list(live.items()):
            rc=job.poll()
            if rc is None:continue
            if rc:failed[k]=time.time();print('stage failed',k,rc,flush=True)
            else:completed.add(k)
            del live[k]
        prep=[0]*4;training=[0]*4;evals=[0]*4
        for _,gpu,kind in live.values():{'pack':prep,'train':training,'eval':evals}[kind][gpu]+=1
        def launch(k,cmd,gpu,mode,kind):
            if k in live or k in completed or k in failed:return
            live[k]=start(k,cmd,gpu,mode),gpu,kind
            {'pack':prep,'train':training,'eval':evals}[kind][gpu]+=1
            print('started',k,'gpu',gpu,'pid',live[k][0].pid,flush=True)
        expected=0;done=0
        for ti,(task,setting) in enumerate(tasks):
            if not gate(task):continue
            folder=base(task,setting);src=marker(task,setting)
            if task!='red' and not (task=='drawer' and setting=='free') and src.exists():
                if not (folder/'paper/dataset.json').exists():
                    gpu=min(range(4),key=lambda g:(prep[g],(g-ti)%4))
                    if sum(prep)<3:
                        launch(f'{task}_{setting}_pack',['train_stage.py',task,setting,'pack','6'],gpu,task+'_paper','pack')
                for which,ready in [('marker',src),('paper',folder/'paper/dataset.json')]:
                    if not ready.exists() or result_path(task,setting,'ours' if which=='marker' else 'humanego').exists():continue
                    gpu=min(range(4),key=lambda g:(training[g],(g-ti-(1 if which=='paper' else 0))%4))
                    if training[gpu]<2:launch(f'{task}_{setting}_fit_{which}',['train_stage.py',task,setting,which],gpu,task+('_paper' if which=='paper' else '')+'_train','train')
            for method in METHODS:
                if not result_path(task,setting,method).is_file():continue
                name=f'{task}_{setting}_{method}_pilot'
                pilot=OUT/'pilots'/task/setting/'xarm7'/method/'fixed_black/000-002/receipt.json'
                mode=task+('_paper' if method=='humanego' else '')
                if not pilot.is_file():
                    gpu=min(range(4),key=lambda g:evals[g])
                    if evals[gpu]<5:launch(name,['eval_pair.py',task,setting,'xarm7',method,'fixed_black','--stop','2','--pilot'],gpu,mode,'eval')
                    continue
                for condition in CONDITIONS:
                    for arm in ARMS:
                        key=f'{task}_{setting}_{arm}_{method}_{condition}'
                        receipt=OUT/'evaluation'/task/setting/arm/method/condition/'000-100/receipt.json'
                        expected+=1
                        if receipt.exists():done+=1;continue
                        gpu=min(range(4),key=lambda g:evals[g])
                        if evals[gpu]<5:
                            launch(key,['eval_pair.py',task,setting,arm,method,condition],gpu,mode,'eval')
        if time.time()-last>12:
            write(OUT/'campaign_status.json',dict(evaluated_cells=done,ready_cells=expected,live={k:{'pid':v[0].pid,'gpu':v[1],'stage':v[2]} for k,v in live.items()},failed=failed))
            last=time.time()
        # Explicit retry signals allow a repaired adapter to resume individual stages.
        for k in list(failed):
            flag=OUT/'retry'/k
            if flag.exists():flag.unlink();del failed[k]
        if done==len(tasks)*48 and not live:break
        time.sleep(5)
if __name__=='__main__':
    with (OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
