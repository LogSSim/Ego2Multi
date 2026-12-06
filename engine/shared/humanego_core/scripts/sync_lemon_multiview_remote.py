#!/usr/bin/env python3
"""Recover remote workers and locally validate each received immutable data file."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time
import traceback

from lemon_multiview_data import ROOT, OUT, sha, write_json
from validate_lemon_multiview import validate

SOCKET = '/tmp/humanego1111-deploy-control.sock'
HOST = 'operator@example.invalid'
REMOTE = '/home/operator/Ego/Process_Ego/1111_lemon_stereo/repo/our_data/1111_lemon_stereo'
SSH = ['ssh', '-S', SOCKET, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', HOST]
REMOTE_QUERY = r'''
import json,subprocess,os,time
from pathlib import Path
out=Path('/home/operator/Ego/Process_Ego/1111_lemon_stereo/repo/our_data/1111_lemon_stereo');root=out.parents[1]
sources=json.loads((out/'intake/sources.json').read_text())['episodes'];expected={r['episode'] for r in sources if r['processing_host']=='remote'}
def alive(pid,needle):
 try:return needle in Path('/proc') .joinpath(str(pid),'cmdline').read_text()
 except (OSError,ValueError):return False
history=out/'failure_history';history.mkdir(exist_ok=True)
for p in (out/'failures').glob('*.json'):
 attempts=list(history.glob(p.stem+'.attempt*.json'))
 if len(attempts)<2:p.replace(history/(p.stem+'.attempt'+str(len(attempts)+1)+'.json'))
pending=[(n,r) for n in expected for r in ('head','fix') if not (out/'data'/r/'diagnostics'/(n+'.json')).exists() and not (out/'failures'/(r+'_'+n+'.json')).exists()]
jobs=json.loads((out/'remote_workers.json').read_text()) if (out/'remote_workers.json').exists() else []
for i in range(2):
 job=next((j for j in jobs if j['worker']==i),None)
 if pending and (job is None or not alive(job['pid'],'prepare_lemon_multiview.py')):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),LEMON_NPZ_STORED='1',LEMON_VERIFY_SOURCE_ARRAYS='1')
  cmd=['/home/operator/Ego/Process_Ego/1110_lemon/runtime_main.sh',str(root/'scripts/prepare_lemon_multiview.py'),'--worker-id',str(i),'--host','remote']
  with (out/f'worker{i}.log').open('a') as f:p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  jobs=[j for j in jobs if j['worker']!=i]+[dict(worker=i,pid=p.pid,gpu=i)]
(out/'remote_workers.json').write_text(json.dumps(jobs))
missing=[n for n in expected if not (out/'intake/verified_sources'/(n+'.json')).exists()]
vpath=out/'verifier_restart.json';v=json.loads(vpath.read_text()) if vpath.exists() else dict(attempts=0,pid=0)
if missing and v['attempts']<3 and not alive(v['pid'],'transfer_lemon_multiview_sources.py'):
 cmd=['python3','-u',str(root/'scripts/transfer_lemon_multiview_sources.py'),'--workers','1']
 with (out/'source_verification.log').open('a') as f:p=subprocess.Popen(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 v=dict(attempts=v['attempts']+1,pid=p.pid);vpath.write_text(json.dumps(v))
rows=[]
for role in ('head','fix'):
 for p in sorted((out/'data'/role/'diagnostics').glob('*.json')):
  d=json.loads(p.read_text())
  rows.append(dict(episode=d['episode'],role=role,sha256=d['prepared_npz_sha256'],frames=d['frames']))
workers=[]
for p in (out/'workers').glob('worker[01].json'):
 workers.append(json.loads(p.read_text()))
failures=[json.loads(p.read_text()) for p in (out/'failures').glob('*.json')]
print(json.dumps(dict(episodes=rows,workers=workers,failures=failures,missing_verified_sources=missing,updated_at=time.time())))
'''


def reconnect():
    with socket.create_connection(('172.16.0.192',22), timeout=4):
        pass
    helper = Path('/tmp/askpass_humanego.sh')
    assert helper.exists()
    cmd = ['ssh','-f','-N','-M','-S',SOCKET,'-o','ControlMaster=yes','-o','ControlPersist=8h',
           '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ConnectTimeout=10',HOST]
    env = dict(os.environ, SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE='force',
               DISPLAY=os.environ.get('DISPLAY',':0'))
    subprocess.run(cmd, env=env, start_new_session=True, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=25)


def receive(item, source):
    role, name = item['role'], item['episode']
    staging = OUT/'incoming_remote'/role
    staging.mkdir(parents=True,exist_ok=True)
    path = staging/(name+'.npz')
    receipt_path = staging/(name+'.json')
    ssh = SSH[:-1]
    def fetch(relative, dest, force=False):
        cmd=['rsync','-az','--compress-choice=zstd','--compress-level=3','--partial','--timeout=120',
             *(['--ignore-times'] if force else []),
             '-e',shlex.join(ssh),HOST+':'+REMOTE+'/'+relative,str(dest)]
        subprocess.run(cmd,cwd=ROOT,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
    for suffix, dest in [('episodes/'+name+'.npz',path),('diagnostics/'+name+'.json',receipt_path)]:
        fetch('data/'+role+'/'+suffix,dest)
    receipt=json.loads(receipt_path.read_text())
    if sha(path) != receipt['prepared_npz_sha256']:
        # An incorrect producer digest cannot be repaired by retransmitting
        # identical bytes. Re-attest every native RGB/depth frame on the
        # producer, retain the original receipt, and pin its stable digest.
        remote_script=str(Path(REMOTE).parents[1]/'scripts/reverify_lemon_multiview_archive.py')
        command=['/home/operator/Ego/Process_Ego/1110_lemon/runtime_main.sh',remote_script,
                 '--episode',name,'--role',role,'--expected-sha256',receipt['prepared_npz_sha256']]
        checked=subprocess.run(SSH+[shlex.join(command)],check=True,text=True,
                               capture_output=True,timeout=240)
        audit=json.loads(checked.stdout.splitlines()[-1])
        assert audit['status']=='passed' and audit['source_raw_sha256']==source['sha256']
        fetch('data/'+role+'/diagnostics/'+name+'.json',receipt_path,force=True)
        receipt=json.loads(receipt_path.read_text())
        assert receipt['prepared_npz_sha256']==audit['prepared_npz_sha256']
        if sha(path) != receipt['prepared_npz_sha256']:
            fetch('data/'+role+'/episodes/'+name+'.npz',path,force=True)
    assert sha(path)==receipt['prepared_npz_sha256']
    attestation=receipt.get('archive_reverification')
    if attestation:
        audit_path=OUT/'archive_reverification_remote'/role/(name+'.json')
        audit_path.parent.mkdir(parents=True,exist_ok=True)
        fetch('archive_reverification/'+role+'/'+name+'.json',audit_path,force=True)
        assert sha(audit_path)==attestation['sha256']
        audit=json.loads(audit_path.read_text())
        assert audit['status']=='passed' and audit['all_native_rgb_and_left_right_depth_frames_exact']
        assert audit['source_raw_sha256']==source['sha256']
        assert audit['prepared_npz_sha256']==receipt['prepared_npz_sha256']
    else:
        assert receipt['prepared_npz_sha256']==item['sha256']
    result=validate(source,role,path,receipt)
    target=OUT/'data'/role/'episodes'/path.name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert sha(target)==receipt['prepared_npz_sha256']
    else:
        path.replace(target)
    if source['training_eligible']:
        training=OUT/'train'/role/'episodes'/target.name
        training.parent.mkdir(parents=True,exist_ok=True)
        if training.exists():
            assert training.stat().st_ino==target.stat().st_ino
        else:
            os.link(target,training)
    write_json(OUT/'validation'/role/(name+'.json'),result)
    receipt.update(prepared_path=str(target),processing_host='remote',independent_local_validation='passed')
    write_json(OUT/'data'/role/'diagnostics'/(name+'.json'),receipt)
    return dict(episode=name,role=role,status='published',bytes=target.stat().st_size)


def main():
    assert json.loads((OUT/'remote_preflight_passed.json').read_text())['status']=='passed'
    handle=(OUT/'remote_sync.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    running={};attempts={};last_reconnect=0
    report=dict(status='running',pid=os.getpid(),published=[],failed=[])
    with ThreadPoolExecutor(max_workers=2) as pool:
        while not (OUT/'data_complete.json').exists():
            for key,future in list(running.items()):
                if not future.done():continue
                del running[key]
                try:report['published'].append(future.result())
                except Exception as error:
                    traceback.print_exc()
                    report['failed'].append(dict(episode=key[1],role=key[0],attempt=attempts[key],error=repr(error)))
            try:
                completed=subprocess.run(SSH+['python3 -'],input=REMOTE_QUERY,text=True,capture_output=True,check=True,timeout=30)
                remote=json.loads(completed.stdout)
                write_json(OUT/'remote_processing_status.json',remote)
                sources={r['episode']:r for r in json.loads((OUT/'intake/sources.json').read_text())['episodes']}
                for item in remote['episodes']:
                    role,name=item['role'],item['episode'];key=(role,name)
                    if role not in ('head','fix') or name not in sources:continue
                    if key in running or (OUT/'data'/role/'diagnostics'/(name+'.json')).exists():continue
                    if attempts.get(key,0)>=3:continue
                    attempts[key]=attempts.get(key,0)+1
                    running[key]=pool.submit(receive,item,sources[name])
                report.update(connection='connected',remote_completed=len(remote['episodes']),
                              active_receives=len(running),remote_failures=len(remote['failures']))
            except Exception as error:
                report.update(connection='retrying',connection_error=repr(error))
                if time.monotonic()-last_reconnect>45:
                    try:reconnect()
                    except Exception as failure:report['reconnect_error']=repr(failure)
                    last_reconnect=time.monotonic()
            report['updated_utc']=datetime.now(timezone.utc).isoformat()
            write_json(OUT/'remote_sync_status.json',report)
            time.sleep(8)
    report.update(status='complete')
    write_json(OUT/'remote_sync_status.json',report)


if __name__=='__main__':main()
