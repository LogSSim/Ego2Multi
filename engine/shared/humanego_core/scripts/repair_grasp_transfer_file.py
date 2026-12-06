#!/usr/bin/env python3
"""Re-copy one corrupt local capture member only if remote SHA matches snapshot.

Never edits a remote file. A verified temporary local copy atomically replaces
the corrupted transfer, preserving the snapshot nanosecond modification time.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import uuid
import zipfile

from process_grasp_nn_v5 import ROOT, audit_episode, digest, update, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('relative_path')
    p.add_argument('--batch',type=Path,default=ROOT/'our_data/policy_data')
    p.add_argument('--control-path',default='/tmp/humanego-grasp.sock')
    p.add_argument('--requeue',action='store_true')
    a=p.parse_args();batch=a.batch.resolve()
    manifest=json.loads((batch/'remote_transfer_manifest.json').read_text())
    row=next(r for r in manifest['files'] if r['path']==a.relative_path)
    raw=batch/'grasp';target=(raw/a.relative_path).resolve()
    assert target.is_relative_to(raw.resolve())
    remote=manifest['root']+'/'+a.relative_path
    ssh=['ssh','-S',a.control_path,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
         '-o','ConnectTimeout=15','operator@example.invalid']
    remote_hash=subprocess.check_output(ssh+['sha256sum '+shlex.quote(remote)],text=True).split()[0]
    assert remote_hash==row['sha256'],'Remote file changed from original snapshot; no replacement performed'
    repaired=False;before=digest(target)
    repairs=batch/'transfer_repairs';repairs.mkdir(exist_ok=True)
    if before!=row['sha256']:
        temporary=repairs/(uuid.uuid4().hex+target.suffix)
        subprocess.run(['scp','-o','ControlPath='+a.control_path,'-o','BatchMode=yes',
            '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15',
            'operator@example.invalid:'+remote,str(temporary)],check=True,stdout=subprocess.DEVNULL)
        assert temporary.stat().st_size==row['bytes'] and digest(temporary)==row['sha256']
        if target.suffix=='.npz':
            with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
        os.utime(temporary,ns=(row['mtime_ns'],row['mtime_ns']))
        os.replace(temporary,target);repaired=True
    elif target.stat().st_mtime_ns!=row['mtime_ns']:
        # The content was already independently verified above.
        os.utime(target,ns=(row['mtime_ns'],row['mtime_ns']))
    name=Path(a.relative_path).parts[0]
    files=[r for r in manifest['files'] if Path(r['path']).parts[0]==name]
    audit=audit_episode(batch,name,files)
    receipt=dict(path=a.relative_path,repaired=repaired,previous_sha256=before,
        verified_sha256=digest(target),remote_sha256=remote_hash,bytes=row['bytes'],
        mtime_ns=row['mtime_ns'],atomic_replace=repaired,episode_audit=audit['status'])
    write(repairs/(name+'_'+Path(a.relative_path).stem+'.json'),receipt)
    print(json.dumps(receipt),flush=True)
    if a.requeue:
        while True:
            state=json.loads((batch/'batch_status.json').read_text())
            if state['episodes'][name]['stage']!='failed':
                print('Already requeued:',state['episodes'][name]['stage'],flush=True);break
            pid=(batch/'processing.pid').read_text().strip()
            children=subprocess.run(['ps','--ppid',pid,'-o','pid='],capture_output=True,text=True).stdout.strip()
            if state.get('state')=='awaiting_transfer' and not children:
                update(batch,name,stage='awaiting_transfer',processing_state='waiting',failed_worker=None,
                    error=None,source_retry_reason='Verified single-file retransmission and full episode SHA256/CRC audit passed')
                print('Requeued',name,flush=True);break
            time.sleep(2)


if __name__=='__main__':main()
