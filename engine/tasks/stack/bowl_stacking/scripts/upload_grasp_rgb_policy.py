#!/usr/bin/env python3
"""Finish a staged RGB inference release and verify every uploaded member."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
NAME = 'deploy_act_grasp_nn_v5_zed_rgb_2000'

REMOTE_VERIFY = r'''
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
import hashlib,json,sys
stage,destination,expected_manifest,expected_checkpoint=sys.argv[1:]
stage,destination=Path(stage),Path(destination)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert stage.is_dir() and not destination.exists(),'Release already exists or staging missing'
assert sha(stage/'SHA256SUMS.txt')==expected_manifest,'Manifest mismatch'
members={}
for line in (stage/'SHA256SUMS.txt').read_text().splitlines():
 digest,name=line.split('  ',1);p=PurePosixPath(name)
 assert not p.is_absolute() and '..' not in p.parts and name not in members
 target=stage.joinpath(*p.parts)
 assert not target.is_symlink() and target.is_file()
 assert sha(target)==digest,name
 members[name]=digest
files={p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}
assert files==set(members)|{'SHA256SUMS.txt'},'Unexpected staging files'
assert members['best.pt']==expected_checkpoint,'Checkpoint differs from training best'
status=json.loads((stage/'status.json').read_text())
assert status['status']=='complete' and status['epoch']==2000 and status['best_epoch']==1670
stage.rename(destination)
receipt=dict(status='verified',host='example.invalid',user='capture_host',remote_directory=str(destination),
 member_hashes_verified=len(members),best_checkpoint_sha256=expected_checkpoint,
 checksum_manifest_sha256=expected_manifest,completed_training_epochs=2000,best_checkpoint_epoch=1670,
 use_depth=False,dataset_variant='nn_v5',split_counts=[48,1,1],robot_commands_sent=False,
 verified_at_utc=datetime.now(timezone.utc).isoformat())
(destination/'UPLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    bundle = BASE / NAME
    plan = json.loads((BASE / 'rgb_deploy_upload_plan.json').read_text())
    assert plan['destination'] == '/home/operator/Ego/policy/' + NAME
    assert plan['stage'].startswith('/home/operator/Ego/policy/.' + NAME + '.incoming_')
    assert (bundle / 'smoke_local.json').is_file()
    assert json.loads((bundle / 'smoke_local.json').read_text())['status'] == 'passed'
    files = sorted(path for path in bundle.rglob('*')
                   if path.is_file() and '__pycache__' not in path.parts
                   and path.name not in {'SHA256SUMS.txt', 'UPLOAD_RECEIPT.json'})
    assert not any(path.is_symlink() for path in files)
    manifest = ''.join(sha(path) + '  ' + path.relative_to(bundle).as_posix() + '\n' for path in files)
    (bundle / 'SHA256SUMS.txt').write_text(manifest)
    host = 'operator@example.invalid'
    options = ['-o', 'ControlPath=' + plan['ssh_control_path'], '-o', 'BatchMode=yes',
               '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15']
    remote_shell = shlex.join(['ssh', *options])
    subprocess.run(['rsync', '-a', '--checksum', '--partial', '--timeout=120',
                    '--exclude=__pycache__/', '--exclude=*.pyc', '--exclude=UPLOAD_RECEIPT.json',
                    '-e', remote_shell, str(bundle) + '/', host + ':' + plan['stage'] + '/'], check=True)
    command = 'python3 - ' + shlex.join([plan['stage'], plan['destination'],
                                       sha(bundle / 'SHA256SUMS.txt'), sha(bundle / 'best.pt')])
    result = subprocess.run(['ssh', *options, host, command], input=REMOTE_VERIFY,
                            capture_output=True, text=True, check=True)
    receipt = json.loads(result.stdout)
    reports = BASE / 'deployment_remote_reports'
    reports.mkdir(exist_ok=True)
    (reports / 'upload_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
