#!/usr/bin/env python3
"""Upload the standalone absolute HumanEgo RGB release and verify its payload."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'our_data/policy_data/act_training'
RUN=BASE/'nn_v5_humanego_rgb_absolute_clean_2000'
NAME='deploy_act_grasp_nn_v5_humanego_rgb_absolute_2000'
BUNDLE=BASE/NAME
HOST='operator@example.invalid'
REMOTE_ROOT='/home/operator/Ego/policy'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


VERIFY=r'''
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
import hashlib,json,sys
stage,destination,expected_manifest,expected_checkpoint=sys.argv[1:]
stage,destination=Path(stage),Path(destination)
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
assert stage.is_dir() and not destination.exists(),'Staging missing or release already exists'
assert sha(stage/'SHA256SUMS.txt')==expected_manifest,'Manifest mismatch'
members={}
for line in (stage/'SHA256SUMS.txt').read_text().splitlines():
 digest,name=line.split('  ',1);relative=PurePosixPath(name)
 assert not relative.is_absolute() and '..' not in relative.parts and name not in members
 path=stage.joinpath(*relative.parts)
 assert path.is_file() and not path.is_symlink() and sha(path)==digest,name
 members[name]=digest
files={p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file()}
assert files==set(members)|{'SHA256SUMS.txt'},'Unexpected staging members'
assert members['best.pt']==expected_checkpoint,'Checkpoint mismatch'
status=json.loads((stage/'status.json').read_text())
config=json.loads((stage/'config.json').read_text())
assert status['status']=='complete' and status['epoch']==2000 and status['best_epoch']==1240
assert config['action_encoding']=='absolute_base_flange'
assert config['state_dim']==10 and config['action_dim']==10 and config['horizon']==8
assert not config['use_depth'] and not config['use_camera_extrinsics']
assert config['visual_alignment_required_at_deployment']
assert json.loads((stage/'smoke_local.json').read_text())['status']=='passed'
stage.rename(destination)
receipt=dict(status='verified',remote_directory=str(destination),host='example.invalid',
 checkpoint_epoch=1240,training_epochs=2000,checkpoint_sha256=expected_checkpoint,
 manifest_sha256=expected_manifest,member_hashes_verified=len(members),
 action_encoding='absolute_base_flange',visual_preprocessing_required=True,
 hardware_connections=0,robot_commands_sent=False,
 verified_at_utc=datetime.now(timezone.utc).isoformat())
(destination/'UPLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--control-path',default='/tmp/humanego-absolute-oct28.sock')
    args=parser.parse_args()
    assert sha(BUNDLE/'best.pt')==sha(RUN/'best.pt')
    assert json.loads((BUNDLE/'smoke_local.json').read_text())['status']=='passed'
    assert not any(p.is_symlink() for p in BUNDLE.rglob('*'))
    files=sorted(p for p in BUNDLE.rglob('*') if p.is_file()
                 and '__pycache__' not in p.parts and p.suffix!='.pyc'
                 and p.name not in {'SHA256SUMS.txt','UPLOAD_RECEIPT.json'})
    manifest=BUNDLE/'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(BUNDLE).as_posix()}\n' for p in files))
    destination=REMOTE_ROOT+'/'+NAME
    stage=REMOTE_ROOT+'/.'+NAME+'.incoming_oct28'
    options=['-S',args.control_path,'-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15']
    plan=dict(destination=destination,stage=stage,manifest_sha256=sha(manifest),
              checkpoint_sha256=sha(BUNDLE/'best.pt'),created_at_utc=datetime.now(timezone.utc).isoformat())
    (BASE/'humanego_absolute_upload_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    subprocess.run(['ssh',*options,HOST,'test ! -e '+shlex.quote(destination)],check=True)
    subprocess.run(['rsync','-a','--checksum','--partial','--timeout=120',
                    '--exclude=__pycache__/','--exclude=*.pyc','--exclude=UPLOAD_RECEIPT.json',
                    '-e',shlex.join(['ssh',*options]),str(BUNDLE)+'/',HOST+':'+stage+'/'],check=True)
    command='python3 - '+shlex.join([stage,destination,sha(manifest),sha(BUNDLE/'best.pt')])
    completed=subprocess.run(['ssh',*options,HOST,command],input=VERIFY,text=True,capture_output=True,check=True)
    receipt=json.loads(completed.stdout)
    reports=BASE/'deployment_humanego_absolute_remote_reports'
    reports.mkdir(exist_ok=True)
    (reports/'upload_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
