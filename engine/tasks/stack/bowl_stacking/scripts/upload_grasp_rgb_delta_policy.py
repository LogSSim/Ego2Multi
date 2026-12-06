#!/usr/bin/env python3
"""Upload the RGB delta deployment bundle to a new verified remote directory."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
NAME = 'deploy_act_grasp_nn_v5_zed_rgb_delta_2000'
RUN = BASE / 'nn_v5_zed_rgb_delta_official_2000'
REMOTE_ROOT = '/home/operator/Ego/policy'
HOST = 'operator@example.invalid'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


REMOTE_VERIFY = r'''
from datetime import datetime,timezone
from pathlib import Path,PurePosixPath
import hashlib,json,sys
stage,destination,expected_manifest,expected_checkpoint=sys.argv[1:]
stage,destination=Path(stage),Path(destination)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
assert stage.is_dir() and not destination.exists(),'Destination already exists or staging missing'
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
assert members['best.pt']==expected_checkpoint,'Checkpoint differs from completed training'
config=json.loads((stage/'config.json').read_text())
status=json.loads((stage/'status.json').read_text())
assert status['status']=='complete' and status['epoch']==2000 and status['best_epoch']==1710
assert config['state_dim']==10 and config['action_dim']==10 and config['horizon']==8
assert config['use_depth'] is False and config['use_camera_extrinsics'] is False
assert config['action_encoding']=='current_flange_relative_delta'
stage.rename(destination)
receipt=dict(status='verified',host='example.invalid',user='capture_host',remote_directory=str(destination),
 member_hashes_verified=len(members),best_checkpoint_sha256=expected_checkpoint,
 checksum_manifest_sha256=expected_manifest,completed_training_epochs=2000,best_checkpoint_epoch=1710,
 input='ZED left RGB plus current flange XYZ/rotation6/grasp10',use_depth=False,
 use_camera_extrinsics=False,action_encoding=config['action_encoding'],
 output='decoded absolute base-flange poses and absolute gripper scores',robot_commands_sent=False,
 verified_at_utc=datetime.now(timezone.utc).isoformat())
(destination/'UPLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--control-path', default='/tmp/humanego-delta-upload-oct27.sock')
    args = parser.parse_args()
    bundle = BASE / NAME
    status = json.loads((RUN/'status.json').read_text())
    assert status['status'] == 'complete' and status['best_epoch'] == 1710
    assert json.loads((bundle/'smoke_local.json').read_text())['status'] == 'passed'
    assert sha(bundle/'best.pt') == sha(RUN/'best.pt')
    excluded = {'SHA256SUMS.txt', 'UPLOAD_RECEIPT.json'}
    files = sorted(path for path in bundle.rglob('*') if path.is_file()
                   and '__pycache__' not in path.parts and path.suffix != '.pyc'
                   and path.name not in excluded)
    assert not any(path.is_symlink() for path in bundle.rglob('*'))
    manifest = bundle/'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{sha(path)}  {path.relative_to(bundle).as_posix()}\n' for path in files))
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination = REMOTE_ROOT+'/'+NAME
    stage = REMOTE_ROOT+'/.'+NAME+'.incoming_'+timestamp
    options = ['-o','ControlPath='+args.control_path,'-o','BatchMode=yes',
               '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15']
    plan = dict(destination=destination,stage=stage,ssh_control_path=args.control_path,
                manifest_sha256=sha(manifest),checkpoint_sha256=sha(bundle/'best.pt'))
    (BASE/'rgb_delta_deploy_upload_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    subprocess.run(['ssh',*options,HOST,'test ! -e '+shlex.quote(destination)],check=True)
    subprocess.run(['rsync','-a','--checksum','--partial','--timeout=120',
                    '--exclude=__pycache__/','--exclude=*.pyc','--exclude=UPLOAD_RECEIPT.json',
                    '-e',shlex.join(['ssh',*options]),str(bundle)+'/',HOST+':'+stage+'/'],check=True)
    command = 'python3 - '+shlex.join([stage,destination,sha(manifest),sha(bundle/'best.pt')])
    result = subprocess.run(['ssh',*options,HOST,command],input=REMOTE_VERIFY,
                            text=True,capture_output=True,check=True)
    receipt = json.loads(result.stdout)
    reports = BASE/'deployment_rgb_delta_remote_reports'
    reports.mkdir(exist_ok=True)
    (reports/'upload_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
