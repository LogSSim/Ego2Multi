#!/usr/bin/env python3
"""Upload and hash-verify the completed stereo RGB-D inference release."""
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
NAME = 'deploy_act_grasp_nn_v5_humanego_dual_rgbd_2000'
BUNDLE = BASE / NAME
HOST = 'operator@example.invalid'
REMOTE_ROOT = '/home/operator/Ego/policy'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


VERIFY = r'''
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib, json, sys
stage, destination, expected_manifest, expected_checkpoint = sys.argv[1:]
stage, destination = Path(stage), Path(destination)
def sha(p):
 with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
assert stage.is_dir() and not destination.exists()
assert sha(stage/'SHA256SUMS.txt') == expected_manifest
members = {}
for line in (stage/'SHA256SUMS.txt').read_text().splitlines():
 digest, name = line.split('  ', 1)
 relative = PurePosixPath(name)
 assert not relative.is_absolute() and '..' not in relative.parts and name not in members
 path = stage.joinpath(*relative.parts)
 assert path.is_file() and not path.is_symlink() and sha(path) == digest, name
 members[name] = digest
assert members['best.pt'] == expected_checkpoint
status = json.loads((stage/'status.json').read_text())
metadata = json.loads((stage/'package_metadata.json').read_text())
assert status['status'] == 'complete' and status['epoch'] == 2000 and status['best_epoch'] == 1965
assert metadata['action_encoding'] == 'absolute_base_flange'
assert metadata['use_depth'] and metadata['state_dim'] == 28 and metadata['horizon'] == 8
assert metadata['camera_names'] == ['zed_left', 'zed_right']
assert (stage/'policy.py').is_file() and (stage/'infer.py').is_file()
stage.rename(destination)
receipt = dict(status='verified', remote_directory=str(destination), checkpoint_epoch=1965,
 training_epochs=2000, checkpoint_sha256=expected_checkpoint, manifest_sha256=expected_manifest,
 member_hashes_verified=len(members), camera_names=metadata['camera_names'],
 action_encoding=metadata['action_encoding'], verified_at_utc=datetime.now(timezone.utc).isoformat(),
 hardware_connections=0, robot_commands_sent=False)
(destination/'UPLOAD_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--control-path', default='/tmp/humanego-dual-rgbd-oct30.sock')
    args = parser.parse_args()
    assert sha(BUNDLE / 'best.pt') == sha(BASE / 'nn_v5_humanego_dual_rgbd_2000/best.pt')
    assert (BUNDLE / 'policy.py').is_file() and (BUNDLE / 'infer.py').is_file()
    files = sorted(p for p in BUNDLE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
                   and p.suffix != '.pyc' and p.name not in {'SHA256SUMS.txt', 'UPLOAD_RECEIPT.json'})
    assert not any(p.is_symlink() for p in files)
    manifest = BUNDLE / 'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(BUNDLE).as_posix()}\n' for p in files))
    destination = REMOTE_ROOT + '/' + NAME
    stage = REMOTE_ROOT + '/.' + NAME + '.incoming_oct30'
    options = ['-S', args.control_path, '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
               '-o', 'ConnectTimeout=15']
    subprocess.run(['ssh', *options, HOST, 'test ! -e ' + shlex.quote(destination)], check=True)
    subprocess.run(['rsync', '-a', '--checksum', '--partial', '--timeout=120',
        '--exclude=__pycache__/', '--exclude=*.pyc', '--exclude=UPLOAD_RECEIPT.json',
        '-e', shlex.join(['ssh', *options]), str(BUNDLE)+'/', HOST+':'+stage+'/'], check=True)
    result = subprocess.run(['ssh', *options, HOST,
        shlex.quote(REMOTE_ROOT+'/.venv/bin/python')+' - '+shlex.join([stage, destination, sha(manifest), sha(BUNDLE/'best.pt')])],
        input=VERIFY, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f'Remote release verification failed:\n{result.stdout}\n{result.stderr}')
    receipt = json.loads(result.stdout)
    reports = BASE / 'deployment_humanego_dual_rgbd_remote_reports'
    reports.mkdir(exist_ok=True)
    (reports/'upload_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
