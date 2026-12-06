#!/usr/bin/env python3
"""Upload and verify the complete nn_v1 release, without contacting robot APIs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from prepare_oct19_robot_trajectories import sha, write_json

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / 'our_data/20261023'
HOST = 'operator@example.invalid'
CONTROL = '/tmp/humanego-nnv1.sock'
PARENT = '/home/operator/Ego/Process_Ego'


def ssh(code):
    return subprocess.run(['ssh', '-S', CONTROL, '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=12', '-o', 'StrictHostKeyChecking=yes', HOST, 'python3 -'],
        input=code, text=True, capture_output=True, check=True)


def main():
    archive = BATCH / 'replay_upload/nn_v1.zip'
    checksum = archive.with_suffix('.zip.sha256')
    digest = sha(archive)
    assert checksum.read_text().split()[0] == digest
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stage = f'{PARENT}/.nn_v1_upload_{stamp}'
    ssh(f'''from pathlib import Path
parent=Path({PARENT!r}); stage=Path({stage!r})
assert parent.is_dir()
assert not (parent/'nn_v1').exists(), 'Existing nn_v1 will not be overwritten'
assert not (parent/'nn_v1.zip').exists(), 'Existing nn_v1.zip will not be overwritten'
stage.mkdir()
import numpy
print(numpy.__version__)
''')
    subprocess.run(['scp', '-o', f'ControlPath={CONTROL}', '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=12', '-o', 'StrictHostKeyChecking=yes', str(archive), str(checksum),
        f'{HOST}:{stage}/'], check=True)
    result = ssh(f'''from pathlib import Path
import hashlib,json,zipfile,subprocess,sys,os,datetime
parent=Path({PARENT!r}); stage=Path({stage!r}); archive=stage/'nn_v1.zip'
expected={digest!r}
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for item in z.infolist():
  p=Path(item.filename)
  assert p.parts[0]=='nn_v1' and '..' not in p.parts and not p.is_absolute()
  assert (item.external_attr>>16)&0o170000 != 0o120000, 'Unexpected symbolic link'
 z.extractall(stage)
root=stage/'nn_v1'
hashes={{}}
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
 h,rel=line.split('  ',1)
 p=Path(rel)
 assert '..' not in p.parts and not p.is_absolute()
 assert (root/p).is_file() and hashlib.sha256((root/p).read_bytes()).hexdigest()==h, rel
 hashes[rel]=h
actual={{p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}}
assert actual==set(hashes)|{{'SHA256SUMS.txt'}}
manifest=json.loads((root/'manifest.json').read_text())
assert manifest['version']=='nn_v1' and manifest['frames']==286
for rel,row in manifest['files'].items():
 assert hashes[rel]==row['sha256'] and (root/rel).stat().st_size==row['bytes']
loader=[]
for flags in ([],['--raw']):
 p=subprocess.run([sys.executable,str(root/'read_trajectories.py'),*flags],text=True,capture_output=True,check=True)
 loader.append(p.stdout.strip())
assert not (parent/'nn_v1').exists() and not (parent/'nn_v1.zip').exists()
os.rename(root,parent/'nn_v1')
os.rename(archive,parent/'nn_v1.zip')
os.rename(stage/'nn_v1.zip.sha256',parent/'nn_v1.zip.sha256')
stage.rmdir()
receipt=dict(status='passed',host='example.invalid',directory=str(parent/'nn_v1'),
 archive=str(parent/'nn_v1.zip'),archive_sha256=expected,files_verified=len(actual),
 total_frames=286,trajectory_count=2,all_file_sha256_verified=True,zip_crc_verified=True,
 raw_and_smoothed_loader_verified=True,loader_output=loader,
 local_video_full_decode_and_remote_sha256_verified=True,remote_video_decoded=False,
 robot_commands_sent=False,verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(parent/'nn_v1_upload_verification.json').write_text(json.dumps(receipt,indent=2)+'\\n')
print(json.dumps(receipt,indent=2))
''')
    receipt = json.loads(result.stdout)
    write_json(BATCH / 'replay_upload/nn_v1_remote_upload_receipt.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
