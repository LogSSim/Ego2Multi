#!/usr/bin/env python3
"""Transfer an existing release using authenticated SSH, then verify all members."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess
import uuid

REMOTE_SCRIPT = r'''
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import hashlib,json,shutil,stat,sys,zipfile
part,expected,root_name,archive_name=sys.argv[1:]
part=Path(part);actual=hashlib.sha256(part.read_bytes()).hexdigest()
assert actual==expected,'Archive hash mismatch'
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
base=part.parent;target=base/root_name;archive=base/archive_name
if target.exists():target=base/(root_name+'_'+stamp)
assert not target.exists()
if archive.exists():
 if hashlib.sha256(archive.read_bytes()).hexdigest()==expected:part.unlink()
 else:
  archive=base/(Path(archive_name).stem+'_'+stamp+'.zip')
  assert not archive.exists();part.rename(archive)
else:part.rename(archive)
target.mkdir()
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 names=set()
 for info in z.infolist():
  p=PurePosixPath(info.filename)
  assert not p.is_absolute() and '..' not in p.parts and p.parts[0]==root_name
  assert not stat.S_ISLNK(info.external_attr>>16) and info.filename not in names
  names.add(info.filename);rel=p.relative_to(root_name)
  if not rel.parts:continue
  out=target.joinpath(*rel.parts)
  if info.is_dir():out.mkdir(parents=True,exist_ok=True)
  else:
   out.parent.mkdir(parents=True,exist_ok=True)
   with z.open(info) as src,out.open('xb') as dst:shutil.copyfileobj(src,dst)
checks=[]
for line in (target/'SHA256SUMS.txt').read_text().splitlines():
 digest,rel=line.split('  ',1);p=PurePosixPath(rel)
 assert not p.is_absolute() and '..' not in p.parts
 assert hashlib.sha256(target.joinpath(*p.parts).read_bytes()).hexdigest()==digest,rel
 checks.append(rel)
actual_files={p.relative_to(target).as_posix() for p in target.rglob('*') if p.is_file()}
assert set(checks)==actual_files-{'SHA256SUMS.txt'}
receipt=dict(status='verified',host='example.invalid',user='capture_host',remote_directory=str(target),
 remote_archive=str(archive),archive_sha256=actual,archive_bytes=archive.stat().st_size,
 crc_verified=True,member_hashes_verified=len(checks),verified_at_utc=datetime.now(timezone.utc).isoformat())
(target/'UPLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('root_name')
    parser.add_argument('--destination', default='/home/operator/Ego/Process_Ego')
    parser.add_argument('--control-path', default='/tmp/humanego-v5-upload/ssh.sock')
    args = parser.parse_args()
    archive = args.archive.resolve()
    host = 'operator@example.invalid'
    options = ['-o', 'ControlPath=' + args.control_path, '-o', 'BatchMode=yes',
               '-o', 'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes']
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    part = args.destination + '/.' + archive.name + '.' + uuid.uuid4().hex[:10] + '.part'
    subprocess.run(['ssh', *options, host, 'mkdir -p ' + shlex.quote(args.destination)], check=True)
    subprocess.run(['scp', *options, str(archive), host + ':' + part], check=True)
    command = 'python3 - ' + ' '.join(shlex.quote(x) for x in (part, digest, args.root_name, archive.name))
    result = subprocess.run(['ssh', *options, host, command], input=REMOTE_SCRIPT,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    receipt = json.loads(result.stdout)
    archive.with_suffix('.upload_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
