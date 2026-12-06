#!/usr/bin/env python3
"""Keep disjoint, resumable grasp copy jobs alive, then verify every byte."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];BATCH=ROOT/'our_data/policy_data'
SOCKETS=['/tmp/humanego-grasp.sock','/tmp/humanego-grasp-fast.sock','/tmp/humanego-grasp-2.sock','/tmp/humanego-grasp-3.sock']
def source_ready(row):
 try:
  p=BATCH/'grasp'/row['path'];s=p.stat()
  return p.is_file() and s.st_size==row['bytes'] and s.st_mtime_ns==row['mtime_ns']
 except (FileNotFoundError,NotADirectoryError):return False
def running(i):
 needle=f'--files-from=our_data/policy_data/transfer_shard_{i}.txt'
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:parts=(p/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
  if parts and Path(os.fsdecode(parts[0])).name=='rsync' and needle.encode() in parts:return True
 return False

def main():
 manifest=json.loads((BATCH/'remote_transfer_manifest.json').read_text());rows=manifest['files'];attempts=[0]*4;children={}
 while True:
  pending=[r for r in rows if not source_ready(r)]
  if not pending:break
  for i in range(4):
   shard=set((BATCH/f'transfer_shard_{i}.txt').read_text().splitlines())
   if not any(r['path'] in shard for r in pending) or running(i):continue
   if attempts[i]>=6:raise RuntimeError(f'Transfer shard {i} failed repeatedly; inspect logs')
   attempts[i]+=1;print('Resuming shard',i,'attempt',attempts[i],flush=True)
   command=['rsync','-az','--modify-window=-1','--compress-choice=zlib','--compress-level=3','--partial','--timeout=180','--info=progress2',f'--files-from=our_data/policy_data/transfer_shard_{i}.txt','-e',f'ssh -S {SOCKETS[i]} -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15','operator@example.invalid:/home/operator/Ego/collect_data/policy_data/grasp/','our_data/policy_data/grasp/']
   log=(BATCH/f'logs/transfer_shard_{i}.log').open('ab');children[i]=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True);log.close()
  for child in children.values():child.poll()
  time.sleep(20)
 print('All expected file sizes and source mtimes present; awaiting final SHA256 verification.',flush=True)
 # A separate verifier owns transfer_status.json and transfer_verification.json.
 while not (BATCH/'transfer_verification.json').is_file():time.sleep(10)
 result=json.loads((BATCH/'transfer_verification.json').read_text())
 if result['status']!='passed':raise RuntimeError('Final transfer verification failed: '+str(result.get('hash_mismatches')))
 print('All source hashes verified. Transfer complete.',flush=True)
if __name__=='__main__':main()
