#!/usr/bin/env python3
"""Verify byte-for-byte copies against the captured remote SHA256 manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
def source_ready(raw,row):
 """Rsync may leave a full-size --partial file before preserving its mtime."""
 try:
  p=raw/row['path'];s=p.stat()
  return p.is_file() and s.st_size==row['bytes'] and s.st_mtime_ns==row['mtime_ns']
 except (FileNotFoundError,NotADirectoryError):return False
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(path,d):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(path)
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--batch',type=Path,default=ROOT/'our_data/policy_data');a.add_argument('--watch',action='store_true');args=a.parse_args()
 batch=args.batch.resolve();m=json.loads((batch/'remote_transfer_manifest.json').read_text());raw=batch/'grasp';rows=m['files'];total=sum(r['bytes'] for r in rows)
 while True:
  ready=[r for r in rows if source_ready(raw,r)]
  ready_names={r['path'] for r in ready};missing=[r['path'] for r in rows if r['path'] not in ready_names]
  state=dict(status='copying' if missing else 'verifying',files_ready=len(ready),files_total=len(rows),bytes_ready=sum(r['bytes'] for r in ready),bytes_total=total,frames_total=m['frames'],episodes_total=len(m['episodes']),missing_files=missing,updated_utc=datetime.now(timezone.utc).isoformat())
  write(batch/'transfer_status.json',state)
  if not missing:break
  if not args.watch:raise SystemExit('Copy still incomplete: '+str(len(missing))+' files')
  time.sleep(30)
 def check(r):
  p=raw/r['path']
  try:
   before=p.stat();h=digest(p);after=p.stat()
  except (FileNotFoundError,NotADirectoryError):return r['path']
  return r['path'] if h!=r['sha256'] or before.st_size!=r['bytes'] or after.st_size!=r['bytes'] or before.st_mtime_ns!=r['mtime_ns'] or after.st_mtime_ns!=r['mtime_ns'] else None
 with ThreadPoolExecutor(max_workers=4) as pool:bad=[x for x in pool.map(check,rows) if x]
 actual={p.relative_to(raw).as_posix() for p in raw.rglob('*') if p.is_file()}
 expected={r['path'] for r in rows};extra=sorted(actual-expected)
 state.update(status='passed' if not bad and not extra else 'failed',all_sha256_verified=not bad,hash_mismatches=bad,unexpected_files=extra,verified_utc=datetime.now(timezone.utc).isoformat())
 write(batch/'transfer_verification.json',state);write(batch/'transfer_status.json',state)
 print(json.dumps({k:v for k,v in state.items() if k!='missing_files'},indent=2))
 if state['status']!='passed':raise SystemExit(1)
if __name__=='__main__':main()
