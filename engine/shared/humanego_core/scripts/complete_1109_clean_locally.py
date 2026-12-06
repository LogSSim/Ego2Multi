#!/usr/bin/env python3
"""Finish original HumanEgo products locally after trajectory GPU workers exit."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'our_data/1109_10_demos_processed'

def complete(p,n):
 f=p/'report.json'
 if not f.is_file():return False
 d=json.loads(f.read_text())
 return d.get('status')=='complete' and d.get('frames_processed')==n and (p/'comparison.mp4').is_file() and (p/'metadata.json').is_file() and all((p/'frames'/f'{i:06d}'/f).is_file() for i in range(n) for f in ['rgb_WoArm.png','mask_arm.png','mask_arm_dilated.png','quality.json'])

def write(x):
 p=OUT/'local_clean_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)

def main():
 pid=int((OUT/'processing.pid').read_text());write(dict(status='waiting_for_local_trajectory_gpu',pid=pid))
 while '--start-now' not in sys.argv and Path(f'/proc/{pid}/cmdline').is_file():
  try:
   if b'process_lemon_marker_batch.py' not in Path(f'/proc/{pid}/cmdline').read_bytes():break
  except FileNotFoundError:break
  time.sleep(20)
 rows=json.loads((OUT/'intake/inventory.json').read_text())['episodes'];done=[];errors=[]
 for e in rows:
  name=e['episode'];n=e['committed_frames'];src=OUT/'processing/episodes'/name/'converted'/name
  for role in ['head','fix']:
   local=OUT/'original_humanego_local'/name/role;remote=OUT/'original_humanego'/name/role
   if complete(remote,n) or complete(local,n):done.append(name+'/'+role);continue
   if not (src/'conversion_report.json').is_file():errors.append(name+'/'+role+': missing converted capture');continue
   cmd=[str(ROOT/'preours/.egoforce_env/bin/python'),'-u',str(ROOT/'scripts/preprocess_original_humanego_capture.py'),'--source-episode',str(src),'--output',str(local),'--camera',role,'--device','cuda','--resume']
   write(dict(status='running',current=name+'/'+role,complete=done,errors=errors));print('START',name,role,flush=True)
   log=OUT/'local_clean_logs'/f'{name}_{role}.log';log.parent.mkdir(exist_ok=True)
   with log.open('a') as f:p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   if p.returncode or not complete(local,n):errors.append(name+'/'+role+': see '+str(log))
   else:done.append(name+'/'+role)
   write(dict(status='running',current=name+'/'+role,complete=done,errors=errors))
 write(dict(status='complete' if len(done)==20 else 'partial',complete=done,errors=errors));print('DONE',len(done),'errors',errors,flush=True)
if __name__=='__main__':main()
