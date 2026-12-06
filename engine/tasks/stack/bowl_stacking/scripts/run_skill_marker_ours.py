#!/usr/bin/env python3
"""Preflight and supervise two ours ACTs with current-frame object conditions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lemon_multiview_data import ROOT, write_json
from prepare_skill_marker_ours import VERSIONS

TRAINER=ROOT/'scripts/train_skill_marker_ours.py'
LOGGER=ROOT/'scripts/sync_our_data_act_swanlab.py'
LOGGER_PYTHON=ROOT/'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'


def now():
    return datetime.now(timezone.utc).isoformat()


def command(root,mode,output,batch,epochs,check=False):
    role='head' if mode=='head_marker' else 'fix'
    result=[sys.executable,'-u',str(TRAINER),'--source',str(root/mode/'episodes'),
        '--output',str(output),'--epochs',str(epochs),'--batch-size',str(batch),'--workers','2',
        '--device','cuda:0','--target-version',VERSIONS[mode],'--use-depth','--allow-offline-observations',
        '--camera-names',role+'_left',role+'_right','--split-counts','48','1','1',
        '--split-file',str(root/mode/'split.json'),'--checkpoint-every','10',
        '--backbone-weights',str(Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')]
    if check:result+=['--check-only','--benchmark-batches','32','64']
    elif (output/'last.pt').exists():result.append('--resume')
    return result


def launch(arguments,log,environment):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as stream:
        return subprocess.Popen(arguments,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT)


def train_one(root,mode,batch,epochs,environment):
    run=root/'runs'/mode;run.mkdir(parents=True,exist_ok=True)
    job_path=run/'job.json'
    job=dict(name=mode,phase='starting',supervisor_pid=os.getpid(),started_utc=now(),
        epochs=epochs,swanlab_step_unit='epoch',batch_size=batch,split_counts=[48,1,1],
        input_reference_frame='desk_marker' if mode=='head_marker' else 'robot_base',
        output_reference_frame='desk_marker' if mode=='head_marker' else 'robot_base',
        variant='ours',state_dim=36,object_reference_frame='desk_marker',
        object_conditions='lemon XYZ3 + ring XYZ3 + validity2, same frame',
        actual_robot_commands_sent=False)
    previous=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
    if previous.get('status')=='complete':return dict(job,phase='complete',reused=True)
    args=command(root,mode,run,batch,epochs)
    history_path=run/'epochs.jsonl'
    history_before=history_path.stat().st_mtime_ns if history_path.exists() else None
    resuming='--resume' in args
    process=launch(args,run/'training.log',environment)
    job.update(phase='training',training_pid=process.pid,command=args)
    write_json(job_path,job)
    logger=None;launches=0;last_launch=-1000.
    while process.poll() is None:
        # Resume restores the checkpoint's history before appending new epochs.
        # Wait for that rewrite so the logger never tails a file being rolled back.
        history_ready=not resuming or (history_path.exists() and history_path.stat().st_mtime_ns!=history_before)
        if history_ready and (run/'config.json').is_file() and (logger is None or logger.poll() is not None) and launches<3 and time.monotonic()-last_launch>60:
            logger_args=[str(LOGGER_PYTHON),'-u',str(LOGGER),'--run',str(run),
                '--project','HumanEgo','--name',mode+'_ours_targets_1112_50_2000ep','--poll-seconds','5']
            logger=launch(logger_args,run/'swanlab.log',environment)
            launches+=1;last_launch=time.monotonic()
            job.update(swanlab_pid=logger.pid,swanlab_command=logger_args,logger_launches=launches)
            write_json(job_path,job)
        time.sleep(5)
    if process.returncode:
        if logger is not None and logger.poll() is None:logger.terminate()
        job.update(phase='failed',exit_code=process.returncode,stopped_utc=now())
        write_json(job_path,job)
        raise subprocess.CalledProcessError(process.returncode,args)
    status=json.loads((run/'status.json').read_text())
    if status['status']!='complete' or status['epoch']!=epochs:raise RuntimeError('Trainer exited without completing the schedule')
    job.update(phase='complete',completed_utc=now(),best_epoch=status['best_epoch'])
    write_json(job_path,job)
    if logger is not None:
        try:logger.wait(timeout=180)
        except subprocess.TimeoutExpired:pass
    return job


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=2000)
    args=parser.parse_args();root=args.root.resolve()
    lock=(root/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(phase='waiting_for_preparation',supervisor_pid=os.getpid(),started_utc=now(),
        epochs=args.epochs,names=list(VERSIONS),split_counts=[48,1,1],swanlab_step_unit='epoch')
    status_path=root/'training_status.json';write_json(status_path,state)
    while True:
        reports=[json.loads((root/mode/'preparation_report.json').read_text()) if (root/mode/'preparation_report.json').exists() else {} for mode in VERSIONS]
        if any(report.get('failures') for report in reports):raise RuntimeError('Dataset preparation failed; inspect per-model preparation report')
        if all(report.get('status')=='passed' for report in reports):break
        time.sleep(5)
    if any(len(report['episodes'])!=50 or report['total_frames']!=7740 for report in reports):
        raise ValueError('Expected 50 recordings / 7740 frames per camera')
    splits=[json.loads((root/mode/'split.json').read_text()) for mode in VERSIONS]
    if splits[0]!=splits[1]:raise ValueError('Both runs must hold out the same recordings')
    environment=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    state.update(phase='preflight',preflight_started_utc=now());write_json(status_path,state)
    batches={};benchmarks={}
    for mode in VERSIONS:
        out=root/mode/'preflight';out.mkdir(exist_ok=True)
        with (out/'preflight.log').open('ab') as log:
            subprocess.run(command(root,mode,out,32,args.epochs,check=True),cwd=ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        verification=json.loads((out/'verification.json').read_text())
        if not (verification['passed'] and verification['depth_loaded'] and
                verification['gradient_l1']['depth_encoder']>0 and verification['gradient_l1']['camera_extrinsic_input']>0 and
                verification['gradient_l1']['object_position_input']>0 and verification['gradient_l1']['object_validity_input']>0):
            raise RuntimeError('RGB-D/extrinsic/object gradient preflight failed')
        safe=[row for row in verification['benchmarks'] if row['passed'] and row['peak_cuda_allocated_bytes']<7*2**30]
        if not safe:raise RuntimeError('No safe batch size for two concurrent ACTs')
        selected=max(safe,key=lambda row:row['batch_size']);batches[mode]=selected['batch_size'];benchmarks[mode]=selected
        state.update(batches=batches,benchmarks=benchmarks);write_json(status_path,state)
    state.update(phase='training',concurrent_runs=2,training_started_utc=now());write_json(status_path,state)
    results=[];failures=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(train_one,root,mode,batches[mode],args.epochs,environment):mode for mode in VERSIONS}
        for future in as_completed(futures):
            try:results.append(future.result())
            except Exception as error:failures.append(dict(mode=futures[future],error=repr(error)))
            state.update(runs=results,failures=failures);write_json(status_path,state)
    state.update(phase='failed' if failures else 'complete',completed_utc=now());write_json(status_path,state)
    if failures:raise RuntimeError(failures)


if __name__=='__main__':
    try:main()
    except Exception as error:
        if '--root' in sys.argv:
            path=Path(sys.argv[sys.argv.index('--root')+1])/'training_status.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            state.update(phase='failed',error=repr(error),stopped_utc=now());write_json(path,state)
        raise
