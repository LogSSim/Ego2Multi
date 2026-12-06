#!/usr/bin/env python3
"""Resume fix_robot alone after head_marker has finished its training."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from lemon_multiview_data import ROOT, write_json
from run_skill_marker_ours import command, launch, now, LOGGER, LOGGER_PYTHON


def load(path):
    return json.loads(path.read_text())


def main(args):
    root=args.root.resolve();run=root/'runs/fix_robot'
    lock=(root/'training.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed=load(root/'runs/head_marker/status.json')
    if completed['status']!='complete' or completed['epoch']!=args.epochs:
        raise ValueError('Finish head_marker before resuming fix_robot')
    previous=load(run/'status.json')
    if previous['status']!='paused':raise ValueError('Expected a paused fix checkpoint')
    epoch=previous['restart_checkpoint_epoch']
    if not (run/'last.pt').exists() or args.epochs<=epoch:
        raise ValueError('A restartable checkpoint below the requested final epoch is required')
    segment=f'bs{args.batch_size}_from{epoch}'
    environment=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    state=dict(phase='preflight',supervisor_pid=os.getpid(),started_utc=now(),
        names=['fix_robot'],completed_names=['head_marker'],paused_names=[],epochs=args.epochs,
        batches=dict(fix_robot=args.batch_size),concurrent_runs=1,
        resumed_from_checkpoint_epoch=epoch,swanlab_step_unit='epoch')
    status_path=root/'training_status.json';write_json(status_path,state)
    pipeline=load(root/'pipeline_status.json')
    pipeline.update(phase='fix_only_preflight',pipeline_pid=os.getpid(),
        active_runs=['fix_robot'],completed_runs=['head_marker'],paused_runs=[],training_queued=False,
        updated_utc=now(),training_override='fix_batch_override.json')
    write_json(root/'pipeline_status.json',pipeline)
    override=dict(request='Resume fix_robot with batch 128 after head_marker completed',
        requested_batch_size=args.batch_size,epochs=args.epochs,
        resumed_fix_checkpoint_epoch=epoch,completed_head_epoch=completed['epoch'],
        supervisor_pid=os.getpid(),created_utc=now(),swanlab_segment=segment,
        head_training_complete=True,head_best_epoch=completed['best_epoch'])
    write_json(root/'fix_batch_override.json',override)
    arguments=command(root,'fix_robot',run,args.batch_size,args.epochs)
    verification_args=arguments+['--check-only','--benchmark-batches',str(args.batch_size)]
    with (root/'fix_bs128_preflight.log').open('ab') as log:
        subprocess.run(verification_args,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    verification=load(run/'verification.json')
    benchmark=verification['benchmarks'][-1]
    required=['depth_encoder','camera_extrinsic_input','object_position_input','object_validity_input']
    if not (verification['passed'] and verification['resumed_checkpoint_epoch']==epoch
            and benchmark['passed'] and benchmark['batch_size']==args.batch_size
            and all(benchmark['gradient_l1'][key]>0 for key in required)):
        raise RuntimeError('Fix continuation preflight failed')
    write_json(root/'fix_bs128_verification.json',verification)
    state.update(phase='training',training_started_utc=now(),benchmark=benchmark)
    write_json(status_path,state)
    history=run/'epochs.jsonl';history_before=history.stat().st_mtime_ns
    process=launch(arguments,run/'training.log',environment)
    job=load(run/'job.json')
    job.update(phase='training',supervisor_pid=os.getpid(),training_pid=process.pid,
        command=arguments,batch_size=args.batch_size,epochs=args.epochs,
        resumed_from_checkpoint_epoch=epoch,resumed_utc=now(),swanlab_segment=segment)
    job.pop('swanlab_pid',None);job.pop('swanlab_command',None)
    write_json(run/'job.json',job)
    pipeline.update(phase='training_fix_only',updated_utc=now())
    write_json(root/'pipeline_status.json',pipeline)
    logger=None;attempts=0;last_attempt=-1000.
    while process.poll() is None:
        # The trainer rolls history back to the exact saved optimizer epoch.
        ready=history.stat().st_mtime_ns!=history_before
        if ready and (logger is None or logger.poll() is not None) and attempts<3 and time.monotonic()-last_attempt>60:
            logger_args=[str(LOGGER_PYTHON),'-u',str(LOGGER),'--run',str(run),
                '--project','HumanEgo','--name',f'fix_robot_ours_targets_bs{args.batch_size}_1112_50_2000ep',
                '--segment',segment,'--start-epoch',str(epoch+1),'--poll-seconds','5']
            logger=launch(logger_args,run/'swanlab_bs128.log',environment)
            attempts+=1;last_attempt=time.monotonic()
            job.update(swanlab_pid=logger.pid,swanlab_command=logger_args,logger_launches=attempts)
            job.update(swanlab_log=str(run/'swanlab_bs128.log'),
                swanlab_receipt=str(root/'runs/swanlab_logging/runs/fix_robot/segments'/segment/'sync_receipt.json'))
            write_json(run/'job.json',job)
        time.sleep(2)
    if process.returncode:
        job.update(phase='failed',exit_code=process.returncode,stopped_utc=now())
        write_json(run/'job.json',job)
        if logger is not None and logger.poll() is None:logger.terminate()
        raise subprocess.CalledProcessError(process.returncode,arguments)
    final=load(run/'status.json')
    if final['status']!='complete' or final['epoch']!=args.epochs:
        raise RuntimeError('Fix exited without completing the requested schedule')
    job.update(phase='complete',completed_utc=now(),best_epoch=final['best_epoch'])
    write_json(run/'job.json',job)
    if logger is not None:
        try:logger.wait(timeout=180)
        except subprocess.TimeoutExpired:pass
    state.update(phase='complete',completed_names=['head_marker','fix_robot'],completed_utc=now())
    write_json(status_path,state)
    pipeline.update(phase=state['phase'],active_runs=[],completed_runs=['head_marker','fix_robot'],updated_utc=now())
    write_json(root/'pipeline_status.json',pipeline)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--epochs',type=int,default=2000)
    args=parser.parse_args()
    if args.batch_size<1 or args.epochs<1:parser.error('batch-size and epochs must be positive')
    try:main(args)
    except Exception as error:
        path=args.root/'training_status.json'
        state=load(path) if path.exists() else {}
        state.update(phase='failed',error=repr(error),stopped_utc=now());write_json(path,state)
        path=args.root/'pipeline_status.json'
        state=load(path) if path.exists() else {}
        state.update(phase='failed',error=repr(error),stopped_utc=now());write_json(path,state)
        raise
