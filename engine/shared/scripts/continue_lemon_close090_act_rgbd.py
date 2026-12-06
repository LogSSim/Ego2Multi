#!/usr/bin/env python3
"""Resume the verified marker RGB-D ACT run to 2k epoch steps, with cloud logging."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare_lemon_close090_act_rgbd import ROOT,OUTPUT
from run_lemon_close090_act_rgbd import report_plot
from train_our_data_act import json_write

LOGGER_PYTHON=ROOT/'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
LOGGER=ROOT/'scripts/sync_our_data_act_swanlab.py'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=OUTPUT/'runs/head_rgbd_marker_2000ep')
    args=parser.parse_args();run=args.run
    lock=(run/'continuation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior=json.loads((run/'job.json').read_text())
    command=prior['training_command']
    command[command.index('--epochs')+1]='2000'
    command[command.index('--output')+1]=str(run)
    if '--resume' not in command:command.append('--resume')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    job=dict(prior,phase='resuming',epochs=2000,requested_swanlab_steps=2000,swanlab_step_unit='epoch',
             optimizer_updates_per_epoch=44,planned_optimizer_updates=88000,
             supervisor_pid=os.getpid(),run_directory=str(run),training_command=command,
             continuation_started_utc=datetime.now(timezone.utc).isoformat())
    json_write(run/'job.json',job)
    logger=None;logger_attempts=0;last_logger_launch=-1000.
    try:
        with (run/'training.log').open('a') as log:
            training=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            job.update(training_pid=training.pid);json_write(run/'job.json',job)
            while training.poll() is None:
                config=json.loads((run/'config.json').read_text())
                history=(run/'epochs.jsonl').read_text().splitlines()
                fresh=config['epochs']==2000 and history and json.loads(history[-1])['epoch']>job['resume_checkpoint_epoch']
                if fresh and (logger is None or logger.poll() is not None) and logger_attempts<3 and time.monotonic()-last_logger_launch>60:
                    logger_command=[str(LOGGER_PYTHON),'-u',str(LOGGER),'--run',str(run),'--project','HumanEgo',
                        '--name','ACT-lemon-close090-head-RGBD-marker-pose-2000ep-20261110','--poll-seconds','5']
                    with (run/'swanlab.log').open('a') as logger_log:
                        logger=subprocess.Popen(logger_command,cwd=ROOT,env=env,stdout=logger_log,stderr=subprocess.STDOUT)
                    logger_attempts+=1;last_logger_launch=time.monotonic()
                    job.update(phase='training',swanlab_pid=logger.pid,swanlab_command=logger_command,
                               swanlab_launch_attempts=logger_attempts);json_write(run/'job.json',job)
                time.sleep(5)
        if training.returncode:raise subprocess.CalledProcessError(training.returncode,command)
        assert json.loads((run/'status.json').read_text())['status']=='complete'
        report_plot(run)
        with (run/'analysis.log').open('w') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/analyze_lemon_close090_act_rgbd.py'),'--run',str(run)],
                           cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        job.update(phase='complete',training_completed=True,exit_code=0,
                   completed_utc=datetime.now(timezone.utc).isoformat());json_write(run/'job.json',job)
        if logger is not None:logger.wait(timeout=180)
    except Exception as error:
        job.update(phase='failed',error=repr(error),stopped_utc=datetime.now(timezone.utc).isoformat())
        json_write(run/'job.json',job);raise


if __name__=='__main__':main()
