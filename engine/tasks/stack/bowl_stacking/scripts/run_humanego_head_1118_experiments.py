#!/usr/bin/env python3
"""Prepare all captures, gate on complete 1118 processing, then train both ICT variants."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from new_skill_1118_remote_runtime import write, sha

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--existing-preparation-pid',type=int)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    out=Path(config['output']);assert out.resolve()==out and out.is_relative_to('/opt/ego2multi/workspace/others/humanego')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'experiments.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()));lock.flush()
    processes={}
    def status(phase,**more):
        runs={}
        for variant in config['gpus']:
            p=out/'runs'/variant/'status.json'
            if p.exists():runs[variant]=json.loads(p.read_text())
        prep=Path(config['prepared'])/'preparation_status.json'
        write(out/'pipeline_status.json',dict(phase=phase,pid=os.getpid(),variants=runs,
            preparation=json.loads(prep.read_text()) if prep.exists() else None,
            child_pids={k:p.pid for k,p in processes.items()},updated_utc=datetime.now(timezone.utc).isoformat(),**more))
    def launch(name,script,extra,physical_gpu=None):
        log_path=out/'logs'/f'{name}.log';log_path.parent.mkdir(exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        if physical_gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(physical_gpu)
        argv=[sys.executable,'-u',str(ROOT/'scripts'/script),'--config',str(args.config),*extra]
        with log_path.open('ab',buffering=0) as log:
            process=subprocess.Popen(argv,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        processes[name]=process
        write(out/'jobs'/f'{name}.json',dict(pid=process.pid,argv=argv,log=str(log_path),physical_gpu=physical_gpu))
        return process
    try:
        source_files=['run_humanego_head_1118_experiments.py','prepare_humanego_head_1118.py',
                      'humanego_head_1118_data.py','train_humanego_head_1118.py','validate_humanego_head_1118.py']
        identity=dict(config=config,sources={p:sha(ROOT/'scripts'/p) for p in source_files})
        path=out/'implementation.json'
        if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Changed experiment source/configuration')
        write(path,identity);status('preparing_HEAD_left_dataset')
        if args.existing_preparation_pid:
            prepared_status=Path(config['prepared'])/'preparation_status.json'
            while not prepared_status.exists() or json.loads(prepared_status.read_text())['status']!='complete':
                process_path=Path(f'/proc/{args.existing_preparation_pid}/cmdline')
                if not process_path.exists() or b'prepare_humanego_head_1118.py' not in process_path.read_bytes():
                    raise RuntimeError('Existing HEAD preparation process ended without completing')
                status('preparing_HEAD_left_dataset',existing_preparation_pid=args.existing_preparation_pid);time.sleep(10)
        else:
            process=launch('preparation','prepare_humanego_head_1118.py',[])
            while process.poll() is None:status('preparing_HEAD_left_dataset');time.sleep(10)
            if process.returncode:raise RuntimeError('HEAD dataset preparation failed; inspect logs/preparation.log')
        while True:
            intake=Path(config['processed'])/'validation.json'
            if intake.exists():
                validation=json.loads(intake.read_text())
                if validation['status']=='passed' and validation['camera_episodes']==100:break
            previous=json.loads((Path(config['processed'])/'status.json').read_text())
            if previous['phase'] in ['failed','complete_with_failures']:raise RuntimeError('1118 preprocessing did not pass')
            status('waiting_for_all_100_processed_sequences',completed=previous['completed_camera_episodes']);time.sleep(10)
        process=launch('dataset_validation','validate_humanego_head_1118.py',[])
        while process.poll() is None:status('validating_left_images_and_both_coordinate_targets');time.sleep(10)
        if process.returncode:raise RuntimeError('Prepared input/coordinate validation failed')
        preflights={variant:launch('preflight_'+variant,'train_humanego_head_1118.py',
                     ['--variant',variant,'--smoke'],gpu) for variant,gpu in config['gpus'].items()}
        while any(p.poll() is None for p in preflights.values()):status('training_preflight');time.sleep(10)
        for variant,process in preflights.items():
            report=out/'preflight'/variant/'preflight.json'
            if process.returncode or not report.exists() or json.loads(report.read_text())['status']!='passed':
                raise RuntimeError('Training preflight failed: '+variant)
        trainers={variant:launch('train_'+variant,'train_humanego_head_1118.py',['--variant',variant],gpu)
                  for variant,gpu in config['gpus'].items()}
        while any(p.poll() is None for p in trainers.values()):status('training');time.sleep(10)
        for variant,process in trainers.items():
            report=json.loads((out/'runs'/variant/'status.json').read_text())
            if process.returncode or report['status']!='complete':raise RuntimeError('Training failed: '+variant)
        status('complete')
    except Exception as error:
        status('failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
