#!/usr/bin/env python3
"""Extract causal object conditions, export ours datasets, then train two ACTs.

Vision runs in a separate process and releases its GPU allocation before either
training preflight starts. CPU exports overlap the next recording's vision work.
All source data and the previous normal models remain read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from lemon_multiview_data import ROOT, sha, write_json

SOURCE_FILES = (
    'run_skill_marker_ours_pipeline.py', 'run_skill_marker_ours.py',
    'extract_skill_marker_conditions.py', 'segment_pickplace_targets.py',
    'prepare_skill_marker_ours.py', 'prepare_lemon_fix_robot.py',
    'train_skill_marker_ours.py', 'act_rgb_standard_policy.py',
    'act_rgbd_standard_policy.py', 'train_our_data_act.py',
    'sync_our_data_act_swanlab.py', 'lemon_multiview_data.py',
)


def now():
    return datetime.now(timezone.utc).isoformat()


def extraction(args):
    from extract_skill_marker_conditions import ObjectPositionEstimator, episode
    from prepare_skill_marker_ours import prepare_one

    names = sorted(p.name for p in (args.source/'converted').glob('episode_*') if p.is_dir())
    if len(names) != 50:
        raise ValueError('Expected all 50 transferred recordings')
    cal = dict(data=json.loads(args.calibration.read_text()), sha256=sha(args.calibration))
    state = dict(phase='extracting',started_utc=now(),pid=os.getpid(),
                 total_episodes=50,total_frames=7740,completed_episodes=0,
                 completed_frames=0,valid_counts=dict(head=[0,0],fix=[0,0]),
                 exported_camera_episodes=0)
    progress = args.root/'condition_status.json'
    write_json(progress,state)
    estimator = ObjectPositionEstimator('cuda:0')
    exports = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name in names:
            receipts = episode(args.source,args.root/'conditions',name,estimator,workers=2)
            for mode in ('head_marker','fix_robot'):
                exports.append(pool.submit(prepare_one,args.source,args.root/mode,name,mode,
                    {} if mode=='head_marker' else cal,args.root/'conditions'))
            # Surface export errors while GPU extraction is still running.
            for future in exports:
                if future.done():future.result()
            state['completed_episodes'] += 1
            state['completed_frames'] += receipts[0]['frames']
            for receipt in receipts:
                counts = state['valid_counts'][receipt['camera_role']]
                state['valid_counts'][receipt['camera_role']] = [a+b for a,b in zip(counts,receipt['valid_counts'])]
            state.update(last_episode=name,updated_utc=now(),
                         exported_camera_episodes=sum(future.done() for future in exports))
            write_json(progress,state)
            print(json.dumps(state),flush=True)
        for future in exports:future.result()
    if state['completed_frames'] != 7740:
        raise ValueError('Transferred recording frame count changed')
    state.update(phase='complete',completed_utc=now(),exported_camera_episodes=len(exports))
    write_json(progress,state)


def run_logged(command,log,environment):
    with log.open('ab') as stream:
        subprocess.run(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def pipeline(args):
    args.root.mkdir(parents=True,exist_ok=True)
    lock=(args.root/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code = {name:sha(ROOT/'scripts'/name) for name in SOURCE_FILES}
    config = dict(source=str(args.source),root=str(args.root),epochs=args.epochs,
        calibration_sha256=sha(args.calibration),source_code_sha256=code,
        variant='ours',state_dim=36,split_counts=[48,1,1],
        outputs=dict(head_marker='desk_marker grasp centre',fix_robot='robot_base flange'),
        objects='same-frame marker-frame lemon XYZ3 + ring XYZ3 + validity2',
        training_cameras=dict(head_marker='head stereo RGB-D',fix_robot='fixed stereo RGB-D'),
        deployment_camera_role='fix',swanlab_project='HumanEgo')
    config_path=args.root/'pipeline_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Pipeline configuration or source changed; inspect before resuming')
    write_json(config_path,config)
    snapshot=args.root/'pipeline_source_snapshot';snapshot.mkdir(exist_ok=True)
    for name in SOURCE_FILES:shutil.copy2(ROOT/'scripts'/name,snapshot/name)
    state=dict(phase='extracting_conditions',pipeline_pid=os.getpid(),started_utc=now(),
               epochs=args.epochs,training_queued=True,config=str(config_path))
    status=args.root/'pipeline_status.json';write_json(status,state)
    environment=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')

    def check_code():
        if {name:sha(ROOT/'scripts'/name) for name in SOURCE_FILES} != code:
            raise ValueError('Pipeline source changed during processing')

    common=['--source',str(args.source),'--root',str(args.root),
            '--calibration',str(args.calibration),'--epochs',str(args.epochs)]
    run_logged([sys.executable,'-u',str(Path(__file__).resolve()),*common,'--extract-only'],
               args.root/'conditions.log',environment)
    check_code()
    state.update(phase='finalizing_datasets',updated_utc=now());write_json(status,state)
    def prepare(mode):
        command=[sys.executable,'-u',str(ROOT/'scripts/prepare_skill_marker_ours.py'),
            '--source',str(args.source),'--output',str(args.root/mode),
            '--mode',mode,'--conditions',str(args.root/'conditions'),'--workers','2']
        if mode=='fix_robot':command+=['--calibration',str(args.calibration)]
        run_logged(command,args.root/(mode+'_preparation.log'),environment)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(prepare,mode) for mode in ('head_marker','fix_robot')]
        for future in futures:future.result()
    check_code()
    state.update(phase='training_preflight_and_schedule',updated_utc=now())
    write_json(status,state)
    run_logged([sys.executable,'-u',str(ROOT/'scripts/run_skill_marker_ours.py'),
                '--root',str(args.root),'--epochs',str(args.epochs)],
               args.root/'training_supervisor.log',environment)
    state.update(phase='complete',completed_utc=now(),training_queued=False)
    write_json(status,state)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=2000)
    parser.add_argument('--extract-only',action='store_true')
    args=parser.parse_args()
    for key in ('source','root','calibration'):setattr(args,key,getattr(args,key).resolve())
    if args.epochs<1:parser.error('epochs must be positive')
    if args.root==args.source or args.root.is_relative_to(args.source):
        parser.error('Use a separate output directory')
    try:
        extraction(args) if args.extract_only else pipeline(args)
    except Exception as error:
        path=args.root/('condition_status.json' if args.extract_only else 'pipeline_status.json')
        state=json.loads(path.read_text()) if path.exists() else {}
        state.update(phase='failed',error=repr(error),traceback=traceback.format_exc(),stopped_utc=now())
        write_json(path,state)
        raise


if __name__=='__main__':main()
