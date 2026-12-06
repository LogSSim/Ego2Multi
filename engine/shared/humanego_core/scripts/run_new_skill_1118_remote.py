"""Run the selected 1118 recipe for independent FIX/HEAD sequences on H20."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def worker(config, ordinal, jobs):
    yolo_dir = Path(config['output']) / 'yolo' / str(ordinal)
    yolo_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(config['gpus'][ordinal]), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
        PYOPENGL_PLATFORM='egl', YOLO_CONFIG_DIR=str(yolo_dir),
        ULTRALYTICS_AUTOINSTALL='false', PYTHONUNBUFFERED='1')
    destination=Path(config['output'])
    log=(destination/'logs'/f'gpu_{ordinal}.log').open('a',buffering=1)
    os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
    from new_skill_1118_remote_runtime import infer,publish_episode,lama,write as runtime_write
    from run_hawor_fixed_review import load_model
    from ultralytics import YOLO
    import cv2
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    model,contract=load_model()
    contract.update(recipe_id='ours_hawor_pinch_v1',physical_gpu=config['gpus'][ordinal],actual_camera_inputs=True)
    write(destination/f'runtime_gpu_{ordinal}.json',contract)
    detector=YOLO(str(ROOT/'benchmarks/HaWoR/weights/external/detector.pt'))
    engine,gripper_config=lama(config)
    failures=[]
    for episode,role in jobs:
        state_path=destination/'states'/f'{episode}_{role}.json'
        old=json.loads(state_path.read_text()) if state_path.exists() else {}
        if old.get('status')=='complete': continue
        state=dict(episode=episode,role=role,status='processing',stage='HaWoR',gpu=config['gpus'][ordinal],started_utc=now())
        write(state_path,state)
        try:
            prediction=infer(config,episode,role,model,detector,contract)
            state.update(stage='actions_render_pointcloud',updated_utc=now());write(state_path,state)
            report=publish_episode(config,episode,role,prediction,engine,gripper_config)
            state.update(status='complete',stage='verified',frames=report['frames'],valid_actions=report['valid_actions'],
                orientation_valid_frames=report['orientation_valid_frames'],updated_utc=now(),
                viewer=f'pointcloud/{role}/{episode}/viewer.html',
                validation=f'data/{role}/ours/{episode}/validation.json')
            write(state_path,state)
        except Exception as error:
            state.update(status='failed',stage='failed',error=repr(error),traceback=traceback.format_exc(),updated_utc=now())
            write(state_path,state);traceback.print_exc();failures.append([episode,role,repr(error)])
        print(json.dumps(state,ensure_ascii=False),flush=True)
    return failures


def publish(config, phase):
    out=Path(config['output']);tasks={}
    for path in (out/'states').glob('*.json'):
        state=json.loads(path.read_text());tasks[state['episode']+'_'+state['role']]=state
    report=dict(phase=phase,pid=os.getpid(),recipe_id='ours_hawor_pinch_v1',episodes=config['episodes'],roles=['fix','head'],
        expected_episodes=50,expected_camera_episodes=100,completed_camera_episodes=sum(s['status']=='complete' for s in tasks.values()),
        failed_camera_episodes=sum(s['status']=='failed' for s in tasks.values()),
        completed_frames=sum(s.get('frames',0) for s in tasks.values() if s['status']=='complete'),
        updated_utc=now(),tasks=tasks)
    write(out/'status.json',report);write(out/'pointcloud_status.json',report)
    return report


def preflight(config):
    baseline=Path(config['baseline']);out=Path(config['output'])
    golden=json.loads(Path(config['transfer_manifest']).read_text())
    def verify(row):
        path=Path(config['raw'])/row['path']
        if path.resolve()!=path or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise RuntimeError('Raw capture integrity failed: '+row['path'])
        return row['path']
    raw_report=out/'raw_verification.json'
    if not raw_report.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:checked=list(pool.map(verify,golden['files']))
        write(raw_report,dict(status='passed',files=len(checked),episodes=golden['episode_count'],
            total_bytes=golden['total_bytes'],verified_utc=now(),source_manifest_sha256=sha(config['transfer_manifest'])))
    manifest=json.loads((baseline/'manifest.json').read_text())
    if manifest['episodes']!=config['episodes'] or len(manifest['camera_episodes'])!=100:raise RuntimeError('Incomplete baseline batch')
    for row in manifest['files']:
        path=baseline/row['path']
        if path.resolve()!=path or sha(path)!=row['sha256']:raise RuntimeError('Changed baseline artifact: '+row['path'])
    golden_files={r['path']:r for r in golden['files']}
    for row in manifest['camera_episodes']:
        original=golden_files[row['episode']+'/episode.hdf5']
        if original['sha256']!=row['source_hdf5_sha256'] or original['bytes']!=row['source_bytes']:
            raise RuntimeError('Baseline belongs to different raw data')
    model_status=json.loads((Path(config['models'])/'download_status.json').read_text())
    if model_status['status']!='complete':raise RuntimeError('Model download not verified')
    for name,digest in [('hawor.ckpt',config['hawor_sha256']),('lama_fp32.onnx',config['lama_sha256'])]:
        if sha(Path(config['models'])/name)!=digest:raise RuntimeError('Model SHA256 differs: '+name)
    write(out/'intake.json',dict(status='passed',raw_verification=str(raw_report),baseline_files=len(manifest['files']),
        camera_episodes=100,frames_per_camera=7740,baseline_manifest_sha256=sha(baseline/'manifest.json'),verified_utc=now()))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text());out=Path(config['output'])
    for key in ['output','baseline','models']:
        path=Path(config[key]);assert path.resolve()==path and path.is_relative_to('/opt/ego2multi/workspace/others/humanego')
    raw=Path(config['raw']);assert raw.resolve()==raw and raw.is_relative_to('/opt/ego2multi/workspace/data/humanego')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    for name in ['states','logs']: (out/name).mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'skills/new_skill_1118/assets/remote_index.html',out/'index.html')
    source_files=['run_new_skill_1118_remote.py','new_skill_1118_remote_runtime.py','review_hawor_gripper_orientation.py',
                  'skill_marker_xyz_smoothing.py','skill_marker_gripper_review.py','run_hawor_fixed_review.py']
    implementation=dict(config=config,sources={name:sha(ROOT/'scripts'/name) for name in source_files})
    record=out/'implementation.json'
    if record.exists() and json.loads(record.read_text())!=implementation:raise RuntimeError('Implementation changed; inspect before resuming')
    write(record,implementation);publish(config,'verifying_inputs')
    try:
        preflight(config)
        jobs=[(episode,role) for episode in config['episodes'] for role in ['fix','head']]
        with ProcessPoolExecutor(max_workers=len(config['gpus']),mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(worker,config,i,jobs[i::len(config['gpus'])]) for i in range(len(config['gpus']))]
            pending=set(futures)
            while pending:
                done,pending=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                publish(config,'processing')
                for future in done: future.result()
        final=publish(config,'complete');failures=[s for s in final['tasks'].values() if s['status']=='failed']
        if failures:
            publish(config,'complete_with_failures');raise RuntimeError(f'{len(failures)} camera sequences failed; inspect states')
        if final['completed_camera_episodes']!=100 or final['completed_frames']!=15480:raise RuntimeError('Full-batch coverage mismatch')
        write(out/'validation.json',dict(status='passed',recipe_id='ours_hawor_pinch_v1',episodes=50,camera_episodes=100,
            frames=7740,camera_frames=15480,completed_utc=now(),raw_inputs_read_only=True,
            ground_truth_pose_evaluation_completed=False,all_camera_sources_independent=True))
    except Exception as error:
        write(out/'fatal_error.json',dict(error=repr(error),traceback=traceback.format_exc(),updated_utc=now()))
        publish(config,'failed');raise


if __name__=='__main__': main()
