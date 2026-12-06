"""Background four-route marker extraction, gated on the complete transfer."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));temp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verified_intake(raw,names):
    raw=Path(raw)
    gate=read(raw/'_transfer/processing_gate.json')
    ready=read(raw/'_transfer/ready_manifest.json')
    inventory=read(raw/'_transfer/source_inventory.json')
    if (gate.get('status')!='ready' or gate.get('verified_episodes')!=len(names)
            or gate.get('verified_files')!=len(inventory['files'])
            or ready.get('status')!='all_transfers_verified'
            or set(ready['episodes'])!=set(names)):
        raise RuntimeError('The entire frozen transfer must be independently verified')
    for name in names:
        receipt=read(raw/name/'.transfer_verified.json')
        if (receipt!=ready['episodes'][name] or receipt.get('status')!='verified'
                or not receipt.get('all_five_files_verified')
                or receipt.get('source_independent_sha256_passes')!=2
                or len(receipt.get('sha256',''))!=64):
            raise RuntimeError('Incomplete verified receipt: '+name)
    for row in inventory['files']:
        path=raw/row['path']
        if not path.is_file() or path.stat().st_size!=row['bytes']:
            raise RuntimeError('Verified input disappeared or changed size: '+row['path'])
    return dict(transfer_gate=gate,ready_manifest=ready)


class Batch:
    def __init__(self,config):
        self.c=config;self.out=Path(config['output']);self.raw=Path(config['raw_root'])
        self.py=config['python'];self.gpu=threading.Lock();self.mutex=threading.RLock()
        self.locks={};self.rows={};self.started=time.time()
        self.names=read(self.raw/'_transfer/source_inventory.json')['episodes']
        self.calibration=self.out/'calibration/hand_calibration.json'
        sources=['run_skill_marker.py','skill_marker_geometry.py','skill_marker_repair.py','skill_marker_visual.py',
                 'convert_capture_hdf5.py','head_marker_geometry.py','process_head_marker_hands.py',
                 'process_grasp_nn_v5.py','fit_nn_v5_stereo_kinematics.py','postprocess_head_marker.py',
                 'reprocess_lemon_gripper_close085.py','segment_pickplace_targets.py','stereo_rgbd_utils.py']
        self.implementation=dict(config=config,source_sha256={name:sha(ROOT/'scripts'/name) for name in sources})
        self.method_identity=hashlib.sha256(json.dumps(self.implementation,sort_keys=True).encode()).hexdigest()

    def publish(self,phase=None):
        with self.mutex:
            old=read(self.out/'status.json') if (self.out/'status.json').exists() else {}
            state=dict(phase=phase or old.get('phase','processing'),pid=os.getpid(),
                       expected_episodes=len(self.names),expected_camera_episodes=2*len(self.names),
                       variants=['fix_normal','fix_ours','head_normal','head_ours'],
                       completed_camera_episodes=sum(x.get('status') in ('complete','needs_review') for x in self.rows.values()),
                       failed_camera_episodes=sum(x.get('status')=='failed' for x in self.rows.values()),
                       tasks=self.rows,elapsed_seconds=round(time.time()-self.started,1),
                       updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            transfer_path=self.raw/'_transfer/status.json'
            if transfer_path.exists():
                transfer=read(transfer_path)
                state['transfer']={k:transfer.get(k) for k in ('phase','copied_files','total_files','copied_bytes','total_bytes','verified_files','updated_utc')}
                state['transfer']['verified_episodes']=len(transfer.get('ready_episodes',[]))
            write(self.out/'status.json',state)

    def command(self,key,args,artifacts,gpu=False):
        args=list(map(str,args))
        receipt=self.out/'receipts'/(key+'.json')
        identity=hashlib.sha256(json.dumps([args,self.method_identity]).encode()).hexdigest()
        if receipt.is_file():
            previous=read(receipt)
            if previous.get('status')=='passed':
                if previous['command_identity']!=identity:raise RuntimeError('Configuration changed: '+key)
                if not all(Path(p).is_file() and (Path(p).name=='prepare_report.json' or sha(p)==h) for p,h in previous['artifacts'].items()):raise RuntimeError('Saved artifact changed: '+key)
                return
            raise RuntimeError('Previous failed stage requires review/new output: '+key)
        log=self.out/'logs'/(key+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',
                 TRANSFORMERS_OFFLINE='1',PYOPENGL_PLATFORM='egl',
                 __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json',PYTHONUNBUFFERED='1')
        try:
            with self.gpu if gpu else nullcontext():
                with log.open('ab',buffering=0) as stream:
                    subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                   stdout=stream,stderr=subprocess.STDOUT,check=True)
            if not all(Path(p).is_file() for p in artifacts):raise RuntimeError('Stage did not produce required artifacts: '+key)
            write(receipt,dict(status='passed',command=list(map(str,args)),command_identity=identity,
                               artifacts={str(p):sha(p) for p in artifacts}))
        except Exception as error:
            write(receipt,dict(status='failed',command=list(map(str,args)),error=repr(error),log=str(log)))
            raise

    def prepared(self,name):
        with self.mutex:lock=self.locks.setdefault(name,threading.Lock())
        with lock:
            converted=self.out/'converted'/name;geometry=self.out/'geometry'/name
            expected=read(self.raw/name/'.transfer_verified.json')['sha256']
            self.command(name+'_convert',[self.c['convert_python'],ROOT/'scripts/convert_capture_hdf5.py',
                         '--source-episode',self.raw/name,'--output',converted,'--verification-attempts','3','--verify-source-hash'],
                         [converted/'conversion_report.json',converted/'metadata.json',converted/'frames.jsonl'])
            if read(converted/'conversion_report.json')['source_sha256']!=expected:raise RuntimeError('Conversion source differs from verified transfer')
            self.command(name+'_geometry',[self.py,ROOT/'scripts/skill_marker_geometry.py','--episode',converted,
                         '--output',geometry,'--primary-id',str(self.c['primary_marker_id']),
                         '--backup-id',str(self.c['backup_marker_id']),'--side-m',str(self.c['marker_size_m'])],
                         [geometry/'report.json',geometry/'head/geometry.npz',geometry/'fix/geometry.npz'])
            return converted,geometry

    def hand_command(self,name,role,mode,worker=None,calibration=True):
        args=[self.py,ROOT/'scripts/process_head_marker_hands.py','--mode',mode,'--source-episode',self.out/'converted'/name,
              '--batch',self.out/'hand'/role/name,'--camera-role',role,'--reference-camera-role','fix','--hand','left']
        if worker:args[0]=self.c['wilor_python'] if worker=='wilor' else self.c['sapiens_python'] if worker=='sapiens' else self.py;args+=['--worker',worker]
        if calibration:args+=['--hand-calibration',self.calibration]
        return args

    def hand(self,name,role,calibration=True):
        batch=self.out/'hand'/role/name;fit=batch/'nn_v5/episodes'/name;cache=batch/'work_v6/episodes'/name
        prefix=name+'_'+role
        # Preparation identity changes once bootstrap supplies the new operator calibration.
        self.command(prefix+'_prepare_'+str(calibration),self.hand_command(name,role,'prepare',calibration=calibration),[batch/'prepare_report.json'])
        for worker,artifact in [('wilor',cache/'hand_pose_wilor_official.npz'),('sapiens',fit/'stereo_observations.npz')]:
            self.command(prefix+'_'+worker+'_'+str(calibration),self.hand_command(name,role,'worker',worker,calibration=calibration),[artifact],gpu=True)
        if calibration:
            self.command(prefix+'_fit',self.hand_command(name,role,'worker','fit'),
                         [fit/'grasp_center_camera_nn_v5_raw.npz',fit/'nn_v5_stereo_fit.npz'],gpu=True)
        return batch,fit,cache

    def bootstrap(self):
        if self.calibration.exists():return
        errors=[]
        for name in self.names[:3]:
            try:
                self.publish('estimating_new_operator_hand_calibration')
                self.prepared(name);batch,fit,_=self.hand(name,'head',calibration=False)
                calibration=batch/'nn_v5/hand_calibration.json'
                self.command(name+'_bootstrap_calibration',[self.py,ROOT/'scripts/fit_nn_v5_stereo_kinematics.py',
                             '--data-root',batch,'--cache-root',batch/'work_v6/episodes','--output-root',batch/'nn_v5',
                             '--episode',name,'--steps','1000'],[calibration,fit/'nn_v5_stereo_fit.npz'],gpu=True)
                self.calibration.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(calibration,self.calibration)
                write(self.out/'calibration/source.json',dict(episode=name,camera_role='head',sha256=sha(self.calibration),
                       prior_operator_calibration_reused=False,bootstrap_failures=errors))
                return
            except Exception as error:errors.append(dict(episode=name,error=repr(error)))
        raise RuntimeError('No bootstrap episode passed: '+repr(errors))

    def relabel(self,name,role,fit,cache):
        # Same 0.90/1.0 hysteresis and original two-pass WiLoR label filtering.
        sys.path.insert(0,str(ROOT/'scripts'))
        from reprocess_lemon_gripper_close085 import threshold_states
        def load(p):
            with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
        target=self.out/'camera_actions'/role/(name+'.npz')
        if target.exists():return target
        camera=load(fit/'grasp_center_camera_nn_v5_raw.npz');fused=load(cache/'sapiens2_depth_fused_actions.npz')
        np.testing.assert_array_equal(camera['frame_index'],fused['frame_index'])
        labels=threshold_states(fused['pinch_ratio'],fused['pinch_distance_m'],fused['palm_length_m'],fused['grasp_valid'],
                                close=self.c['close_threshold'],reopen=self.c['reopen_threshold'])
        camera.update(grasp_state=labels['grasp_state'],grasp_valid=labels['grasp_valid'])
        description=json.loads(str(camera['metadata_json']));description.update(close_threshold=self.c['close_threshold'],reopen_threshold=self.c['reopen_threshold'])
        camera['metadata_json']=np.asarray(json.dumps(description));target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,**camera)
        return target

    def process(self,name,role):
        key=name+'_'+role
        try:
            with self.mutex:self.rows[key]=dict(status='processing',episode=name,role=role)
            self.publish('processing')
            converted,geometry_root=self.prepared(name);geometry=geometry_root/role/'geometry.npz'
            batch,fit,cache=self.hand(name,role)
            camera=self.relabel(name,role,fit,cache)
            normal=self.out/'data'/role/'normal'/name;ours=self.out/'data'/role/'ours'/name
            self.command(key+'_normal',[self.py,ROOT/'scripts/postprocess_head_marker.py','--raw-episode',converted,
                         '--camera-trajectory',camera,'--geometry',geometry,'--output',normal,'--hand-camera-role',role,
                         '--object-camera-role','fix','--object-mode','none','--skip-plots'],
                         [normal/'actions_marker_raw.npz',normal/'actions_marker_smoothed.npz',normal/'trajectory.npz',normal/'report.json'])
            self.command(key+'_normal_validation',[self.py,ROOT/'scripts/validate_marker_actions.py',normal,'--geometry',geometry],
                         [normal/'verification.json'])
            targets=self.out/'targets'/name
            with self.locks[name]:
                if not (targets/'targets.json').exists():
                    report=read(normal/'report.json');close=report['metadata']['phase_selection']['close_frame_index']
                    records=[json.loads(x) for x in (converted/'frames.jsonl').read_text().splitlines()]
                    close_row=next(i for i,r in enumerate(records) if r['index']==close)
                    refs=sorted({0,max(0,min(10,close_row//4)),max(0,min(20,close_row//2))})
                    self.command(name+'_targets',[self.py,ROOT/'scripts/segment_pickplace_targets.py','--raw-episode',converted,
                                 '--geometry',geometry_root/'head/geometry.npz','--output',targets,'--camera-role','fix',
                                 '--pick-prompt','yellow lemon.','--place-prompt','blue ring. blue hoop.',
                                 '--pick-reference-mode','surface-median','--place-reference-mode','ring-plane',
                                 '--frames',*map(str,refs),'--device','cuda'],[targets/'targets.json'],gpu=True)
            self.command(key+'_ours',[self.py,ROOT/'scripts/skill_marker_repair.py','--source',normal/'actions_marker_smoothed.npz',
                         '--targets',targets/'targets.json','--geometry',geometry,'--output',ours],[ours/'actions_marker_ours.npz',ours/'report.json'])
            view=self.out/'viewer'/role/name
            self.command(key+'_visual',[self.py,ROOT/'scripts/skill_marker_visual.py','--raw',self.raw/name,'--converted',converted,
                         '--role',role,'--geometry',geometry,'--normal',normal/'actions_marker_smoothed.npz',
                         '--ours',ours/'actions_marker_ours.npz','--fit',fit/'nn_v5_stereo_fit.npz','--targets',targets/'targets.json',
                         '--output',view,'--normal-data',normal,'--ours-data',ours],
                         [view/'index.html',view/'review.json',view/'visual_report.json',normal/'rgbd.npz',ours/'rgbd.npz'],gpu=True)
            review=read(ours/'report.json')['status']!='passed' or read(view/'visual_report.json')['review_frames']>0
            with self.mutex:self.rows[key]=dict(status='needs_review' if review else 'complete',episode=name,role=role,viewer=f'viewer/{role}/{name}/index.html')
        except Exception as error:
            with self.mutex:self.rows[key]=dict(status='failed',episode=name,role=role,error=repr(error))
            write(self.out/'failures'/(key+'.json'),dict(error=repr(error),traceback=traceback.format_exc()))
        self.publish()

    def run(self):
        self.out.mkdir(parents=True,exist_ok=True)
        lock=(self.out/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock.write(str(os.getpid()));lock.flush()
        implementation=self.out/'implementation.json'
        if implementation.exists() and read(implementation)!=self.implementation:
            raise RuntimeError('Implementation or configuration changed; choose a new output directory')
        write(implementation,self.implementation)
        while not (self.raw/'_transfer/processing_gate.json').exists():
            self.publish('waiting_for_all_50_verified_transfers');time.sleep(15)
        write(self.out/'intake.json',verified_intake(self.raw,self.names))
        self.bootstrap()
        with ThreadPoolExecutor(max_workers=self.c['workers']) as pool:
            futures=[pool.submit(self.process,name,role) for name in self.names for role in ('head','fix')]
            for f in as_completed(futures):f.result()
        self.publish('complete' if all(x['status']=='complete' for x in self.rows.values()) else 'complete_with_review_or_failures')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--validate-config',action='store_true')
    args=p.parse_args();config=read(args.config)
    for key in ('python','convert_python','wilor_python','sapiens_python'):
        if not Path(config[key]).is_file():raise FileNotFoundError(config[key])
    if config['primary_marker_id']==config['backup_marker_id']:raise ValueError('Require two different physical marker IDs')
    if args.validate_config:print(json.dumps({'status':'passed','config':config},ensure_ascii=False));return
    batch=Batch(config)
    try:batch.run()
    except Exception as error:
        write(batch.out/'fatal_error.json',dict(error=repr(error),traceback=traceback.format_exc()))
        batch.publish('failed');raise


if __name__=='__main__':main()
