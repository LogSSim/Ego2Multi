"""Run HEAD-only replay, ICT baselines, and the paired H20 evaluation grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
from datetime import datetime,timezone
import fcntl
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
import traceback

import numpy as np

from geometry import ROOT
sys.path.insert(0,str(ROOT))
from new_skill_1118_remote_runtime import read,sha,write
from humanego_head_1118_data import split_episodes

WORK='/opt/ego2multi/workspace/others'
GPU_PY=Path(WORK)/'humanego/new_skill_1118/env/bin/python'
SIM_PY=Path(WORK)/'generalgrasp_handoff_20261030/venv/bin/python'
ORIGINAL=Path(WORK)/'humanego/two_head_marker_ICT_20261125'
CALIBRATION=ORIGINAL/'eval_fix_calibration_20261125.json'
HERE=Path(__file__).resolve().parent
CONDITIONS=('fixed','moved','fixed_screen','fixed_black')
EMBODIMENTS=('xarm7','aloha2','panda','ur5e')
NATIVE_PROFILES=(('cross_embodiment','lemon_native'),
                 ('cross_embodiment_contact_v2','lemon_contact_v2'))
CUDA_LIB=Path('/usr/local/cuda-12.8/targets/x86_64-linux/lib')
TORCH_CUDNN=Path('/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib')


class Experiment:
    def __init__(self,args):
        self.raw,self.out=args.raw,args.out
        self.gpus=args.gpus
        self.cache=self.out/'perception/hub'
        self.scene=args.scene
        self.replay_out=args.replay_out or self.out
        if self.replay_out!=self.out:
            self.replay_out.mkdir(parents=True,exist_ok=True)
            for name in ('actions','object_tracks','training_dataset'):
                alias=self.replay_out/name
                if not alias.is_symlink():
                    alias.symlink_to(self.out/name,target_is_directory=True)
                if alias.resolve()!=self.out/name:
                    raise ValueError(f'Unexpected replay inputs at {alias}')
        self.inventory=args.inventory
        self.source=json.loads(self.inventory.read_text())
        self.names=sorted(row['name'] for row in self.source['episodes'])
        self.split=split_episodes(self.names,self.names[41])
        self.training_names=self.split['train']
        self.base=self.out/'baselines'
        self.base_weights=self.base/'runs/head_marker_ICT/best.pt'
        self.calibration=self.out/'calibration.simulation.json'
        self.errors={}
        self.done={}
        self.write_lock=threading.RLock()
        self.status_path=self.out/('pilot_status.json' if args.pilot else 'experiment_status.json')
        self.pilot_episode=args.pilot_episode
        if self.pilot_episode is not None and (not args.pilot or self.pilot_episode not in self.training_names):
            raise ValueError('Pilot episode must be in the training split')

    def status(self,stage,**extra):
        with self.write_lock:
            values=dict(stage=stage, working_directory=str(ROOT), cameras=['head'],
                        scene=str(self.scene),physical_replay_directory=str(self.replay_out/'physical_replay'),
                        raw_verified=sum((self.raw/n/'head_verified.json').is_file() for n in self.names),
                        total=len(self.names), completed=self.done, errors=self.errors,
                        updated=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**extra)
            write(self.status_path,values)

    def cmd(self,key,python,script,*args,gpu=None,extra_env=None):
        folder=self.out/'logs'
        folder.mkdir(exist_ok=True)
        log=folder/f'{key}.log'
        argv=list(map(str,(python,'-u',script,*args)))
        yolo_config=self.out/'yolo'/str(gpu)
        yolo_config.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,PYTHONPATH=f'{ROOT}:{ROOT}/scripts:{ROOT}/dependencies',
                 PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',PYGLET_HEADLESS='1',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',LP_NUM_THREADS='1',
                 PYTHONUNBUFFERED='1',ULTRALYTICS_AUTOINSTALL='false',HF_HUB_OFFLINE='1',
                 YOLO_CONFIG_DIR=str(yolo_config))
        if python == GPU_PY:
            env['PYTHONPATH'] += f':{WORK}/HumanEgo/runtime_matching'
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES']=str(gpu)
            env['MUJOCO_EGL_DEVICE_ID']='0'
        if extra_env is not None:
            env.update(extra_env)
        with log.open('a',buffering=1) as f:
            print(' '.join(argv),file=f)
            result=subprocess.run(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        with self.write_lock:
            if result.returncode:
                self.errors[key]=dict(exit=result.returncode,log=str(log))
                raise RuntimeError(f'{key} exited {result.returncode}. Log {log}')
            self.done[key]=dict(exit=0,log=str(log))
            self.errors.pop(key,None)

    def prepare(self,name,phase,gpu=None,bootstrap=False):
        options=['--bootstrap-hand-calibration'] if bootstrap else []
        env=None
        if phase=='observations':
            libraries=[str(CUDA_LIB),str(TORCH_CUDNN),'/usr/lib/x86_64-linux-gnu']
            if os.environ.get('LD_LIBRARY_PATH'):
                libraries.append(os.environ['LD_LIBRARY_PATH'])
            env=dict(LD_LIBRARY_PATH=':'.join(libraries),
                     LD_PRELOAD=str(CUDA_LIB/'libcublasLt.so.12'))
        self.cmd(f'prepare_{phase}_{name}',GPU_PY,HERE/'prepare.py','--raw',self.raw,
                 '--out',self.out,'--inventory',self.inventory,'--episode',name,
                 '--phase',phase,'--cache',self.cache,*options,gpu=gpu,extra_env=env)

    def await_ready(self,path,phase):
        while not path.is_file():
            self.status(phase,waiting_for=str(path))
            time.sleep(20)

    def replay(self,name=None):
        self.cmd('physical_replay' if name is None else f'physical_replay_pilot_{name}',SIM_PY,HERE/'replay.py',
                 '--out',self.replay_out,'--scene',self.scene,'--calibration',self.calibration,
                 *([] if name is None else ['--episode',name]),gpu=self.gpus[0])

    def native_pass(self,names):
        weights=self.out/'perception/weights_verified'
        self.await_ready(weights,'waiting_for_HEAD_cleaning_weights')
        calibration=self.out/'hand_calibration.json'
        while not calibration.is_file():
            eligible=next((k for k in self.training_names if (self.raw/k/'head_verified.json').is_file()),None)
            if eligible is not None:
                self.prepare(eligible,'nn_v5',self.gpus[0],bootstrap=True)
                break
            self.status('waiting_for_verified_HEAD_capture')
            time.sleep(20)

        pending=list(names)
        pending_lock=threading.Lock()

        def work(gpu):
            errors={}
            while True:
                with pending_lock:
                    if not pending:
                        break
                    name=next((k for k in pending if (self.raw/k/'head_verified.json').is_file()),None)
                    if name is not None:
                        pending.remove(name)
                if name is None:
                    self.status('waiting_for_verified_HEAD_capture')
                    time.sleep(20)
                    continue
                self.status('processing_HEAD_labels',active_episode=name,gpu=gpu)
                try:
                    self.prepare(name,'nn_v5',gpu)
                    self.prepare(name,'hawor',gpu)
                    self.prepare(name,'objects')
                    self.status('cleaning_HEAD_RGB',active_episode=name,gpu=gpu)
                    self.prepare(name,'observations',gpu)
                except Exception as error:
                    errors[name]=str(error)
            return errors
        errors={}
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            for future in as_completed([pool.submit(work,g) for g in self.gpus]):
                errors.update(future.result())
        if errors:
            raise RuntimeError(f'HEAD preparation remains incomplete: {errors}')

    def create_dataset(self):
        d=self.out/'training_dataset'
        receipts={}
        for name in self.names:
            meta=json.loads((d/'sessions'/name/'receipt.json').read_text())
            path=self.out/'observations'/f'{name}.h5'
            track=self.out/'object_tracks'/f'{name}.npz'
            if (sha(path)!=meta['sha256'] or sha(track)!=meta.get('object_track_sha256')
                    or meta['source_camera']!='head' or not meta['windows']):
                raise ValueError(f'Incomplete HEAD training dataset {name}')
            receipts[name]=meta
        write(d/'dataset.json',dict(status='passed',cameras=['head'],episodes=len(receipts),
              split=self.split,frames=sum(row['frames'] for row in receipts.values()),captures=receipts))
        write(self.out/'validation.json',dict(status='passed',camera_episodes=len(receipts),cameras=['head']))
        exp=dict(output=str(self.base),prepared=str(d),processed=str(self.out),expected_camera_episodes=len(receipts),
                 horizon=50,epochs=400,seed=7,episodes=self.names,validation_episode=self.split['validation'][0],
                 variant_definitions={'head_marker_ICT':'HEAD left RGB with marker-reference actions',
                                      'head_obj_ICT':'HEAD left RGB with observation-camera-reference actions'})
        path=self.out/'baseline_config.json'
        write(path,exp)
        return path

    def geometry(self):
        from bowls import LOWER,UPPER,initial_bowls
        starts,initial_grasps,offsets=[],[],[]
        initial_recordings=[]
        for name in self.training_names:
            raw=read(self.out/'object_tracks'/f'{name}.npz')
            actions=read(self.out/'actions'/name/'actions_marker_ours.npz')
            initial=initial_bowls(raw['T_marker_object'],raw['object_valid'])
            starts.append(initial[:,:2,3])
            good=np.flatnonzero(actions['action_valid']&(actions['grasp_state']==0))
            if len(good):
                initial_grasps.append(actions['T_marker_grasp'][good[0]])
                initial_recordings.append(name)
            grasp=actions['grasp_state']
            index=np.flatnonzero((grasp[:-1]==0)&(grasp[1:]==1))+1
            for row in index:
                estimates=np.flatnonzero(raw['object_valid'][:row,UPPER])
                if actions['action_valid'][row] and len(estimates):
                    pose=actions['T_marker_grasp'][row]
                    center=raw['T_marker_object'][estimates[-1],UPPER,:3,3]
                    offsets.append(pose[:3,:3].T@(center-pose[:3,3]))
                    break
        starts=np.asarray(starts)
        lower=np.median(starts[:,LOWER],axis=0)
        bounds=np.quantile(starts[:,UPPER],[.05,.95],axis=0)
        if len(initial_grasps)<10 or (np.ptp(bounds,axis=0)<.012).any():
            raise ValueError('Sparse training-only closed-loop reset geometry')
        poses=np.stack(initial_grasps)
        index=int(np.argmin(np.linalg.norm(poses[:,:3,3]-np.median(poses[:,:3,3],axis=0),axis=1)))
        write(self.out/'reset_geometry.json',dict(upper_xy_bounds=bounds,lower_xy=lower,initial_grasp=poses[index],
              reference_recording=initial_recordings[index],
              inputs='training HEAD RGB-D observations and 1118 gripper waypoints'))
        if len(offsets)>=10:
            write(self.out/'closing_offset.json',dict(offset_tcp_m=np.median(offsets,axis=0),
                  samples=len(offsets),validation_excluded=True))

    def train(self,config):
        jobs=[('head_marker_ICT',self.gpus[0]),('head_obj_ICT',self.gpus[-1])]
        def one(variant,gpu):
            path=self.base/'runs'/variant/'status.json'
            if path.is_file() and json.loads(path.read_text()).get('status')=='complete':
                return
            for smoke in (True,False):
                self.cmd(f'{variant}_preflight' if smoke else variant,GPU_PY,
                         ROOT/'scripts/train_humanego_head_1118.py','--config',config,
                         '--variant',variant,*(['--smoke'] if smoke else []),gpu=gpu)
        self.status('training_HEAD_baselines')
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            for f in as_completed([pool.submit(one,*job) for job in jobs]):
                f.result()

    def views(self):
        for mode in ('moving','fixed','hybrid'):
            if (self.out/'views'/mode/'manifest.json').is_file():
                continue
            self.status('rendering_policy_views',mode=mode)
            try:
                self.cmd(f'prepare_views_{mode}',SIM_PY,HERE/'prepare_views.py',
                         '--out',self.out,'--raw',self.raw,'--scene',self.scene,'--calibration',self.calibration,
                         '--replay-dir',self.replay_out/'physical_replay',
                         '--stats',self.base/'runs/head_marker_ICT/normalization.json','--mode',mode,'--workers',6,
                         gpu=self.gpus[0])
            except RuntimeError:
                self.status('view_preparation_needs_review',mode=mode)

    def finetune(self):
        jobs=[
            ('ego_mixed','moving',False),('ego_static','moving',False),
            ('mixed','fixed',False),('static','fixed',False),
            ('right','fixed',False),('wrist','fixed',False),
            ('pose_ego_mixed','moving',True),('ours_rgb','hybrid',True),('ours_rgbd','hybrid',True),
        ]
        def one(gpu,items):
            for name,group,pose in items:
                out=self.out/'models'/name
                if (out/'validation.json').is_file():
                    continue
                self.status('training_view_variants',variant=name,gpu=gpu)
                data=self.out/'views'/group
                if not (data/'manifest.json').is_file():
                    with self.write_lock:
                        self.errors[f'train_{name}']=dict(missing_manifest=str(data/'manifest.json'))
                    continue
                impl=('import sys; from pathlib import Path; '
                      'sys.path.insert(0, "preours/two_head_marker_ict");')
                if group=='hybrid':
                    args=['--data',data,'--out',out,'--profile',name]
                else:
                    impl += ('import train_camera_mix as impl; impl.INIT=Path(sys.argv.pop(1)); '
                             'impl.main()')
                    args=[self.base_weights,'--data',data,'--out',out,'--arm',
                          name.removeprefix('pose_'),*(['--camera-pose-tokens'] if pose else [])]
                if group=='hybrid':
                    self.cmd(f'train_{name}',GPU_PY,HERE/'train_hybrid_entry.py',
                             self.base_weights,*args,gpu=gpu)
                else:
                    self.cmd(f'train_{name}',GPU_PY,'-c',impl,*args,gpu=gpu)
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            for f in as_completed([pool.submit(one,g,jobs[i::len(self.gpus)]) for i,g in enumerate(self.gpus)]):
                f.result()

    def evaluation(self):
        camera_arms=['ego_mixed','ego_static','mixed','static','right','wrist']
        cases=[]
        def cp(name):return self.out/'models'/name/'policy.pt'
        def add(key,checkpoint,mode,layout,condition,options=(),first=0,stop=50):
            cases.append((key,checkpoint,mode,layout,condition,options,first,stop))
        baseline=self.base/'runs/head_obj_ICT/best.pt'
        for condition in CONDITIONS:
            add(f'humanego/{condition}',baseline,'head_obj','fix',condition)
            add(f'head_marker/{condition}',self.base_weights,'head_marker','fix',condition)
            add(f'mono/{condition}',cp('ego_mixed'),'marker','fix',condition,('--raw-axis',))
            add(f'dual/{condition}',cp('ego_mixed'),'marker','fix_right',condition,('--raw-axis',))
            for method,checkpoint,mode,layout in (
                ('humanego',baseline,'head_obj','fix'),
                ('single_axis',cp('ego_mixed'),'marker','fix'),
                ('dual_axis',cp('ego_mixed'),'marker','fix_right'),
            ):
                add(f'axis100/{method}/{condition}',checkpoint,mode,layout,condition,stop=100)
            add(f'camera_pose/{condition}',cp('pose_ego_mixed'),'marker','fix_right',condition,
                ('--raw-axis','--pose-tokens'))
            add(f'axis_xy/{condition}',cp('ego_mixed'),'marker','fix_right',condition,
                ('--xy',self.out/'closing_offset.json'))
            for variant in ('ours_rgb','ours_rgbd'):
                add(f'{variant}/{condition}',self.out/'models'/variant/'best.pt',variant,'fix_right',
                    condition,('--pose-tokens',))
        for arm in camera_arms:
            for layout in ((arm,) if arm in ('right','wrist') else ('fix','right','wrist','fix_right','fix_wrist')):
                for condition in ('fixed','moved'):
                    if arm=='ego_mixed' and layout in ('fix','fix_right'):
                        continue
                    add(f'camera_layouts/{arm}/{layout}/{condition}',cp(arm),'marker',layout,
                        condition,('--raw-axis',),stop=30)
        for layout in ('fix','fix_right','fix_wrist'):
            if layout=='fix_wrist':
                add(f'camera_layouts/ego_mixed/{layout}/fixed_screen',cp('ego_mixed'),'marker',layout,
                    'fixed_screen',('--raw-axis',),stop=30)
        add('axis/fixed',cp('ego_mixed'),'marker','fix_right','fixed')
        add('xy/fixed',cp('ego_mixed'),'marker','fix_right','fixed',
            ('--raw-axis','--xy',self.out/'closing_offset.json'))
        add('camera_input_ablation/mono_rgb_dual_pose',cp('ego_mixed'),'marker','fix','fixed',
            ('--raw-axis','--pose-layout','fix_right'))
        add('camera_input_ablation/dual_rgb_mono_pose',cp('ego_mixed'),'marker','fix_right','fixed',
            ('--raw-axis','--pose-layout','fix'))
        add('occlusion_mechanism/pose_only',cp('ego_mixed'),'marker','fix_right','fixed_black',
            ('--raw-axis','--clear-encoder'))
        add('occlusion_mechanism/image_only',cp('ego_mixed'),'marker','fix_right','fixed_black',
            ('--raw-axis','--pose-screen','clear'))
        for key,view,opts in [('mono','fix',('--raw-axis',)),('dual','fix_right',('--raw-axis',)),
                              ('axis_xy','fix_right',('--xy',self.out/'closing_offset.json'))]:
            add(f'new_placements/{key}',cp('ego_mixed'),'marker',view,'fixed',opts,first=50,stop=100)
        reset=json.loads((self.out/'reset_geometry.json').read_text())
        reference=self.out/'actions'/reset['reference_recording']/'actions_marker_ours.npz'
        for suite,contact_profile in NATIVE_PROFILES:
            for robot in EMBODIMENTS:
                for material in ('rigid','soft'):
                    options=('--robot',robot,'--reference',reference,'--contact-profile',contact_profile)
                    if material=='soft':
                        options+=('--young-pa','350000')
                    for method,checkpoint,mode,layout in (
                        ('humanego',baseline,'head_obj','fix'),
                        ('single_axis',cp('ego_mixed'),'marker','fix'),
                        ('dual_axis',cp('ego_mixed'),'marker','fix_right'),
                    ):
                        add(f'{suite}/{robot}/{material}/{method}',checkpoint,mode,layout,'fixed',options,stop=100)
        eval_root=self.out/'evaluation'
        errors={}
        def per_gpu(gpu,items):
            own={}
            for key,checkpoint,variant,layout,condition,opts,first,stop in items:
                target=eval_root/key
                if (target/'summary.json').is_file():
                    continue
                try:
                    self.status('closed_loop_evaluation',active_case=key,gpu=gpu)
                    self.cmd('eval_'+key.replace('/','_'),SIM_PY,HERE/'evaluate.py',
                             '--scene',self.scene,'--calibration',self.calibration,'--checkpoint',checkpoint,
                             '--reset',self.out/'reset_geometry.json','--out',target,'--profile',variant,
                             '--layout',layout,'--condition',condition,'--first-trial',first,'--trials',stop,
                             *opts,*(['--video'] if key in ('axis_xy/fixed','humanego/fixed','ours_rgbd/fixed') else []),
                             gpu=gpu)
                except Exception as error:
                    own[key]=str(error)
            return own
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            for f in as_completed([pool.submit(per_gpu,g,cases[i::len(self.gpus)]) for i,g in enumerate(self.gpus)]):
                errors.update(f.result())
        rows=[]
        for key,checkpoint,variant,layout,condition,opts,first,stop in cases:
            report=eval_root/key/'summary.json'
            if report.is_file():
                result=json.loads(report.read_text())
                if result['trials']!=stop-first:
                    errors[key]='Incorrect evaluation trial count'
                rows.append(dict(case=key,**{k:result[k] for k in ('layout','condition','trials','successes',
                                                                   'lifted','stable_placements','calibrated')},
                                 success_rate=result['successes']/result['trials']))
        if rows:
            with (self.out/'success_rates.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        pairs=[]
        for condition in CONDITIONS:
            for name,one,two in (
                ('camera_baseline',f'mono/{condition}',f'dual/{condition}'),
                ('axis100',f'axis100/single_axis/{condition}',f'axis100/dual_axis/{condition}'),
                ('depth',f'ours_rgb/{condition}',f'ours_rgbd/{condition}'),
            ):
                if (eval_root/one/'summary.json').is_file() and (eval_root/two/'summary.json').is_file():
                    pairs.append(self.paired(eval_root,name,condition,one,two))
        for suite,_ in NATIVE_PROFILES:
            for robot in EMBODIMENTS:
                for material in ('rigid','soft'):
                    prefix=f'{suite}/{robot}/{material}'
                    one,two=f'{prefix}/single_axis',f'{prefix}/dual_axis'
                    if (eval_root/one/'summary.json').is_file() and (eval_root/two/'summary.json').is_file():
                        pairs.append(self.paired(eval_root,prefix,'fixed',one,two))
        if pairs:
            with (self.out/'paired_comparison.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        write(self.out/'evaluation_summary.json',dict(total_cells=len(cases),completed_cells=len(rows),errors=errors,rows=rows))
        if errors or len(rows)!=len(cases):
            raise RuntimeError('Closed-loop comparison is incomplete')

    @staticmethod
    def paired(eval_root,name,condition,first,second):
        paths=[eval_root/key for key in (first,second)]
        resets=[json.loads((p/'resets.json').read_text()) for p in paths]
        outcomes=[{row['trial']:row['success'] for row in json.loads((p/'trials.json').read_text())} for p in paths]
        if not outcomes[0] or set(outcomes[0])!=set(outcomes[1]):
            raise ValueError(f'Paired trials differ for {first} and {second}')
        counts=[0,0,0,0]
        for trial in outcomes[0]:
            for key in ('upper_xy','lower_xy','marker_true'):
                np.testing.assert_array_equal(resets[0][str(trial)][key],resets[1][str(trial)][key])
            a,b=[int(group[trial]) for group in outcomes]
            counts[2*a+b]+=1
        neither,only_second,only_first,both=counts
        discordant=only_second+only_first
        p_value=min(1.,2*sum(comb(discordant,k) for k in range(min(only_first,only_second)+1))/2**discordant)
        return dict(comparison=name,condition=condition,first=first,second=second,trials=len(outcomes[0]),
                    only_first=only_first,only_second=only_second,both=both,neither=neither,
                    delta_success_percentage_points=100*(only_second-only_first)/len(outcomes[0]),mcnemar_p=p_value)

    def run(self,pilot):
        # The test camera uses the existing simulator viewpoint calibration.
        setup=json.loads(CALIBRATION.read_text())
        write(self.calibration,setup)
        if pilot:
            name=None
            candidates=[self.pilot_episode] if self.pilot_episode is not None else self.training_names
            while name is None:
                name=next((key for key in candidates if (self.raw/key/'head_verified.json').is_file()),None)
                if name is None:
                    self.status('waiting_for_first_HEAD_recording')
                    time.sleep(20)
            self.status('HEAD_action_pilot',episode=name)
            self.prepare(name,'nn_v5',self.gpus[0],bootstrap=True)
            self.prepare(name,'hawor',self.gpus[0])
            self.prepare(name,'objects')
            self.replay(name)
            self.status('HEAD_action_pilot_complete',episode=name)
            return
        self.native_pass(self.names)
        self.await_ready(self.out/'head_transfer_complete.json','waiting_for_HEAD_upload')
        transfer=json.loads((self.out/'head_transfer_complete.json').read_text())
        if transfer['status']!='verified' or transfer['cameras']!=['head'] or set(transfer['episodes'])!=set(self.names):
            raise ValueError('HEAD transfer receipt disagrees with the fixed experiment inventory')
        self.geometry()
        self.status('physical_replay')
        try:
            self.replay()
        except RuntimeError:
            self.status('physical_replay_needs_review')
        if not (self.out/'scripted_rim_control/batch/summary.json').is_file():
            self.status('scripted_rim_control')
            self.cmd('scripted_rim_control',SIM_PY,HERE/'scripted.py',
                     '--scene',self.scene,'--calibration',self.calibration,
                     '--reset',self.out/'reset_geometry.json',
                     '--out',self.out/'scripted_rim_control/batch','--trials',50,gpu=self.gpus[0])
        config=self.create_dataset()
        with ThreadPoolExecutor(max_workers=1) as pool:
            training=pool.submit(self.train,config)
            normalization=self.base/'runs/head_marker_ICT/normalization.json'
            while not normalization.is_file():
                if training.done():
                    training.result()
                    if not normalization.is_file():
                        raise FileNotFoundError(normalization)
                    break
                time.sleep(5)
            self.views()
            training.result()
        self.finetune()
        self.evaluation()
        if 'physical_replay' in self.errors:
            raise RuntimeError('Training and closed-loop tests finished. See the partial physical replay report.')
        self.status('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','out','inventory','scene'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',default=[2,3])
    p.add_argument('--replay-out',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--pilot-episode')
    args=p.parse_args()
    if not args.out.is_relative_to('/opt/ego2multi/workspace/others/humanego') or args.out.resolve()!=args.out:
        p.error('Expected canonical H20 results directory')
    if args.replay_out is not None and (not args.replay_out.is_relative_to(args.out)
                                       or args.replay_out.resolve()!=args.replay_out):
        p.error('Expected a canonical replay directory inside the experiment output')
    args.out.mkdir(parents=True,exist_ok=True)
    app=Experiment(args)
    lock_path=args.out/('pilot.lock' if args.pilot else 'experiment.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            app.run(args.pilot)
        except Exception as error:
            app.status('failed',message=str(error),traceback=traceback.format_exc())
            raise


if __name__=='__main__':
    main()
