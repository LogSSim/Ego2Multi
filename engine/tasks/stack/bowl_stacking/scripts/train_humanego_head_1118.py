#!/usr/bin/env python3
"""Two HEAD-left coordinate experiments using the released HumanEgo training step."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import random
import time
import traceback

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from humanego_head_1118_data import load_pair
from ict_6d_policy import make_policy
from new_skill_1118_remote_runtime import read, sha, write
from training.FlowMatchingTrainer import TrainConfig, EMAModel, train_one_epoch, plot_train_curve, plot_eval_curve
from utils.utils_math import set_seed, rot6d_to_R_batch, geodesic_deg_from_R

ROOT = Path(__file__).resolve().parents[1]


def now(): return datetime.now(timezone.utc).isoformat()


def configuration(common, variant, output):
    released = yaml.safe_load((ROOT/'cfg/training/serve_bread/HumanEgo.yaml').read_text())
    names = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k:v for k,v in released.items() if k in names})
    cfg.model_horizon_weighting = released['model_h_weighting']
    cfg.model_horizon_beta = released['model_h_beta']
    cfg.task = None; cfg.data_sources = None; cfg.out_dir = str(output)
    cfg.MPS_PATHS_TRAIN = []; cfg.MPS_PATHS_EVAL = []
    cfg.epochs = common['epochs']; cfg.pred_horizon = common['horizon']; cfg.seed = common['seed']
    cfg.single_hand_side = 'left'
    cfg.frame_mode = 'anchor_frame' if variant == 'head_marker_ICT' else 'camera_frame'
    cfg.use_pcd_features = False; cfg.make_video = False
    assert cfg.pred_horizon == 50 and cfg.batch_size == 32 and cfg.single_hand
    return cfg


def save_torch(path, value):
    temporary = path.with_name(path.name+'.partial')
    torch.save(value, temporary); temporary.replace(path)


def loader(dataset, cfg, training=False):
    workers = cfg.num_workers if training else 0
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=training, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)


@torch.no_grad()
def evaluate(model, batches, cfg, stats):
    model.eval(); generator = torch.Generator(device=cfg.device).manual_seed(17032)
    predictions, targets, holds, paths = [], [], [], []
    for batch in batches:
        rgb, ict, mask, uv = [batch[k].to(cfg.device) for k in ['x_rgb','x_ict','ict_mask','anchor_uv']]
        x = torch.randn((len(rgb), cfg.pred_horizon, 10), device=cfg.device, generator=generator)
        for step in range(cfg.num_inference_steps):
            t = torch.full((len(x), 1), step/cfg.num_inference_steps, device=cfg.device)
            result = model(x_rgb=rgb, x_ict=ict, ict_mask=mask, x_t=x, t=t, anchor_uv=uv)
            x = x + result['v_pred'].float()/cfg.num_inference_steps
        if not torch.isfinite(x).all(): raise FloatingPointError('Nonfinite validation ODE trajectory')
        predictions.append(x.cpu()); targets.append(batch['y_action'])
        current = torch.cat([batch['x_ict'][:, 0, 1:10], batch['x_ict'][:, 0, -1:]], -1)
        holds.append(current[:, None].expand(-1, cfg.pred_horizon, -1).clone()); paths += batch['json_path']
    pred, target, hold = [torch.cat(v) for v in [predictions, targets, holds]]
    std = torch.tensor(stats['pos']['std'])
    def metric(value):
        position = torch.linalg.vector_norm((value[..., :3]-target[..., :3])*std, dim=-1)
        rotation = geodesic_deg_from_R(rot6d_to_R_batch(value[..., 3:9].reshape(-1,6)),
                                      rot6d_to_R_batch(target[..., 3:9].reshape(-1,6))).reshape(position.shape)
        truth, guessed = target[..., 9] >= .5, value[..., 9] >= .5
        def f1(rows):
            a,b = guessed[:, rows],truth[:, rows]
            tp=(a&b).sum().item();fp=(a&~b).sum().item();fn=(~a&b).sum().item()
            return 2*tp/max(1,2*tp+fp+fn)
        return dict(frames=len(value),pos_err_w_m=float(position.mean()),rot_err_w_deg=float(rotation.mean()),
            grasp_f1_w=f1(slice(None)),grasp_accuracy=float((truth==guessed).float().mean()),
            pos_err_k1_m=float(position[:,0].mean()),pos_err_kK_m=float(position[:,-1].mean()),
            rot_err_k1_deg=float(rotation[:,0].mean()),rot_err_kK_deg=float(rotation[:,-1].mean()),
            grasp_f1_k1=f1(0),grasp_f1_kK=f1(-1))
    return metric(pred), metric(hold), dict(pred=pred.numpy(),target=target.numpy(),hold=hold.numpy(),paths=paths)


def preview(path, arrays, cfg, stats, variant):
    source = json.loads(Path(arrays['paths'][0]).read_text())
    image = cv2.imread(source['obs']['rgb_WoArm_WArmObjKpts_path'])
    K=np.asarray(source['metadata']['k']).reshape(3,3)
    camera = np.linalg.inv(source['metadata']['c2w']) if variant == 'head_marker_ICT' else np.eye(4)
    for field,color in [('target',(50,220,70)),('pred',(70,80,255))]:
        xyz=arrays[field][0,:,:3]*stats['pos']['std']+stats['pos']['mean']
        xyz=xyz@camera[:3,:3].T+camera[:3,3];pixel=xyz@K.T
        previous=None
        for point,z in zip(pixel,xyz[:,2]):
            if z<=.02:previous=None;continue
            uv=point[:2]/point[2]
            if not np.isfinite(uv).all() or abs(uv).max()>30000:previous=None;continue
            current=tuple(np.rint(uv).astype(int))
            if previous is not None:cv2.line(image,previous,current,color,1,cv2.LINE_AA)
            previous=current
    image=cv2.resize(image,(640,360))
    cv2.putText(image,'GREEN: dataset labels  RED: policy prediction',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(path),image)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--variant',choices=['head_marker_ICT','head_obj_ICT'],required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();common=json.loads(args.config.read_text())
    out=Path(common['output'])/('preflight' if args.smoke else 'runs')/args.variant
    assert out.resolve()==out and out.is_relative_to('/opt/ego2multi/workspace/others/humanego')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.write(str(os.getpid()));lock.flush()
    status=out/'status.json'
    try:
        write(status,dict(status='loading',pid=os.getpid(),variant=args.variant,updated_utc=now()))
        intake=json.loads((Path(common['processed'])/'validation.json').read_text())
        prepared=Path(common['prepared']);data=json.loads((prepared/'dataset.json').read_text())
        assert intake['status']=='passed' and intake['camera_episodes']==common.get('expected_camera_episodes',100) and data['status']=='passed'
        cfg=configuration(common,args.variant,out)
        cv2.setNumThreads(1);torch.set_num_threads(4);set_seed(cfg.seed)
        train,validation,stats,split=load_pair(prepared,args.variant,cfg)
        assert len(train.sessions)==49 and len(validation.sessions)==1
        train_counts={n:0 for n in split['train']}
        for p in train.samples:train_counts[Path(p).parents[3].name]+=1
        if not all(train_counts.values()):raise ValueError('A training recording has no valid 50-step window')
        files=['scripts/train_humanego_head_1118.py','scripts/humanego_head_1118_data.py',
               'scripts/prepare_humanego_head_1118.py','scripts/ict_6d_policy.py',
               'training/FlowMatchingModel.py','training/FlowMatchingDataloader.py','training/FlowMatchingTrainer.py',
               'cfg/training/serve_bread/HumanEgo.yaml','utils/utils_math.py']
        identity=dict(common=common,variant=args.variant,sources={p:sha(ROOT/p) for p in files},
                      dataset_sha256=sha(prepared/'dataset.json'),split_sha256=sha(prepared/'split.json'))
        old=out/'identity.json'
        if old.exists() and json.loads(old.read_text())!=identity:raise ValueError('Changed experiment identity')
        write(old,identity);write(out/'config.json',dict(asdict(cfg),variant=args.variant,policy_image='head_left',
            policy_right=False,policy_depth=False,policy_pointcloud=False,split_counts=[49,1],
            coordinate_reference='desk_marker' if args.variant=='head_marker_ICT' else 'HEAD camera at observation time',
            source_recipe='ours_hawor_pinch_v1',source_dataset=str(prepared),current_state_offline_future_fitted=True,
            hand_pose_source='1118 stereo midpoint and independent HEAD HaWoR; aria_mps is only the upstream JSON hands-key selector',
            upstream_training_function='training.FlowMatchingTrainer.train_one_epoch',
            changes_from_release=['ZED HEAD left; actual left gripper instead of Aria right hand',
                'marker reference in head_marker_ICT; current camera reference in head_obj_ICT',
                'strict complete valid future chunks instead of forward filling absent labels',
                'calibrated image dimensions and no spotlight for absent/out-of-image anchor',
                'decode binary-regression grasp with threshold .5, without a second sigmoid',
                'explicit recording split and atomic resumable checkpoints']))
        write(out/'normalization.json',dict(stats,fit_recordings=split['train'],validation_excluded=True))
        write(out/'split.json',split)
        write(out/'dataset.json',dict(train_recordings=49,validation_recordings=1,train_windows=len(train),
            validation_windows=len(validation),train_windows_per_recording=train_counts,horizon=50))
        model=make_policy(dict(horizon=cfg.pred_horizon,max_ict=cfg.max_ict,image_size=cfg.image_size)).to(cfg.device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
        ema=EMAModel(model,decay=cfg.ema_decay)
        scaler=torch.amp.GradScaler('cuda',enabled=cfg.use_amp)
        if args.smoke:
            smoke_train=Subset(train,list(range(min(64,len(train)))))
            smoke_validation=Subset(validation,list(range(min(32,len(validation)))))
            before=[p.detach().clone() for p in list(model.parameters())[:4]]
            result,steps=train_one_epoch(model,loader(smoke_train,cfg,True),opt,scaler,cfg,1,0,
                                       max(1,len(smoke_train)//cfg.batch_size)*cfg.epochs,ema)
            assert steps>=2 and np.isfinite(result['loss'])
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            change=max(float((p.detach()-v).abs().max()) for p,v in zip(model.parameters(),before))
            assert change>0
            metric,hold,arrays=evaluate(model,loader(smoke_validation,cfg),cfg,stats)
            preview(out/'validation_preview.jpg',arrays,cfg,stats,args.variant)
            write(out/'preflight.json',dict(status='passed',optimizer_updates=steps,loss=result['loss'],
                finite_gradients=True,parameter_max_change=change,validation=metric,hold_current=hold,
                rgb_input_shape=[3,*cfg.image_size],policy_right=False,policy_depth=False,policy_pointcloud=False))
            write(status,dict(status='passed',variant=args.variant,updated_utc=now()));return
        train_loader=loader(train,cfg,True);validation_loader=loader(validation,cfg)
        start_epoch,global_step,best_score,best_epoch=1,0,float('inf'),0
        latest=out/'latest.pt'
        if latest.exists():
            checkpoint=torch.load(latest,map_location=cfg.device,weights_only=False)
            if checkpoint['identity'] != identity:raise ValueError('Checkpoint belongs to a different experiment')
            model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['opt'])
            ema.shadow=checkpoint['ema'];scaler.load_state_dict(checkpoint['scaler'])
            start_epoch=checkpoint['epoch']+1;global_step=checkpoint['global_step']
            best_score,best_epoch=checkpoint['best_score'],checkpoint['best_epoch']
            random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
            torch.set_rng_state(checkpoint['torch_rng'].cpu());torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu())
        history=[];history_path=out/'epochs.jsonl'
        if history_path.exists():
            history=[json.loads(line) for line in history_path.read_text().splitlines() if json.loads(line)['epoch']<start_epoch]
            history_path.write_text(''.join(json.dumps(r)+'\n' for r in history))
        total_steps=cfg.epochs*len(train_loader);started=time.monotonic()
        for epoch in range(start_epoch,cfg.epochs+1):
            tick=time.monotonic()
            write(status,dict(status='training',pid=os.getpid(),variant=args.variant,epoch=epoch-1,
                active_epoch=epoch,target_epochs=cfg.epochs,optimizer_updates=global_step,updated_utc=now()))
            result,global_step=train_one_epoch(model,train_loader,opt,scaler,cfg,epoch,global_step,total_steps,ema)
            ema.apply_shadow()
            metric,hold,arrays=evaluate(model,validation_loader,cfg,stats)
            score=metric['pos_err_w_m']+metric['rot_err_w_deg']/100.-metric['grasp_f1_w']*.1
            if not np.isfinite(score):raise FloatingPointError('Nonfinite validation score')
            if score<best_score:
                best_score,best_epoch=score,epoch
                save_torch(out/'best.pt',dict(epoch=epoch,model=model.state_dict(),cfg=asdict(cfg),
                    stats=stats,variant=args.variant,identity=identity,validation=metric))
                write(out/'best_validation.json',dict(epoch=epoch,score=score,metrics=metric,hold_current=hold))
            if epoch==1 or epoch%100==0 or epoch==cfg.epochs:
                preview(out/f'validation_epoch_{epoch:04d}.jpg',arrays,cfg,stats,args.variant)
            ema.restore()
            row=dict(epoch=epoch,**result,**metric,hold_current=hold,elapsed_s=round(time.monotonic()-tick,3))
            history.append(row)
            with history_path.open('a') as stream:stream.write(json.dumps(row)+'\n')
            if epoch==1 or epoch%5==0 or epoch==cfg.epochs:
                save_torch(latest,dict(epoch=epoch,global_step=global_step,model=model.state_dict(),
                    opt=opt.state_dict(),ema=ema.shadow,scaler=scaler.state_dict(),best_score=best_score,best_epoch=best_epoch,
                    python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),identity=identity,cfg=asdict(cfg)))
                plot_train_curve(history,str(out));plot_eval_curve(history,str(out))
            write(out/'eval_snapshots'/f'eval_ep_{epoch:04d}.json',dict(epoch=epoch,**metric,hold_current=hold))
            write(status,dict(status='training' if epoch<cfg.epochs else 'final_evaluation',pid=os.getpid(),
                variant=args.variant,epoch=epoch,target_epochs=cfg.epochs,optimizer_updates=global_step,best_epoch=best_epoch,
                epoch_seconds=row['elapsed_s'],validation=metric,updated_utc=now()))
            print(json.dumps(dict(variant=args.variant,epoch=epoch,loss=result['loss'],validation=metric,
                                  best_epoch=best_epoch,seconds=row['elapsed_s'])),flush=True)
        checkpoint=torch.load(out/'best.pt',map_location=cfg.device,weights_only=False)
        model.load_state_dict(checkpoint['model'])
        metric,hold,arrays=evaluate(model,validation_loader,cfg,stats)
        np.savez_compressed(out/'validation_predictions.npz',**{k:np.asarray(v) for k,v in arrays.items()})
        preview(out/'validation_best.jpg',arrays,cfg,stats,args.variant)
        write(out/'metrics.json',dict(best_epoch=checkpoint['epoch'],validation=metric,hold_current=hold,
            test_recordings=0,selection_and_metrics_use_the_single_validation_recording=True,
            ground_truth_robot_rollout_evaluated=False,wall_seconds=time.monotonic()-started))
        write(status,dict(status='complete',variant=args.variant,epoch=cfg.epochs,best_epoch=checkpoint['epoch'],
                          validation=metric,updated_utc=now()))
    except Exception as error:
        write(status,dict(status='failed',variant=args.variant,error=repr(error),traceback=traceback.format_exc(),updated_utc=now()))
        raise


if __name__=='__main__':main()
