#!/usr/bin/env python3
"""Train HumanEgo ICT + flow matching on older ours labels and full object SE(3).

One FIX left RGB image; no depth/right-image/PCD policy branches. Geometry front
end still requires metric RGB-D at deployment. Robot SDKs are never imported.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ict_6d_data import load_datasets
from ict_6d_policy import make_policy
from prepare_ict_object_6d import digest, write_json
from train_our_data_act import metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def move(batch, device, image_size):
    result = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    result['x_rgb'] = F.interpolate(result.pop('rgb').float()/255., size=image_size,
                                     mode='bilinear', align_corners=False)
    return result


def loss_for_batch(model, data, generator=None):
    target = data['target']
    noise = torch.randn(target.shape, dtype=target.dtype, device=target.device, generator=generator)
    t = torch.rand((len(target), 1), device=target.device, generator=generator)
    xt = (1-t[:, :, None])*noise+t[:, :, None]*target
    pred = model(x_rgb=data['x_rgb'], x_ict=data['x_ict'], ict_mask=data['ict_mask'],
                 x_t=xt, t=t, anchor_uv=data['anchor_uv'])
    # Grasp is a binary 0/1 regression target, as in the official dataloader.
    # It must be decoded with clip/threshold .5, not a second sigmoid.
    return model.compute_loss(pred, {'v_target': target-noise},
                              weights=dict(w_flow=1., w_pos=5., w_rot=1., w_g=10.))


class EMA:
    def __init__(self, model, decay=.999):
        self.decay = decay
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1-self.decay)
            else:
                self.shadow[key].copy_(value)

    @contextmanager
    def apply(self, model):
        backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def make_loader(dataset, config, *, shuffle=False):
    workers = config['workers'] if shuffle else 0
    return DataLoader(dataset, batch_size=config['batch_size'] if shuffle else 64,
                      shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, drop_last=False)


@torch.inference_mode()
def validation_loss(model, loader, device, config):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(17031)
    sums = dict(loss=0., position=0., rotation=0., grasp=0.)
    count = 0
    for batch in loader:
        data = move(batch, device, config['image_size'])
        with amp(device):
            losses = loss_for_batch(model, data, generator)
        n = len(data['target'])
        for out, field in [('loss', 'loss'), ('position', 'loss_pos'), ('rotation', 'loss_rot'), ('grasp', 'loss_g')]:
            sums[out] += float(losses[field])*n
        count += n
    return {key: value/count for key, value in sums.items()}


@torch.inference_mode()
def sample_actions(model, data, config, generator):
    x = torch.randn(data['target'].shape, device=data['target'].device, generator=generator)
    dt = 1/config['num_inference_steps']
    with amp(x.device):
        for step in range(config['num_inference_steps']):
            t = torch.full((len(x), 1), step*dt, device=x.device)
            pred = model(x_rgb=data['x_rgb'], x_ict=data['x_ict'], ict_mask=data['ict_mask'],
                         x_t=x, t=t, anchor_uv=data['anchor_uv'])
            x = x+dt*pred['v_pred'].float()
    if not torch.isfinite(x).all():
        raise FloatingPointError('Nonfinite ODE sample')
    x[..., 9].clamp_(0., 1.)
    return x


@torch.inference_mode()
def evaluate(model, loader, device, config, stats, *, seed=17032):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    arrays = dict(pred=[], target=[], hold=[], sample_index=[])
    for batch in loader:
        data = move(batch, device, config['image_size'])
        arrays['pred'].append(sample_actions(model, data, config, generator).cpu().numpy())
        arrays['target'].append(batch['target'].numpy())
        arrays['hold'].append(batch['hold'][:, None].expand(-1, config['horizon'], -1).numpy())
        arrays['sample_index'].append(batch['sample_index'].numpy())
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    return metrics(arrays['pred'], arrays['target'], stats), metrics(arrays['hold'], arrays['target'], stats), arrays


def selection_score(metric):
    result = metric['all']
    return result['position_mm_mean']+.5*result['rotation_deg_mean']+20*(1-result['grasp']['f1'])


def cpu_state(state):
    return {key: value.detach().cpu() for key, value in state.items()}


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.partial')
    torch.save(value, temporary)
    temporary.replace(path)


def preflight(model, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
    data = move(next(iter(loader)), device, config['image_size'])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.monotonic()
    losses_seen = []
    gradient_norms = {}
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        with amp(device):
            losses = loss_for_batch(model, data)
        if not torch.isfinite(losses['loss']):
            raise FloatingPointError('Nonfinite preflight loss')
        losses['loss'].backward()
        if step == 0:
            for name in ['state_proj.weight', 'rgb_embed.proj.weight', 'head_v.weight']:
                param = dict(model.named_parameters())[name]
                norm = float(param.grad.norm())
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError('Missing or nonfinite gradient in '+name)
                gradient_norms[name] = norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        losses_seen.append(float(losses['loss']))
    torch.cuda.synchronize(device)
    elapsed = time.monotonic()-started
    return dict(status='passed', batch_size=len(data['target']),
                image_shape=list(data['x_rgb'].shape), token_shape=list(data['x_ict'].shape),
                active_tokens=data['ict_mask'].sum(0).cpu().tolist(),
                future_shape=list(data['target'].shape), finite_losses=losses_seen,
                gradient_norms=gradient_norms, seconds_per_update=elapsed/3,
                cuda_peak_memory_gb=torch.cuda.max_memory_allocated(device)/1e9,
                no_test_episode_forwarded=True, smoke_optimizer_updates_discarded=True)


def base_config(args):
    return dict(model='HumanEgo_ICT_full_SE3_FlowMatching', epochs=args.epochs,
                batch_size=args.batch_size, workers=args.workers, seed=7,
                horizon=8, action_dim=10, max_ict=8, image_size=[240, 320],
                camera_names=['fix_left'], use_depth=False, use_pcd_features=False,
                lr=1e-4, weight_decay=.01, grad_clip=1., warmup_updates=200,
                min_lr_ratio=.05, ema_decay=.999, eval_every=10,
                num_inference_steps=20, max_delta_time_s=.1,
                architecture='official HumanEgo FlowMatchingModel, 384 dimensions, 6 layers, 8 heads',
                pretrained_backbone=None, image_normalization='RGB float 0..1, no ImageNet normalization',
                image_augmentation='none; preserve source full-image geometry and baseline images',
                source_action_variant='old ours distance-smoothed, pre new_skill_1118',
                input_reference_frame='robot_base', output_reference_frame='robot_base',
                action_encoding='absolute_base_flange',
                pose_point='output URDF flange; input ICT gripper at flange @ saved T_flange_grasp',
                token_layout='type1 + pose9 + full gripper-in-entity9 + flag1; pad to 8x20',
                entity_order=['gripper', 'ring (anchor)', 'lemon', 'padding'],
                object_pose_dimensionality='6 DoF SE3; XYZ3 and interleaved rotation6 at model input',
                object_pose_source='current native left RGB-D geometry; PCA initialization, causal ICP; ring measured plane',
                object_orientation_limitations='estimated geometric frames; ring axial yaw uses SO2 marker-X gauge; lemon axial spin weakly observable',
                current_state_uses_future_frames=True,
                observation_limitation='old ours state and rendered gripper use offline fitted demonstrations; live robot feedback differs',
                object_pose_uses_future_frames=False, object_pose_uses_actions=False,
                deployment_frontend_requires='left RGB plus aligned metric depth and saved base-camera/tool calibration',
                action_grasp='binary 0/1 regression; clip and threshold at .5 without sigmoid',
                done_supervised=False, auxiliary_tasks=False,
                differences_from_released_config=['ZED FIX left instead of Aria', '8-step horizon for existing ACT comparison instead of 50',
                    'robot-base flange targets instead of camera-frame human hand',
                    'RGB-D estimated geometric object SE3 instead of published object preprocessing',
                    'no image/target temporal augmentation', 'missing anchor spotlight disabled'],
                split_counts=[48, 1, 1], swanlab_step_unit='epoch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root', type=Path, default=ROOT/'our_data/1112_50_act_ours_targets_v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = base_config(args)
    status_path = args.output/'status.json'
    if not args.resume and (args.output/'epochs.jsonl').exists():
        raise ValueError('Existing training history; use --resume')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_bf16_supported():
        raise ValueError('This run requires a CUDA device supporting bfloat16')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    seed_all(config['seed'])
    try:
        pose_status = json.loads((args.output/'object_pose_status.json').read_text())
        if pose_status['status'] != 'passed' or pose_status['completed'] != 50:
            raise ValueError('All 50 object pose episodes must finish first')
        write_json(status_path, dict(status='loading', pid=os.getpid(), config=config))
        datasets, stats, report = load_datasets(args.old_root, args.output/'object_poses', config, args.output)
        config.update(optimizer_updates_per_epoch=math.ceil(len(datasets['train'])/config['batch_size']),
                      planned_optimizer_updates=math.ceil(len(datasets['train'])/config['batch_size'])*config['epochs'])
        snapshot = args.output/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        sources = [Path(__file__), ROOT/'scripts/ict_6d_data.py', ROOT/'scripts/ict_6d_policy.py',
                   ROOT/'scripts/prepare_ict_object_6d.py', ROOT/'scripts/train_our_data_act.py',
                   ROOT/'training/FlowMatchingModel.py', ROOT/'utils/utils_math.py']
        config['source_sha256'] = {str(p.relative_to(ROOT)): digest(p) for p in sources}
        for p in sources:
            target = snapshot/p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
        write_json(args.output/'config.json', config)
        model = make_policy(config).to(device)
        for param in model.head_done.parameters():
            param.requires_grad_(False)
        if not args.resume:
            verification = preflight(model, datasets['train'], config, device)
            write_json(args.output/'verification.json', verification)
            print(json.dumps(dict(preflight=verification)), flush=True)
            if args.preflight_only:
                write_json(status_path, dict(verification, status='preflight_passed'))
                return
            # Benchmark optimizer updates are not part of the real run.
            del model
            torch.cuda.empty_cache()
            seed_all(config['seed'])
            model = make_policy(config).to(device)
            for param in model.head_done.parameters():
                param.requires_grad_(False)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                     lr=config['lr'], weight_decay=config['weight_decay'])
        ema = EMA(model, config['ema_decay'])
        start_epoch, global_step, best_score, best_epoch = 1, 0, float('inf'), 0
        elapsed_prior = 0.
        if args.resume:
            checkpoint = torch.load(args.output/'latest.pt', map_location=device, weights_only=False)
            if checkpoint['config'] != config:
                raise ValueError('Resume configuration or code differs from saved checkpoint')
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            ema.shadow = {k: v.to(device) for k, v in checkpoint['ema'].items()}
            start_epoch, global_step = checkpoint['epoch']+1, checkpoint['global_step']
            best_score, best_epoch = checkpoint['best_score'], checkpoint['best_epoch']
            elapsed_prior = checkpoint['elapsed_seconds']
            history_path = args.output/'epochs.jsonl'
            rows = [json.loads(l) for l in history_path.read_text().splitlines()]
            # A checkpoint is durable before its matching history/status row.
            # Keep only rows covered by that optimizer state.
            rows = [r for r in rows if r['epoch'] < start_epoch]
            history_path.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))
            torch.set_rng_state(checkpoint['rng_cpu'].cpu())
            torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint['rng_cuda']])
        train_loader = make_loader(datasets['train'], config, shuffle=True)
        val_loader = make_loader(datasets['validation'], config)
        started = time.monotonic()
        for epoch in range(start_epoch, config['epochs']+1):
            epoch_started = time.monotonic()
            model.train()
            sums = dict(loss=0., position=0., rotation=0., grasp=0.)
            count = 0
            for batch in train_loader:
                progress = max(0, global_step-config['warmup_updates'])/max(1, config['planned_optimizer_updates']-config['warmup_updates'])
                factor = min((global_step+1)/config['warmup_updates'], 1.)*(config['min_lr_ratio']+(1-config['min_lr_ratio'])*.5*(1+math.cos(math.pi*progress)))
                lr = config['lr']*factor
                for group in optimizer.param_groups:
                    group['lr'] = lr
                data = move(batch, device, config['image_size'])
                optimizer.zero_grad(set_to_none=True)
                with amp(device):
                    losses = loss_for_batch(model, data)
                if not torch.isfinite(losses['loss']):
                    raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, update {global_step}')
                losses['loss'].backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                ema.update(model)
                n = len(data['target'])
                for out, field in [('loss', 'loss'), ('position', 'loss_pos'), ('rotation', 'loss_rot'), ('grasp', 'loss_g')]:
                    sums[out] += float(losses[field])*n
                count += n
                global_step += 1
            row = dict(epoch=epoch, optimizer_updates=global_step,
                       train={key: value/count for key, value in sums.items()},
                       learning_rate=lr, gradient_norm_last_batch=float(norm),
                       elapsed_seconds=elapsed_prior+time.monotonic()-started)
            # Validate actual ODE samples and select checkpoints on EMA weights.
            with ema.apply(model):
                row['validation_flow'] = validation_loss(model, val_loader, device, config)
                if epoch == 1 or epoch % config['eval_every'] == 0 or epoch == config['epochs']:
                    result, hold, _ = evaluate(model, val_loader, device, config, stats)
                    row.update(validation=result, hold_current=hold, selection_score=selection_score(result))
                    if row['selection_score'] < best_score:
                        best_score, best_epoch = row['selection_score'], epoch
                        save_torch(args.output/'best.pt', dict(model=cpu_state(model.state_dict()),
                            config=config, stats=stats, epoch=epoch, validation=result,
                            checkpoint_kind='EMA inference weights'))
                        write_json(args.output/'best_validation.json', dict(epoch=epoch, metrics=result, hold_current=hold, score=best_score))
            if epoch % 10 == 0 or epoch == 1 or epoch == config['epochs']:
                save_torch(args.output/'latest.pt', dict(model=cpu_state(model.state_dict()),
                    ema=cpu_state(ema.shadow), optimizer=optimizer.state_dict(), epoch=epoch,
                    global_step=global_step, best_score=best_score, best_epoch=best_epoch,
                    config=config, stats=stats, elapsed_seconds=row['elapsed_seconds'],
                    rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all()))
            row['epoch_seconds'] = time.monotonic()-epoch_started
            with (args.output/'epochs.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                stream.flush()
            write_json(status_path, dict(status='training', pid=os.getpid(), epoch=epoch,
                target_epochs=config['epochs'], optimizer_updates=global_step,
                updates_per_epoch=config['optimizer_updates_per_epoch'], best_epoch=best_epoch,
                epoch_seconds=row['epoch_seconds'], elapsed_seconds=row['elapsed_seconds'],
                recent_train_loss=row['train']['loss'], recent_val_flow_loss=row['validation_flow']['loss'],
                updated_utc=datetime.now(timezone.utc).isoformat()))
            print(json.dumps(row, allow_nan=False), flush=True)
        checkpoint = torch.load(args.output/'best.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        test_loader = make_loader(datasets['test'], config)
        test, hold, arrays = evaluate(model, test_loader, device, config, stats, seed=17033)
        np.savez_compressed(args.output/'test_predictions.npz', **arrays)
        write_json(args.output/'metrics.json', dict(best_epoch=checkpoint['epoch'],
            validation=checkpoint['validation'], test=test, hold_current_test=hold,
            test_evaluations_this_run=1, runtime_limitation=config['observation_limitation']))
        write_json(status_path, dict(status='complete', epoch=config['epochs'], best_epoch=checkpoint['epoch'],
                                    optimizer_updates=global_step, test_evaluations_this_run=1,
                                    updated_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as error:
        if not isinstance(error, SystemExit) or error.code:
            write_json(status_path, dict(status='failed', pid=os.getpid(), error_type=type(error).__name__,
                                        error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
