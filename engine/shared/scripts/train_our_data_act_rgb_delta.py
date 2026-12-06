#!/usr/bin/env python3
"""Train RGB-only original ACT with current-flange-relative future delta actions.

All 8 future poses are relative to the same current causal observed flange.
Base-frame XYZ displacement and R_current.T @ R_future are learned; grasp stays
absolute. Evaluation decodes actions to absolute base-flange poses. Prepared
RGB-D files are reused but their depth payload is never deserialized. The
current state is an estimated demo proxy, not measured robot feedback.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import gc
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from act_rgb_delta_policy import ACTRGBDeltaPolicy, DEFAULT_VENDOR, OFFICIAL_COMMIT
from act_delta_actions import (DELTA_CONTRACT, decode_delta_actions,
                               encode_delta_actions, normalize_delta_actions)
from train_our_data_act import (autocast, check_rotation6d, json_write,
                               make_split, metrics, sha256, windows)


SCRIPT = Path(__file__).resolve()
MODEL_SOURCE = SCRIPT.with_name('act_rgb_delta_policy.py')
DELTA_SOURCE = SCRIPT.with_name('act_delta_actions.py')
HELPER_SOURCE = SCRIPT.with_name('train_our_data_act.py')
READ_FIELDS = ('rgb', 'state_action10', 'target_action10',
               'frame_index', 'time_s', 'valid')


def read_rgb_episode(path, image_size, target_version='nn_v5'):
    """Read only RGB whitelist arrays; never access archive[depth]."""
    with np.load(path, allow_pickle=False) as archive:
        missing = set(READ_FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        data = {key: archive[key].copy() for key in READ_FIELDS}
        if target_version != 'v6':
            description = json.loads(str(archive['metadata_json']))
            if description.get('target_version') != target_version:
                raise ValueError(f'{path}: target version does not match {target_version}')
            if description.get('current_state_causal') is not True:
                raise ValueError(f'{path}: current state must use causal observations')
    n = len(data['time_s'])
    height, width = image_size
    shapes = dict(rgb=(n, height, width, 3), state_action10=(n, 10),
                  target_action10=(n, 10),
                  frame_index=(n,), time_s=(n,), valid=(n,))
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f'{path}: {key} has {data[key].shape}, expected {shape}')
    if data['rgb'].dtype != np.uint8 or data['valid'].dtype != np.bool_:
        raise ValueError(f'{path}: RGB must be uint8 and valid must be boolean')
    if data['frame_index'].dtype.kind not in 'iu':
        raise ValueError(f'{path}: frame_index must be integer')
    if n == 0 or not (np.diff(data['frame_index']) > 0).all():
        raise ValueError(f'{path}: empty or unordered frame_index')
    if not np.isfinite(data['time_s']).all() or not (np.diff(data['time_s']) > 0).all():
        raise ValueError(f'{path}: time_s must be finite and increasing')
    for key in ('state_action10', 'target_action10'):
        active = data[key][data['valid']]
        if data[key].dtype.kind != 'f' or not np.isfinite(active).all():
            raise ValueError(f'{path}: valid {key} must be finite floating values')
        check_rotation6d(active[:, 3:9], f'{path}:{key}')
    for key in ('state_action10', 'target_action10'):
        if not np.isin(data[key][data['valid'], 9], [0., 1.]).all():
            raise ValueError(f'{path}: valid grasp must be binary 0/1')
    data.update(name=path.stem, path=str(path.resolve()))
    return data


def delta_normalization(episodes, config):
    """Estimate independent absolute-state/delta-action stats from train only."""
    points = np.concatenate([data[key][data['valid'], :3] for data in episodes
                             for key in ('state_action10', 'target_action10')])
    stats = dict(pos_mean=points.mean(0).tolist(),
                 pos_std=np.maximum(points.std(0), .01).tolist(),
                 policy='Training episodes only; same absolute state+target XYZ normalization as baseline; std floor 0.01 m')
    deltas = []
    for data in episodes:
        starts, _ = windows(data, config['horizon'], config['sample_stride'],
                            config['max_delta_time_s'])
        if starts:
            starts = np.asarray(starts)
            future = starts[:, None] + np.arange(1, config['horizon'] + 1)
            deltas.append((data['target_action10'][future, :3] -
                           data['state_action10'][starts, None, :3]).reshape(-1, 3))
    if not deltas:
        raise ValueError('Training episodes have no complete causal future delta windows')
    values = np.concatenate(deltas).astype(np.float64)
    stats.update(delta_pos_mean=values.mean(0).tolist(),
                 delta_pos_std=np.maximum(values.std(0), .01).tolist(),
                 delta_future_samples=int(len(values)),
                 delta_policy='Training episodes and valid full future windows only; each horizon equally weighted; std floor 0.01 m',
                 state_policy='Train state+target absolute XYZ combined as baseline; std floor 0.01 m; no camera extrinsics input')
    return stats


class RGBDeltaEpisodeDataset(Dataset):
    def __init__(self, episodes, config, stats):
        self.episodes, self.config, self.stats = episodes, config, stats
        self.samples, self.segment_report = [], []
        for episode, data in enumerate(episodes):
            starts, segments = windows(data, config['horizon'], config['sample_stride'],
                                        config['max_delta_time_s'])
            self.samples.extend((episode, frame) for frame in starts)
            self.segment_report.append(dict(episode=data['name'], frames=len(data['valid']),
                                            valid_frames=int(data['valid'].sum()),
                                            windows=len(starts), segments=segments))
        self.pos_mean = np.asarray(stats['pos_mean'], np.float32)
        self.pos_std = np.asarray(stats['pos_std'], np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode, frame = self.samples[index]
        data = self.episodes[episode]
        anchor = data['state_action10'][frame].astype(np.float32, copy=True)
        state = anchor.copy()
        state[:3] = (state[:3] - self.pos_mean) / self.pos_std
        future = frame + np.arange(1, self.config['horizon'] + 1)
        absolute = data['target_action10'][future].astype(np.float32, copy=True)
        target = normalize_delta_actions(encode_delta_actions(anchor, absolute), self.stats)
        return dict(rgb=torch.from_numpy(data['rgb'][frame].transpose(2, 0, 1).copy())[None],
                    state=torch.from_numpy(state[:self.config['state_dim']].copy()),
                    target=torch.from_numpy(target), anchor=torch.from_numpy(anchor),
                    target_absolute=torch.from_numpy(absolute), hold=torch.from_numpy(anchor.copy()),
                    real=torch.ones(self.config['horizon'], dtype=torch.bool),
                    sample_index=torch.tensor(index))


def loader(dataset, batch_size, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)


def move(batch, device):
    data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    data['rgb'] = data['rgb'].float() / 255.
    return data


def original_losses(model, result, target):
    error = (result['actions'].float() - target).abs()
    terms = model.loss(result, target)
    # Component losses are diagnostic only. Official total is equal weighting
    # across all ten action coordinates, not sum of separately weighted groups.
    components = torch.stack([terms['loss'], error[..., :3].mean(),
                              error[..., 3:9].mean(), error[..., 9].mean(),
                              terms['kl'], terms['l1']])
    return terms['loss'], components


def forward_batch(model, data, training=False):
    arguments = {}
    if training:
        arguments.update(actions=data['target'], real=data['real'])
    return model(data['rgb'], data['state'], **arguments)


@torch.inference_mode()
def evaluate(model, data_loader, stats, device, return_arrays=False):
    """Prior predictions decoded to absolute metres/SO(3) before metrics."""
    model.eval()
    gathered = {key: [] for key in ('pred', 'target', 'hold', 'anchor',
                                    'pred_delta_normalized', 'target_delta_normalized',
                                    'sample_index')}
    for batch in data_loader:
        data = move(batch, device)
        with autocast(device):
            result = forward_batch(model, data)
        prediction = result['actions'].float()
        if not torch.isfinite(prediction).all() or result['kl'].item() != 0:
            raise FloatingPointError('Inference must be finite and use zero-z prior')
        raw = prediction.cpu().numpy()
        anchor = batch['anchor'].numpy()
        gathered['pred'].append(decode_delta_actions(anchor, raw, stats))
        gathered['target'].append(batch['target_absolute'].numpy())
        gathered['hold'].append(np.broadcast_to(anchor[:, None], raw.shape).copy())
        gathered['anchor'].append(anchor)
        gathered['pred_delta_normalized'].append(raw)
        gathered['target_delta_normalized'].append(batch['target'].numpy())
        gathered['sample_index'].append(batch['sample_index'].numpy())
    arrays = {key: np.concatenate(value) for key, value in gathered.items()}
    # Keep the existing result-plotter's decoded absolute-normalized schema.
    # Preserve physical arrays explicitly, and never pass raw deltas to metrics.
    for key in ('pred', 'target', 'hold'):
        arrays[key + '_absolute'] = arrays[key].copy()
        arrays[key][..., :3] = ((arrays[key][..., :3] - np.asarray(stats['pos_mean'])) /
                                 np.asarray(stats['pos_std']))
    output = (metrics(arrays['pred'], arrays['target'], stats),
              metrics(arrays['hold'], arrays['target'], stats))
    return (*output, arrays) if return_arrays else output


def verify_delta_contract(datasets, stats):
    """Round-trip every available window and verify original absolute labels."""
    report = dict(passed=True, splits={}, depth_loaded=False,
                  common_current_anchor_for_all_horizons=True,
                  metrics_arrays='decoded absolute base-flange XYZ normalized with absolute pos stats + rotation6 + absolute grasp')
    for name, dataset in datasets.items():
        largest_xyz, largest_rotation, largest_grasp, count = 0., 0., 0., 0
        for episode, frame in dataset.samples:
            data = dataset.episodes[episode]
            anchor = data['state_action10'][frame]
            future = frame + np.arange(1, dataset.config['horizon'] + 1)
            truth = data['target_action10'][future]
            normalized = normalize_delta_actions(encode_delta_actions(anchor, truth), stats)
            decoded = decode_delta_actions(anchor, normalized, stats)
            largest_xyz = max(largest_xyz, float(np.max(np.abs(decoded[..., :3] - truth[..., :3]))))
            largest_rotation = max(largest_rotation, float(np.max(np.abs(decoded[..., 3:9] - truth[..., 3:9]))))
            largest_grasp = max(largest_grasp, float(np.max(np.abs(decoded[..., 9] - truth[..., 9]))))
            count += len(future)
        if largest_xyz > 2e-7 or largest_rotation > 2e-5 or largest_grasp != 0:
            raise AssertionError(f'Delta encoding loses original {name} labels: {largest_xyz}, {largest_rotation}, {largest_grasp}')
        report['splits'][name] = dict(windows=len(dataset), future_samples=count,
                                     max_xyz_error_m=largest_xyz,
                                     max_rotation6_error=largest_rotation,
                                     max_grasp_error=largest_grasp)
    return report


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def make_rgb_split(names, seed, counts=None):
    """Split whole episodes; retain the original 39-demo split by default."""
    if counts is None:
        return make_split(names, seed)
    if len(counts) != 3 or any(count < 1 for count in counts):
        raise ValueError('split-counts must contain three positive integers')
    if len(names) != len(set(names)) or sum(counts) != len(names):
        raise ValueError('split-counts must account for every unique episode')
    order = np.random.default_rng(seed).permutation(sorted(names)).tolist()
    train_end, validation_end = counts[0], counts[0] + counts[1]
    split = dict(train=sorted(order[:train_end]),
                 validation=sorted(order[train_end:validation_end]),
                 test=sorted(order[validation_end:]))
    assert sorted(sum(split.values(), [])) == sorted(names)
    assert all(set(split[a]).isdisjoint(split[b]) for a, b in
               [('train', 'validation'), ('train', 'test'), ('validation', 'test')])
    return split


def verify_batch(model, dataset, config, device, batch_size=2, steps=1):
    """Real data forward/backward, finite gradients, and safe GPU timing."""
    model.train()
    batch_size = min(batch_size, len(dataset))
    data = move(next(iter(loader(dataset, batch_size, 0))), device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    begun = time.monotonic()
    elapsed = []
    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        step_start = time.monotonic()
        with autocast(device):
            result = forward_batch(model, data, training=True)
            loss, components = original_losses(model, result, data['target'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite real-data verification loss')
        loss.backward()
        if any(not torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None):
            raise FloatingPointError('Nonfinite official ACT gradients')
        synchronize(device)
        elapsed.append(time.monotonic() - step_start)
    gradients = {name: float(parameter.grad.abs().sum()) for name, parameter in (
        ('rgb_backbone', model.model.backbones[0][0].body.conv1.weight),
        ('posterior', model.model.latent_proj.weight),
        ('current_state', model.model.input_proj_robot_state.weight),
        ('action', model.model.action_head.weight))}
    if not all(np.isfinite(value) and value > 0 for value in gradients.values()):
        raise AssertionError(f'Nonfinite/missing gradients: {gradients}')
    if any(parameter.grad is not None for parameter in model.model.is_pad_head.parameters()):
        raise AssertionError('Unsupervised pad head unexpectedly received gradients')
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    free = torch.cuda.mem_get_info(device)[0] if device.type == 'cuda' else None
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(), autocast(device):
        prior = forward_batch(model, data)
        repeat = forward_batch(model, data)
    torch.testing.assert_close(prior['actions'], repeat['actions'], atol=0, rtol=0)
    assert prior['kl'].item() == 0
    result_shape = list(result['actions'].shape)
    report = dict(passed=True, batch_size=batch_size,
                  train={key: float(value) for key, value in zip(
                      ['loss', 'position', 'rotation', 'grasp', 'kl', 'l1'], components.detach().cpu())},
                  shape=result_shape, gradient_l1=gradients,
                  deterministic_zero_latent_inference=True,
                  future_images_or_states_used=False, depth_loaded=config['use_depth'],
                  done_loss_used=False, padding_loss_used=False, optimizer_steps=0,
                  bf16_autocast=device.type == 'cuda' and torch.cuda.is_bf16_supported(),
                  seconds_per_forward_backward=elapsed,
                  elapsed_s=time.monotonic() - begun,
                  peak_cuda_allocated_bytes=peak, cuda_free_bytes_after_backward=free)
    del data, result, prior, repeat, loss, components
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return report


def config_for(args):
    config = dict(policy_type='ACT', model='official tonyzhaozh ACT Cartesian RGB delta-action adaptation',
                official_repository='https://github.com/tonyzhaozh/act', official_commit=OFFICIAL_COMMIT,
                seed=7, fps=15, camera_names=['zed_left'], horizon=8,
                sample_stride=1, max_delta_time_s=.10, image_size=[180, 320],
                state_dim=9 if args.pose_only_state else 10, action_dim=10, hidden_dim=512, dim_feedforward=3200,
                heads=8, encoder_layers=4, decoder_layers=7, latent_dim=32, dropout=.1,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=1e-5, lr_backbone=1e-5, weight_decay=1e-4, kl_weight=10.,
                learning_rate_schedule='fixed official ACT AdamW learning rates',
                use_depth=False, read_array_whitelist=list(READ_FIELDS),
                done_supervised=False, padding_supervised=False,
                action_loss='Original ACT mean L1 across 10 action coordinates + 10*KL',
                input_reference_frame='robot_base', output_reference_frame='base XYZ displacement plus current-flange relative rotation',
                pose_point='URDF flange as prepared',
                current_state='causal raw pre-hold V5 observation; estimated demo proxy, not robot feedback',
                state_layout='flange XYZ3 + row-major rot6' + ('' if args.pose_only_state else ' + current grasp1'),
                use_camera_extrinsics=False, input_images_shape=[1, 3, 180, 320],
                target=f'offline {"V6" if args.target_version == "v6" else args.target_version} smoothed target_action10; final binary grasp',
                **(dict(dataset_variant=args.target_version, split_counts=args.split_counts)
                   if args.target_version != 'v6' or args.split_counts is not None else {}),
                rotation_encoding='R[:, :2].reshape(6), interleaved row-major columns',
                grasp_convention='0=open,1=closed; physical unnormalized regression; clip [0,1], >=.5 closed',
                image_augmentation='none, original ACT RGB ImageNet normalization',
                future_indices='t+1..t+8; full chunks only; split invalid/time/index gaps; no interpolation',
                checkpoint_selection='validation position_mm + .5*rotation_deg + 20*(1-grasp_F1)',
                pretrained_backbone='torchvision ResNet18 ImageNet1K V1',
                backbone_weights=str(args.backbone_weights.resolve()) if args.backbone_weights else None,
                vendor_path=str(args.vendor.resolve()), source=str(args.source.resolve()))
    if args.target_version == 'nn_v5':
        config.update(
            current_state='Causal same-frame Sapiens2-depth/WiLoR HumanEgo pose and raw binary grasp; fixed-open-tool flange mapping; estimated demo proxy, not robot feedback',
            target='Saved nn_v5 smoothed base-flange target_action10; extra 100 ms smoothing; unchanged binary grasp',
            target_uses_offline_future_frames=True,
            current_state_uses_future_frames=False)
    if args.checkpoint_every != 1:
        config['resume_checkpoint_interval_epochs'] = args.checkpoint_every
    config.update(DELTA_CONTRACT)
    config['target_absolute_source'] = config['target']
    config['target'] += '; encoded relative to current causal observed flange, absolute grasp unchanged'
    config['current_state_normalization'] = 'Same train-only absolute XYZ normalization as baseline; camera extrinsics excluded'
    config['test_prediction_arrays'] = 'pred/target/hold: decoded absolute base-flange XYZ normalized using pos_mean/std + rot6 + grasp; *_absolute: physical metres; *_delta_normalized: raw model encoding; anchor: current physical state'
    config['temporal_aggregation'] = False
    return config


def snapshot_sources(output, config):
    snapshot = output / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for source in (SCRIPT, MODEL_SOURCE, DELTA_SOURCE, HELPER_SOURCE):
        shutil.copy2(source, snapshot / source.name)
    vendor = Path(config['vendor_path'])
    shutil.copytree(vendor / 'detr', snapshot / 'act_official_vendor/detr', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for filename in ('LICENSE', 'HUMAN_EGO_ADAPTER.md', 'HUMAN_EGO_ADAPTER.patch'):
        shutil.copy2(vendor / filename, snapshot / 'act_official_vendor' / filename)
    # Shared helper import dynamically loads this file, although the trainer
    # never instantiates it. Preserve the dependency for reproducible imports.
    shared_model = SCRIPT.parents[1] / 'preours/act_policy.py'
    shutil.copy2(shared_model, snapshot / 'act_policy.py')
    code_files = [path for path in snapshot.rglob('*') if path.is_file()]
    json_write(output / 'provenance.json', dict(
        source_sha256={str(path.relative_to(snapshot)): sha256(path) for path in sorted(code_files)},
        official_commit=OFFICIAL_COMMIT, torch=torch.__version__, numpy=np.__version__,
        actual_robot_commands_sent=False, loaded_arrays=config['read_array_whitelist'],
        depth_loaded=config['use_depth'], model_initialized_from_old_policy_checkpoint=False,
        shared_helper_model_instantiated=False, action_encoding=config['action_encoding']))


def load_backbone(model, weights):
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state = {key: value for key, value in state.items() if not key.startswith('fc.')}
    model.model.backbones[0][0].body.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vendor', type=Path, default=DEFAULT_VENDOR)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backbone-weights', type=Path)
    parser.add_argument('--target-version', choices=['v6', 'n_v2', 'nn_v5'], default='nn_v5')
    parser.add_argument('--checkpoint-every', type=int, default=20,
                        help='Atomically save restartable last.pt every N epochs and at final epoch')
    parser.add_argument('--split-counts', nargs=3, type=int, default=[48, 1, 1], metavar=('TRAIN', 'VAL', 'TEST'),
                        help='Whole-episode counts; default same 48/1/1 as nn_v5 baseline')
    parser.add_argument('--pose-only-state', action='store_true', help='Exclude current gripper state as well: flange XYZ+rot6 input (state_dim=9)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--benchmark-batches', nargs='*', type=int, default=[],
                        help='Only with --check-only; finite real-data forward/backward timings')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error('epochs/batch-size must be positive, workers nonnegative')
    if args.checkpoint_every < 1:
        parser.error('checkpoint-every must be positive')
    if args.benchmark_batches and not args.check_only:
        parser.error('--benchmark-batches requires --check-only')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume or a new output directory')
    if args.resume and not (output / 'last.pt').is_file():
        raise FileNotFoundError('--resume requires last.pt')
    config = config_for(args)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    paths = sorted(args.source.resolve().glob('episode_*.npz'))
    split = make_rgb_split([path.stem for path in paths], config['seed'], args.split_counts)
    fingerprint = {path.stem: sha256(path) for path in paths}
    if args.resume:
        previous = json.loads((output / 'config.json').read_text())
        for key, value in config.items():
            if key not in ('epochs', 'batch_size', 'backbone_weights') and previous.get(key) != value:
                raise ValueError(f'Resume config differs: {key}')
        if json.loads((output / 'input_sha256.json').read_text()) != fingerprint:
            raise ValueError('Source data changed since checkpoint')
        if json.loads((output / 'split.json').read_text()) != split:
            raise ValueError('Split changed since checkpoint')
        previous['epochs'] = args.epochs
        previous['batch_size'] = args.batch_size
        config = previous
    episodes = {path.stem: read_rgb_episode(path, config['image_size'], args.target_version)
                for path in paths}
    stats = delta_normalization([episodes[name] for name in split['train']], config)
    if args.resume and json.loads((output / 'normalization.json').read_text()) != stats:
        raise ValueError('Train-only normalization changed')
    datasets = {key: RGBDeltaEpisodeDataset([episodes[name] for name in names], config, stats)
                for key, names in split.items()}
    if not all(len(dataset) for dataset in datasets.values()):
        raise ValueError('At least one split has no complete continuous future windows')
    contract_report = verify_delta_contract(datasets, stats)
    json_write(output / 'delta_contract_qa.json', contract_report)
    json_write(output / 'split.json', split)
    json_write(output / 'input_sha256.json', fingerprint)
    json_write(output / 'normalization.json', stats)
    json_write(output / 'dataset.json', {key: dict(episodes=len(split[key]),
               frames=sum(len(episodes[name]['valid']) for name in split[key]),
               windows=len(dataset), segments=dataset.segment_report) for key, dataset in datasets.items()})
    snapshot_sources(output, config)
    policy_class = ACTRGBDeltaPolicy
    model = policy_class(config, pretrained=not args.resume and not args.backbone_weights).to(device)
    if args.backbone_weights and not args.resume:
        load_backbone(model, args.backbone_weights)
    # The pad head stays present for official checkpoint compatibility but is
    # unsupervised and absent from the objective, exactly as in original ACT.
    optimizer = model.configure_optimizers()
    json_write(output / 'model_config.json', model.config)
    train_loader = loader(datasets['train'], config['batch_size'], args.workers, shuffle=True)
    validation_loader = loader(datasets['validation'], config['batch_size'], args.workers)
    start, best, best_epoch, history = 1, float('inf'), None, []
    if args.resume:
        checkpoint = torch.load(output / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        start, best, history = checkpoint['epoch'] + 1, checkpoint['best_score'], checkpoint['history']
        best_epoch = checkpoint['best_epoch']
        if args.epochs <= checkpoint['epoch']:
            raise ValueError('Target epochs must exceed checkpoint epoch')
        if not (output / 'best.pt').is_file():
            raise FileNotFoundError('Resume must preserve best.pt')
        # best.pt can be newer than the periodic optimizer checkpoint.
        saved_best = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
        value = saved_best['validation']['all']
        saved_score = value['position_mm_mean'] + .5 * value['rotation_deg_mean'] + 20 * (1 - value['grasp']['f1'])
        if saved_score < best:
            best, best_epoch = saved_score, saved_best['epoch']
        del saved_best
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if device.type == 'cuda' and checkpoint['cuda_rng'] is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu(), device)
        np.random.set_state(checkpoint['numpy_rng']); random.setstate(checkpoint['python_rng'])
        code_now = json.loads((output / 'provenance.json').read_text())['source_sha256']
        if checkpoint.get('source_sha256') != code_now:
            raise ValueError('Trainer/model source changed since checkpoint')
    json_write(output / 'config.json', config)
    if args.check_only:
        verification = verify_batch(model, datasets['train'], config, device)
        verification.update(delta_contract=contract_report,
                            split_windows={key: len(dataset) for key, dataset in datasets.items()},
                            resumed_checkpoint_epoch=start - 1 if args.resume else None,
                            parameters=sum(parameter.numel() for parameter in model.parameters()))
        benchmarks = []
        for batch_size in args.benchmark_batches:
            try:
                benchmark = verify_batch(model, datasets['train'], config, device, batch_size, steps=3)
                benchmark['estimated_forward_backward_epoch_s'] = (
                    len(datasets['train']) / batch_size * np.mean(benchmark['seconds_per_forward_backward'][1:]))
                benchmarks.append(benchmark)
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                gc.collect(); torch.cuda.empty_cache()
                benchmarks.append(dict(batch_size=batch_size, passed=False, error='CUDA out of memory'))
                break
        verification['benchmarks'] = benchmarks
        json_write(output / 'verification.json', verification)
        print(json.dumps(verification, allow_nan=False, indent=2), flush=True)
        return
    history_path = output / 'epochs.jsonl'
    history_path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in history))
    begun, previous_elapsed = time.time(), history[-1]['elapsed_seconds'] if history else 0.
    print('dataset', json.dumps({key: len(dataset) for key, dataset in datasets.items()}),
          'device', device, 'parameters', sum(parameter.numel() for parameter in model.parameters()), flush=True)
    for epoch in range(start, config['epochs'] + 1):
        model.train()
        summed, count = torch.zeros(6, device=device), 0
        for batch in train_loader:
            data = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                result = forward_batch(model, data, training=True)
                loss, components = original_losses(model, result, data['target'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            # Official ACT uses no clipping in its optimizer loop. Nonfinite
            # gradients abort before parameter updates rather than corrupting
            # the restartable last checkpoint.
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            count += len(data['rgb'])
            summed += components.detach() * len(data['rgb'])
        row = dict(epoch=epoch, elapsed_seconds=previous_elapsed + time.time() - begun,
                   learning_rates=[group['lr'] for group in optimizer.param_groups],
                   gradient_norm_last_batch=float(gradient_norm),
                   train=dict(zip(['loss', 'position', 'rotation', 'grasp', 'kl', 'l1'],
                                  (summed / count).cpu().tolist())))
        if epoch == 1 or epoch % 5 == 0 or epoch == config['epochs']:
            metric, hold = evaluate(model, validation_loader, stats, device)
            value = metric['all']
            score = value['position_mm_mean'] + .5 * value['rotation_deg_mean'] + 20 * (1 - value['grasp']['f1'])
            row.update(validation=metric, hold_current=hold, selection_score=score)
            if score < best:
                best, best_epoch = score, epoch
                torch.save(dict(model=model.state_dict(), config=config, model_config=model.config,
                                stats=stats, epoch=epoch, validation=metric), output / 'best.partial.pt')
                (output / 'best.partial.pt').replace(output / 'best.pt')
            print('validation', epoch, json.dumps(value), flush=True)
        history.append(row)
        with history_path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        save_restart = epoch % args.checkpoint_every == 0 or epoch == config['epochs']
        if save_restart:
            checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                              best_score=best, best_epoch=best_epoch, config=config, model_config=model.config,
                              stats=stats, history=history, torch_rng=torch.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                              numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                              source_sha256=json.loads((output / 'provenance.json').read_text())['source_sha256'])
            torch.save(checkpoint, output / 'last.partial.pt')
            (output / 'last.partial.pt').replace(output / 'last.pt')
        elapsed = previous_elapsed + time.time() - begun
        json_write(output / 'status.json', dict(status='training', epoch=epoch, epochs=config['epochs'],
                   best_epoch=best_epoch, best_score=best, elapsed_seconds=elapsed,
                   restart_checkpoint_epoch=epoch if save_restart else max(start - 1, epoch // args.checkpoint_every * args.checkpoint_every),
                   eta_seconds=(time.time() - begun) / (epoch - start + 1) * (config['epochs'] - epoch)))
        print('epoch', epoch, 'loss', row['train']['loss'], flush=True)
    best_checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint['model'])
    test_metric, test_hold, arrays = evaluate(model, loader(datasets['test'], config['batch_size'], args.workers),
                                             stats, device, return_arrays=True)
    np.savez_compressed(output / 'test_predictions.npz', **arrays)
    json_write(output / 'metrics.json', dict(best_epoch=best_checkpoint['epoch'],
               validation=best_checkpoint['validation'], test=test_metric, hold_current_test=test_hold,
               test_evaluations_this_run=1, elapsed_seconds=previous_elapsed + time.time() - begun,
               evaluation='Held-out demos; delta outputs decoded using same current causal anchor into absolute base poses; zero-z prior; no robot rollout'))
    json_write(output / 'status.json', dict(status='complete', epoch=config['epochs'], epochs=config['epochs'],
               best_epoch=best_checkpoint['epoch'], elapsed_seconds=previous_elapsed + time.time() - begun))
    print('COMPLETE', json.dumps(test_metric['all']), flush=True)


if __name__ == '__main__':
    main()
