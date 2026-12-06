#!/usr/bin/env python3
"""Train original ACT with ZED-left RGB and Cartesian state/extrinsics.

Depth arrays are only deserialized with --use-depth. Input current state is a demonstration
estimate, not measured robot feedback. Future labels are the selected offline
Cartesian flange trajectories. This script never imports a robot SDK.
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

from act_rgb_standard_policy import ACTRGBStandardPolicy, DEFAULT_VENDOR, OFFICIAL_COMMIT
from train_our_data_act import (autocast, check_rotation6d, json_write,
                               make_split, metrics, normalization as base_normalization, sha256, windows)


SCRIPT = Path(__file__).resolve()
MODEL_SOURCE = SCRIPT.with_name('act_rgb_standard_policy.py')
HELPER_SOURCE = SCRIPT.with_name('train_our_data_act.py')
READ_FIELDS = ('rgb', 'state_action10', 'target_action10', 'camera_state9',
               'frame_index', 'time_s', 'valid')
OURS_MARKER_VERSION = 'skill_marker_ours_targets_v1'
OURS_ROBOT_VERSION = 'skill_fix_robot_ours_targets_v1'
CONDITION_FIELDS = ('object_position6', 'object_valid2')


def normalization(episodes):
    stats = base_normalization(episodes)
    means, stds, counts = [], [], []
    for target in range(2):
        observed = [e['object_position6'][e['valid'] & e['object_valid2'][:, target],
                     target * 3:target * 3 + 3] for e in episodes]
        values = np.concatenate(observed)
        if len(values) < 10 or not np.isfinite(values).all():
            raise ValueError('Insufficient valid train-only object positions')
        means.extend(values.mean(0).tolist())
        stds.extend(np.maximum(values.std(0), .01).tolist())
        counts.append(len(values))
    stats.update(object_mean=means, object_std=stds, object_valid_train_counts=counts,
                 object_missing_encoding='normalized XYZ zero and corresponding validity=0',
                 object_reference_frame='desk_marker', object_statistics_source='train only')
    return stats


def read_rgb_episode(path, image_size, target_version='v6', use_depth=False, *, allow_offline_observations=False):
    """Read only explicitly allowed arrays; RGBD preparation is reused as-is."""
    with np.load(path, allow_pickle=False) as archive:
        missing = set(READ_FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        data = {key: archive[key].copy() for key in (*READ_FIELDS, *CONDITION_FIELDS)}
        if use_depth:
            data['depth'] = archive['depth'].copy()
        if target_version != 'v6':
            description = json.loads(str(archive['metadata_json']))
            if description.get('target_version') != target_version:
                raise ValueError(f'{path}: target version does not match {target_version}')
            if description.get('current_state_causal') is not True:
                offline_proxy = (allow_offline_observations and target_version in ('lemon_close090_marker', 'lemon_close090_robot', OURS_MARKER_VERSION, OURS_ROBOT_VERSION)
                    and description.get('observation_timing') == 'same_frame'
                    and description.get('current_state_causal') is False
                    and description.get('state_uses_future_frames') is True
                    and bool(description.get('offline_observation_reason')))
                if not offline_proxy:
                    raise ValueError(f'{path}: current state must use causal observations or explicitly declared offline proxies')
            if target_version in ('lemon_close090_robot', OURS_ROBOT_VERSION) and not (
                    description.get('coordinate_frame') == 'robot_base'
                    and description.get('controlled_frame') == 'URDF_flange'
                    and description.get('action_encoding') == 'absolute_base_flange'):
                raise ValueError(f'{path}: fix_robot requires absolute robot-base flange actions')
            if target_version == OURS_MARKER_VERSION and not (
                    description.get('coordinate_frame') == 'desk_marker'
                    and description.get('controlled_frame') == 'grasp_center_not_flange'
                    and description.get('action_encoding') == 'absolute_marker_grasp'):
                raise ValueError(f'{path}: head_marker requires absolute marker grasp actions')
    n = len(data['time_s'])
    if (data['object_position6'].shape != (n, 6) or data['object_valid2'].shape != (n, 2)
            or data['object_valid2'].dtype != np.bool_
            or not np.isfinite(data['object_position6']).all()):
        raise ValueError('Expected finite per-frame object XYZ6 and boolean validity2')
    if not (description.get('object_positions_same_frame') is True
            and description.get('object_positions_use_future_frames') is False
            and description.get('object_reference_frame') == 'desk_marker'):
        raise ValueError('Object inputs must be same-frame marker coordinates without future observations')
    height, width = image_size
    # Single-view legacy episodes store RGB [N,H,W,3], while the dual-view
    # builder stores [N,C,H,W,3].  Infer C from the persisted array rather
    # than trusting a documentary metadata field.
    if data['rgb'].ndim == 4:
        camera_count = 1
    elif data['rgb'].ndim == 5:
        camera_count = int(data['rgb'].shape[1])
    else:
        raise ValueError(f'{path}: RGB must have rank 4 or 5')
    rgb_shape = (n, height, width, 3) if camera_count == 1 else (n, camera_count, height, width, 3)
    camera_state_shape = (n, 9 * camera_count)
    shapes = dict(rgb=rgb_shape, state_action10=(n, 10),
                  target_action10=(n, 10), camera_state9=camera_state_shape,
                  frame_index=(n,), time_s=(n,), valid=(n,))
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f'{path}: {key} has {data[key].shape}, expected {shape}')
    if use_depth:
        depth = data['depth']
        depth_shape = ((n, height, width) if camera_count == 1
                       else (n, camera_count, height, width))
        if depth.shape != depth_shape or depth.dtype != np.float32:
            raise ValueError(f'{path}: depth must be float32 metres, shape {depth_shape}')
        if not np.isfinite(depth).all() or not ((depth == 0) | ((depth > .05) & (depth < 5.))).all():
            raise ValueError(f'{path}: depth must be valid metres or zero for missing pixels')
    if data['rgb'].dtype != np.uint8 or data['valid'].dtype != np.bool_:
        raise ValueError(f'{path}: RGB must be uint8 and valid must be boolean')
    if data['frame_index'].dtype.kind not in 'iu':
        raise ValueError(f'{path}: frame_index must be integer')
    if n == 0 or not (np.diff(data['frame_index']) > 0).all():
        raise ValueError(f'{path}: empty or unordered frame_index')
    if not np.isfinite(data['time_s']).all() or not (np.diff(data['time_s']) > 0).all():
        raise ValueError(f'{path}: time_s must be finite and increasing')
    for key in ('state_action10', 'target_action10', 'camera_state9'):
        active = data[key][data['valid']]
        if data[key].dtype.kind != 'f' or not np.isfinite(active).all():
            raise ValueError(f'{path}: valid {key} must be finite floating values')
        if key == 'camera_state9':
            for camera in range(camera_count):
                check_rotation6d(active[:, camera * 9 + 3:camera * 9 + 9],
                                 f'{path}:{key}[{camera}]')
        else:
            check_rotation6d(active[:, 3:9], f'{path}:{key}')
    for key in ('state_action10', 'target_action10'):
        if not np.isin(data[key][data['valid'], 9], [0., 1.]).all():
            raise ValueError(f'{path}: valid grasp must be binary 0/1')
    data.update(name=path.stem, path=str(path.resolve()), camera_count=camera_count)
    return data


class RGBEpisodeDataset(Dataset):
    def __init__(self, episodes, config, stats):
        self.episodes, self.config = episodes, config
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
        self.camera_mean = np.asarray(stats['camera_mean'], np.float32)
        self.camera_std = np.asarray(stats['camera_std'], np.float32)
        self.object_mean = np.asarray(stats['object_mean'], np.float32)
        self.object_std = np.asarray(stats['object_std'], np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode, frame = self.samples[index]
        data = self.episodes[episode]
        state = data['state_action10'][frame].astype(np.float32, copy=True)
        state[:3] = (state[:3] - self.pos_mean) / self.pos_std
        camera = data['camera_state9'][frame].astype(np.float32, copy=True)
        camera_blocks = camera.reshape(-1, 9)
        mean_blocks = self.camera_mean.reshape(-1, 3)
        std_blocks = self.camera_std.reshape(-1, 3)
        camera_blocks[:, :3] = (camera_blocks[:, :3] - mean_blocks) / std_blocks
        camera = camera_blocks.reshape(-1)
        future = frame + np.arange(1, self.config['horizon'] + 1)
        target = data['target_action10'][future].astype(np.float32, copy=True)
        target[:, :3] = (target[:, :3] - self.pos_mean) / self.pos_std
        rgb = data['rgb'][frame]
        if rgb.ndim == 3:
            rgb = rgb.transpose(2, 0, 1)[None]
        elif rgb.ndim == 4:
            rgb = rgb.transpose(0, 3, 1, 2)
        else:
            raise ValueError(f'prepared RGB has unexpected rank {rgb.ndim}')
        flags = data['object_valid2'][frame]
        objects = (data['object_position6'][frame].astype(np.float32) - self.object_mean) / self.object_std
        objects = np.where(np.repeat(flags, 3), objects, np.float32(0))
        batch = dict(rgb=torch.from_numpy(rgb.copy()),
                    state=torch.from_numpy(np.concatenate([state, camera, objects, flags.astype(np.float32)])),
                    target=torch.from_numpy(target), hold=torch.from_numpy(state),
                    real=torch.ones(self.config['horizon'], dtype=torch.bool),
                    sample_index=torch.tensor(index))
        if self.config['use_depth']:
            depth = data['depth'][frame]
            if depth.ndim == 2:
                depth = depth[None]
            elif depth.ndim != 3:
                raise ValueError(f'prepared depth has unexpected rank {depth.ndim}')
            batch['depth'] = torch.from_numpy(depth.copy())
        return batch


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
    arguments = dict(depth=data['depth']) if model.config['use_depth'] else {}
    if training:
        arguments.update(actions=data['target'], real=data['real'])
    return model(data['rgb'], data['state'], **arguments)


@torch.inference_mode()
def evaluate(model, data_loader, stats, device, return_arrays=False):
    model.eval()
    pred, target, hold, indices = [], [], [], []
    for batch in data_loader:
        data = move(batch, device)
        with autocast(device):
            result = forward_batch(model, data)
        prediction = result['actions'].float()
        if not torch.isfinite(prediction).all() or result['kl'].item() != 0:
            raise FloatingPointError('Inference must be finite and use zero-z prior')
        pred.append(prediction.cpu().numpy())
        target.append(data['target'].cpu().numpy())
        hold.append(data['hold'][:, None].expand(-1, model.config['horizon'], -1).cpu().numpy())
        indices.append(batch['sample_index'].numpy())
    arrays = dict(pred=np.concatenate(pred), target=np.concatenate(target),
                  hold=np.concatenate(hold), sample_index=np.concatenate(indices))
    output = metrics(arrays['pred'], arrays['target'], stats), metrics(arrays['hold'], arrays['target'], stats)
    return (*output, arrays) if return_arrays else output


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


def load_episode_split(path, names, counts=None):
    """Require a complete, disjoint persisted split for dataset comparisons."""
    split = json.loads(Path(path).read_text())
    if set(split) != {'train', 'validation', 'test'}:
        raise ValueError('Split file must contain train, validation and test')
    if any(not isinstance(items, list) or not items or
           any(not isinstance(name, str) for name in items) for items in split.values()):
        raise ValueError('Every split must contain a nonempty list of episode names')
    assigned = sum(split.values(), [])
    if len(assigned) != len(set(assigned)) or sorted(assigned) != sorted(names):
        raise ValueError('Split file must assign every input episode exactly once')
    if counts is not None and [len(split[key]) for key in ('train', 'validation', 'test')] != counts:
        raise ValueError('Split file counts disagree with --split-counts')
    return split


def verify_batch(model, dataset, config, device, batch_size=2, steps=1):
    """Real data forward/backward, finite gradients, and safe GPU timing."""
    model.train()
    batch_size = min(batch_size, len(dataset))
    data = move(next(iter(loader(dataset, batch_size, 0))), device)
    data['state'].requires_grad_(True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    begun = time.monotonic()
    elapsed = []
    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        data['state'].grad = None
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
    if config['use_depth']:
        gradients['depth_encoder'] = sum(float(parameter.grad.abs().sum())
                                         for parameter in model.depth_encoder.parameters()
                                         if parameter.grad is not None)
    gradients['camera_extrinsic_input'] = float(data['state'].grad[:, 10:28].abs().sum())
    gradients['object_position_input'] = float(data['state'].grad[:, 28:34].abs().sum())
    gradients['object_validity_input'] = float(data['state'].grad[:, 34:36].abs().sum())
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
                  future_images_or_states_used=bool(config.get('current_state_uses_future_frames', False)),
                  only_current_observation_row_loaded=True, depth_loaded=config['use_depth'],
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
    config = dict(policy_type='ACT', model='official tonyzhaozh ACT Cartesian RGB adaptation',
                official_repository='https://github.com/tonyzhaozh/act', official_commit=OFFICIAL_COMMIT,
                seed=7, fps=15, camera_names=list(args.camera_names), horizon=8,
                sample_stride=1, max_delta_time_s=.10, image_size=[180, 320],
                state_dim=10 + 9 * len(args.camera_names), action_dim=10, hidden_dim=512, dim_feedforward=3200,
                heads=8, encoder_layers=4, decoder_layers=7, latent_dim=32, dropout=.1,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=1e-5, lr_backbone=1e-5, weight_decay=1e-4, kl_weight=10.,
                learning_rate_schedule='fixed official ACT AdamW learning rates',
                use_depth=False, read_array_whitelist=list(READ_FIELDS),
                done_supervised=False, padding_supervised=False,
                action_loss='Original ACT mean L1 across 10 action coordinates + 10*KL',
                input_reference_frame='robot_base', output_reference_frame='robot_base',
                pose_point='URDF flange as prepared',
                current_state='causal raw pre-hold V5 observation; estimated demo proxy, not robot feedback',
                state_layout='flange XYZ3 + row-major rot6 + grasp1 + camera XYZ3 + row-major rot6',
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
    if args.target_version == 'nn_v5_post_first_cycle_v2':
        config.update(
            current_state='Causal same-frame Sapiens2-depth/WiLoR pose and raw binary grasp; fixed-open-tool flange mapping; estimated demo proxy, not robot feedback',
            target='best_post_process/results_first_cycle_v2 camera grasp pose mapped to base flange with fixed open tool; bounded 60 ms XYZ/SO3 smoothing in first cycle only; reopening and tail preserved; no further smoothing',
            target_uses_offline_future_frames=True,
            current_state_uses_future_frames=False)
    if args.target_version == 'lemon_close090_marker':
        config.update(input_reference_frame='desk_marker',output_reference_frame='desk_marker',
            pose_point='grasp_center_not_flange',
            current_state='Same-frame raw marker grasp XYZ/rotation plus unfiltered 0.90 hysteresis grasp; NN_v5 fit and camera geometry are offline demonstration proxies',
            state_layout='marker grasp XYZ3 + row-major rot6 + raw hysteresis grasp1 + T_marker_head XYZ3 + row-major rot6',
            camera_pose_equation='T_marker_head = inverse(T_head_marker)',
            target='0.90 validated marker pickplace optimized action; rejected blocks retain baseline',
            target_uses_offline_future_frames=True,current_state_uses_future_frames=True,
            allow_offline_observations=args.allow_offline_observations,
            observation_limitation='Offline evaluation with temporally regularized demonstration-state proxies; not causal robot feedback or an online rollout',
            dataset_preparation_report=str(args.source.resolve().parent/'preparation_report.json'),
            dataset_preparation_report_sha256=sha256(args.source.resolve().parent/'preparation_report.json'),
            close_threshold=.90,reopen_threshold=1.)
        if len(args.camera_names) > 1:
            config.update(
                state_layout='marker grasp XYZ3 + row-major rot6 + raw hysteresis grasp1 + per-camera T_marker_camera XYZ3 and rot6; order=' + ','.join(args.camera_names),
                camera_pose_equation='T_marker_left=inverse(T_left_marker); T_marker_right=T_marker_left @ T_left_right',
                source_multiview_pipeline=True)
            prepared = json.loads((args.source.resolve().parent/'preparation_report.json').read_text())
            if prepared.get('camera_names') != list(args.camera_names):
                raise ValueError('Prepared stereo camera order differs from training arguments')
            config.update(visual_preprocessing_id=prepared['visual_preprocessing_id'],
                          visual_preprocessing_contract=prepared['visual_preprocessing_contract'],
                          right_depth_source='native left measured depth reprojected with rectified stereo K_left,K_right and baseline; no depth completion')
    if args.target_version == 'lemon_close090_robot':
        report_path = args.source.resolve().parent / 'preparation_report.json'
        prepared = json.loads(report_path.read_text())
        if prepared.get('status') != 'passed' or prepared.get('camera_names') != list(args.camera_names):
            raise ValueError('A verified fixed-camera robot-base dataset with the same camera order is required')
        if not prepared.get('renderer_geometry_invariant') or not prepared.get('grasp_timestamps_and_validity_unchanged'):
            raise ValueError('Robot-base conversion did not preserve rendering, grasp labels and timing')
        config.update(
            action_encoding='absolute_base_flange', use_camera_extrinsics=True,
            input_reference_frame='robot_base', output_reference_frame='robot_base',
            pose_point='URDF flange as prepared',
            current_state='Same-frame robot-base flange demonstration proxy derived from marker grasp and fixed-camera/tool calibration; raw 0.90 hysteresis grasp',
            state_layout='base flange XYZ3 + interleaved rot6 + raw grasp1 + per-camera T_base_camera XYZ3 and rot6; order=' + ','.join(args.camera_names),
            camera_pose_equation='T_base_left=fixed calibration; T_base_right=T_base_left @ T_left_right',
            action_conversion='T_base_flange=T_base_fix @ inverse(T_marker_fix) @ T_marker_grasp @ inverse(T_flange_grasp)',
            target='0.90 validated marker targets mapped to absolute robot-base flange poses, without further smoothing or grasp changes',
            target_uses_offline_future_frames=True, current_state_uses_future_frames=True,
            allow_offline_observations=args.allow_offline_observations,
            observation_limitation='Offline temporally regularized demonstration-state proxies; not causal robot feedback or an online rollout',
            dataset_preparation_report=str(report_path), dataset_preparation_report_sha256=sha256(report_path),
            calibration_sha256=prepared['calibration_sha256'],
            calibration_validation_status=prepared['calibration_validation_status'],
            tool_calibration_measured=prepared['tool_calibration_measured'],
            close_threshold=.90, reopen_threshold=1., source_multiview_pipeline=True,
            visual_preprocessing_id=prepared['visual_preprocessing_id'],
            visual_preprocessing_contract=prepared['visual_preprocessing_contract'],
            visual_input='same-frame fixed left/right RGB; human hand/arm removed, background inpainted and current-state virtual gripper rendered',
            right_depth_source='native measured left depth reprojected through calibrated stereo geometry; per-eye removal masks; zero holes')
    if args.target_version in (OURS_MARKER_VERSION, OURS_ROBOT_VERSION):
        report_path = args.source.resolve().parent / 'preparation_report.json'
        prepared = json.loads(report_path.read_text())
        if prepared.get('status') != 'passed' or prepared.get('camera_names') != list(args.camera_names):
            raise ValueError('A verified ours dataset with the selected camera order is required')
        if prepared.get('target_version') != args.target_version or prepared.get('variant') != 'ours':
            raise ValueError('Expected ours labels with goal-distance repair and per-frame object conditions')
        robot = args.target_version == OURS_ROBOT_VERSION
        frame = 'robot_base' if robot else 'desk_marker'
        if prepared['coordinate_frame'] != frame:
            raise ValueError('Prepared action reference frame differs from requested model')
        config.update(
            action_encoding='absolute_base_flange' if robot else 'absolute_marker_grasp',
            use_camera_extrinsics=True, input_reference_frame=frame, output_reference_frame=frame,
            pose_point='URDF flange as prepared' if robot else 'grasp_center_not_flange',
            current_state='Same-frame ours distance-repaired demonstration pose and binary grasp, matching the rendered current virtual gripper; offline NN_v5 and geometry proxy',
            state_layout='current action10 + left camera XYZ3/rot6 + right camera XYZ3/rot6; order='+','.join(args.camera_names),
            camera_pose_equation=prepared['camera_pose_equation'],
            target='Future t+1..t+8 ours distance-repaired actions; unresolved frames excluded; '+('absolute base flange with fixed tool compensation' if robot else 'absolute marker grasp centre'),
            target_uses_offline_future_frames=True, current_state_uses_future_frames=True,
            allow_offline_observations=args.allow_offline_observations,
            observation_limitation='Both same-frame state and rendered current gripper use offline temporally fitted ours demonstrations; deployment uses live feedback and may differ',
            dataset_preparation_report=str(report_path), dataset_preparation_report_sha256=sha256(report_path),
            close_threshold=.90, reopen_threshold=1., visual_preprocessing_id=prepared['visual_preprocessing_id'],
            visual_preprocessing_contract=prepared['visual_preprocessing_contract'],
            visual_input='Same-frame '+','.join(args.camera_names)+' RGB; hand/arm removed, markers and task objects protected, current ours virtual gripper rendered',
            visual_alignment='Current state and rendered virtual gripper use the identical ours pose; future target rows are decoder supervision only',
            normal_labels_only=False, ours_goal_distance_repair_applied=True, dataset_source='1112_50', source_multiview_pipeline=True,
            right_depth_source='measured native left optical Z reprojected to rectified right; per-eye removal masks; no completed depth')
        if robot:
            config.update(calibration_sha256=prepared['calibration_sha256'],
                          calibration_validation_status=prepared['calibration_validation_status'],
                          tool_calibration_measured=prepared['tool_calibration_measured'],
                          action_conversion=prepared['action_conversion'])
    if args.split_file:
        config.update(split_file=str(args.split_file.resolve()),
                      split_file_sha256=sha256(args.split_file))
    if args.checkpoint_every != 1:
        config['resume_checkpoint_interval_epochs'] = args.checkpoint_every
    if args.use_depth:
        config.update(model='official tonyzhaozh ACT Cartesian RGB-D adaptation', use_depth=True,
                      read_array_whitelist=[*READ_FIELDS, 'depth'],
                      depth_input='same-frame per-camera optical-Z metres, missing pixels zero',
                      depth_preprocessing='INTER_NEAREST 180x320; valid 0.05<z<5m; clean z/5 plus valid mask',
                      depth_fusion='depth-mask CNN feature added to projected RGB feature before ACT transformer',
                      depth_encoder_pretrained=False)
    if args.target_version not in (OURS_MARKER_VERSION, OURS_ROBOT_VERSION):
        raise ValueError('This trainer is dedicated to ours actions with object conditions')
    config.update(state_dim=36, extra_state_dim=8,
                  state_layout='current action10 + camera18 + marker-frame lemon XYZ3 + ring XYZ3 + validity2',
                  state_encoding='action10 + camera18 + object_position6 + object_valid2',
                  object_condition_fields=list(CONDITION_FIELDS),
                  object_reference_frame='desk_marker', object_positions_same_frame=True,
                  object_positions_use_future_frames=False,
                  object_position_definition='visible lemon surface median and ring interior tabletop center',
                  object_missing_encoding='train-mean imputation in metric space; normalized zero plus validity=0',
                  input_images_shape=[2, 3, 180, 320],
                  deployment_camera_role='fix', deployment_zed_serial=19518649,
                  training_camera_role='head' if args.target_version == OURS_MARKER_VERSION else 'fix')
    config['read_array_whitelist'] += list(CONDITION_FIELDS)
    return config


def snapshot_sources(output, config):
    snapshot = output / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for source in (SCRIPT, MODEL_SOURCE, HELPER_SOURCE):
        shutil.copy2(source, snapshot / source.name)
    if config['use_depth']:
        source = SCRIPT.with_name('act_rgbd_standard_policy.py')
        shutil.copy2(source, snapshot / source.name)
    if config.get('dataset_variant') == 'nn_v5_post_first_cycle_v2':
        for name in ('prepare_postprocessed_act_rgbd.py', 'stereo_rgbd_utils.py'):
            shutil.copy2(SCRIPT.with_name(name), snapshot / name)
    if config.get('dataset_variant') == 'lemon_close090_marker':
        for name in ('prepare_lemon_close090_act_rgbd.py','extract_lemon_head_depth.py'):
            shutil.copy2(SCRIPT.with_name(name), snapshot / name)
        if config.get('source_multiview_pipeline'):
            for name in ('lemon_multiview_data.py', 'prepare_lemon_multiview.py', 'stereo_rgbd_utils.py'):
                shutil.copy2(SCRIPT.with_name(name), snapshot / name)
            visual = snapshot / 'preprocess'
            visual.mkdir(exist_ok=True)
            shutil.copy2(SCRIPT.parent.parent/'preprocess/EmbodimentCleanRGB.py', visual/'EmbodimentCleanRGB.py')
    if config.get('dataset_variant') == 'lemon_close090_robot':
        for name in ('prepare_lemon_fix_robot.py', 'lemon_multiview_data.py', 'stereo_rgbd_utils.py'):
            shutil.copy2(SCRIPT.with_name(name), snapshot / name)
        data_root = Path(config['source']).parent
        visual = snapshot / 'preprocess'
        visual.mkdir(exist_ok=True)
        shutil.copy2(data_root/'visual_source/EmbodimentCleanRGB.py', visual/'EmbodimentCleanRGB.py')
        (output/'calibration').mkdir(exist_ok=True)
        shutil.copy2(data_root/'calibration/deployment.json', output/'calibration/deployment.json')
    if config.get('dataset_variant') in (OURS_MARKER_VERSION, OURS_ROBOT_VERSION):
        for name in ('prepare_skill_marker_ours.py', 'extract_skill_marker_conditions.py', 'segment_pickplace_targets.py', 'skill_marker_repair.py', 'prepare_lemon_fix_robot.py', 'lemon_multiview_data.py'):
            shutil.copy2(SCRIPT.with_name(name), snapshot / name)
        visual = snapshot / 'preprocess'
        visual.mkdir(exist_ok=True)
        shutil.copy2(SCRIPT.parent.parent/'preprocess/EmbodimentCleanRGB.py', visual/'EmbodimentCleanRGB.py')
        if config['dataset_variant'] == OURS_ROBOT_VERSION:
            (output/'calibration').mkdir(exist_ok=True)
            shutil.copy2(Path(config['source']).parent/'calibration/deployment.json', output/'calibration/deployment.json')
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
        shared_helper_model_instantiated=False))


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
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backbone-weights', type=Path)
    parser.add_argument('--target-version', choices=['v6', 'n_v2', 'nn_v5', 'nn_v5_post_first_cycle_v2', 'lemon_close090_marker', 'lemon_close090_robot', OURS_MARKER_VERSION, OURS_ROBOT_VERSION], default='v6')
    parser.add_argument('--allow-offline-observations', action='store_true',
                        help='Explicitly allow declared offline hand/camera state proxies in lemon_close090 marker/robot datasets')
    parser.add_argument('--checkpoint-every', type=int, default=1,
                        help='Atomically save restartable last.pt every N epochs and at final epoch')
    parser.add_argument('--use-depth', action='store_true', help='Add synchronized per-camera depth and validity-mask features')
    parser.add_argument('--camera-names', nargs='+', default=['zed_left'],
                        help='Camera order in each prepared RGB/depth array; dual input uses zed_left zed_right')
    parser.add_argument('--split-counts', nargs=3, type=int, metavar=('TRAIN', 'VAL', 'TEST'),
                        help='Whole-episode counts; default retains the original 31/4/4 split')
    parser.add_argument('--split-file', type=Path,
                        help='Explicit complete episode split, validated against source and optional counts')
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
    names = [path.stem for path in paths]
    split = (load_episode_split(args.split_file, names, args.split_counts) if args.split_file
             else make_rgb_split(names, config['seed'], args.split_counts))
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
    episodes = {path.stem: read_rgb_episode(path, config['image_size'], args.target_version, args.use_depth,
                    allow_offline_observations=args.allow_offline_observations)
                for path in paths}
    stats = normalization([episodes[name] for name in split['train']])
    if args.resume and json.loads((output / 'normalization.json').read_text()) != stats:
        raise ValueError('Train-only normalization changed')
    datasets = {key: RGBEpisodeDataset([episodes[name] for name in names], config, stats)
                for key, names in split.items()}
    if not all(len(dataset) for dataset in datasets.values()):
        raise ValueError('At least one split has no complete continuous future windows')
    json_write(output / 'split.json', split)
    json_write(output / 'input_sha256.json', fingerprint)
    json_write(output / 'normalization.json', stats)
    json_write(output / 'dataset.json', {key: dict(episodes=len(split[key]),
               frames=sum(len(episodes[name]['valid']) for name in split[key]),
               windows=len(dataset), segments=dataset.segment_report) for key, dataset in datasets.items()})
    snapshot_sources(output, config)
    policy_class = ACTRGBStandardPolicy
    if args.use_depth:
        from act_rgbd_standard_policy import StandardACTRGBD
        policy_class = StandardACTRGBD
    model = policy_class(config, pretrained=not args.resume and not args.backbone_weights).to(device)
    if args.target_version in ('lemon_close090_robot', OURS_ROBOT_VERSION, OURS_MARKER_VERSION):
        model.config.update({key: config[key] for key in
                             ('action_encoding', 'input_reference_frame', 'output_reference_frame',
                              'pose_point', 'use_camera_extrinsics')})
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
        verification.update(split_windows={key: len(dataset) for key, dataset in datasets.items()},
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
               evaluation=('Held-out demos; offline temporally regularized demonstration-state proxies; zero-z prior; no robot rollout'
                           if config.get('allow_offline_observations') else
                           'Held-out demos; current causal estimated states; zero-z prior; no robot rollout')))
    json_write(output / 'status.json', dict(status='complete', epoch=config['epochs'], epochs=config['epochs'],
               best_epoch=best_checkpoint['epoch'], elapsed_seconds=previous_elapsed + time.time() - begun))
    print('COMPLETE', json.dumps(test_metric['all']), flush=True)


if __name__ == '__main__':
    main()
