#!/usr/bin/env python3
"""Train a new 15 Hz Cartesian ACT from prepared ZED RGB-D V6 episodes.

This script never imports a robot SDK or sends commands. Its input state is a
causal, pre-hold observation; only future targets use the offline V6 labels.
Place the unchanged preours/act_policy.py beside this script for remote use.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


SCRIPT = Path(__file__).resolve()
MODEL_SOURCE = SCRIPT.with_name('act_policy.py')
if not MODEL_SOURCE.is_file():
    MODEL_SOURCE = SCRIPT.parents[1] / 'preours' / 'act_policy.py'
if not MODEL_SOURCE.is_file():
    raise FileNotFoundError('Copy preours/act_policy.py beside train_our_data_act.py')
spec = importlib.util.spec_from_file_location('our_data_act_architecture', MODEL_SOURCE)
architecture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(architecture)
ACTPolicy = architecture.ACTPolicy

FIELDS = ('rgb', 'depth', 'state_action10', 'target_action10',
          'camera_state9', 'frame_index', 'time_s', 'valid')


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def json_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def check_rotation6d(value, label):
    columns = value.reshape(-1, 3, 2)
    gram = np.swapaxes(columns, -1, -2) @ columns
    if not np.allclose(gram, np.eye(2), atol=2e-4, rtol=0):
        raise ValueError(f'{label}: rotation6d must contain two orthonormal columns')


def read_episode(path, image_size):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        data = {key: archive[key].copy() for key in FIELDS}
    n = len(data['time_s'])
    height, width = image_size
    shapes = dict(rgb=(n, height, width, 3), depth=(n, height, width),
                  state_action10=(n, 10), target_action10=(n, 10),
                  camera_state9=(n, 9), frame_index=(n,), time_s=(n,), valid=(n,))
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f'{path}: {key} has {data[key].shape}, expected {shape}')
    if data['rgb'].dtype != np.uint8 or data['valid'].dtype != np.bool_:
        raise ValueError(f'{path}: RGB must be uint8 and valid must be bool')
    if data['frame_index'].dtype.kind not in 'iu':
        raise ValueError(f'{path}: frame_index must use integer storage')
    if n == 0 or not (np.diff(data['frame_index']) > 0).all():
        raise ValueError(f'{path}: empty or non-increasing frame_index')
    if not np.isfinite(data['time_s']).all() or not (np.diff(data['time_s']) > 0).all():
        raise ValueError(f'{path}: time_s must be finite and strictly increasing')
    for key in ('depth', 'state_action10', 'target_action10', 'camera_state9'):
        if data[key].dtype.kind != 'f':
            raise ValueError(f'{path}: {key} must use floating point storage')
    valid = data['valid']
    for key in ('state_action10', 'target_action10', 'camera_state9'):
        active = data[key][valid]
        if not np.isfinite(active).all():
            raise ValueError(f'{path}: nonfinite {key} on a valid row')
        check_rotation6d(active[:, 3:9], f'{path}:{key}')
    for key in ('state_action10', 'target_action10'):
        if not np.isin(data[key][valid, -1], [0., 1.]).all():
            raise ValueError(f'{path}: valid {key} grasp must be binary 0/1')
    depth = data['depth']
    finite_positive = depth[np.isfinite(depth) & (depth > 0)]
    if len(finite_positive) and np.median(finite_positive) > 10:
        raise ValueError(f'{path}: depth appears to use millimetres, expected metres')
    # Missing pixels stay missing. No spatial or temporal depth completion occurs.
    data['name'] = path.stem
    data['path'] = str(path.resolve())
    return data


def windows(data, horizon, stride, max_dt):
    """Full t+1..t+H labels within valid, time-contiguous segments; no padding."""
    valid = data['valid']
    n = len(valid)
    connected = np.zeros(n, bool)
    if n > 1:
        dt = np.diff(data['time_s'])
        connected[1:] = (valid[:-1] & valid[1:] & (dt > 0) & (dt <= max_dt)
                         & (np.diff(data['frame_index']) == 1))
    result, segments = [], []
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        start, end = i, i + 1
        while end < n and connected[end]:
            end += 1
        segments.append([start, end])
        result.extend(range(start, max(start, end - horizon), stride))
        i = end
    return result, segments


def make_split(names, seed):
    if len(names) != 39 or len(set(names)) != 39:
        raise ValueError('This run requires exactly 39 unique episodes for the 31/4/4 split')
    order = np.random.default_rng(seed).permutation(sorted(names)).tolist()
    split = dict(train=sorted(order[:31]), validation=sorted(order[31:35]),
                 test=sorted(order[35:]))
    assert sorted(sum(split.values(), [])) == sorted(names)
    assert all(set(split[a]).isdisjoint(split[b]) for a, b in
               [('train', 'validation'), ('train', 'test'), ('validation', 'test')])
    return split


def normalization(episodes):
    points = np.concatenate([data[key][data['valid'], :3] for data in episodes
                             for key in ('state_action10', 'target_action10')])
    # camera_state9 is one XYZ+rot6 block per camera.  Legacy datasets have
    # one block (9 values); dual-camera datasets concatenate two blocks.
    cameras = np.concatenate([
        data['camera_state9'][data['valid']].reshape(-1, data['camera_state9'].shape[1] // 9, 9)[..., :3]
        .reshape(-1, 3 * (data['camera_state9'].shape[1] // 9))
        for data in episodes], axis=0)
    if not len(points) or not len(cameras):
        raise ValueError('Training episodes have no valid state/target/camera positions')
    return dict(pos_mean=points.mean(0).tolist(), pos_std=np.maximum(points.std(0), .01).tolist(),
                camera_mean=cameras.mean(0).tolist(),
                camera_std=np.maximum(cameras.std(0), .01).tolist(),
                policy='Training episodes only; state and target XYZ combined; std floor 0.01 m')


class EpisodeDataset(Dataset):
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
        self.camera_mean = np.asarray(stats['camera_mean'], np.float32)
        self.camera_std = np.asarray(stats['camera_std'], np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode, frame = self.samples[index]
        data = self.episodes[episode]
        future = frame + np.arange(1, self.config['horizon'] + 1)
        state = data['state_action10'][frame].astype(np.float32, copy=True)
        state[:3] = (state[:3] - self.pos_mean) / self.pos_std
        camera = data['camera_state9'][frame].astype(np.float32, copy=True)
        camera[:3] = (camera[:3] - self.camera_mean) / self.camera_std
        target = data['target_action10'][future].astype(np.float32, copy=True)
        target[:, :3] = (target[:, :3] - self.pos_mean) / self.pos_std
        tokens = np.zeros((2, 20), np.float32)
        tokens[0, 0], tokens[1, 0] = 2., 5.
        tokens[0, 1:10], tokens[0, -1] = state[:9], state[-1]
        tokens[1, 1:10], tokens[1, -1] = camera, 1.
        return dict(rgb=torch.from_numpy(data['rgb'][frame].transpose(2, 0, 1).copy()),
                    depth=torch.from_numpy(data['depth'][frame][None].astype(np.float32, copy=True)),
                    tokens=torch.from_numpy(tokens), target=torch.from_numpy(target),
                    hold=torch.from_numpy(state),
                    real=torch.ones(self.config['horizon'], dtype=torch.bool),
                    sample_index=torch.tensor(index))


def loader(dataset, batch_size, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)


def move(batch, device, augment=False):
    data = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    data['rgb'] = data['rgb'].float() / 255.
    if augment:
        brightness = torch.empty(len(data['rgb']), 1, 1, 1, device=device).uniform_(.85, 1.15)
        contrast = torch.empty_like(brightness).uniform_(.85, 1.15)
        mean = data['rgb'].mean((2, 3), keepdim=True)
        data['rgb'] = ((data['rgb'] - mean) * contrast + mean).mul(brightness).clamp(0, 1)
    return data


def rotation_decode(actions):
    columns = actions[..., 3:9].reshape(-1, 3, 2)
    b1 = F.normalize(columns[..., 0], dim=-1, eps=1e-8)
    a2 = columns[..., 1] - (b1 * columns[..., 1]).sum(-1, keepdim=True) * b1
    b2 = F.normalize(a2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1).reshape(*actions.shape[:-1], 3, 3)


def binary_metrics(score, target):
    predicted, truth = score >= .5, target >= .5
    tp, fp, fn = int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())
    return dict(accuracy=float((predicted == truth).mean()),
                f1=float(2 * tp / max(2 * tp + fp + fn, 1)),
                precision=float(tp / max(tp + fp, 1)), recall=float(tp / max(tp + fn, 1)),
                positives=int(truth.sum()), tp=tp, fp=fp, fn=fn)


def metrics(prediction, target, stats):
    pred, truth = torch.from_numpy(prediction), torch.from_numpy(target)
    std = pred.new_tensor(stats['pos_std'])
    position = torch.linalg.vector_norm((pred[..., :3] - truth[..., :3]) * std, dim=-1).numpy() * 1000
    rel = rotation_decode(pred).transpose(-1, -2) @ rotation_decode(truth)
    cosine = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    angle = torch.acos(cosine).numpy() * (180 / np.pi)
    def summary(p, r, g, gt):
        return dict(position_mm_mean=float(p.mean()), position_mm_median=float(np.median(p)),
                    position_mm_p95=float(np.percentile(p, 95)), position_mm_max=float(p.max()),
                    rotation_deg_mean=float(r.mean()), rotation_deg_median=float(np.median(r)),
                    rotation_deg_p95=float(np.percentile(r, 95)), rotation_deg_max=float(r.max()),
                    grasp=binary_metrics(g, gt), future_samples=int(p.size))
    grasp, actual = prediction[..., -1], target[..., -1]
    return dict(all=summary(position, angle, grasp, actual),
                first=summary(position[:, 0], angle[:, 0], grasp[:, 0], actual[:, 0]),
                last=summary(position[:, -1], angle[:, -1], grasp[:, -1], actual[:, -1]),
                per_horizon=[summary(position[:, h], angle[:, h], grasp[:, h], actual[:, h])
                             for h in range(position.shape[1])], windows=len(prediction))


def autocast(device):
    if device.type == 'cuda' and torch.cuda.is_bf16_supported():
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def evaluate(model, data_loader, stats, device, return_arrays=False):
    model.eval()
    pred, target, hold, indices = [], [], [], []
    for batch in data_loader:
        data = move(batch, device)
        with autocast(device):
            result = model(data['rgb'], data['tokens'], depth=data['depth'])
        actions = result['actions'].float()
        if not torch.isfinite(actions).all():
            raise FloatingPointError('Nonfinite ACT evaluation output')
        pred.append(actions.cpu().numpy())
        target.append(data['target'].cpu().numpy())
        hold.append(data['hold'][:, None].expand(-1, model.config['horizon'], -1).cpu().numpy())
        indices.append(batch['sample_index'].numpy())
    arrays = dict(pred=np.concatenate(pred), target=np.concatenate(target),
                  hold=np.concatenate(hold), sample_index=np.concatenate(indices))
    output = (metrics(arrays['pred'], arrays['target'], stats),
              metrics(arrays['hold'], arrays['target'], stats))
    return (*output, arrays) if return_arrays else output


def learning_rates(epoch, config):
    continuation = config.get('continuation_schedule')
    if continuation:
        progress = min(max((epoch - continuation['start_epoch']) /
                           max(continuation['end_epoch'] - continuation['start_epoch'], 1), 0.), 1.)
        factor = .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
        return [value * factor for value in continuation['initial_lrs']]
    warmup = min(epoch / 5., 1.)
    progress = max(epoch - 5, 0) / max(config['epochs'] - 5, 1)
    factor = warmup * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
    return [config['lr'] * factor, config['backbone_lr'] * factor]


def losses(result, target, config):
    error = (result['actions'] - target).abs()
    position, rotation, grasp = error[..., :3].mean(), error[..., 3:9].mean(), error[..., -1].mean()
    total = (config['position_weight'] * position + config['rotation_weight'] * rotation
             + config['grasp_weight'] * grasp + config['kl_weight'] * result['kl'])
    return total, torch.stack([total, position, rotation, grasp, result['kl']])


def verify_batch(model, dataset, config, device):
    model.train()
    data = move(next(iter(loader(dataset, min(2, len(dataset)), 0))), device)
    model.zero_grad(set_to_none=True)
    result = model(data['rgb'], data['tokens'], data['target'], data['real'], depth=data['depth'])
    loss, _ = losses(result, data['target'], config)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite single-batch verification loss')
    loss.backward()
    gradients = dict(depth=float(model.depth_encoder[0].weight.grad.abs().sum()),
                     posterior=float(model.to_distribution.weight.grad.abs().sum()),
                     action=float(model.action_head.weight.grad.abs().sum()))
    if not all(np.isfinite(value) and value > 0 for value in gradients.values()):
        raise AssertionError(f'Missing/nonfinite verification gradients: {gradients}')
    if model.done_head.weight.grad is not None or model.done_head.bias.grad is not None:
        raise AssertionError('Unsupervised done head unexpectedly received a gradient')
    model.zero_grad(set_to_none=True)
    return dict(passed=True, batch_size=len(data['rgb']), loss=float(loss.detach()),
                shape=list(result['actions'].shape), gradient_l1=gradients,
                done_loss_used=False, optimizer_steps=0)


def default_config(args):
    return dict(policy_type='act', model='Cartesian ACT CVAE', seed=7, fps=15,
                horizon=8, sample_stride=1, max_delta_time_s=.10, image_size=[180, 320],
                embed_dim=256, latent_dim=32, heads=8, encoder_layers=2, decoder_layers=4,
                epochs=args.epochs, batch_size=args.batch_size, lr=3e-4, backbone_lr=1e-5,
                use_depth=True, position_weight=5., rotation_weight=1., grasp_weight=2., kl_weight=1.,
                done_weight=0., done_supervised=False, input_reference_frame='robot_base',
                output_reference_frame='robot_base', pose_point='URDF flange/tool0 as prepared',
                current_state='causal raw pre-hold state_action10; grasp_state_raw',
                target='offline V6 smoothed target_action10; final binary grasp',
                rotation_encoding='R[:, :2].reshape(6), interleaved row-major columns',
                grasp_convention='0=open, 1=closed; regression score threshold .5 at evaluation',
                image_augmentation='brightness/contrast 0.85..1.15; no flip/crop',
                future_indices='t+1..t+8; no padding or interpolation; split at invalid/time/frame gaps',
                checkpoint_selection='validation position_mm + .5*rotation_deg + 20*(1-grasp_F1)',
                pretrained_backbone=args.backbone_weights or 'torchvision official ResNet18 ImageNet',
                source=str(args.source.resolve()))


def self_test(device):
    """Check label shift, missing capture boundary, disjoint split and real gradients."""
    config = dict(horizon=8, sample_stride=1, max_delta_time_s=.10, image_size=[180, 320],
                  embed_dim=256, latent_dim=32, heads=8, encoder_layers=2, decoder_layers=4,
                  use_depth=True, position_weight=5., rotation_weight=1., grasp_weight=2., kl_weight=1.)
    n = 24
    action = np.zeros((n, 10), np.float32)
    action[:, 0] = np.arange(n) * .002
    action[:, 2] = .6
    action[:, 3:9] = np.eye(3)[:, :2].reshape(6)
    action[:, -1] = np.arange(n) >= 10
    target = action.copy()
    target[:, 1] = .04 + np.arange(n) * .001
    camera = action[:, :9].copy()
    camera[:, :3] = [.5, .2, 1.]
    times = np.arange(n) / 15.
    times[12:] += 1 / 15.
    rgb = np.full((n, 180, 320, 3), 128, np.uint8)
    depth = np.full((n, 180, 320), .6, np.float32)
    depth[:, :10] = 0.
    with tempfile.TemporaryDirectory(prefix='our_data_act_check_') as directory:
        path = Path(directory) / 'episode_fixture.npz'
        np.savez(path, rgb=rgb, depth=depth, state_action10=action, target_action10=target,
                 camera_state9=camera, frame_index=np.arange(n), time_s=times, valid=np.ones(n, bool))
        data = read_episode(path, config['image_size'])
        starts, segments = windows(data, 8, 1, .10)
        assert starts == [0, 1, 2, 3, 12, 13, 14, 15] and segments == [[0, 12], [12, 24]]
        assert all(not (i < 12 <= i + 8) for i in starts)
        stats = normalization([data])
        dataset = EpisodeDataset([data], config, stats)
        sample = dataset[0]
        restored = sample['target'].numpy().copy()
        restored[:, :3] = restored[:, :3] * np.asarray(stats['pos_std']) + np.asarray(stats['pos_mean'])
        np.testing.assert_allclose(restored, target[1:9], atol=1e-7)
        np.testing.assert_allclose(sample['tokens'][0, 1:4].numpy() * np.asarray(stats['pos_std'])
                                   + np.asarray(stats['pos_mean']), action[0, :3], atol=1e-7)
        # Changing every future label never changes the current observation token.
        before = sample['tokens'].clone()
        data['target_action10'][1:, 0] += .5
        torch.testing.assert_close(dataset[0]['tokens'], before)
        data['target_action10'][1:, 0] -= .5
        data['valid'][2] = False
        invalid_starts, _ = windows(data, 8, 1, .10)
        assert not any(i <= 2 <= i + 8 for i in invalid_starts)
        data['valid'][2] = True
        split = make_split([f'episode_{i:02d}' for i in range(39)], 7)
        assert [len(split[key]) for key in ('train', 'validation', 'test')] == [31, 4, 4]
        model = ACTPolicy(config, pretrained=False).to(device)
        verification = verify_batch(model, dataset, config, device)
        identity = metrics(target[None, :8], target[None, :8], stats)
        assert identity['all']['position_mm_max'] == 0. and identity['all']['rotation_deg_max'] == 0.
        model.eval()
        batch = move(next(iter(loader(dataset, 2, 0))), device)
        with torch.inference_mode():
            first = model(batch['rgb'], batch['tokens'], depth=batch['depth'])['actions']
            second = model(batch['rgb'], batch['tokens'], depth=batch['depth'])['actions']
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    return dict(**verification, target_starts_at_next_frame=True, causal_tokens_test=True,
                gap_windows_test=True, invalid_windows_test=True, split_sizes=[31, 4, 4],
                deterministic_zero_latent_test=True, metrics_identity_test=True)


def load_backbone(model, weights):
    state = torch.load(weights, map_location='cpu', weights_only=True)
    # Official torchvision ResNet18 dictionary, including unused classifier keys.
    network = architecture.resnet18(weights=None, norm_layer=architecture.FrozenBatchNorm2d)
    network.load_state_dict(state, strict=True)
    model.backbone.load_state_dict(torch.nn.Sequential(*list(network.children())[:-2]).state_dict())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, help='prepared_act/episodes containing exactly 39 NPZ files')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backbone-weights', help='Official resnet18-f37072fd.pth; avoids downloading')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Validate real dataset plus one forward/backward; no optimizer step')
    parser.add_argument('--self-test', action='store_true', help='Synthetic contract and full-model gradient verification only')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error('epochs/batch-size must be positive and workers nonnegative')
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu for verification')
    if args.self_test:
        print(json.dumps(self_test(device), indent=2, allow_nan=False), flush=True)
        return
    if args.source is None or args.output is None:
        parser.error('--source and --output are required for a data run')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and not args.resume:
        raise FileExistsError('Use --resume or a new output directory')
    if args.resume and not (output / 'last.pt').is_file():
        raise FileNotFoundError('--resume requires last.pt')
    config = default_config(args)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    paths = sorted(args.source.resolve().glob('episode_*.npz'))
    split = make_split([path.stem for path in paths], config['seed'])
    fingerprint = {path.stem: sha256(path) for path in paths}
    if args.resume:
        previous_config = json.loads((output / 'config.json').read_text())
        old_epochs = previous_config['epochs']
        if previous_config['source'] != str(args.source.resolve()):
            raise ValueError('Resume source path differs')
        if json.loads((output / 'input_sha256.json').read_text()) != fingerprint:
            raise ValueError('Prepared source data changed since the checkpoint')
        if json.loads((output / 'split.json').read_text()) != split:
            raise ValueError('Episode split changed since the checkpoint')
        config = previous_config
        config['epochs'] = args.epochs
    episodes = {path.stem: read_episode(path, config['image_size']) for path in paths}
    stats = normalization([episodes[name] for name in split['train']])
    if args.resume and json.loads((output / 'normalization.json').read_text()) != stats:
        raise ValueError('Train-only normalization changed')
    datasets = {key: EpisodeDataset([episodes[name] for name in names], config, stats)
                for key, names in split.items()}
    if not all(len(value) for value in datasets.values()):
        raise ValueError('At least one split has no full continuous future windows')
    json_write(output / 'split.json', split)
    json_write(output / 'input_sha256.json', fingerprint)
    json_write(output / 'normalization.json', stats)
    json_write(output / 'dataset.json', {key: dict(episodes=len(split[key]),
               frames=sum(len(episodes[name]['valid']) for name in split[key]),
               windows=len(value), segments=value.segment_report) for key, value in datasets.items()})
    snapshot = output / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for path in (SCRIPT, MODEL_SOURCE):
        shutil.copy2(path, snapshot / path.name)
    json_write(output / 'provenance.json', dict(
        code_sha256={path.name: sha256(path) for path in (SCRIPT, MODEL_SOURCE)},
        torch=torch.__version__, numpy=np.__version__, actual_robot_commands_sent=False,
        done_head_ignored=True, model_initialized_from_old_policy_checkpoint=False))
    model = ACTPolicy(config, pretrained=not args.resume and not args.backbone_weights).to(device)
    if args.backbone_weights and not args.resume:
        load_backbone(model, args.backbone_weights)
    # Keep architecture-compatible auxiliary parameters, but do not train or use them.
    model.done_head.requires_grad_(False)
    groups = [dict(params=[parameter for name, parameter in model.named_parameters()
                           if parameter.requires_grad and not name.startswith('backbone.')], lr=config['lr']),
              dict(params=model.backbone.parameters(), lr=config['backbone_lr'])]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    train_loader = loader(datasets['train'], config['batch_size'], args.workers, shuffle=True)
    validation_loader = loader(datasets['validation'], config['batch_size'], args.workers)
    start, best, history = 1, float('inf'), []
    if args.resume:
        checkpoint = torch.load(output / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        start, best, history = checkpoint['epoch'] + 1, checkpoint['best_score'], checkpoint['history']
        if args.epochs <= checkpoint['epoch']:
            raise ValueError('Target epochs must exceed last checkpoint epoch')
        if old_epochs != args.epochs:
            config['continuation_schedule'] = dict(start_epoch=start, end_epoch=args.epochs,
                                                   initial_lrs=[group['lr'] for group in optimizer.param_groups])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if device.type == 'cuda' and checkpoint['cuda_rng'] is not None:
            torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu(), device)
        np.random.set_state(checkpoint['numpy_rng']); random.setstate(checkpoint['python_rng'])
        # Rebuild the readable log from the persisted checkpoint to remove any
        # epochs logged after that checkpoint before an interrupted restart.
    # Commit the extended schedule together with its new epoch target. Writing
    # the target earlier can lose the continuation schedule after interruption.
    json_write(output / 'config.json', config)
    if args.check_only:
        verification = verify_batch(model, datasets['train'], config, device)
        verification['resumed_checkpoint_epoch'] = start - 1 if args.resume else None
        json_write(output / 'verification.json', verification)
        print(json.dumps(verification), flush=True)
        return
    history_path = output / 'epochs.jsonl'
    history_path.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in history))
    begun = time.time()
    previous_elapsed = history[-1]['elapsed_seconds'] if history else 0.
    print('dataset', json.dumps({key: len(value) for key, value in datasets.items()}),
          'device', device, 'parameters', sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(start, config['epochs'] + 1):
        model.train()
        for group, rate in zip(optimizer.param_groups, learning_rates(epoch, config)):
            group['lr'] = rate
        summed, count = torch.zeros(5, device=device), 0
        for batch in train_loader:
            data = move(batch, device, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                result = model(data['rgb'], data['tokens'], data['target'], data['real'], depth=data['depth'])
                loss, components = losses(result, data['target'], config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            count += len(data['rgb'])
            summed += components.detach() * len(data['rgb'])
        row = dict(epoch=epoch, elapsed_seconds=previous_elapsed + time.time() - begun,
                   learning_rates=[group['lr'] for group in optimizer.param_groups],
                   train=dict(zip(['loss', 'position', 'rotation', 'grasp', 'kl'], (summed / count).cpu().tolist())))
        if epoch == 1 or epoch % 5 == 0 or epoch == config['epochs']:
            metric, hold = evaluate(model, validation_loader, stats, device)
            value = metric['all']
            score = value['position_mm_mean'] + .5 * value['rotation_deg_mean'] + 20 * (1 - value['grasp']['f1'])
            row.update(validation=metric, hold_current=hold, selection_score=score)
            if score < best:
                best = score
                torch.save(dict(model=model.state_dict(), config=config, stats=stats, epoch=epoch,
                                validation=metric), output / 'best.partial.pt')
                (output / 'best.partial.pt').replace(output / 'best.pt')
            print('validation', epoch, json.dumps(value), flush=True)
        history.append(row)
        with history_path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        # Every epoch is restartable; the small model does not justify losing
        # nine epochs of work while reporting a newer epoch in status.json.
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                          best_score=best, config=config, stats=stats, history=history,
                          torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                          numpy_rng=np.random.get_state(), python_rng=random.getstate())
        torch.save(checkpoint, output / 'last.partial.pt')
        (output / 'last.partial.pt').replace(output / 'last.pt')
        json_write(output / 'status.json', dict(status='training', epoch=epoch, epochs=config['epochs'],
                   best_score=best, elapsed_seconds=previous_elapsed + time.time() - begun,
                   eta_seconds=(time.time() - begun) / (epoch - start + 1) * (config['epochs'] - epoch)))
        print('epoch', epoch, 'loss', row['train']['loss'], flush=True)
    best_checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint['model'])
    test_metric, test_hold, arrays = evaluate(model, loader(datasets['test'], config['batch_size'], args.workers),
                                             stats, device, return_arrays=True)
    np.savez_compressed(output / 'test_predictions.npz', **arrays)
    json_write(output / 'metrics.json', dict(best_epoch=best_checkpoint['epoch'],
               validation=best_checkpoint['validation'], test=test_metric, hold_current_test=test_hold,
               test_evaluations_this_run=1, elapsed_seconds=previous_elapsed + time.time() - begun,
               evaluation='Held-out recorded episodes; causal observed states; proxy future labels; no robot rollout'))
    json_write(output / 'status.json', dict(status='complete', epoch=config['epochs'], epochs=config['epochs'],
               best_epoch=best_checkpoint['epoch'], elapsed_seconds=previous_elapsed + time.time() - begun))
    print('COMPLETE', json.dumps(test_metric['all']), flush=True)


if __name__ == '__main__':
    main()
