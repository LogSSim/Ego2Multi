#!/usr/bin/env python3
"""Train the paired free-gripper Lemon policy in calibrated pinch coordinates."""

import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

import numpy as np

from lemon_canonical_pinch import FREE_TCP_TO_PINCH_M, convert_split, representation, tcp_targets_to_pinch


DATA = Path('/opt/ego2multi/workspace/data/humanego')
OUT = Path('/opt/ego2multi/workspace/others/humanego')
BASELINE = OUT / 'paired_settings_20261202'
DEFAULT_SOURCE = DATA / 'lemon_setting1_target_smooth_20261203/lemon/free/marker'
EPISODE_COUNTS = {'train': 320, 'validation': 64}
WINDOW_COUNTS = {'train': 14485, 'validation': 3008}
EPOCHS = 48
BATCH = 64
STEPS = 10896


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.is_symlink():
        raise ValueError(f'Output must not be a symlink: {path}')
    if path.is_file() and read(path) == value:
        return
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def source_plan(path):
    source = read(path / 'manifest.json')
    if source['training_setting'] != 'free' or source['robots'] != ['free_gripper']:
        raise ValueError('Setting 1 must use only the original free gripper')
    if source['arm_conditioning'] != 'free_gripper_one_hot_v1':
        raise ValueError('Expected the paired free-gripper conditioning contract')
    if len(source['layouts']) != 4 or 'right_rgbd_pose' not in source:
        raise ValueError('Expected the paired RGB-D marker source and its four training layouts')
    if {k: len(v) for k, v in source['splits'].items()} != EPISODE_COUNTS:
        raise ValueError('Training and validation episode counts must match the original Setting 1')
    counts = {k: sum(source['counts'][name] for name in names) for k, names in source['splits'].items()}
    if counts != WINDOW_COUNTS:
        raise ValueError(f'Training window counts changed: {counts}')
    ids = [name for names in source['splits'].values() for name in names]
    if len(ids) != len(set(ids)) or any(not name or Path(name).name != name for name in ids):
        raise ValueError('Episode names must be unique safe filenames across both splits')
    return source


def prepare(source, output):
    import h5py

    manifest = source_plan(source)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'marker_data'
    marker.mkdir(exist_ok=True)
    if marker.resolve() != marker:
        raise ValueError(f'Isolated marker directory must not be a symlink: {marker}')
    contract = representation()
    canonical = dict(manifest, action_representation=contract,
                     source_marker_manifest_sha256=sha(source / 'manifest.json'),
                     representation_code_sha256=sha(Path(__file__).with_name('lemon_canonical_pinch.py')))
    frozen = marker / 'manifest.json'
    if frozen.is_file() and read(frozen) != canonical:
        raise ValueError('Isolated marker directory is already bound to another representation or source')
    for role, names in manifest['splits'].items():
        for name in names:
            original = source / f'{name}.h5'
            metadata = manifest['training_and_validation_replays'][name]
            if metadata['robot'] != 'free_gripper' or metadata['role'] != role:
                raise ValueError(f'Replay split or embodiment changed: {name}')
            with h5py.File(original, 'r') as h5:
                if h5.attrs['robot'] != 'free_gripper' or h5['rgb'].shape[1] != 2:
                    raise ValueError(f'Missing original two-view free-gripper data: {name}')
                if h5.attrs['physical_trace_sha256'] != metadata['trace_sha256']:
                    raise ValueError(f'Replay hash mismatch: {name}')
                if h5['y_action'].shape != (manifest['counts'][name], 50, 10):
                    raise ValueError(f'Invalid original action window shape: {name}')
                if len(h5['rgb']) != len(h5['y_action']):
                    raise ValueError(f'Image and action window lengths differ: {name}')
            link = marker / original.name
            if link.is_symlink():
                if link.resolve() != original.resolve():
                    raise ValueError(f'Source changed for existing link: {link}')
            elif link.exists():
                raise ValueError(f'Expected an existing symlink or an empty destination: {link}')
            else:
                link.symlink_to(original)
    write(frozen, canonical)
    write(output / 'representation.json', contract)
    write(output / 'data_proof.json', {
        'source_marker_data': str(source),
        'source_marker_manifest_sha256': canonical['source_marker_manifest_sha256'],
        'pinch_manifest': str(frozen),
        'pinch_manifest_sha256': sha(frozen),
        'replays': EPISODE_COUNTS,
        'windows': WINDOW_COUNTS,
        'embodiments': manifest['robots'],
        'identical_rgb_and_grasp_labels': True,
        'action_representation': contract,
    })
    return marker


def pinch_stats(path, episodes):
    import h5py
    from scipy.spatial.transform import Rotation

    positions = []
    for name in episodes:
        with h5py.File(path / f'{name}.h5', 'r') as episode:
            board = episode['board_est'][:]
            actions = episode['commands'][:]
        rotation = Rotation.from_quat(actions[:, 3:7]).as_matrix()
        world = tcp_targets_to_pinch(actions[:, :3], rotation, FREE_TCP_TO_PINCH_M)
        positions.append((world - board[:3, 3]) @ board[:3, :3])
    all_positions = np.concatenate(positions)
    if not np.isfinite(all_positions).all() or np.any(all_positions.std(axis=0) < 1e-5):
        raise ValueError('Degenerate pinch target normalization')
    return {'pos': {'mean': all_positions.mean(axis=0).tolist(),
                    'std': all_positions.std(axis=0).tolist()}}


def train(marker, output):
    import torch
    import train_embodiment_camera as trainer
    from settings import META

    model_dir = output / 'marker'
    model_dir.mkdir(exist_ok=True)
    if model_dir.resolve() != model_dir:
        raise ValueError(f'Isolated checkpoint directory must not be a symlink: {model_dir}')
    status_path = model_dir / 'status.json'
    if not status_path.is_file() or read(status_path).get('state') != 'complete':
        original_load = trainer.load_split
        original_save = trainer.save_torch

        def load_split(path, manifest, name, normalization=None):
            if normalization is None:
                raise ValueError('The canonical experiment uses original scratch training and train-only statistics')
            arrays = original_load(path, manifest, name, None)
            before, after = normalization
            convert_split(arrays['y_action'].numpy(), arrays['ict'].numpy(), arrays['mask'].numpy(), before, after)
            return arrays

        def save_torch(path, value):
            if Path(path).name == 'policy.pt':
                value['experiment']['action_representation'] = representation()
            original_save(path, value)

        trainer.ARM_NAMES = ('free_gripper',)
        trainer.EMBODIMENT_CONDITIONING = 'free_gripper_one_hot_v1'
        trainer.training_stats = pinch_stats
        trainer.load_split = load_split
        trainer.save_torch = save_torch
        sys.argv = ['train', '--data', str(marker), '--out', str(model_dir), '--epochs', str(EPOCHS),
                    '--batch', str(BATCH), '--scratch-metadata', str(META)]
        trainer.main()

    status = read(status_path)
    checkpoint = model_dir / 'policy.pt'
    model = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (status['state'] != 'complete' or status['epoch'] != EPOCHS or status['steps'] != STEPS
            or status['sha256'] != sha(checkpoint) or model['steps'] != STEPS
            or model['experiment']['data_manifest_sha256'] != sha(marker / 'manifest.json')
            or model['experiment']['action_representation'] != representation()):
        raise ValueError('Completed checkpoint does not match the frozen pinch contract and original training budget')
    write(output / 'training_complete.json', {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
        'marker_manifest': str(marker / 'manifest.json'), 'marker_manifest_sha256': sha(marker / 'manifest.json'),
        'action_representation': representation(), 'epochs': EPOCHS, 'batch': BATCH,
        'optimizer_steps': STEPS, 'free_gripper_only': True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if not source.is_relative_to(DATA) or not (source / 'manifest.json').is_file():
        raise ValueError(f'Expected an existing H20 Lemon marker source under {DATA}: {source}')
    if out == OUT or not out.is_relative_to(OUT) or out.is_relative_to(BASELINE):
        raise ValueError(f'Expected a named experiment under {OUT} outside the official tree: {out}')
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    with (out / 'canonical_train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = prepare(source, out)
        if not args.prepare_only:
            train(marker, out)


if __name__ == '__main__':
    main()
