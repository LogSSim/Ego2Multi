#!/usr/bin/env python3
"""Use the paired H20 Lemon renderer and trainer on an isolated replay bank."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import sys


DATA_AREA = Path('/opt/ego2multi/workspace/data/humanego')
OUTPUT_AREA = Path('/opt/ego2multi/workspace/others/humanego')
EXPERIMENT = 'paired_settings_20261202'
OFFICIAL_BANK = DATA_AREA / EXPERIMENT / 'lemon/free'
OFFICIAL_RUN = OUTPUT_AREA / EXPERIMENT / 'lemon/free'
REPLAY_FIELDS = ('id', 'role', 'source_episode', 'robot', 'trace_sha256')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def isolated_paths(bank, run):
    bank, run = bank.resolve(), run.resolve()
    if not bank.is_relative_to(DATA_AREA) or bank.is_relative_to(DATA_AREA / EXPERIMENT):
        raise ValueError(f'Expected an isolated data bank under {DATA_AREA}: {bank}')
    if not run.is_relative_to(OUTPUT_AREA) or run.is_relative_to(OUTPUT_AREA / EXPERIMENT):
        raise ValueError(f'Expected an isolated output root under {OUTPUT_AREA}: {run}')
    if bank == DATA_AREA or run == OUTPUT_AREA:
        raise ValueError('Expected a named experiment directory')
    if not (bank / 'replays.json').is_file():
        raise ValueError(f'Expected a completed replay bank at {bank}')
    for directory in ('physics', 'marker'):
        if not (bank / directory).resolve().is_relative_to(bank):
            raise ValueError(f'Replay directory escapes the bank: {bank / directory}')
    if not (run / 'marker').resolve().is_relative_to(run):
        raise ValueError(f'Checkpoint directory escapes the output root: {run}')
    return bank, run


def read_bank(bank):
    official_manifest = read(OFFICIAL_BANK / 'marker/manifest.json')
    official_records = official_manifest['training_and_validation_replays']
    rows = read(bank / 'replays.json')
    records = {row['id']: row for row in rows}
    if len(records) != len(rows) or set(records) != set(official_records):
        raise ValueError('Replay bank must contain the original 320 train and 64 validation IDs once each')
    order = []
    for role in ('train', 'validation'):
        for name in official_manifest['splits'][role]:
            row = records[name]
            for field in REPLAY_FIELDS:
                if field not in row:
                    raise ValueError(f'Missing physics replay field {field}: {name}')
            if any(row[k] != official_records[name][k] for k in ('source_episode', 'robot', 'role')):
                raise ValueError(f'Physics replay changed the source, embodiment or split for {name}')
            if role != row['role'] or row['robot'] != 'free_gripper' or row.get('success') is not True:
                raise ValueError(f'Expected a successful in-split free-gripper replay: {name}')
            order.append(row)
    return official_manifest, order


def verify_trace(bank, row):
    path = bank / 'physics' / f"{row['id']}.npz"
    if not path.resolve().is_relative_to(bank) or sha(path) != row['trace_sha256']:
        raise ValueError(f'Replay path or hash mismatch: {path}')


def render(args):
    import lemon_data

    manifest, records = read_bank(args.bank)
    selected = records[args.shard::args.shards]
    folder = args.bank / 'marker'
    folder.mkdir(exist_ok=True)

    def base(task, setting):
        if (task, setting) != ('lemon', 'free'):
            raise ValueError(f'Unexpected renderer request for {task}/{setting}')
        return args.bank

    lemon_data.base = base
    pending, reused = [], []
    for row in selected:
        verify_trace(args.bank, row)
        name = row['id']
        destination = folder / f'{name}.h5'
        if destination.exists():
            continue
        original = manifest['training_and_validation_replays'][name]
        if original['trace_sha256'] != row['trace_sha256']:
            pending.append(row)
            continue
        old_path = OFFICIAL_BANK / 'marker' / destination.name
        tmp = destination.with_name(f'.{destination.name}.{os.getpid()}.partial')
        shutil.copyfile(old_path, tmp)
        tmp.replace(destination)
        reused.append(name)
    if pending:
        groups = lemon_data.chunks(pending, 5)
        rendered = {}
        with ProcessPoolExecutor(min(args.workers, len(groups))) as pool:
            tasks = [pool.submit(lemon_data.render_group, ('free', group)) for group in groups]
            for task in as_completed(tasks):
                rendered.update(task.result())
                print(f'render shard {args.shard}/{args.shards}: {len(rendered)}/{len(pending)} new episodes', flush=True)
    write(args.run / f'render_{args.shards:03}_{args.shard:03}.json',
          {'selected': len(selected), 'rendered': len(pending), 'reused_identical': reused})


def build_manifest(args):
    import h5py
    import numpy as np

    manifest, rows = read_bank(args.bank)
    marker = args.bank / 'marker'
    counts = {}
    replay_hashes = {}
    for row in rows:
        name = row['id']
        file = marker / f'{name}.h5'
        verify_trace(args.bank, row)
        if not file.resolve().is_relative_to(marker):
            raise ValueError(f'Rendered file escapes the isolated bank: {file}')
        with h5py.File(file, 'r') as rendered, np.load(args.bank / 'physics' / f'{name}.npz') as trace:
            for field, expected in (('robot', 'free_gripper'), ('episode', name),
                                    ('source_episode', row['source_episode']),
                                    ('physical_trace_sha256', row['trace_sha256']),
                                    ('pose_source_rule', manifest['dual_rgbd_pose'])):
                if rendered.attrs[field] != expected:
                    raise ValueError(f'Invalid {field} for {file}')
            for field in ('commands', 'qpos'):
                if not np.array_equal(rendered[field][:], trace[field]):
                    raise ValueError(f'Rendered {field} differs from the checked physics trace: {file}')
            count = len(rendered['frames'])
            if count != manifest['counts'][name]:
                raise ValueError(f'Unexpected window budget change in {name}: {manifest["counts"][name]} to {count}')
            for field in ('rgb', 'ict', 'mask', 'uv', 'visibility', 'y_action', 'y_done'):
                if len(rendered[field]) != count:
                    raise ValueError(f'Incomplete {field} in {file}')
            counts[name] = count
            replay_hashes[name] = row['trace_sha256']

    manifest['counts'] = counts
    manifest['training_and_validation_replays'] = {row['id']: row for row in rows}
    manifest['smoothing_ablation'] = {'baseline_manifest_sha256': sha(OFFICIAL_BANK / 'marker/manifest.json'),
                                      'physics_manifest_sha256': sha(args.bank / 'replays.json')}
    write(marker / 'manifest.json', manifest)
    write(args.run / 'training_data_proof.json', {
        'replays': {k: len(v) for k, v in manifest['splits'].items()},
        'windows': {k: sum(counts[n] for n in v) for k, v in manifest['splits'].items()},
        'physics_trace_hashes': replay_hashes,
        'marker_manifest_sha256': sha(marker / 'manifest.json'),
        **manifest['smoothing_ablation'],
    })
    print(f'verified {len(counts)} rendered episodes and the original window budget', flush=True)


def train(args):
    import torch
    import train_embodiment_camera as trainer
    from settings import META

    marker = args.bank / 'marker'
    proof = read(args.run / 'training_data_proof.json')
    if proof['marker_manifest_sha256'] != sha(marker / 'manifest.json'):
        raise ValueError('Marker manifest changed after verification')
    if proof['physics_manifest_sha256'] != sha(args.bank / 'replays.json'):
        raise ValueError('Physics replay manifest changed after rendering')
    official = read(OFFICIAL_RUN / 'marker/status.json')
    batch, epochs = 64, 48
    model_dir = args.run / 'marker'
    model_dir.mkdir(exist_ok=True)
    with (args.run / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_file = model_dir / 'status.json'
        if not status_file.is_file() or read(status_file).get('state') != 'complete':
            trainer.ARM_NAMES = ('free_gripper',)
            trainer.EMBODIMENT_CONDITIONING = 'free_gripper_one_hot_v1'
            sys.argv = ['train', '--data', str(marker), '--out', str(model_dir), '--epochs', str(epochs),
                        '--batch', str(batch), '--scratch-metadata', str(META)]
            trainer.main()
        status = read(status_file)
        checkpoint = model_dir / 'policy.pt'
        model = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (status['state'] != 'complete' or status['epoch'] != epochs or status['steps'] != official['steps']
                or status['sha256'] != sha(checkpoint) or model['steps'] != status['steps']
                or model['experiment']['data_manifest_sha256'] != proof['marker_manifest_sha256']):
            raise ValueError('Completed checkpoint does not match the verified manifest, hash or training budget')
        write(args.run / 'training_complete.json', {
            'checkpoint': str(checkpoint), 'checkpoint_sha256': status['sha256'],
            'epochs': epochs, 'batch': batch, 'optimizer_steps': status['steps'],
            'marker_manifest': str(marker / 'manifest.json'),
            'marker_manifest_sha256': proof['marker_manifest_sha256'],
            'free_gripper_only': True,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('render', 'manifest', 'train'))
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.shard < args.shards:
        parser.error('Expected positive workers and 0 <= shard < shards')
    args.bank, args.run = isolated_paths(args.bank, args.run)
    args.run.mkdir(parents=True, exist_ok=True)
    os.chdir(args.run)
    {'render': render, 'manifest': build_manifest, 'train': train}[args.stage](args)


if __name__ == '__main__':
    main()
