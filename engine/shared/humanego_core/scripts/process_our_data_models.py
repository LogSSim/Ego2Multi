#!/usr/bin/env python3
"""Process every completed transferred episode using the unchanged V6 models.

The source hash manifest gates readiness, allowing GPU processing to overlap
with rsync. This does not modify the source collection or move a robot.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from stage_our_data_episodes import stage

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'our_data')
    parser.add_argument('--raw-root', type=Path, help='Raw episode root; default ROOT/raw/policy_data')
    parser.add_argument('--source-manifest', type=Path, help='Audited source manifest; default ROOT/transfer_source_manifest.json')
    parser.add_argument('--watch-transfer', action='store_true')
    parser.add_argument('--hand', choices=['left', 'right'], default='right')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = args.source_manifest or root / 'transfer_source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'passed'
    raw = (args.raw_root or root / 'raw/policy_data').resolve()
    work = root / 'work_v6/episodes'
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    source_files = {row['path']: row for row in manifest['files']}
    episodes = sorted(manifest['episodes'], key=lambda r: r['session_id'])
    env = os.environ.copy()
    # Select the installed NVIDIA EGL provider; the shell's inherited Conda
    # provider directory contains Mesa only and fails to initialize offscreen.
    env['__EGL_VENDOR_LIBRARY_DIRS'] = '/usr/share/glvnd/egl_vendor.d'
    env['__EGL_VENDOR_LIBRARY_FILENAMES'] = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
    env['PYTHONUNBUFFERED'] = '1'
    numerical_python = ROOT / 'preours/.egoforce_env/bin/python'
    sapiens_python = ROOT / 'preours/.sapiens2_runtime/bin/python'
    status = dict(status='running', total_episodes=len(episodes), total_source_frames=manifest['frame_count'],
                  completed_episodes=0, completed_source_frames=0, episodes=[], active_episode=None,
                  models='Official WiLoR full32 FP32; official Sapiens2-1B BF16 full-image ROI; existing depth-fuse thresholds')
    processed = set()

    def command(args, logfile):
        print('Running:', ' '.join(str(a) for a in args), flush=True)
        with logfile.open('a') as stream:
            subprocess.run([str(a) for a in args], cwd=ROOT, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)

    def prediction_ok(path, n):
        if not path.is_file():
            return False
        import numpy as np
        with np.load(path, allow_pickle=False) as d:
            from hand_selection import operation_hand
            return (len(d['frame_index']) == n and d['frame_index'].tolist() == list(range(n))
                    and operation_hand(d)[0] == args.hand)

    try:
        while len(processed) < len(episodes):
            ready = []
            for ep in episodes:
                name = ep['session_id']
                if name in processed:
                    continue
                relative_episode = Path(ep['episode_relative_path'])
                selected = [row for rel, row in source_files.items()
                            if Path(rel).parent in (relative_episode, relative_episode / 'frames')]
                assert len(selected) == ep['manifest_rows'] + 2
                if all((raw / row['path']).is_file() and (raw / row['path']).stat().st_size == row['bytes'] for row in selected):
                    ready.append((ep, selected))
            if not ready:
                status['active_episode'] = None
                status['state'] = 'waiting_for_complete_source_episode'
                write(root / 'processing_status.json', status)
                if not args.watch_transfer:
                    raise RuntimeError('Some source episodes have not finished transferring')
                time.sleep(10)
                continue
            for ep, selected in ready:
                name = ep['session_id']
                n = ep['manifest_rows']
                status['active_episode'] = name
                status['state'] = 'checking_source_hashes'
                write(root / 'processing_status.json', status)
                for row in selected:
                    assert digest(raw / row['path']) == row['sha256'], row['path']
                stage(raw, work)
                target = work / name
                model_path = target / 'hand_pose_wilor_official.npz'
                if not prediction_ok(model_path, n):
                    status['state'] = 'wilor'
                    write(root / 'processing_status.json', status)
                    command([numerical_python, ROOT / 'scripts/estimate_hand_pose_wilor_official.py',
                             '--data-root', work, '--episode', name, '--hand', ('left' if args.hand == 'left' else 'both')], logs / (name + '_wilor.log'))
                assert prediction_ok(model_path, n)
                sapiens_path = target / 'hand_pose_sapiens2.npz'
                if not prediction_ok(sapiens_path, n):
                    status['state'] = 'sapiens2'
                    write(root / 'processing_status.json', status)
                    command([sapiens_python, ROOT / 'scripts/estimate_hand_pose_sapiens2.py',
                             '--data-root', work, '--episode', name, '--hand', args.hand, '--roi', 'full', '--threshold', '.3'],
                            logs / (name + '_sapiens2.log'))
                assert prediction_ok(sapiens_path, n)
                status['state'] = 'binary_actions_and_depth_fusion'
                write(root / 'processing_status.json', status)
                command([numerical_python, ROOT / 'scripts/convert_wilor_to_robot_actions.py',
                         '--data-root', work, '--episode', name], logs / (name + '_actions.log'))
                # Existing independent 2D/depth fusion function, unchanged.
                from fuse_external_hand_2d_depth import fuse
                fusion = fuse(target, 'sapiens2')
                from make_continuous_gripper_trajectories import load
                official = load(model_path)
                report = dict(episode=name, frames=n, source_sha256_passed=True,
                    source_relative_path=ep['episode_relative_path'],
                    operation_hand=args.hand,
                    wilor_operating_hand_detected_frames=int(official['output_present'][:, int(args.hand == 'right')].sum()),
                    position_sources=fusion['position_sources'],
                    valid_fused_actions=fusion['depth_fused_frames'],
                    prediction_sha256={p.name: digest(p) for p in (model_path, sapiens_path, target / 'sapiens2_depth_fused_actions.npz')})
                status['episodes'].append(report)
                processed.add(name)
                status['completed_episodes'] = len(processed)
                status['completed_source_frames'] += n
                write(root / 'processing_status.json', status)
                print(f'Completed {name}: {len(processed)}/{len(episodes)} episodes; {status["completed_source_frames"]} frames', flush=True)
        status.update(status='passed', state='all_model_predictions_and_depth_fusion_completed', active_episode=None)
        write(root / 'processing_status.json', status)
        print(json.dumps(status, indent=2), flush=True)
    except Exception as error:
        status.update(status='failed', error=repr(error))
        write(root / 'processing_status.json', status)
        raise


if __name__ == '__main__':
    main()
