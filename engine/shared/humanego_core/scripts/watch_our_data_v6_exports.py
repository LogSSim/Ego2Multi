#!/usr/bin/env python3
"""Export completed model episodes while source transfer/inference continues.

Readiness comes exclusively from processing_status.json's completed episodes,
not from partially written predictions or staged directories.  Export jobs use
the established CPU-only exporter with explicit episode names and --resume.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'our_data')
    parser.add_argument('--source-manifest', type=Path, help='Audited manifest; default ROOT/transfer_source_manifest.json')
    parser.add_argument('--interval', type=float, default=15.)
    parser.add_argument('--once', action='store_true', help='Export current completed episodes, then exit')
    args = parser.parse_args()
    if not 1 <= args.interval <= 60: parser.error('interval must be between 1 and 60 seconds')
    root = args.root.resolve()
    manifest = json.loads((args.source_manifest or root / 'transfer_source_manifest.json').read_text())
    assert manifest['status'] == 'passed'
    expected = {row['session_id']: int(row['manifest_rows']) for row in manifest['episodes']}
    assert len(expected) == len(manifest['episodes']), 'Duplicate episode names in source manifest'
    expected_frames = int(manifest['frame_count'])
    assert sum(expected.values()) == expected_frames
    data_root, output_root = root / 'work_v6/episodes', root / 'processed_v6'
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    (root / 'export_watcher.pid').write_text(str(os.getpid()) + '\n')
    status_path = root / 'export_status.json'
    status = dict(status='running', pid=os.getpid(), started_utc=utc_now(), updated_utc=utc_now(),
        expected_episodes=len(expected), expected_source_frames=expected_frames,
        completed_episodes=0, completed_source_frames=0, trajectory_variants=0, trajectory_files=0,
        exported_episodes=[], state='waiting_for_completed_model_episodes',
        processing_status_path=str(root / 'processing_status.json'), output_root=str(output_root),
        actual_robot_commands_sent=False)
    checked = set()
    write(status_path, status)
    print(f'V6 export watcher PID {os.getpid()}; expected {len(expected)} episodes / {expected_frames} frames', flush=True)
    try:
        while True:
            processing_path = root / 'processing_status.json'
            if not processing_path.is_file():
                if args.once: break
                time.sleep(args.interval)
                continue
            try:
                processing = json.loads(processing_path.read_text())
            except json.JSONDecodeError:
                time.sleep(args.interval)
                continue
            completed = processing.get('episodes', [])
            by_name = {row['episode']: row for row in completed}
            assert len(by_name) == len(completed), 'Duplicate model-completion episode rows'
            assert set(by_name) <= set(expected), 'Unexpected model-completion episode'
            newly_ready = sorted(set(by_name) - checked)
            if newly_ready:
                for name in newly_ready:
                    row = by_name[name]
                    assert row['source_sha256_passed'] is True and row['frames'] == expected[name]
                    predictions = row['prediction_sha256']
                    assert {'hand_pose_wilor_official.npz', 'hand_pose_sapiens2.npz', 'sapiens2_depth_fused_actions.npz'} <= set(predictions)
                    for filename, value in predictions.items():
                        path = data_root / name / filename
                        assert path.is_file() and sha(path) == value, f'Unfinished/changed cached prediction: {path}'
                names = sorted(checked | set(newly_ready))
                command = [sys.executable, str(ROOT / 'scripts/export_our_data_v6.py'),
                    '--data-root', str(data_root), '--output-root', str(output_root), '--resume']
                for name in names: command.extend(['--episode', name])
                status.update(state='exporting_completed_model_episodes', active_episodes=newly_ready, updated_utc=utc_now())
                write(status_path, status)
                with (logs / 'v6_exports.log').open('a') as stream:
                    subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
                checked.update(newly_ready)
                summary = json.loads((output_root / 'summary.json').read_text())
                assert summary['episode_count'] == len(checked)
                assert summary['unique_frames'] == sum(expected[name] for name in checked)
                assert {row['episode'] for row in summary['episodes']} == checked
                status.update(completed_episodes=len(checked), completed_source_frames=summary['unique_frames'],
                    trajectory_variants=summary['trajectory_variants'], trajectory_files=summary['trajectory_files'],
                    exported_episodes=sorted(checked), active_episodes=[], updated_utc=utc_now(),
                    state='waiting_for_completed_model_episodes')
                write(status_path, status)
                print(f'Exported {len(checked)}/{len(expected)} episodes, {summary["unique_frames"]}/{expected_frames} frames, {summary["trajectory_files"]} trajectory files', flush=True)
            if checked == set(expected):
                files = list((output_root / 'trajectories').glob('episode_*/wilor_v6_*.*'))
                required = {output_root / 'trajectories' / name / f'wilor_v6_{stage}{ext}'
                    for name in expected for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')}
                assert set(files) == required and all(path.stat().st_size > 0 for path in required)
                assert status['trajectory_variants'] == 2 * len(expected)
                assert status['trajectory_files'] == len(required) == 6 * len(expected)
                status.update(status='passed', state='all_model_completed_episodes_exported',
                    finished_utc=utc_now(), updated_utc=utc_now(), exact_trajectory_file_count_verified=True)
                write(status_path, status)
                print(json.dumps(status, indent=2), flush=True)
                return
            if processing.get('status') == 'failed':
                raise RuntimeError('Model pipeline failed: ' + str(processing.get('error')))
            if processing.get('status') == 'passed':
                raise RuntimeError('Model pipeline ended without every expected completion record')
            if args.once: break
            time.sleep(args.interval)
        status.update(status='partial', state='one_shot_completed', updated_utc=utc_now())
        write(status_path, status)
    except BaseException as error:
        status.update(status='failed', state='export_failed', error=repr(error), updated_utc=utc_now())
        write(status_path, status)
        raise


if __name__ == '__main__':
    main()
