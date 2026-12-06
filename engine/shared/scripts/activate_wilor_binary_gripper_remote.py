#!/usr/bin/env python3
"""Preserve old V2/V3/V4 releases, then point existing version entries to binary data."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math

NAME = 'HumanEgo_wilor_binary_gripper_v2_v3_v4_20260929'
EXPECTED = {'episode_20260929_174934_765803_ca63f5': 102,
            'episode_20260929_174950_235803_d30ca4': 126,
            'episode_20260929_175014_930587_893008': 134}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hashes(root):
    assert root.is_dir() and not root.is_symlink(), str(root)
    files = {}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():
            files[p.relative_to(root).as_posix()] = 'symlink:' + str(p.readlink())
        elif p.is_file():
            files[p.relative_to(root).as_posix()] = sha(p)
    return files


def verify_version(root, version):
    for line in (root / 'SHA256SUMS.txt').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        assert sha(root / rel) == digest, rel
    points = root / f'new_data/wilor_four_anchor_v{version}'
    assert len(list(points.glob('episode_*/wilor_v*.*'))) == 18
    reports = []
    for episode, count in EXPECTED.items():
        for stage in ('raw', 'smoothed'):
            stem = points / episode / f'wilor_v{version}_{stage}'
            rows = list(csv.DictReader(stem.with_suffix('.csv').open()))
            payload = json.loads(stem.with_suffix('.json').read_text())
            assert len(rows) == len(payload['frames']) == count
            assert payload['metadata']['gripper_mode'] == 'binary'
            assert [int(r['frame_index']) for r in rows] == list(range(count))
            states = []
            for row, frame in zip(rows, payload['frames']):
                assert row['action_valid'].lower() in ('true', '1')
                state = int(row['grasp_state'])
                assert state in (0, 1) and state == int(row['grasp_state_binary'])
                assert float(row['gripper_closure_fraction']) == state
                assert float(row['gripper_open_fraction']) == 1 - state
                assert frame['grasp_state'] == frame['grasp_state_binary'] == state
                assert frame['gripper_closure_fraction'] == state
                assert frame['gripper_open_fraction'] == 1 - state
                for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
                    assert frame[key][-1] == state
                for key in ('x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw'):
                    assert math.isfinite(float(row[key]))
                states.append(state)
            reports.append(dict(version=version, episode=episode, stage=stage,
                                frames=count, valid_actions=count, closed_frames=sum(states),
                                unique_grasp=sorted(set(states)), states=states,
                                file_sha256={s: sha(stem.with_suffix(s)) for s in ('.npz', '.csv', '.json')}))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=Path('/home/operator/Ego/Process_Ego'))
    parser.add_argument('--history', type=Path, default=Path('/home/operator/Ego/Robot_rw/processing_history_20261012'))
    args = parser.parse_args()
    base = args.base.resolve()
    release = args.release.resolve()
    assert release.parent == base and release.name.startswith(NAME)
    receipt = json.loads((release / 'UPLOAD_RECEIPT.json').read_text())
    assert receipt['status'] == 'verified'
    qa = json.loads((release / 'new_data/wilor_binary_gripper_v2_v3_v4/independent_qa.json').read_text())
    assert qa['status'] == 'passed' and qa['variants'] == 18
    reports = [r for v in (2, 3, 4) for r in verify_version(release / f'v{v}', v)]
    shared = {}
    for r in reports:
        if r['episode'] in shared:
            assert r['states'] == shared[r['episode']]
        shared[r['episode']] = r.pop('states')
    # Validate the complete upload manifest again before promoting its entry paths.
    for line in (release / 'SHA256SUMS.txt').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        assert sha(release / rel) == digest, rel
    v1_before = tree_hashes(base / 'v1')
    active = [base / f'v{v}' for v in (2, 3, 4)]
    assert all(p.is_dir() and not p.is_symlink() for p in active), 'Expected old real version directories'
    old_dirs = {p.name: tree_hashes(p) for p in active}
    old_zips = [base / f'HumanEgo_wilor_four_anchor_depth_fuse_v{v}_20260929.zip' for v in (2, 3, 4)]
    assert all(p.is_file() and not p.is_symlink() for p in old_zips)
    zip_sha = {p.name: sha(p) for p in old_zips}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup = args.history / ('before_binary_gripper_' + stamp)
    backup.mkdir(parents=True, exist_ok=False)
    moved, aliases = [], []
    try:
        for p in [*active, *old_zips]:
            dst = backup / p.name
            p.rename(dst)
            moved.append((p, dst))
        for v in (2, 3, 4):
            dst = base / f'v{v}'
            dst.symlink_to(release.relative_to(base) / f'v{v}', target_is_directory=True)
            aliases.append(dst)
        for v in (2, 3, 4):
            assert (base / f'v{v}').resolve() == release / f'v{v}'
            verify_version(base / f'v{v}', v)
            assert tree_hashes(backup / f'v{v}') == old_dirs[f'v{v}']
        for name, digest in zip_sha.items():
            assert sha(backup / name) == digest
        assert tree_hashes(base / 'v1') == v1_before
    except BaseException:
        for p in reversed(aliases):
            if p.is_symlink():
                p.unlink()
        for original, dst in reversed(moved):
            if dst.exists() and not original.exists():
                dst.rename(original)
        raise
    report = dict(status='passed', host='example.invalid', release=str(release),
                  active_version_entries=[str(base / f'v{v}') for v in (2, 3, 4)],
                  trajectory_path='vX/new_data/wilor_four_anchor_vX/episode_*/wilor_vX_{raw,smoothed}.{npz,csv,json}',
                  historical_continuous_backup=str(backup), historical_backups_hash_verified=True,
                  v1_unchanged=True, variants=18, trajectory_files=54, unique_source_frames=362,
                  reports=reports, verified_at_utc=datetime.now(timezone.utc).isoformat())
    (release / 'BINARY_ACTIVATION_RECEIPT.json').write_text(json.dumps(report, indent=2) + '\n')
    (backup / 'ARCHIVE_RECEIPT.json').write_text(json.dumps(dict(replacement_release=str(release),
         original_directory_hashes=old_dirs, original_zip_hashes=zip_sha,
         backup_verified=True), indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
