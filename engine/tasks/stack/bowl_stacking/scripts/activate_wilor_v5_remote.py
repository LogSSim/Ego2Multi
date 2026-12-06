#!/usr/bin/env python3
"""Verify the uploaded V5 and create Process_Ego/v5 without replacing older versions."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json

NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v5_20260929'
EXPECTED = {'episode_20260929_174934_765803_ca63f5': 102,
            'episode_20260929_174950_235803_d30ca4': 126,
            'episode_20260929_175014_930587_893008': 134}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=Path('/home/operator/Ego/Process_Ego'))
    args = parser.parse_args()
    release, base = args.release.resolve(), args.base.resolve()
    assert release.parent == base and release.name.startswith(NAME)
    receipt = json.loads((release / 'UPLOAD_RECEIPT.json').read_text())
    assert receipt['status'] == 'verified'
    qa = json.loads((release / 'new_data/wilor_four_anchor_v5/independent_qa.json').read_text())
    assert qa['status'] == 'passed'
    for line in (release / 'SHA256SUMS.txt').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        assert sha(release / rel) == digest, rel
    alias = base / 'v5'
    assert not alias.exists() and not alias.is_symlink(), 'V5 entry already exists; do not overwrite'
    points = release / 'new_data/wilor_four_anchor_v5'
    assert len(list(points.glob('episode_*/wilor_v5_*.*'))) == 18
    reports = []
    for ep, count in EXPECTED.items():
        for stage in ('raw', 'smoothed'):
            current_v4 = base / f'v4/new_data/wilor_four_anchor_v4/{ep}/wilor_v4_{stage}'
            reference_v4 = release / f'new_data/wilor_binary_gripper_v2_v3_v4/v4/{ep}/wilor_v4_{stage}'
            for suffix in ('.npz', '.csv', '.json'):
                assert sha(current_v4.with_suffix(suffix)) == sha(reference_v4.with_suffix(suffix)), 'Active V4 reference changed'
            source_rows = list(csv.DictReader(reference_v4.with_suffix('.csv').open()))
            stem = points / ep / f'wilor_v5_{stage}'
            rows = list(csv.DictReader(stem.with_suffix('.csv').open()))
            payload = json.loads(stem.with_suffix('.json').read_text())
            assert len(rows) == len(payload['frames']) == count
            assert payload['metadata']['gripper_mode'] == 'binary'
            states = []
            for i, (row, source, record) in enumerate(zip(rows, source_rows, payload['frames'])):
                assert int(row['frame_index']) == record['frame_index'] == i
                assert row['action_valid'].lower() in ('true', '1')
                state = int(row['grasp_state'])
                assert state in (0, 1) and state == int(source['grasp_state'])
                assert int(row['grasp_state_binary']) == state
                assert float(row['gripper_closure_fraction']) == state
                assert float(row['gripper_open_fraction']) == 1 - state
                for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns',
                            'qx', 'qy', 'qz', 'qw', 'roll_rad', 'pitch_rad', 'yaw_rad'):
                    assert row[key] == source[key], key
                assert record['grasp_state'] == state
                for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
                    assert record[key][-1] == state
                states.append(state)
            reports.append(dict(episode=ep, stage=stage, frames=count, valid_actions=count,
                closed_frames=sum(states), grasp_unique_values=sorted(set(states)),
                file_sha256={suffix: sha(stem.with_suffix(suffix)) for suffix in ('.npz', '.csv', '.json')}))
    alias.symlink_to(release.relative_to(base), target_is_directory=True)
    assert alias.resolve() == release
    report = dict(status='passed', host='example.invalid', release=str(release),
        active_version_entry=str(alias), trajectory_directory=str(alias / 'new_data/wilor_four_anchor_v5'),
        variants=6, trajectory_files=18, unique_source_frames=362,
        active_v4_reference_matches=True, reports=reports,
        verified_at_utc=datetime.now(timezone.utc).isoformat())
    (release / 'V5_ACTIVATION_RECEIPT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
