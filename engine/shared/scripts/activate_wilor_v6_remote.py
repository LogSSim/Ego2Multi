#!/usr/bin/env python3
"""Verify uploaded V6 against active V5 and add Process_Ego/v6 safely."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json

NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v6_20260929'
EXPECTED = {'episode_20260929_174934_765803_ca63f5': 102,
            'episode_20260929_174950_235803_d30ca4': 126,
            'episode_20260929_175014_930587_893008': 134}
POSE_COLUMNS = ('x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw',
                'roll_rad', 'pitch_rad', 'yaw_rad',
                'roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad')
GRASP_COLUMNS = ('grasp_state', 'grasp_state_binary', 'grasp_valid', 'grasp_state_raw',
                 'grasp_state_smoothed_pass1', 'gripper_open_fraction', 'gripper_closure_fraction')
SAME_COLUMNS = GRASP_COLUMNS + ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
    'zed_host_timestamp_unix_ns', 'time_s', 'position_valid', 'rotation_valid',
    'aperture_valid', 'valid', 'action_valid', 'comparison_valid', 'position_source', 'invalid_reason')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boolean(value):
    assert value.lower() in ('true', 'false', '1', '0'), value
    return value.lower() in ('true', '1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=Path('/home/operator/Ego/Process_Ego'))
    args = parser.parse_args()
    release, base = args.release.resolve(), args.base.resolve()
    assert release.parent == base and release.name.startswith(NAME)
    receipt = json.loads((release / 'UPLOAD_RECEIPT.json').read_text())
    assert receipt['status'] == 'verified'
    qa = json.loads((release / 'new_data/wilor_four_anchor_v6/independent_qa.json').read_text())
    assert qa['status'] == 'passed'
    for line in (release / 'SHA256SUMS.txt').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        assert sha(release / rel) == digest, rel
    alias = base / 'v6'
    assert not alias.exists() and not alias.is_symlink(), 'V6 exists; do not overwrite'
    points = release / 'new_data/wilor_four_anchor_v6'
    assert len(list(points.glob('episode_*/wilor_v6_*.*'))) == 18
    reports = []
    for ep, count in EXPECTED.items():
        for stage in ('raw', 'smoothed'):
            active_v5 = base / f'v5/new_data/wilor_four_anchor_v5/{ep}/wilor_v5_{stage}'
            source_v5 = release / f'new_data/wilor_four_anchor_v5/{ep}/wilor_v5_{stage}'
            for suffix in ('.npz', '.csv', '.json'):
                assert sha(active_v5.with_suffix(suffix)) == sha(source_v5.with_suffix(suffix)), 'Active V5 reference changed'
            source_rows = list(csv.DictReader(source_v5.with_suffix('.csv').open()))
            source_records = json.loads(source_v5.with_suffix('.json').read_text())['frames']
            stem = points / ep / f'wilor_v6_{stage}'
            rows = list(csv.DictReader(stem.with_suffix('.csv').open()))
            payload = json.loads(stem.with_suffix('.json').read_text())
            assert len(rows) == len(payload['frames']) == count
            metadata = payload['metadata']
            assert metadata['gripper_mode'] == 'binary' and metadata['hold_duration_frames'] == 1
            assert metadata['pose_version'] == 6 and metadata['stage'] == stage
            held = []
            states = []
            previous_index = 0
            for i, (row, src, record) in enumerate(zip(rows, source_rows, payload['frames'])):
                assert int(row['frame_index']) == record['frame_index'] == i
                assert boolean(row['action_valid'])
                for key in SAME_COLUMNS:
                    assert row[key] == src[key], key
                state = int(row['grasp_state'])
                assert state in (0, 1) and int(row['grasp_state_binary']) == state
                assert float(row['gripper_closure_fraction']) == state
                assert float(row['gripper_open_fraction']) == 1-state
                switch = bool(i and state != int(source_rows[i-1]['grasp_state']))
                assert boolean(row['gripper_switch']) == record['gripper_switch'] == switch
                dt = float(row['time_s']) - float(rows[i-1]['time_s']) if i else 0
                hold = switch and boolean(row['valid']) and boolean(rows[i-1]['valid']) and 0 < dt <= .2
                assert boolean(row['pose_held_for_gripper_switch']) == record['pose_held_for_gripper_switch'] == hold
                index = previous_index if hold else i
                assert int(row['pose_hold_source_index']) == record['pose_hold_source_index'] == index
                for key in POSE_COLUMNS:
                    assert row[key] == source_rows[index][key], key
                assert record['T_camera_gripper'] == source_records[index]['T_camera_gripper']
                for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
                    assert record[key][:-1] == source_records[index][key][:-1]
                    assert record[key][-1] == state
                if hold:
                    assert record['T_camera_gripper'] == payload['frames'][i-1]['T_camera_gripper']
                    held.append(i)
                states.append(state)
                previous_index = index
            reports.append(dict(episode=ep, stage=stage, frames=count, valid_actions=count,
                held_frame_indices=held, closed_frames=sum(states), grasp_unique_values=sorted(set(states)),
                file_sha256={suffix: sha(stem.with_suffix(suffix)) for suffix in ('.npz', '.csv', '.json')}))
    assert sum(len(r['held_frame_indices']) for r in reports) == 12
    alias.symlink_to(release.relative_to(base), target_is_directory=True)
    assert alias.resolve() == release
    report = dict(status='passed', host='example.invalid', release=str(release),
        active_version_entry=str(alias), trajectory_directory=str(alias / 'new_data/wilor_four_anchor_v6'),
        variants=6, trajectory_files=18, unique_source_frames=362, unique_switch_events=6,
        hold_duration_frames=1, active_v5_reference_matches=True, reports=reports,
        verified_at_utc=datetime.now(timezone.utc).isoformat())
    (release / 'V6_ACTIVATION_RECEIPT.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
