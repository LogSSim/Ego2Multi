#!/usr/bin/env python3
"""Independent audit of the HumanEgo binary-gripper V2/V3/V4 exports.

This checker never imports the conversion script. It reads the historical
final grasp_state directly, checks all pose arrays bytewise, and reads every
CSV and JSON value back against the NPZ. Passing is an export consistency
check, not a robot calibration or an accuracy measurement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('new_data/wilor_binary_gripper_v2_v3_v4')
STAGES = ('raw', 'smoothed')
FRACTIONS = ('gripper_open_fraction', 'gripper_closure_fraction')
ACTIONS = ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure')
GRASP_FIELDS = ('grasp_state_raw', 'grasp_state_smoothed_pass1', 'grasp_state',
                'grasp_state_binary', 'grasp_valid')
MUTABLE = {*FRACTIONS, *ACTIONS, 'metadata_json'}
NESTED_JSON = {'T_camera_gripper', *ACTIONS}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def bitwise(a, b, note):
    np.testing.assert_array_equal(a, b, err_msg=note)
    assert a.shape == b.shape and a.dtype == b.dtype, note + ' dtype/shape'
    assert a.tobytes() == b.tobytes(), note + ' bytes'


def equal(a, b, note):
    np.testing.assert_array_equal(a, b, err_msg=note)


def standard_json(path):
    def reject(value):
        raise AssertionError(f'{path}: nonstandard JSON {value}')
    return json.loads(Path(path).read_text(), parse_constant=reject)


def integer_state(fused, field):
    """Keep the pre-existing validity contract: missing labels are -1."""
    labels = fused[field].copy()
    valid = fused['grasp_valid'].astype(bool) & np.isin(labels, (0, 1))
    result = np.full(labels.shape, -1, dtype=np.int8)
    result[valid] = labels[valid]
    return result, valid


def control_from_original(fused, aperture_valid):
    state, grasp_valid = integer_state(fused, 'grasp_state')
    valid = grasp_valid & aperture_valid
    state = state.copy()
    state[~valid] = -1
    closure = np.full(len(state), np.nan, dtype=np.float64)
    closure[valid] = state[valid]
    return state, valid, closure, 1.0 - closure


def aliases(d):
    result = {k: a for k, a in d.items() if np.asarray(a).ndim == 1}
    result.update({f'{axis}_m': d['position_camera_m'][:, i]
                   for i, axis in enumerate('xyz')})
    result.update({axis: d['quaternion_xyzw'][:, i]
                   for i, axis in enumerate(('qx', 'qy', 'qz', 'qw'))})
    result.update({f'{axis}_rad': d['rpy_xyz_rad'][:, i]
                   for i, axis in enumerate(('roll', 'pitch', 'yaw'))})
    result.update({f'{axis}_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, i]
                   for i, axis in enumerate(('roll', 'pitch', 'yaw'))})
    return result


def expected_json_value(value, key):
    a = np.asarray(value)
    if a.dtype.kind in 'iu':
        return str(int(value)) if key.endswith('_ns') else int(value)
    if a.dtype.kind == 'b':
        return bool(value)
    if a.dtype.kind == 'f':
        return float(value) if np.isfinite(value) else None
    return str(value)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames), list(reader)


def audit_exports(path, source_path, d):
    columns, rows = read_csv(path.with_suffix('.csv'))
    source_columns, source_rows = read_csv(source_path.with_suffix('.csv'))
    payload = standard_json(path.with_suffix('.json'))
    source_payload = standard_json(source_path.with_suffix('.json'))
    assert len(rows) == len(payload['frames']) == len(d['frame_index'])
    assert columns[:len(source_columns)] == source_columns, 'original CSV column order'
    assert set(columns) == set(source_columns) | set(GRASP_FIELDS), 'CSV grasp fields'
    assert len(columns) == len(set(columns)), 'duplicate CSV columns'
    lookup = aliases(d)
    for i, (row, old_row, frame, old_frame) in enumerate(
            zip(rows, source_rows, payload['frames'], source_payload['frames'])):
        assert set(frame) == set(row) | NESTED_JSON, 'JSON exported frame schema'
        for key in source_columns:
            if key not in FRACTIONS:
                assert row[key] == old_row[key], f'CSV preserved text {key} frame {i}'
                assert frame[key] == old_frame[key], f'JSON preserved field {key} frame {i}'
        assert frame['T_camera_gripper'] == old_frame['T_camera_gripper'], 'JSON transform preserved'
        for key in ACTIONS:
            assert frame[key][:-1] == old_frame[key][:-1], 'JSON action pose preserved'
        for key, value in row.items():
            assert key in lookup, f'unknown CSV field {key}'
            expected = lookup[key][i]
            kind = np.asarray(expected).dtype.kind
            if kind in 'iu':
                assert int(value) == int(expected), f'CSV integer {key}'
            elif kind == 'b':
                assert value == str(bool(expected)), f'CSV bool {key}'
            elif kind == 'f':
                if np.isfinite(expected):
                    assert float(value) == float(expected), f'CSV float {key}'
                else:
                    assert value in ('', 'nan', 'NaN'), f'CSV missing {key}'
            else:
                assert value == str(expected), f'CSV string {key}'
            assert frame[key] == expected_json_value(expected, key), f'JSON scalar {key}'
        for key in NESTED_JSON:
            equal(np.asarray(frame[key], dtype=float), d[key][i], f'JSON nested {key}')
    assert payload['metadata'] == json.loads(str(d['metadata_json'])), 'metadata agreement NPZ/JSON'
    return dict(csv_rows=len(rows), json_frames=len(payload['frames']),
                source_text_preserved=True, all_export_fields_checked=True)


def audit_metadata(meta, source_meta, source_path, fused_path, root):
    assert meta['episode'] == source_meta['episode']
    assert meta['stage'] == source_meta['stage']
    assert meta['frames'] == source_meta['frames']
    assert meta['variant'].startswith(source_meta['variant']) and 'binary' in meta['variant']
    for key in ('coordinate_frame', 'translation_unit', 'angle_unit', 'camera_name',
                'hand', 'robot_base_calibrated', 'actual_robot_commands_sent'):
        assert meta[key] == source_meta[key], f'metadata preserved {key}'
    for key in ('opening_reference_low', 'opening_reference_high', 'opening_reference_policy'):
        assert key not in meta, f'obsolete continuous mapping metadata {key}'
    assert meta['gripper_mode'] == 'binary', 'binary control convention'
    assert meta['grasp_convention'] == '1=closed,0=open,-1=invalid', 'unambiguous binary polarity'
    assert 'grasp_state' in meta['opening_mapping'], 'original final state mapping'
    assert 'continuous' not in meta['opening_convention'].lower(), 'stale control convention'
    assert 'aperture' not in meta['temporal_filter'].lower() or 'no' in meta['temporal_filter'].lower(), 'stale aperture filtering'
    scope = meta['orientation_aperture_policy'].lower()
    assert all(word in scope for word in ('byte-identical', 'only', 'gripper',
                                         'action last columns replaced')), 'pose/control scope'
    assert 'same original final' in meta['gripper_stage_policy'].lower(), 'binary stage policy'
    assert 'no extra gripper filter' in meta['gripper_stage_policy'].lower(), 'no new gripper filter'
    sources = meta['source_sha256']
    required = {str(source_path.relative_to(root)), str(fused_path.relative_to(root))}
    assert required.issubset(sources), 'direct source hashes not declared'
    for name, value in sources.items():
        assert digest(root / name) == value, f'metadata source hash {name}'
    return dict(control_semantics='1=closed,0=open; opening=1-closure',
                obsolete_continuous_mapping_removed=True, metadata_sources_checked=len(sources))


def audit_variant(path, source_path, fused_path, root):
    d, old, fused = load(path), load(source_path), load(fused_path)
    missing = set(old) - set(d)
    assert not missing, f'old arrays missing: {missing}'
    assert set(d) - set(old) <= {*GRASP_FIELDS, 'pose_source_metadata_json'}, 'unexpected new arrays'
    preserved = sorted(set(old) - MUTABLE)
    for key in preserved:
        bitwise(d[key], old[key], f'{path} preserved {key}')
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s'):
        bitwise(d[key], fused[key], f'original final grasp alignment {key}')
    state, grasp_valid, closure, opening = control_from_original(fused, old['aperture_valid'])
    equal(d['grasp_state'], state, 'final historical grasp state')
    equal(d['grasp_state_binary'], state, 'control binary alias')
    equal(d['grasp_valid'], grasp_valid, 'original grasp validity')
    for key in ('grasp_state_raw', 'grasp_state_smoothed_pass1'):
        expected, _ = integer_state(fused, key)
        expected[~grasp_valid] = -1
        equal(d[key], expected, f'historical diagnostic {key}')
    equal(d['gripper_closure_fraction'], closure, 'closure binary')
    equal(d['gripper_open_fraction'], opening, 'open binary complement')
    for key in FRACTIONS:
        assert np.isin(d[key][np.isfinite(d[key])], (0., 1.)).all(), f'nonbinary {key}'
    assert np.isnan(closure[~(grasp_valid & old['aperture_valid'])]).all()
    for key in ACTIONS:
        bitwise(d[key][:, :-1], old[key][:, :-1], f'{key} preserved pose')
        expected = np.where(d['action_valid'], closure, np.nan)
        equal(d[key][:, -1], expected, f'{key} binary last dimension')
        assert np.isnan(d[key][~d['action_valid']]).all(), 'invalid full action remains NaN'
    exports = audit_exports(path, source_path, d)
    meta = audit_metadata(json.loads(str(d['metadata_json'])),
                          json.loads(str(old['metadata_json'])), source_path, fused_path, root)
    valid_state = state[grasp_valid]
    transitions = np.flatnonzero(np.diff(valid_state) != 0) + 1
    return dict(frames=len(state), pose_valid=int(d['valid'].sum()),
                action_valid=int(d['action_valid'].sum()), grasp_valid=int(grasp_valid.sum()),
                closed_frames=int((valid_state == 1).sum()), open_frames=int((valid_state == 0).sum()),
                transition_count=len(transitions), control_state_sequence=state.tolist(),
                pose_preserved_arrays=preserved, exports=exports, metadata=meta)


def audit_invalid_rule():
    """Exercise missing grasp/aperture without editing saved experiment data."""
    fused = {'grasp_state': np.array([0, 1, -1, 0, 1], dtype=np.int8),
             'grasp_valid': np.array([True, True, False, True, True])}
    state, valid, closure, opening = control_from_original(
        fused, np.array([True, True, True, False, True]))
    equal(state, np.array([0, 1, -1, -1, 1], dtype=np.int8), 'synthetic missing integer')
    equal(valid, np.array([True, True, False, False, True]), 'synthetic source/aperture validity')
    equal(closure, np.array([0., 1., np.nan, np.nan, 1.]), 'synthetic missing float')
    equal(opening, np.array([1., 0., np.nan, np.nan, 0.]), 'synthetic complement')
    return dict(status='passed', missing_label_sentinel=-1, invalid_float='NaN')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--source-snapshot', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output if args.output.is_absolute() else root / args.output
    episodes = sorted((root / 'new_data/wilor_four_anchor_v2').glob('episode_*'))
    assert len(episodes) == 3, 'three source episodes required'
    source_files = {}
    for version in (2, 3, 4):
        for ep in episodes:
            for stage in STAGES:
                stem = root / f'new_data/wilor_four_anchor_v{version}' / ep.name / f'wilor_v{version}_{stage}'
                for suffix in ('.npz', '.csv', '.json'):
                    p = stem.with_suffix(suffix)
                    source_files[str(p.relative_to(root))] = digest(p)
    for ep in episodes:
        p = root / 'new_data' / ep.name / 'sapiens2_depth_fused_actions.npz'
        source_files[str(p.relative_to(root))] = digest(p)
    if args.source_snapshot:
        before = standard_json(args.source_snapshot)['files']
        assert before == source_files, 'historical sources changed since independent snapshot'
    records, output_files, state_by_episode = [], {}, {}
    for version in (2, 3, 4):
        for ep in episodes:
            fused_path = root / 'new_data' / ep.name / 'sapiens2_depth_fused_actions.npz'
            for stage in STAGES:
                source_path = root / f'new_data/wilor_four_anchor_v{version}' / ep.name / f'wilor_v{version}_{stage}.npz'
                path = out / f'v{version}' / ep.name / source_path.name
                record = audit_variant(path, source_path, fused_path, root)
                state = record.pop('control_state_sequence')
                if ep.name in state_by_episode:
                    assert state == state_by_episode[ep.name], 'version or stage changes grasp transitions'
                state_by_episode[ep.name] = state
                record.update(version=version, stage=stage, episode=ep.name)
                records.append(record)
                for suffix in ('.npz', '.csv', '.json'):
                    p = path.with_suffix(suffix)
                    output_files[str(p.relative_to(root))] = digest(p)
    assert len(records) == 18 and len(output_files) == 54
    result = dict(status='passed', scope='independent export/pose-preservation audit, no robot accuracy claim',
                  episodes=len(episodes), variants=len(records), trajectory_files=len(output_files),
                  original_episode_frames=sum(len(a) for a in state_by_episode.values()),
                  exported_variant_frames=sum(r['frames'] for r in records),
                  all_versions_and_stages_share_original_final_binary_labels=True,
                  original_source_files_preserved=bool(args.source_snapshot),
                  invalid_rule=audit_invalid_rule(), source_sha256=source_files,
                  output_sha256=output_files, variants_detail=records)
    destination = out / 'independent_qa.json'
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'variants', 'trajectory_files',
                                            'original_episode_frames', 'exported_variant_frames')}))
    print(destination)


if __name__ == '__main__':
    main()
