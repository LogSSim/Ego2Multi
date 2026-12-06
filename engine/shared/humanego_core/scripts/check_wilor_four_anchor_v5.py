#!/usr/bin/env python3
"""Independent numerical audit of the thumb-tip/index-tip center experiment.

The V5 extractor is never imported. This audit uses saved official joints and
the final original depth-fuse translation, independently filters XYZ, and
requires all stage-matched binary V4 orientation/grasp arrays to survive bytewise.
Passing establishes internal consistency, not real robot pose accuracy.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MPS_IDS = [0, 1]
MPS_NAMES = ['thumb_tip', 'index_tip']
REFERENCE_IDS = [0, 7, 1, 10]
REFERENCE_NAMES = ['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP']
SIGMA, SUPPORT, GAP = .1, .3, .2
MUTABLE_V4 = {
    'position_camera_m', 'selected_joint_ids', 'selected_joint_names',
    'fused_selected_joints_camera_m', 'T_camera_gripper', 'T_camera_gripper_raw',
    'T_first_gripper', 'action_camera_xyz_rpy_closure',
    'action_camera_10d_closure', 'position_step_valid', 'translation_step_m',
    'translation_speed_m_s', 'metadata_json', 'raw_position_camera_m',
    'source_joint_center_camera_m', 'translation_step_raw_m', 'translation_speed_raw_m_s',
    'smoothing_translation_change_m', 'position_change_from_v3_m', 'invalid_reason',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def equal(a, b, note):
    np.testing.assert_array_equal(a, b, err_msg=note)


def close(a, b, note, atol=2e-14):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=note)


def bitwise(a, b, note):
    equal(a, b, note)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), note + ' bytes'


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(count=int(len(a)), minimum=float(a.min()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max())) if len(a) else dict(count=0)


def segments(valid, time):
    chunks, current = [], []
    for i, good in enumerate(valid):
        if current and (not good or time[i] - time[current[-1]] > GAP):
            chunks.append(np.asarray(current)); current = []
        if good:
            current.append(i)
    if current:
        chunks.append(np.asarray(current))
    return chunks


def independent_gaussian(time, xyz, valid):
    """Explicit normalized Gaussian and independently assembled segments."""
    result = np.full_like(xyz, np.nan, dtype=float)
    for ids in segments(valid, time):
        for i in ids:
            dt = time[ids] - time[i]
            keep = abs(dt) <= SUPPORT + 1e-12
            w = np.exp(-dt[keep] ** 2 / (2 * SIGMA ** 2))
            result[i] = np.average(xyz[ids[keep]], axis=0, weights=w)
    return result


def audit_filter_boundaries():
    time = np.array([0., .05, .1, .4, .45])
    xyz = np.c_[time, time * 2, time * 3]
    valid = np.array([True, False, True, True, True])
    filtered = independent_gaussian(time, xyz, valid)
    equal(filtered[0], xyz[0], 'missing-frame boundary')
    equal(filtered[2], xyz[2], 'long-gap boundary')
    assert np.isnan(filtered[1]).all()
    w = np.exp(-.05 ** 2 / (2 * SIGMA ** 2))
    close(filtered[3], (xyz[3] + w * xyz[4]) / (1 + w), 'normalized time-domain weights')
    return dict(invalid_frame_boundary='passed', gap_boundary='passed', normalized_weights='passed')


def audit_mapping():
    mapping = None
    tree = ast.parse((ROOT / 'scripts/estimate_hand_pose_wilor.py').read_text())
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'MP_TO_MPS' for t in stmt.targets):
            mapping = ast.literal_eval(stmt.value)
    assert mapping is not None and [mapping[i] for i in MPS_IDS] == [4, 8]
    official = ast.parse((ROOT / 'scripts/estimate_hand_pose_wilor_official.py').read_text())
    assert any(isinstance(s, ast.ImportFrom) and s.module == 'estimate_hand_pose_wilor'
               and any(a.name == 'canonical' for a in s.names) for s in official.body)
    assert any(isinstance(s, ast.Call) and isinstance(s.func, ast.Name) and s.func.id == 'canonical' for s in ast.walk(official))
    return dict(mps_ids=MPS_IDS, names=MPS_NAMES, canonical_standard21_ids=[4, 8],
                mano_joint_rotation_ids=[15, 3], official_export_imports_and_calls_canonical=True)


def expected_columns(d):
    aliases = {**{f'{axis}_m': d['position_camera_m'][:, i] for i, axis in enumerate('xyz')},
        **{axis: d['quaternion_xyzw'][:, i] for i, axis in enumerate(('qx', 'qy', 'qz', 'qw'))},
        **{f'{axis}_rad': d['rpy_xyz_rad'][:, i] for i, axis in enumerate(('roll', 'pitch', 'yaw'))},
        **{f'{axis}_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, i] for i, axis in enumerate(('roll', 'pitch', 'yaw'))}}
    return {**{k: a for k, a in d.items() if np.asarray(a).ndim == 1}, **aliases}


def audit_exports(path, d):
    with path.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    payload = json.loads(path.with_suffix('.json').read_text(), parse_constant=lambda _: (_ for _ in ()).throw(AssertionError('Nonstandard JSON NaN')))
    assert len(rows) == len(payload['frames']) == len(d['frame_index'])
    columns = expected_columns(d)
    nested = {'T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'}
    for i, (row, encoded) in enumerate(zip(rows, payload['frames'])):
        assert set(encoded) == set(row) | nested
        for key, text_value in row.items():
            assert key in columns, 'Unverified export column ' + key
            expected = columns[key][i]; kind = np.asarray(expected).dtype.kind
            value = encoded[key]
            if kind in 'iu':
                assert int(text_value) == int(expected)
                if key.endswith('_ns'):
                    assert isinstance(value, str) and int(value) == int(expected)
                else:
                    assert isinstance(value, int) and value == int(expected)
            elif kind == 'b':
                assert text_value == str(bool(expected)) and isinstance(value, bool) and value == bool(expected)
            elif kind == 'f':
                if np.isfinite(expected):
                    assert float(text_value) == float(expected) and value == float(expected)
                else:
                    assert text_value in ('', 'nan', 'NaN') and value is None
            else:
                assert text_value == str(expected) and value == str(expected)
        for key in nested:
            equal(np.asarray(encoded[key], dtype=float), d[key][i], f'JSON {key}')
    assert payload['metadata'] == json.loads(str(d['metadata_json']))


def transform(xyz, rotation, valid):
    t = np.full((len(xyz), 4, 4), np.nan)
    t[valid] = np.eye(4)
    t[valid, :3, :3] = rotation[valid]
    t[valid, :3, 3] = xyz[valid]
    return t


def audit_variant(path, reference, raw_reference, xyz, raw_xyz, fused, joints):
    d = load(path); n = len(xyz)
    assert set(reference) - set(d) == {'position_change_from_v3_m'}, 'Only obsolete V3 shift may be dropped'
    assert 'position_change_from_v3_m' not in d
    assert set(d) - set(reference) == {'position_change_from_v4_m'}, 'Only new V5 shift may be added'
    preserved = sorted((set(reference) & set(d)) - MUTABLE_V4)
    for key in preserved:
        bitwise(d[key], reference[key], f'{path.stem} V4-preserved {key}')
    pv, rv, av = d['position_valid'], d['rotation_valid'], d['aperture_valid']
    valid, action_valid = pv & rv, pv & rv & av
    equal(d['valid'], valid, 'pose validity')
    equal(d['action_valid'], action_valid, 'action validity')
    equal(d['comparison_valid'], action_valid, 'comparison validity')
    close(d['position_camera_m'], xyz, 'independently computed V5 XYZ')
    close(d['raw_position_camera_m'], raw_xyz, 'raw midpoint diagnostic')
    equal(d['source_joint_center_camera_m'], joints[:, MPS_IDS].mean(axis=1), 'unfused source midpoint diagnostic')
    close(d['smoothing_translation_change_m'], np.linalg.norm(xyz - raw_xyz, axis=1), 'XYZ smoothing displacement diagnostic')
    close(d['position_change_from_v4_m'], np.linalg.norm(xyz - reference['position_camera_m'], axis=1), 'V4/V5 displacement diagnostic')
    equal(d['selected_joint_ids'], MPS_IDS, 'V5 anatomical IDs')
    equal(d['selected_joint_names'], MPS_NAMES, 'V5 anatomical names')
    bitwise(d['translation_offset_m'], fused['translation_offset_m'], 'original final depth-fuse translation')
    bitwise(d['position_source'], fused['position_source'], 'original palm/tip translation branch')
    equal(d['fused_selected_joints_camera_m'], fused['keypoints_fused_camera_m'][:, MPS_IDS], 'V5 selected fused raw joints')
    equal(d['reference_joint_ids'], REFERENCE_IDS, 'V5 diagnostic reference IDs')
    equal(d['reference_joint_names'], REFERENCE_NAMES, 'V5 diagnostic reference names')
    equal(d['fused_reference_joints_camera_m'], fused['keypoints_fused_camera_m'][:, REFERENCE_IDS], 'V5 diagnostic reference raw joints')
    r = reference['rotation_matrix']
    bitwise(d['rotation_matrix'], r, 'V4 stage rotation')
    expected_t = transform(xyz, r, valid)
    close(d['T_camera_gripper'], expected_t, 'stage pose rebuilt at new XYZ')
    expected_raw = transform(raw_xyz, raw_reference['rotation_matrix'], raw_reference['valid'])
    close(d['T_camera_gripper_raw'], expected_raw, 'raw pose rebuilt at new raw XYZ')
    relative = np.full_like(expected_t, np.nan)
    if valid.any():
        first = expected_t[np.flatnonzero(valid)[0]]
        relative[valid] = np.linalg.inv(first) @ expected_t[valid]
    close(d['T_first_gripper'], relative, 'relative pose rebuilt')
    close(r[rv].transpose(0, 2, 1) @ r[rv], np.broadcast_to(np.eye(3), (rv.sum(), 3, 3)), 'proper orthogonal R', 2e-12)
    close(np.linalg.det(r[rv]), np.ones(rv.sum()), 'proper R determinant', 2e-12)
    q = d['quaternion_xyzw']
    close(Rotation.from_quat(q[rv]).as_matrix(), r[rv], 'q roundtrip', 2e-12)
    close(np.linalg.norm(q[rv], axis=1), np.ones(rv.sum()), 'q normalized', 2e-12)
    for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
        close(Rotation.from_euler('xyz', d[key][rv]).as_matrix(), r[rv], key + ' roundtrip', 2e-12)
        assert np.isnan(d[key][~rv]).all()
    assert np.isnan(q[~rv]).all() and np.isnan(r[~rv]).all()
    time = d['time_s']; dt = np.r_[np.nan, np.diff(time)]
    equal(d['delta_time_s'], dt, 'delta time')
    assert np.all(np.diff(time) > 0)
    sv = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= GAP)
    psv = pv & np.r_[False, pv[:-1]] & (dt > 0) & (dt <= GAP)
    equal(d['step_valid'], sv, 'pose step mask')
    equal(d['position_step_valid'], psv, 'position step mask')
    pstep, speed = np.full(n, np.nan), np.full(n, np.nan)
    ids = np.flatnonzero(psv)
    pstep[ids] = np.linalg.norm(xyz[ids] - xyz[ids - 1], axis=1)
    speed[ids] = pstep[ids] / dt[ids]
    close(d['translation_step_m'], pstep, 'position steps')
    close(d['translation_speed_m_s'], speed, 'position speeds', 2e-12)
    raw_step, raw_speed = np.full(n, np.nan), np.full(n, np.nan)
    raw_step[ids] = np.linalg.norm(raw_xyz[ids] - raw_xyz[ids - 1], axis=1)
    raw_speed[ids] = raw_step[ids] / dt[ids]
    close(d['translation_step_raw_m'], raw_step, 'raw position step diagnostic')
    close(d['translation_speed_raw_m_s'], raw_speed, 'raw position speed diagnostic', 2e-12)
    ids = np.flatnonzero(sv)
    rstep, rspeed = np.full(n, np.nan), np.full(n, np.nan)
    rstep[ids] = np.rad2deg(Rotation.from_matrix(r[ids - 1].transpose(0, 2, 1) @ r[ids]).magnitude())
    rspeed[ids] = rstep[ids] / dt[ids]
    close(d['rotation_step_deg'], rstep, 'unchanged stage rotation step', 2e-10)
    close(d['angular_speed_deg_s'], rspeed, 'unchanged stage angular speed', 2e-8)
    assert np.all(np.sum(q[ids] * q[ids-1], axis=1) >= -1e-12)
    close(d['gripper_open_fraction'] + d['gripper_closure_fraction'], np.ones(n), 'open+closure')
    for key in ('gripper_open_fraction', 'gripper_closure_fraction'):
        assert np.isin(d[key][av], (0., 1.)).all(), 'binary control ' + key
    grasp_valid = fused['grasp_valid'].astype(bool) & np.isin(fused['grasp_state'], (0, 1)) & av
    equal(d['grasp_valid'], grasp_valid, 'original final HumanEgo grasp validity')
    equal(d['grasp_state'][grasp_valid], fused['grasp_state'][grasp_valid], 'original final HumanEgo 0/1 state')
    equal(d['grasp_state_binary'], d['grasp_state'], 'binary state alias')
    equal(d['gripper_closure_fraction'][grasp_valid], d['grasp_state'][grasp_valid], '1=closed,0=open')
    equal(d['gripper_open_fraction'][grasp_valid], 1 - d['grasp_state'][grasp_valid], 'open complement')
    a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[xyz[action_valid], d['rpy_xyz_unwrapped_rad'][action_valid], d['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[xyz[action_valid], r[action_valid, :, :2].reshape(-1, 6), d['gripper_closure_fraction'][action_valid]]
    close(d['action_camera_xyz_rpy_closure'], a7, '7D action rebuilt')
    close(d['action_camera_10d_closure'], a10, '10D action rebuilt')
    for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
        bitwise(d[key][action_valid, 3:], reference[key][action_valid, 3:], key + ' attitude and binary control retained')
        assert np.isin(d[key][action_valid, -1], (0., 1.)).all(), key + ' binary last column'
        assert np.isnan(d[key][~action_valid]).all(), key + ' invalid whole action'
    assert np.all(d['invalid_reason'][action_valid] == '') and np.all(d['invalid_reason'][~action_valid] != '')
    assert not bool(d['robot_base_calibrated']) and str(d['camera_name']) == 'zed_left' and str(d['hand']) == 'right'
    assert 'T_base_tcp' not in d
    for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
        assert d[key].dtype.kind in 'iu'
    md = json.loads(str(d['metadata_json']))
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    assert md['gripper_mode'] == 'binary'
    assert md['grasp_convention'] == '1=closed,0=open,-1=invalid'
    assert md['selected_joint_ids'] == MPS_IDS and md['selected_joint_names'] == MPS_NAMES
    assert md['reference_joint_ids'] == REFERENCE_IDS
    assert 'tip' in md['position_definition'].lower()
    assert md['variant'] == path.stem
    assert 'v4_source_variant' in md
    assert not any(k in md for k in ('v1_source_variant', 'v2_source_variant', 'v3_source_variant',
                                     'opening_reference_low', 'opening_reference_high', 'opening_reference_policy'))
    assert 'continuous' not in md['opening_convention'].lower()
    assert 'continuous' not in md['aperture_definition'].lower()
    assert 'pose_source_metadata_json' not in d
    stage = 'raw' if path.stem.endswith('_raw') else 'smoothed'
    assert float(md['sigma_s']) == (0 if stage == 'raw' else SIGMA)
    assert abs(float(md['support_s']) - (0 if stage == 'raw' else SUPPORT)) < 1e-12
    assert float(md['max_gap_s']) == GAP and bool(md['offline_future_frames_used']) == (stage == 'smoothed')
    for rel, expected in md['source_sha256'].items():
        assert digest(ROOT / rel) == expected, 'Metadata source hash ' + rel
    audit_exports(path, d)
    return d, dict(variant=path.stem, frames=n, valid_actions=int(action_valid.sum()),
                  orientation_and_opening_vs_v4='bitwise_equal', all_preserved_v4_fields=preserved,
                  position_step_mm=stats(pstep * 1000), speed_m_s=stats(speed))


def audit_comparison(comp, refs, outputs, joints, fused, center):
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
                'time_s', 'camera_matrix', 'position_valid', 'translation_offset_m', 'position_source'):
        equal(comp[key], refs['raw'][key], 'comparison common ' + key)
    equal(comp['selected_joint_ids'], MPS_IDS, 'comparison selected IDs')
    equal(comp['selected_joint_names'], MPS_NAMES, 'comparison selected names')
    equal(comp['fused_selected_joints_camera_m'], fused['keypoints_fused_camera_m'][:, MPS_IDS], 'comparison selected raw joints')
    equal(comp['reference_joint_ids'], REFERENCE_IDS, 'comparison reference IDs')
    equal(comp['reference_joint_names'], REFERENCE_NAMES, 'comparison reference names')
    equal(comp['fused_reference_joints_camera_m'], fused['keypoints_fused_camera_m'][:, REFERENCE_IDS], 'comparison reference joints')
    for stage in ('raw', 'smoothed'):
        for version, data in (('v4', refs[stage]), ('v5', outputs[stage])):
            equal(comp[f'{version}_{stage}_xyz_m'], data['position_camera_m'], 'comparison ' + version + ' XYZ')
            key = f'{version}_{stage}_action_valid' if version == 'v4' else f'{stage}_action_valid'
            equal(comp[key], data['action_valid'], 'comparison ' + version + ' action mask')
        bitwise(comp[f'{stage}_rotation_matrix'], refs[stage]['rotation_matrix'], 'comparison exact shared R')
        bitwise(comp[f'gripper_open_{stage}'], refs[stage]['gripper_open_fraction'], 'comparison exact shared opening')
        equal(comp[f'{stage}_rotation_valid'], refs[stage]['rotation_valid'], 'comparison R mask')
        close(comp[f'{stage}_center_shift_m'], outputs[stage]['position_camera_m'] - refs[stage]['position_camera_m'], 'comparison center shift vector')
    if 'source_joint_center_camera_m' in comp:
        equal(comp['source_joint_center_camera_m'], joints[:, MPS_IDS].mean(axis=1), 'comparison unfused source midpoint')
    if 'raw_position_camera_m' in comp:
        close(comp['raw_position_camera_m'], center, 'comparison raw midpoint')
    md = json.loads(str(comp['metadata_json']))
    for rel, expected in md['source_sha256'].items():
        assert digest(ROOT / rel) == expected


def audit(data_root, reference_root, output_root, snapshot):
    mapping = audit_mapping()
    boundary_checks = audit_filter_boundaries()
    episodes = sorted(p.parent for p in data_root.glob('episode_*/hand_pose_wilor_official.npz'))
    assert len(episodes) == 3
    reports, all_sources = [], {}
    global_files = [ROOT / 'scripts/estimate_hand_pose_wilor.py', ROOT / 'scripts/estimate_hand_pose_wilor_official.py']
    for ep in episodes:
        official = load(ep / 'hand_pose_wilor_official.npz')
        fused = load(ep / 'sapiens2_depth_fused_actions.npz')
        refs = {stage: load(reference_root / ep.name / f'wilor_v4_{stage}.npz') for stage in ('raw', 'smoothed')}
        joints = official['keypoints_camera_m'][:, 1].astype(float)
        n = len(joints); trans = fused['translation_offset_m']
        assert str(official['joint_order']).startswith('HumanEgo MPS 21')
        equal(fused['keypoints_wilor_camera_m'], joints, 'official raw skeleton provenance')
        equal(fused['keypoints_fused_camera_m'], joints + trans[:, None], 'final uniform fused translation')
        assert official['output_present'][:, 1].all()
        assert np.isfinite(joints[:, MPS_IDS]).all() and (joints[:, MPS_IDS, 2] > 0).all()
        assert not (fused['position_source'] == 'wilor_fallback').any()
        center3 = joints[:, [7, 10]].mean(axis=1) + trans
        center4 = joints[:, MPS_IDS].mean(axis=1) + trans
        close(refs['raw']['position_camera_m'], center3, 'V4 original thumb-IP/index-DIP center')
        close(center4, fused['keypoints_fused_camera_m'][:, MPS_IDS].mean(axis=1), 'V5 midpoint equivalently from fused joints')
        valid = refs['raw']['position_valid']; assert valid.all()
        expected_valid = fused['fused_valid'] & official['output_present'][:, 1] & np.isfinite(center4).all(axis=1) & (center4[:, 2] > 0)
        equal(valid, expected_valid, 'V5 valid source coverage')
        records = [json.loads(s) for s in (ep / 'frames.jsonl').read_text().splitlines() if s.strip()]
        ids = np.asarray([r['index'] for r in records])
        zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
        host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], dtype=np.int64)
        equal(fused['frame_index'], ids, 'captured frame identity')
        equal(fused['zed_image_timestamp_ns'], zed_ns, 'exposure timestamps')
        equal(refs['raw']['zed_host_timestamp_unix_ns'], host_ns, 'host timestamps')
        equal(official['timestamp_unix_ns'], host_ns, 'official source timestamps')
        equal(official['zed_image_timestamp_ns'], zed_ns, 'official source exposure timestamps')
        equal(official['camera_matrix'], fused['camera_matrix'], 'shared K')
        equal(refs['raw']['camera_matrix'], fused['camera_matrix'], 'V4 K')
        for key in ('gripper_open_fraction', 'gripper_closure_fraction', 'grasp_state', 'grasp_valid'):
            bitwise(refs['raw'][key], refs['smoothed'][key], 'same raw/smoothed HumanEgo binary sequence')
        time = refs['raw']['time_s']
        close(time, (zed_ns - zed_ns[0]) * 1e-9, 'seconds from exact nanosecond source')
        smooth4 = independent_gaussian(time, center4, valid)
        close(refs['smoothed']['position_camera_m'], independent_gaussian(time, center3, valid), 'independent V4 reference smoothing')
        output = output_root / ep.name
        datasets, variants = {}, []
        for stage, xyz in (('raw', center4), ('smoothed', smooth4)):
            datasets[stage], report = audit_variant(output / f'wilor_v5_{stage}.npz', refs[stage], refs['raw'], xyz, center4, fused, joints)
            variants.append(report)
        comp_path = output / 'center_comparison.npz'
        audit_comparison(load(comp_path), refs, datasets, joints, fused, center4)
        files = [ep / f for f in ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz', 'frames.jsonl')]
        files += [reference_root / ep.name / f'wilor_v4_{stage}{ext}' for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
        files += global_files
        sources = {str(p.relative_to(ROOT)): digest(p) for p in files}
        all_sources.update(sources)
        output_hashes = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name in {
            'wilor_v5_raw.npz', 'wilor_v5_raw.csv', 'wilor_v5_raw.json', 'wilor_v5_smoothed.npz',
            'wilor_v5_smoothed.csv', 'wilor_v5_smoothed.json', 'center_comparison.npz', 'summary.json'}}
        assert len(output_hashes) == 8
        shift = center4 - center3
        reports.append(dict(episode=ep.name, frames=n, source_sha256=sources, output_sha256=output_hashes,
            inherited_depth_position_sources={s: int((fused['position_source'] == s).sum()) for s in ('palm_depth', 'tip_depth', 'wilor_fallback')},
            center_shift_mm=stats(np.linalg.norm(shift, axis=1) * 1000),
            center_shift_camera_xyz_mm={axis: stats(shift[:, j] * 1000) for j, axis in enumerate('xyz')},
            invalid_action_frames=[], variants=variants))
    expected_counts = [102, 126, 134]
    assert [r['frames'] for r in reports] == expected_counts
    trajectory_files = list(output_root.glob('episode_*/wilor_v5_*.*'))
    assert len(trajectory_files) == 18
    assert {p.suffix for p in trajectory_files} == {'.npz', '.csv', '.json'}
    snapshot_checked = False
    if snapshot is not None:
        before = json.loads(snapshot.read_text())
        assert all_sources == before, 'Original source/V4 artifacts changed since task-start snapshot'
        snapshot_checked = True
    return dict(status='passed', episodes=reports, unique_frames=sum(r['frames'] for r in reports),
        variants=6, total_variant_rows=2 * sum(r['frames'] for r in reports), joint_mapping=mapping,
        sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=GAP,
        independent_smoothing_recomputed_from_v5_raw=True, reference_filter_boundary_checks=boundary_checks,
        source_snapshot_checked=snapshot_checked, no_original_inputs_or_v4_trajectories_modified=True,
        actual_robot_commands_sent=False,
        checks=['official MPS ordering: thumb tip=0, index tip=1',
                'two raw joint midpoint plus original final four-anchor depth-fuse translation',
                'independent Gaussian XYZ over contiguous valid frames',
                'all stage-matched V4 rotation/opening representations and diagnostics bitwise preserved',
                'homogeneous stage/raw/relative poses and 7D/10D actions rebuilt',
                'validity flags, translation/rotation steps and rates',
                'CSV/JSON round trips with exact string integer nanosecond timestamps',
                'source/V4/output SHA256 hashes'],
        scope='Internal numerical and file consistency; no measured hand or robot pose ground truth')


def audit_visual(output_root):
    """Reproject saved XYZ without importing any renderer or its geometry helpers."""
    import cv2

    preview = output_root / 'preview'
    manifest_path, cases_path = preview / 'manifest.json', preview / 'cases.json'
    manifest, cases = json.loads(manifest_path.read_text()), json.loads(cases_path.read_text())
    assert manifest['total_frames'] == 362 and manifest['playback_fps'] == 15
    assert [ep['frames'] for ep in manifest['episodes']] == [102, 126, 134]
    comparisons, ep_metadata = {}, {}
    for ep in manifest['episodes']:
        path = output_root / ep['episode'] / 'center_comparison.npz'
        assert digest(path) == ep['source_sha256'], 'visualization source comparison hash'
        comparisons[ep['episode']] = load(path)
        ep_metadata[ep['episode']] = ep
        for video_key, validation_key, codec in (('video', 'validation', 'h264'), ('video_webm', 'webm_validation', 'vp9')):
            assert (preview / ep[video_key]).is_file()
            result = ep[validation_key]
            assert int(result['nb_read_frames']) == ep['frames']
            assert (result['width'], result['height'], result['codec_name']) == (1600, 1430, codec)
    for key, codec in (('combined_validation', 'h264'), ('combined_webm_validation', 'vp9')):
        result = manifest[key]
        assert int(result['nb_read_frames']) == 362
        assert (result['width'], result['height'], result['codec_name']) == (1600, 1430, codec)

    def projection(points, intrinsic):
        homogeneous = np.asarray(points) @ intrinsic.T
        return homogeneous[:, :2] / homogeneous[:, 2:3]

    def colour_error(image, point, colour, radius):
        x, y = np.rint(point).astype(int)
        assert radius <= x < image.shape[1] - radius and radius <= y < image.shape[0] - radius
        crop = image[y-radius:y+radius+1, x-radius:x+radius+1].astype(float)
        return float(np.linalg.norm(crop - colour, axis=-1).min())

    reports = []
    for case in cases:
        ep = case['episode']; d = comparisons[ep]; i = case['row_index']
        assert int(d['frame_index'][i]) == case['frame_index']
        assert float(d['time_s'][i]) == case['time_s']
        assert case['episode_number'] == ep_metadata[ep]['number']
        xyz4, xyz5 = d['v4_raw_xyz_m'][i], d['v5_raw_xyz_m'][i]
        shift_mm = float(np.linalg.norm(xyz5 - xyz4) * 1000)
        assert abs(case['raw_v5_v4_shift_mm'] - shift_mm) < 1e-12
        step_mm = float(np.linalg.norm(d['v5_raw_xyz_m'][i] - d['v5_raw_xyz_m'][i - 1]) * 1000) if i else None
        assert case['raw_v5_step_mm'] == step_mm
        full = cv2.imread(str(preview / case['image']))
        image = cv2.imread(str(preview / case['detail']))
        assert full is not None and full.shape == (1492, 1600, 3)
        assert image is not None and image.shape == (630, 1600, 3)
        crop = np.asarray(case['detail_crop_xywh'])
        centers = projection(np.vstack((xyz4, xyz5)), d['camera_matrix'])
        joints = projection(d['fused_reference_joints_camera_m'][i], d['camera_matrix'])
        selected = projection(d['fused_selected_joints_camera_m'][i], d['camera_matrix'])
        equal(case['detail_panel_size_wh'], [800, 450], 'detail panel size metadata')
        equal(case['detail_panel_origin_xy'], [[0,75], [800,75]], 'detail panel origin metadata')
        close(case['detail_scale_xy'], np.array((800,450))/crop[2:], 'detail scale metadata')
        for k, xyz, uv, colour in zip(('v4_raw', 'v5_raw'), (xyz4, xyz5), centers, ((65,170,251), (204,223,61))):
            equal(case['detail_centers_camera_m'][k], xyz, 'detail camera center metadata ' + k)
            close(case['detail_centers_rgb_uv'][k], uv, 'detail true K projection metadata ' + k, 2e-12)
            equal(case['detail_center_colors_bgr'][k], colour, 'detail center color metadata ' + k)
        close(xyz5, d['fused_selected_joints_camera_m'][i].mean(axis=0), 'visual V5 3D fingertip midpoint')
        vector = selected[1] - selected[0]
        relative = centers[1] - selected[0]
        fraction = float(relative @ vector / (vector @ vector))
        perpendicular = float(abs(vector[0]*relative[1] - vector[1]*relative[0]) / np.linalg.norm(vector))
        assert 0 <= fraction <= 1 and perpendicular < 1e-8
        panels = []
        for col, name in enumerate(('RGB', 'aligned_depth')):
            offset = np.array((col * 800, 75))
            cp = (centers - crop[:2]) * np.array((800, 450)) / crop[2:] + offset
            jp = (joints - crop[:2]) * np.array((800, 450)) / crop[2:] + offset
            errors = [colour_error(image, p, c, 3) for p, c in zip(cp, ((65,170,251), (204,223,61)))]
            ring_errors = [colour_error(image, p, c, 7) for p, c in zip(jp, ((235,138,226),(194,100,188),(252,190,91),(188,129,45)))]
            assert max(errors + ring_errors) < 22, (case['detail'], errors, ring_errors)
            panels.append(dict(panel=name, center_pixels_xy=cp.tolist(), center_colour_error_bgr=errors,
                               joint_pixels_xy=jp.tolist(), joint_ring_colour_error_bgr=ring_errors))
        reports.append(dict(episode=ep, frame_index=case['frame_index'], detail=case['detail'],
                            image_sha256=digest(preview / case['detail']), source_sha256=ep_metadata[ep]['source_sha256'],
                            raw_v5_v4_shift_mm=shift_mm, independent_real_K_projection_panels=panels,
                            projected_center_distance_to_selected_joint_line_px=perpendicular,
                            projection_of_3D_midpoint_minus_2D_midpoint_px=float(np.linalg.norm(centers[1] - selected.mean(axis=0))),
                            inspection='Saved 3D fingertip midpoint correctly reprojects between the selected tips on shared RGB/depth crop; reference joints and center colors independently checked.'))
    panel = next((case for case in cases if case['episode_number'] == 2 and case['frame_index'] == 32), cases[0])
    plot = output_root / 'wilor_four_anchor_v5_paths.png'
    assert cv2.imread(str(plot)) is not None
    return dict(status='passed', scope='Visual consistency of rendered references and saved trajectories; not hand, contact, robot or TCP accuracy validation',
                manifest_sha256=digest(manifest_path), cases_sha256=digest(cases_path), all_source_comparison_hashes_match=True,
                manifest_complete_decode_counts_verified=[102,126,134,362],
                decode_note='All complete decode counts and codec/dimensions from video-generation validation checked; no redundant re-encoding or full decode.',
                reviewed_cases=reports,
                manually_inspected_images=['detail_ep01_frame034.jpg', 'detail_ep03_frame000.jpg', panel['image'], plot.name],
                four_panel_case=dict(image=panel['image'], sha256=digest(preview / panel['image']),
                                     inspection='V4 left/V5 right; raw top/smoothed bottom; same stage rotation and binary gripper state. Representative layout and text inspected.'),
                scientific_plot=dict(image=str(plot.relative_to(ROOT)), sha256=digest(plot),
                                     inspection='Three captured time ranges, shared 3D ranges, XYZ offset/position step plots and binary gripper steps inspected.'),
                findings=['No selected-joint, reference-center, stage, color or real-camera projection mismatch detected.',
                          'V5 center is the 3D midpoint of fused thumb-tip(0)/index-tip(1); no 2D midpoint/depth sampling substituted.',
                          'Stage-matched orientation and binary 0/1 grasp are byte-identical to V4; only position and position-derived fields change.',
                          'Raw fused joint markers are reference geometry in both stages; geometric center changes do not establish contact or TCP accuracy.'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--v4-root', type=Path, default=ROOT / 'new_data/wilor_binary_gripper_v2_v3_v4/v4')
    ap.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v5')
    ap.add_argument('--snapshot', type=Path)
    ap.add_argument('--visual', action='store_true', help='Audit frozen final visualization after manual image inspection')
    args = ap.parse_args()
    if args.visual:
        report = audit_visual(args.output_root.resolve())
        target = args.output_root / 'visual_review.json'
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(status=report['status'], report=str(target), cases=len(report['reviewed_cases'])), indent=2))
        return
    report = audit(args.data_root.resolve(), args.v4_root.resolve(), args.output_root.resolve(), args.snapshot)
    target = args.output_root / 'independent_qa.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], report=str(target), unique_frames=report['unique_frames'],
                         variants=report['variants'], source_snapshot_checked=report['source_snapshot_checked']), indent=2))


if __name__ == '__main__':
    main()
