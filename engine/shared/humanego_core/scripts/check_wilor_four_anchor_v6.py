#!/usr/bin/env python3
"""Independent audit of V6 single-frame binary-gripper pose hold.

The extractor is never imported.  Expected poses are indexed directly from the
saved corresponding-stage V5 data; transforms, actions and diagnostics are
calculated independently.  Numerical consistency is not robot calibration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
GAP = .2
POSE_FIELDS = (
    'position_camera_m', 'rotation_matrix', 'quaternion_xyzw',
    'rpy_xyz_rad', 'rpy_xyz_unwrapped_rad',
)
MUTABLE = set(POSE_FIELDS) | {
    'T_camera_gripper', 'T_camera_gripper_raw', 'T_first_gripper',
    'action_camera_xyz_rpy_closure', 'action_camera_10d_closure',
    'raw_position_camera_m', 'quaternion_raw_xyzw', 'rpy_raw_xyz_rad',
    'rpy_raw_xyz_unwrapped_rad', 'translation_step_m', 'translation_speed_m_s',
    'rotation_step_deg', 'angular_speed_deg_s', 'translation_step_raw_m',
    'translation_speed_raw_m_s', 'rotation_step_raw_deg', 'angular_speed_raw_deg_s',
    'smoothing_translation_change_m', 'smoothing_rotation_change_deg',
    'metadata_json', 'position_change_from_v4_m', 'orientation_change_from_v2_deg',
}
ADDED = {
    'gripper_switch', 'pose_held_for_gripper_switch', 'pose_hold_source_index',
    'position_change_from_v5_m', 'orientation_change_from_v5_deg',
    'source_v5_position_change_from_v4_m', 'source_v5_orientation_change_from_v2_deg',
}
REMOVED = {'position_change_from_v4_m', 'orientation_change_from_v2_deg'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def equal(a, b, note):
    np.testing.assert_array_equal(a, b, err_msg=note)


def bitwise(a, b, note):
    equal(a, b, note)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), note + ' bytes'


def close(a, b, note, atol=2e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=note)


def statistics(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'count': 0}
    return dict(count=int(len(a)), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max()))


def independent_hold(reference):
    """Find adjacent valid binary changes and independently select pose rows."""
    n = len(reference['time_s'])
    switch = np.zeros(n, bool)
    hold = np.zeros(n, bool)
    source = np.arange(n, dtype=np.int32)
    for i in range(1, n):
        states_valid = bool(reference['grasp_valid'][i] and reference['grasp_valid'][i-1]
                            and reference['aperture_valid'][i] and reference['aperture_valid'][i-1])
        switch[i] = states_valid and reference['grasp_state'][i] != reference['grasp_state'][i-1]
        dt = reference['time_s'][i] - reference['time_s'][i-1]
        hold[i] = bool(switch[i] and reference['valid'][i] and reference['valid'][i-1]
                       and 0 < dt <= GAP)
        if hold[i]:
            source[i] = source[i-1]
    return switch, hold, source


def audit_hold_boundaries():
    """Check semantics at first frame, invalid labels/pose and a long gap."""
    r = dict(time_s=np.array([0., .05, .10, .15, .50, .55, .60, .65]),
             grasp_state=np.array([0, 1, 0, 1, 0, 1, -1, 0], np.int8),
             grasp_valid=np.array([1, 1, 1, 1, 1, 1, 0, 1], bool),
             aperture_valid=np.ones(8, bool),
             valid=np.array([1, 1, 1, 0, 1, 1, 1, 1], bool))
    switch, hold, source = independent_hold(r)
    equal(switch, np.array([0, 1, 1, 1, 1, 1, 0, 0], bool), 'valid adjacent binary changes')
    equal(hold, np.array([0, 1, 1, 0, 0, 1, 0, 0], bool), 'pose/gap boundaries')
    equal(source, np.array([0, 0, 0, 3, 4, 4, 6, 7], np.int32), 'previous output pose for consecutive switches')
    return dict(first_frame='passed', valid_label_boundary='passed',
                invalid_pose_boundary='passed', long_gap_boundary='passed',
                consecutive_switches_previous_output='passed')


def transform(xyz, rotation, valid):
    t = np.full((len(xyz), 4, 4), np.nan)
    for i in np.flatnonzero(valid):
        t[i] = np.eye(4)
        t[i, :3, :3], t[i, :3, 3] = rotation[i], xyz[i]
    return t


def angle(a, b, valid):
    out = np.full(len(a), np.nan)
    ids = np.flatnonzero(valid)
    if len(ids):
        out[ids] = np.degrees(Rotation.from_matrix(a[ids].transpose(0, 2, 1) @ b[ids]).magnitude())
    return out


def independently_recomputed_steps(time, xyz, rotation, pv, valid):
    n = len(time)
    dt = np.r_[np.nan, np.diff(time)]
    pvalid = np.zeros(n, bool)
    rvalid = np.zeros(n, bool)
    pstep, rstep = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(1, n):
        allowed = 0 < dt[i] <= GAP
        pvalid[i] = bool(pv[i] and pv[i-1] and allowed)
        rvalid[i] = bool(valid[i] and valid[i-1] and allowed)
        if pvalid[i]:
            pstep[i] = np.linalg.norm(xyz[i] - xyz[i-1])
        if rvalid[i]:
            rstep[i] = float(np.degrees(Rotation.from_matrix(rotation[i-1].T @ rotation[i]).magnitude()))
    return dict(delta_time_s=dt, position_step_valid=pvalid, step_valid=rvalid,
                translation_step_m=pstep, translation_speed_m_s=pstep / dt,
                rotation_step_deg=rstep, angular_speed_deg_s=rstep / dt)


def columns(d):
    alias = {**{f'{axis}_m': d['position_camera_m'][:, j] for j, axis in enumerate('xyz')},
             **{axis: d['quaternion_xyzw'][:, j] for j, axis in enumerate(('qx', 'qy', 'qz', 'qw'))},
             **{f'{axis}_rad': d['rpy_xyz_rad'][:, j] for j, axis in enumerate(('roll', 'pitch', 'yaw'))},
             **{f'{axis}_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, j] for j, axis in enumerate(('roll', 'pitch', 'yaw'))}}
    return {**{k: a for k, a in d.items() if np.asarray(a).ndim == 1}, **alias}


def audit_exports(path, d):
    with path.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    def reject_constant(value):
        raise AssertionError('Nonstandard JSON constant ' + value)
    payload = json.loads(path.with_suffix('.json').read_text(), parse_constant=reject_constant)
    assert len(rows) == len(payload['frames']) == len(d['frame_index'])
    lookup = columns(d)
    nested = {'T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'}
    for i, (row, encoded) in enumerate(zip(rows, payload['frames'])):
        assert set(encoded) == set(row) | nested
        for key, text in row.items():
            assert key in lookup, 'Unverified export field ' + key
            expect = lookup[key][i]
            kind, actual = np.asarray(expect).dtype.kind, encoded[key]
            if kind in 'iu':
                assert int(text) == int(expect)
                if key.endswith('_ns'):
                    assert isinstance(actual, str) and int(actual) == int(expect)
                else:
                    assert isinstance(actual, int) and actual == int(expect)
            elif kind == 'b':
                assert text == str(bool(expect)) and isinstance(actual, bool) and actual == bool(expect)
            elif kind == 'f':
                if np.isfinite(expect):
                    assert float(text) == float(expect) and actual == float(expect)
                else:
                    assert text in ('', 'nan', 'NaN') and actual is None
            else:
                assert text == str(expect) and actual == str(expect)
        for key in nested:
            equal(np.asarray(encoded[key], float), d[key][i], 'JSON nested ' + key)
    assert payload['metadata'] == json.loads(str(d['metadata_json']))


def audit_variant(path, reference, raw_reference):
    d = load(path)
    n = len(reference['time_s'])
    assert set(reference) - set(d) == REMOVED
    assert set(d) - set(reference) == ADDED
    preserved = sorted(set(reference) - MUTABLE)
    for key in preserved:
        bitwise(d[key], reference[key], 'V5 preserved ' + key)
    for old in REMOVED:
        bitwise(d['source_v5_' + old], reference[old], 'renamed source V5 diagnostic ' + old)
    switch, hold, source = independent_hold(reference)
    raw_switch, raw_hold, raw_source = independent_hold(raw_reference)
    equal(switch, raw_switch, 'stage switch equality')
    equal(hold, raw_hold, 'stage hold equality')
    equal(source, raw_source, 'stage source-index equality')
    equal(d['gripper_switch'], switch, 'independent switch mask')
    equal(d['pose_held_for_gripper_switch'], hold, 'independent hold mask')
    bitwise(d['pose_hold_source_index'], source, 'independent source indices')
    expected = {key: reference[key][source] for key in POSE_FIELDS}
    expected_raw = {key: raw_reference[key][raw_source] for key in POSE_FIELDS}
    for key in POSE_FIELDS:
        bitwise(d[key], expected[key], 'exact corresponding-stage indexed pose ' + key)
        bitwise(d[key][~hold], reference[key][~hold], 'all other rows unchanged ' + key)
        ids = np.flatnonzero(hold)
        bitwise(d[key][ids], d[key][ids-1], 'held pose equals previous output ' + key)
    for target, field in (('raw_position_camera_m', 'position_camera_m'),
                           ('quaternion_raw_xyzw', 'quaternion_xyzw'),
                           ('rpy_raw_xyz_rad', 'rpy_xyz_rad'),
                           ('rpy_raw_xyz_unwrapped_rad', 'rpy_xyz_unwrapped_rad')):
        bitwise(d[target], expected_raw[field], 'current V6 raw diagnostic ' + target)
    pv, rv, av = d['position_valid'], d['rotation_valid'], d['aperture_valid']
    valid, action_valid = pv & rv, pv & rv & av
    equal(d['valid'], valid, 'pose mask')
    equal(d['action_valid'], action_valid, 'action mask')
    equal(d['comparison_valid'], action_valid, 'comparison mask')
    xyz, r, q = d['position_camera_m'], d['rotation_matrix'], d['quaternion_xyzw']
    t = transform(xyz, r, valid)
    bitwise(d['T_camera_gripper'], reference['T_camera_gripper'][source], 'exact indexed full pose')
    raw_t = transform(expected_raw['position_camera_m'], expected_raw['rotation_matrix'], raw_reference['valid'])
    close(d['T_camera_gripper'], t, 'homogeneous pose')
    close(d['T_camera_gripper_raw'], raw_t, 'current raw homogeneous pose')
    relative = np.full_like(t, np.nan)
    if valid.any():
        inverse = np.linalg.inv(t[np.flatnonzero(valid)[0]])
        for i in np.flatnonzero(valid):
            relative[i] = inverse @ t[i]
    close(d['T_first_gripper'], relative, 'relative pose')
    close(r[rv].transpose(0, 2, 1) @ r[rv], np.broadcast_to(np.eye(3), (rv.sum(), 3, 3)), 'R orthogonality')
    close(np.linalg.det(r[rv]), np.ones(rv.sum()), 'R determinant')
    close(Rotation.from_quat(q[rv]).as_matrix(), r[rv], 'q roundtrip')
    close(np.linalg.norm(q[rv], axis=1), np.ones(rv.sum()), 'q unit norm')
    for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
        close(Rotation.from_euler('xyz', d[key][rv]).as_matrix(), r[rv], key + ' roundtrip')
    assert np.isnan(r[~rv]).all() and np.isnan(q[~rv]).all()
    step = independently_recomputed_steps(d['time_s'], xyz, r, pv, valid)
    raw_steps = independently_recomputed_steps(d['time_s'], expected_raw['position_camera_m'],
                                             expected_raw['rotation_matrix'], raw_reference['position_valid'], raw_reference['valid'])
    for key, values in step.items():
        close(d[key], values, 'independent ' + key, 2e-8 if 'speed_deg' in key else 2e-10)
    consecutive = np.flatnonzero(step['step_valid'])
    quaternion_dots = np.sum(q[consecutive] * q[consecutive-1], axis=1)
    assert np.all(quaternion_dots >= -1e-12), 'No quaternion sign flip after hold/resume'
    unwrapped_steps = np.abs(d['rpy_xyz_unwrapped_rad'][consecutive] - d['rpy_xyz_unwrapped_rad'][consecutive-1])
    assert np.all(unwrapped_steps < np.pi), 'No artificial 2pi Euler jump after hold/resume'
    rpy_wrap_difference = (d['rpy_xyz_unwrapped_rad'][rv] - d['rpy_xyz_rad'][rv] + np.pi) % (2*np.pi) - np.pi
    close(rpy_wrap_difference, np.zeros_like(rpy_wrap_difference), 'unwrapped is same Euler rotation modulo 2pi')
    for key in ('translation_step_m', 'translation_speed_m_s', 'rotation_step_deg', 'angular_speed_deg_s'):
        target = key.replace('_m', '_raw_m', 1) if key.startswith('translation') else key.replace('_deg', '_raw_deg', 1)
        close(d[target], raw_steps[key], 'current raw ' + target, 2e-8 if 'speed_deg' in key else 2e-10)
    close(d['smoothing_translation_change_m'], np.linalg.norm(xyz - expected_raw['position_camera_m'], axis=1), 'current raw/stage translation difference')
    close(d['smoothing_rotation_change_deg'], angle(expected_raw['rotation_matrix'], r, rv & raw_reference['rotation_valid']), 'current raw/stage rotation difference', 2e-10)
    close(d['position_change_from_v5_m'], np.linalg.norm(xyz - reference['position_camera_m'], axis=1), 'V5 center shift diagnostic')
    close(d['orientation_change_from_v5_deg'], angle(reference['rotation_matrix'], r, rv & reference['rotation_valid']), 'V5 orientation shift diagnostic', 2e-10)
    a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[xyz[action_valid], d['rpy_xyz_unwrapped_rad'][action_valid], d['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[xyz[action_valid], r[action_valid, :, :2].reshape(-1, 6), d['gripper_closure_fraction'][action_valid]]
    close(d['action_camera_xyz_rpy_closure'], a7, '7D action')
    close(d['action_camera_10d_closure'], a10, '10D action')
    for key in ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure'):
        bitwise(d[key][:, -1], reference[key][:, -1], 'binary action column unchanged ' + key)
        bitwise(d[key][~hold], reference[key][~hold], 'all nonheld action rows unchanged ' + key)
        assert np.isin(d[key][action_valid, -1], (0., 1.)).all()
        assert np.isnan(d[key][~action_valid]).all()
    equal(d['gripper_closure_fraction'][av], d['grasp_state'][av], '1=closed,0=open')
    equal(d['gripper_open_fraction'][av], 1 - d['grasp_state'][av], 'opening complement')
    assert np.all(np.diff(d['time_s']) > 0)
    assert not bool(d['robot_base_calibrated']) and str(d['camera_name']) == 'zed_left' and str(d['hand']) == str(reference['hand']) and str(d['hand']) in ('left', 'right')
    assert 'T_base_tcp' not in d
    md = json.loads(str(d['metadata_json']))
    assert md['variant'] == path.stem and md['gripper_mode'] == 'binary'
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    assert md['grasp_convention'] == '1=closed,0=open,-1=invalid'
    assert md['source_v5_metadata'] == json.loads(str(reference['metadata_json']))
    assert md['v5_source_variant'] == 'wilor_v5_' + ('raw' if path.stem.endswith('_raw') else 'smoothed')
    assert md['hold_duration_frames'] == 1 and 'No new V6 filter' in md['position_smoothing']
    for rel, hash_value in md['source_sha256'].items():
        assert digest(ROOT / rel) == hash_value, 'metadata source digest ' + rel
    audit_exports(path, d)
    events = []
    for i in np.flatnonzero(hold):
        assert d['translation_step_m'][i] == 0.
        close(d['rotation_step_deg'][i], 0., 'held rotation step', 2e-12)
        if i+1 < n and not hold[i+1]:
            for key in POSE_FIELDS:
                bitwise(d[key][i+1], reference[key][i+1], 'next frame recovers V5 ' + key)
        events.append(dict(row_index=int(i), frame_index=int(d['frame_index'][i]), time_s=float(d['time_s'][i]),
                           previous_grasp=int(d['grasp_state'][i-1]), current_grasp=int(d['grasp_state'][i]),
                           source_row_index=int(source[i]), switch_translation_step_mm=float(d['translation_step_m'][i]*1000),
                           switch_rotation_step_deg=float(d['rotation_step_deg'][i]),
                           next_row_index=int(i+1) if i+1<n else None,
                           recovery_translation_step_mm=float(d['translation_step_m'][i+1]*1000) if i+1<n else None,
                           recovery_rotation_step_deg=float(d['rotation_step_deg'][i+1]) if i+1<n else None,
                           original_v5_recovery_translation_step_mm=float(reference['translation_step_m'][i+1]*1000) if i+1<n else None,
                           original_v5_recovery_rotation_step_deg=float(reference['rotation_step_deg'][i+1]) if i+1<n else None))
    return d, dict(variant=path.stem, frames=n, valid_actions=int(action_valid.sum()),
                   held_frames=int(hold.sum()), all_other_pose_rows='bitwise_equal_to_corresponding_v5',
                   all_preserved_v5_fields=preserved, events=events,
                   minimum_consecutive_quaternion_dot=float(quaternion_dots.min()) if len(quaternion_dots) else None,
                   maximum_unwrapped_euler_step_rad=float(unwrapped_steps.max()) if len(unwrapped_steps) else None,
                   position_step_mm=statistics(d['translation_step_m']*1000),
                   rotation_step_deg=statistics(d['rotation_step_deg']))


def audit_comparison(path, source_comparison_path, reference, output):
    d = load(path)
    source_comp = load(source_comparison_path)
    geometry_keys = ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
                     'time_s', 'camera_matrix', 'position_valid', 'selected_joint_ids', 'selected_joint_names',
                     'fused_selected_joints_camera_m', 'reference_joint_ids', 'reference_joint_names',
                     'fused_reference_joints_camera_m', 'thumb_tip_camera_m', 'thumb_ip_camera_m',
                     'index_tip_camera_m', 'index_dip_camera_m', 'source_joint_center_camera_m',
                     'translation_offset_m', 'position_source', 'grasp_valid')
    for key in geometry_keys:
        bitwise(d[key], source_comp[key], 'comparison source geometry ' + key)
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns',
                'time_s', 'camera_matrix', 'grasp_state', 'gripper_switch', 'pose_held_for_gripper_switch', 'pose_hold_source_index'):
        bitwise(d[key], output['raw'][key], 'comparison common ' + key)
    for stage in ('raw', 'smoothed'):
        bitwise(d[f'gripper_open_{stage}'], reference[stage]['gripper_open_fraction'], 'comparison binary opening ' + stage)
        bitwise(d[f'grasp_state_{stage}'], reference[stage]['grasp_state'], 'comparison binary grasp ' + stage)
        for version, arrays in (('v5', reference[stage]), ('v6', output[stage])):
            for suffix, field in (('xyz_m', 'position_camera_m'), ('rotation_matrix', 'rotation_matrix'), ('action_valid', 'action_valid')):
                bitwise(d[f'{version}_{stage}_{suffix}'], arrays[field], 'comparison ' + version + '/' + stage + '/' + field)
    if 'metadata_json' in d:
        for rel, h in json.loads(str(d['metadata_json']))['source_sha256'].items():
            assert digest(ROOT / rel) == h


def audit(reference_root, output_root, snapshot):
    boundary = audit_hold_boundaries()
    episodes = sorted(p for p in reference_root.glob('episode_*') if p.is_dir())
    assert len(episodes) == 3
    reports, sources = [], {}
    for ep in episodes:
        files = [ep / f'wilor_v5_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
        files += [ep / 'center_comparison.npz', ROOT / 'new_data' / ep.name / 'frames.jsonl']
        hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
        sources.update(hashes)
        refs = {stage: load(ep / f'wilor_v5_{stage}.npz') for stage in ('raw', 'smoothed')}
        n = len(refs['raw']['frame_index'])
        records = [json.loads(line) for line in files[-1].read_text().splitlines() if line.strip()]
        equal(refs['raw']['frame_index'], [record['index'] for record in records], 'capture frame identities')
        zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
        host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
        for arrays in refs.values():
            equal(arrays['zed_image_timestamp_ns'], zed_ns, 'captured exact exposure timestamps')
            equal(arrays['zed_host_timestamp_unix_ns'], host_ns, 'captured exact host timestamps')
            close(arrays['time_s'], (zed_ns-zed_ns[0])*1e-9, 'captured time seconds', 1e-14)
        dest = output_root / ep.name
        outputs, variants = {}, []
        for stage in ('raw', 'smoothed'):
            outputs[stage], report = audit_variant(dest / f'wilor_v6_{stage}.npz', refs[stage], refs['raw'])
            variants.append(report)
        audit_comparison(dest / 'comparison.npz', ep / 'center_comparison.npz', refs, outputs)
        out_paths = [dest / f'wilor_v6_{s}{ext}' for s in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
        out_paths += [dest / 'comparison.npz', dest / 'summary.json']
        reports.append(dict(episode=ep.name, frames=n, source_sha256=hashes,
                            output_sha256={p.name: digest(p) for p in out_paths}, variants=variants))
    assert [r['frames'] for r in reports] == [102,126,134]
    assert len(list(output_root.glob('episode_*/wilor_v6_*.*'))) == 18
    if snapshot is not None:
        before = json.loads(snapshot.read_text())
        assert sources == before['source_sha256'], 'V5/source files changed since task-start snapshot'
        assert len(sources) == before['file_count'] == 24
    return dict(status='passed', episodes=reports, unique_frames=sum(r['frames'] for r in reports),
                variants=6, total_variant_rows=sum(r['frames'] for r in reports)*2,
                source_snapshot_checked=snapshot is not None, source_file_count=len(sources),
                no_original_inputs_or_v5_trajectories_modified=True, actual_robot_commands_sent=False,
                hold_policy='Only each binary 0/1 switching frame copies the previous output pose; next non-switch frame immediately returns to its stage-matched V5 pose.',
                independently_indexed_corresponding_v5_stage=True, additional_temporal_filter=False,
                hold_boundary_checks=boundary,
                checks=['All 362 captured frames and exact nanosecond timestamps retained',
                        'Independent binary switch and safe adjacent-pose hold/source-index masks',
                        'XYZ/R/quaternion/RPY exact indexed copies, other rows byte-identical to V5',
                        'Source MANO/FK/joints/fusion/binary labels retained byte-for-byte',
                        'Stage/raw/relative transforms, 7D/10D actions and current raw diagnostics consistent',
                        'Position/rotation changes, steps and speeds independently recomputed',
                        'Each switch step is zero and each recovery pose returns exactly to V5',
                        'CSV/JSON round trips and source/output SHA256 digests'],
                limitation='Single-frame hold can increase the following recovery step; it does not remove the full physical closing/opening transition or establish calibrated TCP/robot pose accuracy.')


def audit_visual(output_root):
    """Independently project each method's actual center/rotation and wireframe."""
    import cv2
    import yaml

    preview = output_root / 'preview'
    manifest_path, cases_path = preview / 'manifest.json', preview / 'cases.json'
    manifest, cases = json.loads(manifest_path.read_text()), json.loads(cases_path.read_text())
    assert manifest['total_frames'] == 362 and manifest['playback_fps'] == 15
    assert [ep['frames'] for ep in manifest['episodes']] == [102,126,134]
    assert len(cases) == 18
    methods = ('v5_raw', 'v6_raw', 'v5_smoothed', 'v6_smoothed')
    method_colors = ((65,170,251), (204,223,61), (65,170,251), (204,223,61))
    axis_colors = ((80,80,245), (105,235,105), (245,155,75))
    joint_colors = ((235,138,226),(194,100,188),(252,190,91),(188,129,45))
    white = (243,244,242)
    cfg = yaml.safe_load((ROOT / 'cfg/preprocess/base/VisualKpts.yaml').read_text())
    comparisons, summaries = {}, {}
    for ep in manifest['episodes']:
        source = output_root / ep['episode'] / 'comparison.npz'
        assert digest(source) == ep['source_sha256']
        comparisons[ep['episode']], summaries[ep['episode']] = load(source), ep
        assert ep['switch_count'] == 2
        for video_key, report_key, codec in (('video','validation','h264'),('video_webm','webm_validation','vp9')):
            assert (preview / ep[video_key]).is_file()
            report = ep[report_key]
            assert int(report['nb_read_frames']) == ep['frames']
            assert (report['width'],report['height'],report['codec_name']) == (1600,1430,codec)
    for key, codec in (('combined_validation','h264'),('combined_webm_validation','vp9')):
        report = manifest[key]
        assert int(report['nb_read_frames']) == 362
        assert (report['width'],report['height'],report['codec_name']) == (1600,1430,codec)
    for name in ('wilor_four_anchor_v6_all.mp4','wilor_four_anchor_v6_all.webm'):
        assert (preview / name).is_file()
    videos = [preview / ep[key] for ep in manifest['episodes'] for key in ('video','video_webm')]
    videos += [preview / 'wilor_four_anchor_v6_all.mp4',preview / 'wilor_four_anchor_v6_all.webm']
    video_hashes = {p.name:digest(p) for p in videos}
    metrics_path = output_root / 'switch_rejoin_metrics.json'
    assert digest(metrics_path) == digest(preview / metrics_path.name), 'Preview metrics identical to top-level report'
    event_report = json.loads(metrics_path.read_text())
    assert len(event_report['episodes']) == 3
    for ep in event_report['episodes']:
        d = comparisons[ep['episode']]
        assert ep['source_sha256'] == summaries[ep['episode']]['source_sha256']
        assert [event['row_index'] for event in ep['events']] == np.flatnonzero(d['gripper_switch']).tolist()
        assert ep['events'] == summaries[ep['episode']]['events'], 'Manifest and scientific plot events identical'
        for event in ep['events']:
            i = event['row_index']
            assert event['frame_index'] == int(d['frame_index'][i]) and event['time_s'] == float(d['time_s'][i])
            assert event['change'] == f"{int(d['grasp_state'][i-1])}->{int(d['grasp_state'][i])}"
            for stage in ('raw','smoothed'):
                for version in ('v5','v6'):
                    method = version+'_'+stage
                    xyz, r = d[method+'_xyz_m'],d[method+'_rotation_matrix']
                    values = event['stages'][stage][version]
                    for name, row in (('switch',i),('rejoin',i+1)):
                        expect_t = float(np.linalg.norm(xyz[row]-xyz[row-1])*1000)
                        expect_r = float(np.degrees(Rotation.from_matrix(r[row-1].T@r[row]).magnitude()))
                        close(values[name+'_translation_mm'],expect_t,'scientific event translation step')
                        close(values[name+'_rotation_deg'],expect_r,'scientific event rotation step',2e-10)

    def project(points, intrinsic):
        points = np.asarray(points)
        assert np.isfinite(points).all() and (points[...,2] > 0).all()
        p = points @ intrinsic.T
        return p[..., :2] / p[..., 2:3]

    def colour_error(image, point, colour, radius=3):
        x, y = np.rint(point).astype(int)
        assert radius <= x < image.shape[1]-radius and radius <= y < image.shape[0]-radius
        crop = image[y-radius:y+radius+1,x-radius:x+radius+1].astype(float)
        return float(np.linalg.norm(crop-np.asarray(colour),axis=-1).min())

    reports, seen = [], set()
    for case in cases:
        ep, i = case['episode'], case['row_index']
        d = comparisons[ep]
        assert (ep,i) not in seen
        seen.add((ep,i))
        assert case['frame_index'] == int(d['frame_index'][i])
        assert case['time_s'] == float(d['time_s'][i])
        assert case['episode_number'] == summaries[ep]['number']
        assert case['pose_held'] == bool(d['pose_held_for_gripper_switch'][i])
        assert case['pose_source_row_index'] == int(d['pose_hold_source_index'][i])
        image = cv2.imread(str(preview / case['detail']))
        full = cv2.imread(str(preview / case['image']))
        assert image is not None and image.shape == (1130,1600,3)
        assert full is not None and full.shape == (1492,1600,3)
        assert digest(preview / case['image']) == case['image_sha256']
        assert digest(preview / case['detail']) == case['detail_sha256']
        crop = np.asarray(case['detail_crop_xywh'])
        assert crop.shape == (4,) and (crop[2:] > 0).all()
        equal(case['detail_panel_size_wh'], [800,450], 'detail panel size')
        origins = np.asarray([[0,62],[800,62],[0,622],[800,622]])
        equal(case['detail_panel_origin_xy'], origins, 'detail panel origins')
        scale = np.asarray([800,450]) / crop[2:]
        if 'detail_scale_xy' in case:
            close(case['detail_scale_xy'], scale, 'detail scale')
        joint_uv = project(d['fused_reference_joints_camera_m'][i],d['camera_matrix'])
        panels = []
        for method, color, origin in zip(methods,method_colors,origins):
            xyz, r = d[method+'_xyz_m'][i], d[method+'_rotation_matrix'][i]
            equal(case['detail_centers_camera_m'][method],xyz,'detail saved center '+method)
            equal(case['detail_rotations_camera'][method],r,'detail saved rotation '+method)
            uv = project(xyz[None],d['camera_matrix'])[0]
            if 'detail_centers_rgb_uv' in case:
                close(case['detail_centers_rgb_uv'][method],uv,'detail true K center projection '+method)
            if 'detail_center_colors_bgr' in case:
                equal(case['detail_center_colors_bgr'][method],white,'detail true center color '+method)
            if 'detail_gripper_colors_bgr' in case:
                equal(case['detail_gripper_colors_bgr'][method],color,'detail true gripper color '+method)
            cp = (uv-crop[:2])*scale+origin
            center_error = colour_error(image,cp,white)
            assert center_error < 25, (case['detail'],method,'center',center_error)
            # Independently assemble axis endpoints from rotation COLUMNS,
            # then check line colors at several interior fractions.
            axes = np.vstack((xyz, xyz[None] + .045*r.T))
            axes_uv = (project(axes,d['camera_matrix'])-crop[:2])*scale+origin
            axis_errors, lengths = [], []
            for endpoint, axis_color in zip(axes_uv[1:],axis_colors):
                length = float(np.linalg.norm(endpoint-axes_uv[0]))
                lengths.append(length)
                if length < 14:
                    axis_errors.append(None)
                    continue
                points = [axes_uv[0]+fraction*(endpoint-axes_uv[0]) for fraction in (.35,.50,.65,.80)]
                err = min(colour_error(image,point,axis_color,3) for point in points)
                assert err < 45, (case['detail'],method,'axis',axis_color,err)
                axis_errors.append(err)
            # Binary opening is current-frame command even while pose is held.
            stage = 'raw' if method.endswith('_raw') else 'smoothed'
            opening = float(d['gripper_open_'+stage][i])
            assert opening in (0.,1.)
            width = cfg['visualkpts_gripper_width_min'] + opening*(cfg['visualkpts_gripper_width_max']-cfg['visualkpts_gripper_width_min'])
            finger, root = cfg['visualkpts_gripper_finger_len'],cfg['visualkpts_gripper_root_depth']
            local = np.array([[-width/2,0,0],[width/2,0,0],[-width/2,-finger,0],
                              [width/2,-finger,0],[0,-finger-root,0]])
            wireframe = local @ r.T + xyz
            wire_uv = (project(wireframe,d['camera_matrix'])-crop[:2])*scale+origin
            wire_errors = []
            for a,b in ((4,2),(4,3),(2,0),(3,1)):
                points = [wire_uv[a]+f*(wire_uv[b]-wire_uv[a]) for f in (.25,.5,.75)]
                error = min(colour_error(image,p,color,3) for p in points)
                assert error < 40, (case['detail'],method,'wire',a,b,error)
                wire_errors.append(error)
            jpoints = (joint_uv-crop[:2])*scale+origin
            ring_errors = [colour_error(image,p,c,7) for p,c in zip(jpoints,joint_colors)]
            # Reference rings can be occluded by the output pose overlay;
            # their exact independently projected locations remain recorded.
            position_step = float(np.linalg.norm(d[method+'_xyz_m'][i]-d[method+'_xyz_m'][i-1])*1000) if i else None
            rotation_step = float(np.degrees(Rotation.from_matrix(d[method+'_rotation_matrix'][i-1].T @ r).magnitude())) if i else None
            close(case['step_metrics'][method]['translation_step_mm'],position_step,'case translation step '+method)
            close(case['step_metrics'][method]['rotation_step_deg'],rotation_step,'case rotation step '+method,2e-10)
            panels.append(dict(method=method,center_pixel_xy=cp.tolist(),center_color_error_bgr=center_error,
                               axis_visible_lengths_px=lengths,axis_color_errors_bgr=axis_errors,
                               gripper_width_m=float(width),wireframe_color_errors_bgr=wire_errors,
                               current_source_joint_pixels_xy=jpoints.tolist(),source_joint_ring_color_errors_bgr=ring_errors))
        reports.append(dict(episode=ep,frame_index=case['frame_index'],detail=case['detail'],
                            image_sha256=digest(preview/case['detail']),source_sha256=summaries[ep]['source_sha256'],
                            pose_held=case['pose_held'],pose_source_row_index=case['pose_source_row_index'],
                            independent_real_K_projection_panels=panels,
                            inspection='All four centers, method-specific attitude axes, binary-width gripper wireframes and per-case step values independently checked.'))
    expected = {(ep,i+shift) for ep,d in comparisons.items() for i in np.flatnonzero(d['gripper_switch']) for shift in (-1,0,1)}
    assert seen == expected, 'Every before/switch/rejoin event frame rendered exactly once'
    panel = next(c for c in cases if c['episode_number']==1 and c['frame_index']==15)
    plot = output_root/'wilor_four_anchor_v6_paths.png'
    switch_plot = output_root/'wilor_four_anchor_v6_switch_rejoin.png'
    assert cv2.imread(str(plot)) is not None and cv2.imread(str(switch_plot)) is not None
    return dict(status='passed',scope='Visual and numerical rendering consistency; not calibrated TCP or robot pose accuracy',
                manifest_sha256=digest(manifest_path),cases_sha256=digest(cases_path),
                video_sha256=video_hashes,switch_rejoin_metrics_sha256=digest(metrics_path),
                all_source_comparison_hashes_match=True,manifest_complete_decode_counts_verified=[102,126,134,362],
                decode_note='Verified renderer complete decode counts, codecs and dimensions; no redundant re-encoding or full video decode.',
                reviewed_cases=reports,
                manually_inspected_images=['detail_ep01_frame015.jpg','detail_ep01_frame016.jpg','detail_ep02_frame072.jpg',panel['image'],plot.name,switch_plot.name],
                four_panel_case=dict(image=panel['image'],sha256=digest(preview/panel['image']),
                                     inspection='V5 left/V6 right; raw top/smoothed bottom; switch holds full saved pose while current binary gripper command changes.'),
                scientific_plot=dict(image=str(plot.relative_to(ROOT)),sha256=digest(plot),
                                     inspection='Three trajectory ranges, V5/V6 differences, position and rotation steps inspected.'),
                switch_rejoin_plot=dict(image=str(switch_plot.relative_to(ROOT)),sha256=digest(switch_plot),
                                        inspection='Zero switch-frame steps and larger following rejoin steps shown with unchanged binary state.'),
                findings=['Every one of six transitions includes before/held/rejoin frames.',
                          'Each method uses its own saved XYZ and rotation; V6 axes and center are held only on switch frames.',
                          'Gripper display width uses current binary command while source bone references remain at current frame.',
                          'Next frame returns exactly to V5 and can have a larger step; hold does not remove the entire transition.'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v5-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v5')
    ap.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v6')
    ap.add_argument('--snapshot', type=Path)
    ap.add_argument('--visual', action='store_true', help='Audit final frozen preview after manual inspection')
    args = ap.parse_args()
    if args.visual:
        report = audit_visual(args.output_root.resolve())
        target = args.output_root / 'visual_review.json'
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status=report['status'],report=str(target),cases=len(report['reviewed_cases'])),indent=2))
        return
    report = audit(args.v5_root.resolve(), args.output_root.resolve(), args.snapshot)
    target = args.output_root / 'independent_qa.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'], report=str(target), unique_frames=report['unique_frames'],
                         variants=report['variants'], source_snapshot_checked=report['source_snapshot_checked']), indent=2))


if __name__ == '__main__':
    main()
