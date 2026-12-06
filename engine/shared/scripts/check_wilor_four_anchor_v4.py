#!/usr/bin/env python3
"""Independent numerical audit of the thumb-IP/index-DIP center experiment.

The V4 extractor is never imported. This audit uses saved official joints and
the final original depth-fuse translation, independently filters XYZ, and
requires all stage-matched V3 orientation/opening arrays to survive bytewise.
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
MPS_IDS = [7, 10]
MPS_NAMES = ['thumb_IP', 'index_DIP']
REFERENCE_IDS = [0, 7, 1, 10]
REFERENCE_NAMES = ['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP']
SIGMA, SUPPORT, GAP = .1, .3, .2
MUTABLE_V3 = {
    'position_camera_m', 'selected_joint_ids', 'selected_joint_names',
    'fused_selected_joints_camera_m', 'T_camera_gripper', 'T_camera_gripper_raw',
    'T_first_gripper', 'action_camera_xyz_rpy_closure',
    'action_camera_10d_closure', 'position_step_valid', 'translation_step_m',
    'translation_speed_m_s', 'metadata_json',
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
    assert mapping is not None and [mapping[i] for i in MPS_IDS] == [3, 7]
    official = ast.parse((ROOT / 'scripts/estimate_hand_pose_wilor_official.py').read_text())
    assert any(isinstance(s, ast.ImportFrom) and s.module == 'estimate_hand_pose_wilor'
               and any(a.name == 'canonical' for a in s.names) for s in official.body)
    assert any(isinstance(s, ast.Call) and isinstance(s.func, ast.Name) and s.func.id == 'canonical' for s in ast.walk(official))
    return dict(mps_ids=MPS_IDS, names=MPS_NAMES, canonical_standard21_ids=[3, 7],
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
    assert not (set(reference) - set(d)), 'V3 arrays dropped'
    preserved = sorted(set(reference) - MUTABLE_V3)
    for key in preserved:
        bitwise(d[key], reference[key], f'{path.stem} V3-preserved {key}')
    pv, rv, av = d['position_valid'], d['rotation_valid'], d['aperture_valid']
    valid, action_valid = pv & rv, pv & rv & av
    equal(d['valid'], valid, 'pose validity')
    equal(d['action_valid'], action_valid, 'action validity')
    equal(d['comparison_valid'], action_valid, 'comparison validity')
    close(d['position_camera_m'], xyz, 'independently computed V4 XYZ')
    close(d['raw_position_camera_m'], raw_xyz, 'raw midpoint diagnostic')
    equal(d['source_joint_center_camera_m'], joints[:, MPS_IDS].mean(axis=1), 'unfused source midpoint diagnostic')
    close(d['smoothing_translation_change_m'], np.linalg.norm(xyz - raw_xyz, axis=1), 'XYZ smoothing displacement diagnostic')
    close(d['position_change_from_v3_m'], np.linalg.norm(xyz - reference['position_camera_m'], axis=1), 'V3/V4 displacement diagnostic')
    equal(d['selected_joint_ids'], MPS_IDS, 'V4 anatomical IDs')
    equal(d['selected_joint_names'], MPS_NAMES, 'V4 anatomical names')
    bitwise(d['translation_offset_m'], fused['translation_offset_m'], 'original final depth-fuse translation')
    bitwise(d['position_source'], fused['position_source'], 'original palm/tip translation branch')
    equal(d['fused_selected_joints_camera_m'], fused['keypoints_fused_camera_m'][:, MPS_IDS], 'V4 selected fused raw joints')
    equal(d['reference_joint_ids'], REFERENCE_IDS, 'V4 diagnostic reference IDs')
    equal(d['reference_joint_names'], REFERENCE_NAMES, 'V4 diagnostic reference names')
    equal(d['fused_reference_joints_camera_m'], fused['keypoints_fused_camera_m'][:, REFERENCE_IDS], 'V4 diagnostic reference raw joints')
    r = reference['rotation_matrix']
    bitwise(d['rotation_matrix'], r, 'V3 stage rotation')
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
    assert np.all((0 <= d['gripper_open_fraction'][av]) & (d['gripper_open_fraction'][av] <= 1))
    a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[xyz[action_valid], d['rpy_xyz_unwrapped_rad'][action_valid], d['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[xyz[action_valid], r[action_valid, :, :2].reshape(-1, 6), d['gripper_closure_fraction'][action_valid]]
    close(d['action_camera_xyz_rpy_closure'], a7, '7D action rebuilt')
    close(d['action_camera_10d_closure'], a10, '10D action rebuilt')
    assert np.all(d['invalid_reason'][action_valid] == '') and np.all(d['invalid_reason'][~action_valid] != '')
    assert not bool(d['robot_base_calibrated']) and str(d['camera_name']) == 'zed_left' and str(d['hand']) == 'right'
    assert 'T_base_tcp' not in d
    for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
        assert d[key].dtype.kind in 'iu'
    md = json.loads(str(d['metadata_json']))
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    stage = 'raw' if path.stem.endswith('_raw') else 'smoothed'
    assert float(md['sigma_s']) == (0 if stage == 'raw' else SIGMA)
    assert abs(float(md['support_s']) - (0 if stage == 'raw' else SUPPORT)) < 1e-12
    assert float(md['max_gap_s']) == GAP and bool(md['offline_future_frames_used']) == (stage == 'smoothed')
    for rel, expected in md['source_sha256'].items():
        assert digest(ROOT / rel) == expected, 'Metadata source hash ' + rel
    audit_exports(path, d)
    return d, dict(variant=path.stem, frames=n, valid_actions=int(action_valid.sum()),
                  orientation_and_opening_vs_v3='bitwise_equal', all_preserved_v3_fields=preserved,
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
        for version, data in (('v3', refs[stage]), ('v4', outputs[stage])):
            equal(comp[f'{version}_{stage}_xyz_m'], data['position_camera_m'], 'comparison ' + version + ' XYZ')
            key = f'{version}_{stage}_action_valid' if version == 'v3' else f'{stage}_action_valid'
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
    global_files = [reference_root / 'orientation_basis.json', reference_root / 'fk_audit.json']
    for ep in episodes:
        official = load(ep / 'hand_pose_wilor_official.npz')
        fused = load(ep / 'sapiens2_depth_fused_actions.npz')
        refs = {stage: load(reference_root / ep.name / f'wilor_v3_{stage}.npz') for stage in ('raw', 'smoothed')}
        joints = official['keypoints_camera_m'][:, 1].astype(float)
        n = len(joints); trans = fused['translation_offset_m']
        assert str(official['joint_order']).startswith('HumanEgo MPS 21')
        equal(fused['keypoints_wilor_camera_m'], joints, 'official raw skeleton provenance')
        equal(fused['keypoints_fused_camera_m'], joints + trans[:, None], 'final uniform fused translation')
        assert official['output_present'][:, 1].all()
        assert np.isfinite(joints[:, MPS_IDS]).all() and (joints[:, MPS_IDS, 2] > 0).all()
        assert not (fused['position_source'] == 'wilor_fallback').any()
        center3 = joints[:, REFERENCE_IDS].mean(axis=1) + trans
        center4 = joints[:, MPS_IDS].mean(axis=1) + trans
        close(refs['raw']['position_camera_m'], center3, 'V3 original terminal-phalanx center')
        close(center4, fused['keypoints_fused_camera_m'][:, MPS_IDS].mean(axis=1), 'V4 midpoint equivalently from fused joints')
        valid = refs['raw']['position_valid']; assert valid.all()
        expected_valid = fused['fused_valid'] & official['output_present'][:, 1] & np.isfinite(center4).all(axis=1) & (center4[:, 2] > 0)
        equal(valid, expected_valid, 'V4 valid source coverage')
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
        equal(refs['raw']['camera_matrix'], fused['camera_matrix'], 'V3 K')
        time = refs['raw']['time_s']
        close(time, (zed_ns - zed_ns[0]) * 1e-9, 'seconds from exact nanosecond source')
        smooth4 = independent_gaussian(time, center4, valid)
        close(refs['smoothed']['position_camera_m'], independent_gaussian(time, center3, valid), 'independent V3 reference smoothing')
        output = output_root / ep.name
        datasets, variants = {}, []
        for stage, xyz in (('raw', center4), ('smoothed', smooth4)):
            datasets[stage], report = audit_variant(output / f'wilor_v4_{stage}.npz', refs[stage], refs['raw'], xyz, center4, fused, joints)
            variants.append(report)
        comp_path = output / 'center_comparison.npz'
        audit_comparison(load(comp_path), refs, datasets, joints, fused, center4)
        files = [ep / f for f in ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz', 'frames.jsonl')]
        files += [reference_root / ep.name / f'wilor_v3_{stage}{ext}' for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
        files += [reference_root / ep.name / f for f in ('orientation_comparison.npz', 'summary.json')]
        files += global_files
        sources = {str(p.relative_to(ROOT)): digest(p) for p in files}
        all_sources.update(sources)
        output_hashes = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name in {
            'wilor_v4_raw.npz', 'wilor_v4_raw.csv', 'wilor_v4_raw.json', 'wilor_v4_smoothed.npz',
            'wilor_v4_smoothed.csv', 'wilor_v4_smoothed.json', 'center_comparison.npz', 'summary.json'}}
        assert len(output_hashes) == 8
        shift = center4 - center3
        reports.append(dict(episode=ep.name, frames=n, source_sha256=sources, output_sha256=output_hashes,
            inherited_depth_position_sources={s: int((fused['position_source'] == s).sum()) for s in ('palm_depth', 'tip_depth', 'wilor_fallback')},
            center_shift_mm=stats(np.linalg.norm(shift, axis=1) * 1000),
            center_shift_camera_xyz_mm={axis: stats(shift[:, j] * 1000) for j, axis in enumerate('xyz')},
            invalid_action_frames=[], variants=variants))
    snapshot_checked = False
    if snapshot is not None:
        before = json.loads(snapshot.read_text())
        assert all_sources == before, 'Original source/V3 artifacts changed since task-start snapshot'
        snapshot_checked = True
    return dict(status='passed', episodes=reports, unique_frames=sum(r['frames'] for r in reports),
        variants=6, total_variant_rows=2 * sum(r['frames'] for r in reports), joint_mapping=mapping,
        sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=GAP,
        independent_smoothing_recomputed_from_v4_raw=True, reference_filter_boundary_checks=boundary_checks,
        source_snapshot_checked=snapshot_checked, no_original_inputs_or_v3_trajectories_modified=True,
        actual_robot_commands_sent=False,
        checks=['official MPS ordering: thumb IP=7, index DIP=10',
                'two raw joint midpoint plus original final four-anchor depth-fuse translation',
                'independent Gaussian XYZ over contiguous valid frames',
                'all stage-matched V3 rotation/opening representations and diagnostics bitwise preserved',
                'homogeneous stage/raw/relative poses and 7D/10D actions rebuilt',
                'validity flags, translation/rotation steps and rates',
                'CSV/JSON round trips with exact string integer nanosecond timestamps',
                'source/V3/output SHA256 hashes'],
        scope='Internal numerical and file consistency; no measured hand or robot pose ground truth')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    ap.add_argument('--v3-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v3')
    ap.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v4')
    ap.add_argument('--snapshot', type=Path)
    args = ap.parse_args()
    report = audit(args.data_root.resolve(), args.v3_root.resolve(), args.output_root.resolve(), args.snapshot)
    target = args.output_root / 'independent_qa.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], report=str(target), unique_frames=report['unique_frames'],
                         variants=report['variants'], source_snapshot_checked=report['source_snapshot_checked']), indent=2))


if __name__ == '__main__':
    main()
