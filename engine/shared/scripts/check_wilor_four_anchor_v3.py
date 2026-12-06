#!/usr/bin/env python3
"""Independent numerical audit of the WiLoR distal-joint orientation experiment.

Recomputes FK, the neutral reference frame, quaternion midpoint and Gaussian
Markley smoothing without importing the extraction implementation. Passing
means internal consistency, not measured hand/robot pose accuracy.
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
SIGMA, SUPPORT, GAP = .1, .3, .2
PARENTS = np.asarray([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14])
PRESERVED = (
    'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns',
    'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix', 'position_camera_m',
    'position_valid', 'aperture_valid', 'gripper_open_fraction',
    'gripper_closure_fraction', 'position_source', 'translation_offset_m',
    'selected_joint_ids', 'selected_joint_names', 'fused_selected_joints_camera_m',
    'hand_pinch_ratio', 'hand_pinch_distance_m', 'hand_palm_length_m',
    'source_keypoints_camera_m', 'camera_name', 'hand', 'robot_base_calibrated',
    'translation_step_m', 'translation_speed_m_s', 'position_step_valid',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def equal(a, b, note):
    np.testing.assert_array_equal(a, b, err_msg=note)


def close(a, b, note, atol=2e-12):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=note)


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


def proper_projection(matrices):
    """Independent SVD nearest proper rotation, including det correction."""
    u, _, vt = np.linalg.svd(matrices)
    correction = np.tile(np.eye(3), (len(matrices), 1, 1))
    correction[:, 2, 2] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def global_fk(rotations):
    out = rotations.copy()
    for j in range(1, 16):
        out[:, j] = out[:, PARENTS[j]] @ rotations[:, j]
    return out


def neutral_basis(rest):
    x = rest[1] - rest[14]; x /= np.linalg.norm(x)
    y = (rest[1] + rest[14]) / 2 - rest[0]
    y -= x * (x @ y); y /= np.linalg.norm(y)
    z = np.cross(x, y); z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def independent_midpoint(a, b):
    """Equal shortest-path quaternion sum, not extractor's matrix log/exp."""
    qa, qb = Rotation.from_matrix(a).as_quat(), Rotation.from_matrix(b).as_quat()
    qb[np.sum(qa * qb, axis=1) < 0] *= -1
    q = qa + qb
    q /= np.linalg.norm(q, axis=1)[:, None]
    return Rotation.from_quat(q).as_matrix()


def independent_smoothing(r, valid, time):
    """Explicit Gaussian window and quaternion outer-product eigensolver."""
    out = np.full_like(r, np.nan)
    for ids in segments(valid, time):
        quats = Rotation.from_matrix(r[ids]).as_quat()
        for i in ids:
            dt = time[ids] - time[i]
            keep = np.abs(dt) <= SUPPORT + 1e-12
            weights = np.exp(-dt[keep] ** 2 / (2 * SIGMA ** 2))
            q = quats[keep]
            _, eigenvectors = np.linalg.eigh(np.einsum('n,ni,nj->ij', weights, q, q))
            out[i] = Rotation.from_quat(eigenvectors[:, -1]).as_matrix()
    return out


def audit_midpoint_properties():
    a = Rotation.from_euler('xyz', [[.3, -.2, 1.], [-1., .6, .5]]).as_matrix()
    b = a @ Rotation.from_rotvec([[.2, .8, -.4], [-.6, -.3, .7]]).as_matrix()
    mid = independent_midpoint(a, b)
    whole = Rotation.from_matrix(a.transpose(0, 2, 1) @ b).magnitude()
    left = Rotation.from_matrix(a.transpose(0, 2, 1) @ mid).magnitude()
    right = Rotation.from_matrix(mid.transpose(0, 2, 1) @ b).magnitude()
    close(left, whole / 2, 'midpoint half angle from thumb')
    close(right, whole / 2, 'midpoint half angle from index')
    close(mid, independent_midpoint(b, a), 'midpoint symmetric')
    g = Rotation.from_euler('xyz', [1., -.4, .2]).as_matrix()
    close(g @ mid, independent_midpoint(g @ a, g @ b), 'global-camera rotation equivariance')
    qa, qb = Rotation.from_matrix(a).as_quat(), Rotation.from_matrix(b).as_quat()
    for sign_a, sign_b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x, y = qa * sign_a, qb * sign_b
        y[np.sum(x * y, axis=1) < 0] *= -1
        q = x + y; q /= np.linalg.norm(q, axis=1)[:, None]
        close(Rotation.from_quat(q).as_matrix(), mid, 'quaternion double-cover sign invariance')
    # Explicit invalid frame and long-gap windows verify the numerical
    # reference itself cannot blend across missing stretches.
    time = np.array([0., .05, .1, .4, .45])
    rr = Rotation.from_euler('z', np.asarray([0., .1, .2, 1., 1.1])[:, None]).as_matrix()
    mask = np.array([True, False, True, True, True])
    filtered = independent_smoothing(rr, mask, time)
    close(filtered[0], rr[0], 'invalid-frame segment boundary')
    close(filtered[2], rr[2], 'long-gap segment boundary')
    assert np.isnan(filtered[1]).all()
    return dict(half_angle_equality='passed', symmetric_midpoint='passed',
                global_rotation_equivariance='passed', quaternion_sign_invariance='passed',
                invalid_frame_and_long_gap_filter_boundaries='passed')


def audit_basis(path):
    basis = json.loads(path.read_text())
    equal(basis['parents'], PARENTS, 'MANO parent topology')
    assert basis['midpoint_joint_ids'] == dict(thumb_IP=15, index_DIP=3)
    assert basis['mano_hand_pose_zero_based_chains'] == dict(thumb_IP=[12, 13, 14], index_DIP=[0, 1, 2])
    rest = np.asarray(basis['rest_joints_mano_m'], dtype=float)
    c = neutral_basis(rest)
    close(c, basis['C_mano_to_gripper'], 'fixed zero-beta basis')
    close(c.T @ c, np.eye(3), 'neutral basis orthogonal')
    close(np.linalg.det(c), 1., 'neutral basis proper')
    # Neutral locals: arbitrary camera/root rotation must agree with a
    # geometric MCP frame. This catches wrong-side offsets and axis flips.
    roots = Rotation.from_euler('xyz', [[0, 0, 0], [.2, -.9, 1.3], [-1.4, .6, -.2]]).as_matrix()
    for root in roots:
        posed = (root @ (rest - rest[0]).T).T + rest[0]
        close(root @ c, neutral_basis(posed), 'neutral geometric frame camera equivariance')
    note = dict(basis_sha256=digest(path), neutral_frame_camera_equivariance='passed',
                zero_beta_rest_reference=True, fixed_basis_determinant=float(np.linalg.det(c)))
    model = ROOT / basis['source_mano_file']
    if model.is_file():
        assert digest(model) == basis['source_mano_sha256']
        import pickle
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with model.open('rb') as stream:
                model_data = pickle.load(stream, encoding='latin1')
        computed_rest = np.asarray(model_data['J_regressor'] @ model_data['v_template'])
        close(computed_rest, rest, 'licensed rest model independent reconstruction')
        note['licensed_model_rest_hash_check'] = 'passed'
    else:
        model_data = None
        note['licensed_model_rest_hash_check'] = 'model absent; exported standalone numeric rest reference checked'
    return basis, c, model_data, note


def expected_columns(d):
    aliases = {**{f'{axis}_m': d['position_camera_m'][:, i] for i, axis in enumerate('xyz')},
        **{axis: d['quaternion_xyzw'][:, i] for i, axis in enumerate(('qx', 'qy', 'qz', 'qw'))},
        **{f'{axis}_rad': d['rpy_xyz_rad'][:, i] for i, axis in enumerate(('roll', 'pitch', 'yaw'))},
        **{f'{axis}_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, i] for i, axis in enumerate(('roll', 'pitch', 'yaw'))}}
    return {**{k: a for k, a in d.items() if np.asarray(a).ndim == 1}, **aliases}


def audit_exports(path, d):
    with path.with_suffix('.csv').open(newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    payload = json.loads(path.with_suffix('.json').read_text(), parse_constant=lambda _: (_ for _ in ()).throw(AssertionError('Nonstandard JSON NaN')))
    assert len(csv_rows) == len(payload['frames']) == len(d['frame_index'])
    columns = expected_columns(d)
    nested = {'T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'}
    for i, (row, encoded) in enumerate(zip(csv_rows, payload['frames'])):
        assert set(encoded) == set(row) | nested
        for key, text_value in row.items():
            assert key in columns, f'Unverified export column {key}'
            expected = columns[key][i]
            kind = np.asarray(expected).dtype.kind
            value = encoded[key]
            if kind in 'iu':
                assert int(text_value) == int(expected)
                if key.endswith('_ns'):
                    assert isinstance(value, str) and int(value) == int(expected)
                else:
                    assert isinstance(value, int) and value == int(expected)
            elif kind == 'b':
                assert text_value == str(bool(expected))
                assert isinstance(value, bool) and value == bool(expected)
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


def audit_variant(path, ref, expected_r, expected_rvalid):
    d = load(path); n = len(d['time_s'])
    for key in PRESERVED:
        equal(d[key], ref[key], f'{path.stem} preserved {key}')
        assert d[key].dtype == ref[key].dtype and d[key].tobytes() == ref[key].tobytes(), f'{key} byte preservation'
    rv = expected_rvalid
    pv, av = ref['position_valid'], ref['aperture_valid']
    valid, action_valid = pv & rv, pv & rv & av
    equal(d['rotation_valid'], rv, 'rotation validity')
    equal(d['valid'], valid, 'pose validity')
    equal(d['action_valid'], action_valid, 'action validity')
    equal(d['comparison_valid'], action_valid, 'comparison validity')
    close(d['rotation_matrix'], expected_r, 'independently recomputed rotation')
    r, q = d['rotation_matrix'], d['quaternion_xyzw']
    close(r[rv].transpose(0, 2, 1) @ r[rv], np.tile(np.eye(3), (rv.sum(), 1, 1)), 'SO3 orthogonality')
    close(np.linalg.det(r[rv]), np.ones(rv.sum()), 'SO3 determinant')
    close(Rotation.from_quat(q[rv]).as_matrix(), r[rv], 'quaternion roundtrip')
    close(np.linalg.norm(q[rv], axis=1), np.ones(rv.sum()), 'quaternion norm')
    for ids in segments(rv, d['time_s']):
        assert np.all(np.sum(q[ids[1:]] * q[ids[:-1]], axis=1) >= -1e-12), 'quaternion sign discontinuity'
        close(d['rpy_xyz_unwrapped_rad'][ids], np.unwrap(d['rpy_xyz_rad'][ids], axis=0), 'segmented Euler unwrap')
    for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
        close(Rotation.from_euler('xyz', d[key][rv]).as_matrix(), r[rv], key + ' roundtrip')
        assert np.isnan(d[key][~rv]).all()
    assert np.isnan(q[~rv]).all() and np.isnan(r[~rv]).all()
    t = np.full((n, 4, 4), np.nan); t[valid] = np.eye(4)
    t[valid, :3, :3] = r[valid]; t[valid, :3, 3] = ref['position_camera_m'][valid]
    close(d['T_camera_gripper'], t, 'homogeneous pose')
    a7, a10 = np.full((n, 7), np.nan), np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[ref['position_camera_m'][action_valid], d['rpy_xyz_unwrapped_rad'][action_valid], ref['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[ref['position_camera_m'][action_valid], r[action_valid, :, :2].reshape(-1, 6), ref['gripper_closure_fraction'][action_valid]]
    close(d['action_camera_xyz_rpy_closure'], a7, '7D action')
    close(d['action_camera_10d_closure'], a10, '10D action')
    time = d['time_s']; delta = np.r_[np.nan, np.diff(time)]
    assert np.all(np.diff(time) > 0)
    equal(d['delta_time_s'], delta, 'time deltas')
    sv = valid & np.r_[False, valid[:-1]] & (delta > 0) & (delta <= GAP)
    equal(d['step_valid'], sv, 'step mask')
    step = np.full(n, np.nan); ids = np.flatnonzero(sv)
    step[ids] = np.rad2deg(Rotation.from_matrix(r[ids - 1].transpose(0, 2, 1) @ r[ids]).magnitude())
    close(d['rotation_step_deg'], step, 'rotation step', 1e-10)
    speed = np.full(n, np.nan); speed[sv] = step[sv] / delta[sv]
    close(d['angular_speed_deg_s'], speed, 'rotation speed', 1e-8)
    assert np.nanmax(step) < 179, 'Observed temporal near-180 flip'
    assert np.all(d['invalid_reason'][action_valid] == '')
    assert np.all(d['invalid_reason'][~action_valid] != '')
    for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
        assert d[key].dtype.kind in 'iu'
    metadata = json.loads(str(d['metadata_json']))
    assert not bool(d['robot_base_calibrated']) and str(d['camera_name']) == 'zed_left' and str(d['hand']) == 'right'
    assert not metadata['actual_robot_commands_sent'] and not metadata['robot_base_calibrated']
    stage = 'raw' if path.stem.endswith('_raw') else 'smoothed'
    assert float(metadata['sigma_s']) == (0 if stage == 'raw' else SIGMA)
    assert abs(float(metadata['support_s']) - (0 if stage == 'raw' else SUPPORT)) < 1e-12
    assert float(metadata['max_gap_s']) == GAP
    assert bool(metadata['offline_future_frames_used']) == (stage == 'smoothed')
    audit_exports(path, d)
    difference = np.rad2deg(Rotation.from_matrix(ref['rotation_matrix'][valid].transpose(0, 2, 1) @ r[valid]).magnitude())
    close(d['orientation_change_from_v2_deg'][valid], difference, 'orientation difference from V2', 1e-10)
    for relative, expected_hash in metadata['source_sha256'].items():
        assert digest(ROOT / relative) == expected_hash, 'Metadata source provenance ' + relative
    return d, dict(variant=path.stem, frames=n, valid_actions=int(action_valid.sum()),
        position_and_opening_vs_v2='bitwise_equal', v2_v3_orientation_difference_deg=stats(difference),
        rotation_step_deg=stats(step), angular_speed_deg_s=stats(speed))


def audit_diagnostics(d, official, raw_fk, thumb, index, c, raw, pair_angle, ambiguity):
    equal(d['mano_global_orient_source'], official['mano_global_orient'][:, 1, 0], 'source MANO root')
    equal(d['mano_hand_pose_source'], official['mano_hand_pose'][:, 1], 'source MANO local joints')
    for key, original in (('mano_global_orient_source', official['mano_global_orient'][:, 1, 0]),
                          ('mano_hand_pose_source', official['mano_hand_pose'][:, 1])):
        assert d[key].dtype == original.dtype and d[key].tobytes() == original.tobytes()
    equal(d['mano_orientation_joint_ids'], [15, 3], 'orientation joint identities')
    equal(d['mano_orientation_joint_names'], ['thumb_IP', 'index_DIP'], 'orientation joint names')
    equal(d['mano_orientation_local_chain_ids'], [[12, 13, 14], [0, 1, 2]], 'orientation chains')
    unprojected = raw_fk[:, [15, 3]]
    projected = np.stack((thumb, index), axis=1)
    close(d['mano_joint_global_rotation_camera_unprojected'], unprojected, 'raw FK diagnostic')
    close(d['mano_joint_global_rotation_camera'], projected, 'projected FK diagnostic')
    close(d['thumb_ip_global_rotation_camera'], thumb, 'thumb raw camera rotation')
    close(d['index_dip_global_rotation_camera'], index, 'index raw camera rotation')
    close(d['thumb_ip_common_gripper_rotation_camera'], thumb @ c, 'thumb common gripper basis')
    close(d['index_dip_common_gripper_rotation_camera'], index @ c, 'index common gripper basis')
    close(d['raw_joint_geodesic_midpoint_rotation_camera'], raw @ c.T, 'midpoint in MANO canonical basis')
    close(d['mano_rest_to_gripper_rotation'], c, 'fixed basis diagnostic')
    ortho = np.max(np.abs(unprojected.transpose(0, 1, 3, 2) @ unprojected - np.eye(3)), axis=(2, 3))
    determinant = np.linalg.det(unprojected)
    close(d['mano_fk_orthogonality_error'], ortho, 'FK roundoff diagnostic')
    close(d['mano_fk_determinant'], determinant, 'FK determinant diagnostic')
    close(d['mano_so3_projection_frobenius_change'], np.linalg.norm(projected - unprojected, axis=(2, 3)), 'projection size diagnostic')
    equal(d['mano_source_rotation_valid'], official['output_present'][:, 1] & (ortho < 1e-4).all(axis=1) & (abs(determinant - 1) < 1e-4).all(axis=1), 'source validity diagnostic')
    close(d['joint_pair_geodesic_angle_deg'], pair_angle, 'joint pair angle', 1e-10)
    equal(d['orientation_midpoint_ambiguous'], ambiguity, 'ambiguity diagnostic')
    assert float(d['orientation_midpoint_ambiguity_threshold_deg']) == 179.
    close(d['source_rotation_unchecked'], raw, 'source midpoint diagnostic')
    # The output must truly bisect the two common-basis joint orientations;
    # no alignment to the old trajectory or physical sign flip is permitted.
    left = np.rad2deg(Rotation.from_matrix((thumb @ c).transpose(0, 2, 1) @ raw).magnitude())
    right = np.rad2deg(Rotation.from_matrix(raw.transpose(0, 2, 1) @ (index @ c)).magnitude())
    close(left, pair_angle / 2, 'actual thumb half angle', 1e-10)
    close(right, pair_angle / 2, 'actual index half angle', 1e-10)


def audit_derived_pose_fields(d, raw, ref_raw, rv):
    time = d['time_s']
    raw_t = np.full((len(time), 4, 4), np.nan)
    valid = ref_raw['position_valid'] & rv
    raw_t[valid] = np.eye(4); raw_t[valid, :3, :3] = raw[valid]
    raw_t[valid, :3, 3] = ref_raw['position_camera_m'][valid]
    close(d['T_camera_gripper_raw'], raw_t, 'source raw pose rebuilt')
    relative = np.full_like(d['T_camera_gripper'], np.nan)
    if d['valid'].any():
        relative[d['valid']] = np.linalg.inv(d['T_camera_gripper'][np.flatnonzero(d['valid'])[0]]) @ d['T_camera_gripper'][d['valid']]
    close(d['T_first_gripper'], relative, 'relative pose rebuilt')
    for key, representation in (('quaternion_raw_xyzw', 'quat'), ('rpy_raw_xyz_rad', 'euler'), ('rpy_raw_xyz_unwrapped_rad', 'euler')):
        transformed = Rotation.from_quat(d[key][rv]).as_matrix() if representation == 'quat' else Rotation.from_euler('xyz', d[key][rv]).as_matrix()
        close(transformed, raw[rv], key + ' raw rotation roundtrip')
    delta = np.r_[np.nan, np.diff(time)]
    sv = valid & np.r_[False, valid[:-1]] & (delta > 0) & (delta <= GAP)
    steps, speeds = np.full(len(time), np.nan), np.full(len(time), np.nan)
    ids = np.flatnonzero(sv)
    steps[ids] = np.rad2deg(Rotation.from_matrix(raw[ids - 1].transpose(0, 2, 1) @ raw[ids]).magnitude())
    speeds[sv] = steps[sv] / delta[sv]
    for key, expected in (('rotation_step_raw_deg', steps), ('source_rotation_step_unchecked_deg', steps), ('angular_speed_raw_deg_s', speeds)):
        close(d[key], expected, key, 1e-8)
    change = np.rad2deg(Rotation.from_matrix(raw[rv].transpose(0, 2, 1) @ d['rotation_matrix'][rv]).magnitude())
    close(d['smoothing_rotation_change_deg'][rv], change, 'smoothing change recomputed', 1e-10)


def audit(data_root, reference_root, output_root, snapshot):
    basis, c, model, basis_report = audit_basis(output_root / 'orientation_basis.json')
    midpoint_properties = audit_midpoint_properties()
    fk_audit_path = output_root / 'fk_audit.json'
    old_fk_audit = json.loads(fk_audit_path.read_text()) if fk_audit_path.is_file() else None
    fk_replay = dict(schema_version=1,
        scope='Derived per-frame rest joint locations for independent FK replay, not a licensed MANO model or mesh',
        source_mano_sha256=basis['source_mano_sha256'],
        source_neutral_basis_sha256=digest(output_root / 'orientation_basis.json'),
        original_template_validation='J_regressor @ (v_template + shapedirs @ saved mano_betas), independently checked against original model hash',
        episodes=[])
    reports = []
    all_sources = {}
    eps = sorted(p.parent for p in data_root.glob('episode_*/hand_pose_wilor_official.npz'))
    assert len(eps) == 3
    for ep in eps:
        official = load(ep / 'hand_pose_wilor_official.npz'); n = len(official['frame_index'])
        output = output_root / ep.name
        refs = {s: load(reference_root / ep.name / f'wilor_v2_{s}.npz') for s in ('raw', 'smoothed')}
        local = np.concatenate((official['mano_global_orient'][:, 1], official['mano_hand_pose'][:, 1]), axis=1).astype(float)
        present = official['output_present'][:, 1]
        finite = present & np.isfinite(local).all(axis=(1, 2, 3))
        assert finite.all(), 'Current dataset must have all saved right-hand MANO parameters'
        local_orth = np.linalg.norm(local.transpose(0, 1, 3, 2) @ local - np.eye(3), axis=(2, 3))
        local_det = np.linalg.det(local)
        assert local_orth.max() < 2e-6 and np.max(abs(local_det - 1)) < 2e-6
        raw_fk = global_fk(local)
        # Joint cumulative transforms are rounded float32 products; project
        # the two accumulated matrices to SO(3) before shortest-path averaging.
        thumb, index = proper_projection(raw_fk[:, 15]), proper_projection(raw_fk[:, 3])
        gap = np.rad2deg(Rotation.from_matrix(thumb.transpose(0, 2, 1) @ index).magnitude())
        ambiguity = gap >= 179.
        rv = finite & ~ambiguity
        raw = independent_midpoint(thumb, index) @ c
        raw[~rv] = np.nan
        smoothed = independent_smoothing(raw, rv, refs['raw']['time_s'])
        variants = []
        datasets = {}
        for stage, expected in (('raw', raw), ('smoothed', smoothed)):
            datasets[stage], report = audit_variant(output / f'wilor_v3_{stage}.npz', refs[stage], expected, rv)
            audit_diagnostics(datasets[stage], official, raw_fk, thumb, index, c, raw, gap, ambiguity)
            audit_derived_pose_fields(datasets[stage], raw, refs['raw'], rv)
            variants.append(report)
        comp = load(output / 'orientation_comparison.npz')
        audit_diagnostics(comp, official, raw_fk, thumb, index, c, raw, gap, ambiguity)
        for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns', 'time_s', 'camera_matrix', 'selected_joint_ids', 'selected_joint_names', 'fused_selected_joints_camera_m', 'translation_offset_m', 'position_source', 'position_valid'):
            equal(comp[key], refs['raw'][key], 'comparison shared ' + key)
        for stage in ('raw', 'smoothed'):
            for version, data in (('v2', refs[stage]), ('v3', datasets[stage])):
                equal(comp[f'{version}_{stage}_xyz_m'], data['position_camera_m'], 'comparison XYZ')
                equal(comp[f'{version}_{stage}_rotation_matrix'], data['rotation_matrix'], 'comparison rotation')
                equal(comp[f'{version}_{stage}_action_valid'], data['action_valid'], 'comparison action mask')
                equal(comp[f'{version}_{stage}_rotation_step_deg'], data['rotation_step_deg'], 'comparison rotation step')
            equal(comp[f'gripper_open_{stage}'], refs[stage]['gripper_open_fraction'], 'comparison opening')
            equal(comp[f'{stage}_rotation_valid'], datasets[stage]['rotation_valid'], 'comparison rotation mask')
            equal(comp[f'{stage}_orientation_change_from_v2_deg'], datasets[stage]['orientation_change_from_v2_deg'], 'comparison orientation delta')
        fk_error = None
        if model is not None:
            beta = official['mano_betas'][:, 1].astype(float)
            vertices = np.asarray(model['v_template'])[None] + np.einsum('vck,nk->nvc', np.asarray(model['shapedirs'])[..., :10], beta)
            js = np.einsum('jv,nvc->njc', model['J_regressor'].toarray(), vertices)
            fk_reference_kind = 'Full licensed template reconstruction plus FK'
            if old_fk_audit is not None:
                old = next(r for r in old_fk_audit['episodes'] if r['episode'] == ep.name)
                equal(old['frame_index'], official['frame_index'], 'rest replay frame identity')
                close(old['shaped_rest_joints_mano_m'], js, 'rest replay numeric artifact vs template')
        else:
            assert old_fk_audit is not None, 'Standalone audit needs exported fk_audit.json'
            assert old_fk_audit['source_mano_sha256'] == basis['source_mano_sha256']
            old = next(r for r in old_fk_audit['episodes'] if r['episode'] == ep.name)
            equal(old['frame_index'], official['frame_index'], 'rest replay frame identity')
            assert old['official_prediction_sha256'] == digest(ep / 'hand_pose_wilor_official.npz')
            js = np.asarray(old['shaped_rest_joints_mano_m'], dtype=float)
            fk_reference_kind = 'Replay from previously template-validated derived rest joints; no template recomputation'
        transforms = np.tile(np.eye(4), (n, 16, 1, 1))
        transforms[:, :, :3, :3] = local; transforms[:, :, :3, 3] = js
        transforms[:, 1:, :3, 3] -= js[:, PARENTS[1:]]
        for j in range(1, 16):
            transforms[:, j] = transforms[:, PARENTS[j]] @ transforms[:, j]
        mapping = {5: 0, 8: 1, 9: 2, 10: 3, 11: 4, 12: 5, 13: 6, 17: 7, 18: 8, 19: 9, 14: 10, 15: 11, 16: 12, 6: 14, 7: 15}
        errors = [np.linalg.norm(transforms[:, mano, :3, 3] + official['pred_cam_t_full'][:, 1] - official['keypoints_camera_m'][:, 1, mps], axis=1) for mps, mano in mapping.items()]
        fk_error = stats(np.concatenate(errors)); assert fk_error['maximum'] < 2e-7
        fk_replay['episodes'].append(dict(episode=ep.name, frames=n,
            frame_index=official['frame_index'].tolist(),
            official_prediction_sha256=digest(ep / 'hand_pose_wilor_official.npz'),
            shaped_rest_joints_mano_m=js.tolist(), original_template_fk_error_m=fk_error))
        inputs = [ep / 'hand_pose_wilor_official.npz', ep / 'sapiens2_depth_fused_actions.npz', ep / 'frames.jsonl']
        inputs += sorted(p for p in (reference_root / ep.name).glob('*') if p.is_file())
        sources = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
        all_sources.update(sources)
        outputs = {p.name: digest(p) for p in sorted(output.glob('*')) if p.is_file()}
        reports.append(dict(episode=ep.name, frames=n, source_sha256=sources, output_sha256=outputs,
            variants=variants, input_rotation_orthogonality_frobenius=stats(local_orth),
            input_rotation_determinant=stats(local_det),
            cumulative_fk_orthogonality_frobenius=stats(np.linalg.norm(raw_fk.transpose(0, 1, 3, 2) @ raw_fk - np.eye(3), axis=(2, 3))),
            accumulated_rotation_projection_frobenius=dict(thumb=stats(np.linalg.norm(thumb - raw_fk[:, 15], axis=(1, 2))), index=stats(np.linalg.norm(index - raw_fk[:, 3], axis=(1, 2)))),
            thumb_index_relative_rotation_deg=stats(gap), near_180_ambiguity_threshold_deg=179.,
            near_180_ambiguity_frames=official['frame_index'][ambiguity].tolist(),
            independent_fk_joint_position_error_m=fk_error, fk_reference_kind=fk_reference_kind))
    if snapshot and snapshot.is_file():
        original = json.loads(snapshot.read_text())
        for relative, old in original.items():
            assert digest(ROOT / relative) == old, f'Input changed during v3 processing: {relative}'
        snapshot_count = len(original)
    else:
        snapshot_count = 0
    if old_fk_audit is None:
        assert model is not None
        fk_audit_path.write_text(json.dumps(fk_replay, indent=2, allow_nan=False) + '\n')
    report = dict(status='passed', scope='Internal geometry, rotation, provenance and serialization consistency; no ground truth accuracy measurement',
        basis=basis_report, orientation_midpoint='Independent shortest-path normalized quaternion sum',
        midpoint_properties=midpoint_properties,
        fk_replay_artifact_sha256=digest(fk_audit_path),
        orientation_smoothing='Independent Gaussian weighted quaternion outer-product principal eigenvector',
        projection_policy='Nearest SO(3) projection of accumulated camera joint rotations, after raw FK',
        compared_input_snapshot_files=snapshot_count, total_frames=sum(r['frames'] for r in reports),
        total_variant_frames=sum(sum(v['frames'] for v in r['variants']) for r in reports),
        total_valid_variant_actions=sum(sum(v['valid_actions'] for v in r['variants']) for r in reports),
        episodes=reports)
    (output_root / 'independent_qa.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--reference-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v2')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v3')
    parser.add_argument('--snapshot', type=Path, default=Path('/tmp/wilor_v3_qa_source_snapshot.json'))
    args = parser.parse_args()
    result = audit(args.data_root, args.reference_root, args.output_root, args.snapshot)
    print(json.dumps({k: result[k] for k in ('status', 'total_frames', 'total_variant_frames', 'total_valid_variant_actions', 'compared_input_snapshot_files')}))


if __name__ == '__main__':
    main()
