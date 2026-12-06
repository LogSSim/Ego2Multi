#!/usr/bin/env python3
"""Independently audit the terminal-phalanx midpoint experiment.

Does not import the V2 extraction code or mutate source/trajectory arrays.
The report is written only after all geometric, export and provenance checks
pass. This is an internal consistency check, not a 3D accuracy evaluation.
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
MPS_IDS = [0, 7, 1, 10]
MPS_NAMES = ['thumb_tip', 'thumb_IP', 'index_tip', 'index_DIP']
SIGMA = .1
SUPPORT = .3
MAX_GAP = .2
PRESERVED = (
    'frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s',
    'camera_matrix', 'zed_host_timestamp_unix_ns', 'rotation_valid',
    'aperture_valid', 'source_hand_front_of_camera', 'source_hand_present',
    'source_rotation_unchecked', 'source_rotation_step_unchecked_deg',
    'frame_sign_corrected', 'frame_geometry_degenerate',
    'source_keypoints_camera_m', 'hand_pinch_ratio', 'hand_pinch_distance_m',
    'hand_palm_length_m', 'gripper_open_fraction', 'gripper_closure_fraction',
    'quaternion_xyzw', 'rpy_xyz_rad', 'rpy_xyz_unwrapped_rad',
    'delta_time_s', 'rotation_step_deg', 'angular_speed_deg_s',
    'camera_name', 'hand', 'robot_base_calibrated',
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def same(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def close(actual, expected, label, atol=1e-14):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, err_msg=label)


def stats(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return dict(count=len(finite), minimum=float(np.min(finite)),
                median=float(np.median(finite)), p95=float(np.percentile(finite, 95)),
                maximum=float(np.max(finite))) if len(finite) else dict(count=0)


def independent_gaussian(time, xyz, valid):
    """Explicit contiguous segments, time-window weights, no source helpers."""
    out = np.full_like(xyz, np.nan, dtype=float)
    segments = []
    chunk = []
    for i in range(len(time)):
        if not valid[i] or (chunk and time[i] - time[chunk[-1]] > MAX_GAP):
            if chunk:
                segments.append(chunk)
            chunk = []
        if valid[i]:
            chunk.append(i)
    if chunk:
        segments.append(chunk)
    for chunk in segments:
        ids = np.asarray(chunk)
        for i in ids:
            delta = time[ids] - time[i]
            keep = np.abs(delta) <= SUPPORT + 1e-12
            weights = np.exp(-(delta[keep] ** 2) / (2 * SIGMA ** 2))
            # np.average intentionally preserves float64 source numerical scale.
            out[i] = np.average(xyz[ids[keep]], axis=0, weights=weights)
    return out


def audit_mapping():
    source = ROOT / 'scripts/estimate_hand_pose_wilor.py'
    tree = ast.parse(source.read_text())
    mapping = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'MP_TO_MPS' for t in stmt.targets):
            mapping = ast.literal_eval(stmt.value)
    assert mapping is not None and [mapping[i] for i in MPS_IDS] == [4, 3, 8, 7]
    official_tree = ast.parse((ROOT / 'scripts/estimate_hand_pose_wilor_official.py').read_text())
    assert any(isinstance(s, ast.ImportFrom) and s.module == 'estimate_hand_pose_wilor'
               and any(a.name == 'canonical' for a in s.names) for s in official_tree.body)
    assert any(isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
               and s.func.id == 'canonical' for s in ast.walk(official_tree))
    return dict(mps_ids=MPS_IDS, names=MPS_NAMES, canonical_standard21_ids=[4, 3, 8, 7],
                official_export_imports_and_calls_canonical=True)


def expected_columns(d):
    """Scalar schema shared by CSV and JSON; actions remain in NPZ."""
    aliases = {
        'x_m': d['position_camera_m'][:, 0], 'y_m': d['position_camera_m'][:, 1],
        'z_m': d['position_camera_m'][:, 2],
        'qx': d['quaternion_xyzw'][:, 0], 'qy': d['quaternion_xyzw'][:, 1],
        'qz': d['quaternion_xyzw'][:, 2], 'qw': d['quaternion_xyzw'][:, 3],
        'roll_rad': d['rpy_xyz_rad'][:, 0],
        'pitch_rad': d['rpy_xyz_rad'][:, 1],
        'yaw_rad': d['rpy_xyz_rad'][:, 2],
        'roll_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, 0],
        'pitch_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, 1],
        'yaw_unwrapped_rad': d['rpy_xyz_unwrapped_rad'][:, 2],
    }
    return {**{k: a for k, a in d.items() if np.asarray(a).ndim == 1}, **aliases}


def audit_serialization(path, data):
    with path.with_suffix('.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    payload = json.loads(path.with_suffix('.json').read_text(),
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             AssertionError(f'Non-standard JSON constant {value}')))
    assert len(rows) == len(payload['frames']) == len(data['frame_index'])
    columns = expected_columns(data)
    for i, (csv_row, json_row) in enumerate(zip(rows, payload['frames'])):
        nested = {'T_camera_gripper', 'action_camera_xyz_rpy_closure', 'action_camera_10d_closure'}
        assert set(json_row) == set(csv_row) | nested
        for name, csv_value in csv_row.items():
            assert name in columns, f'Unverified serialization column {name}'
            expected = columns[name][i]
            actual_json = json_row[name]
            kind = np.asarray(expected).dtype.kind
            if kind in 'iu':
                assert int(csv_value) == int(expected)
                if name.endswith('_ns'):
                    assert isinstance(actual_json, str) and int(actual_json) == int(expected)
                else:
                    assert isinstance(actual_json, int) and actual_json == int(expected)
            elif kind == 'b':
                assert csv_value == str(bool(expected))
                assert isinstance(actual_json, bool) and actual_json == bool(expected)
            elif kind in 'f':
                if np.isfinite(expected):
                    assert float(csv_value) == float(expected)
                    assert actual_json == float(expected)
                else:
                    assert csv_value in ('', 'nan', 'NaN') and actual_json is None
            else:
                assert csv_value == str(expected) and actual_json == str(expected)
        for name in nested:
            encoded = np.asarray(json_row[name], dtype=float)
            same(encoded, data[name][i], f'JSON {name} frame {i}')
    assert payload['metadata'] == json.loads(str(data['metadata_json']))


def audit_variant(path, ref, xyz, source_valid):
    d = load(path)
    n = len(xyz)
    for key in PRESERVED:
        same(d[key], ref[key], f'{path.name}: preserved {key}')
        assert d[key].dtype == ref[key].dtype and d[key].tobytes() == ref[key].tobytes(), \
            f'{path.name}: unchanged component bytes {key}'
    for key in ('timestamp_unix_ns', 'zed_image_timestamp_ns', 'zed_host_timestamp_unix_ns'):
        assert d[key].dtype.kind in 'iu', f'{key} requires integer ns'
    close(d['position_camera_m'], xyz, f'{path.name}: independently computed XYZ')
    same(d['position_valid'], source_valid, f'{path.name}: position mask')
    rotation = ref['T_camera_gripper'][:, :3, :3]
    same(d['rotation_matrix'], rotation, f'{path.name}: R unchanged')
    assert d['rotation_matrix'].dtype == rotation.dtype and d['rotation_matrix'].tobytes() == rotation.tobytes()
    same(d['T_camera_gripper'][:, :3, :3], rotation, f'{path.name}: T rotation unchanged')
    pose_valid = source_valid & d['rotation_valid']
    action_valid = pose_valid & d['aperture_valid']
    same(d['valid'], pose_valid, 'valid requires XYZ and rotation')
    same(d['action_valid'], action_valid, 'action requires pose and aperture')
    same(d['comparison_valid'], action_valid, 'single-method comparison_valid')
    close(d['T_camera_gripper'][pose_valid, :3, 3], xyz[pose_valid], 'T XYZ')
    same(d['T_camera_gripper'][pose_valid, 3], np.tile([0., 0., 0., 1.], (pose_valid.sum(), 1)), 'T bottom row')
    assert np.isnan(d['T_camera_gripper'][~pose_valid]).all()
    r = rotation[pose_valid]
    close(r.transpose(0, 2, 1) @ r, np.tile(np.eye(3), (len(r), 1, 1)), 'SO3 orthogonality', 1e-6)
    close(np.linalg.det(r), np.ones(len(r)), 'SO3 proper determinant', 1e-6)
    q = d['quaternion_xyzw']
    close(Rotation.from_quat(q[pose_valid]).as_matrix(), r, 'q roundtrip', 1e-10)
    close(np.linalg.norm(q[pose_valid], axis=1), np.ones(len(r)), 'q normalized', 1e-10)
    for key in ('rpy_xyz_rad', 'rpy_xyz_unwrapped_rad'):
        close(Rotation.from_euler('xyz', d[key][pose_valid]).as_matrix(), r, f'{key} roundtrip', 1e-10)
        assert np.isnan(d[key][~pose_valid]).all()
    assert np.isnan(q[~pose_valid]).all()
    time = d['time_s']; delta = np.r_[np.nan, np.diff(time)]
    same(d['delta_time_s'], delta, 'delta time')
    assert np.all(np.diff(time) > 0)
    pvalid = source_valid & np.r_[False, source_valid[:-1]] & (delta > 0) & (delta <= MAX_GAP)
    svalid = pose_valid & np.r_[False, pose_valid[:-1]] & (delta > 0) & (delta <= MAX_GAP)
    same(d['position_step_valid'], pvalid, 'position step validity')
    same(d['step_valid'], svalid, 'rotation step validity')
    pstep = np.r_[np.nan, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    close(d['translation_step_m'], pstep, 'translation step', 1e-14)
    speed = np.full(n, np.nan); speed[pvalid] = pstep[pvalid] / delta[pvalid]
    close(d['translation_speed_m_s'], speed, 'translation speed', 1e-12)
    assert np.all(np.sum(q[1:][svalid[1:]] * q[:-1][svalid[1:]], axis=1) >= -1e-12)
    rstep = np.full(n, np.nan)
    adjacent = np.flatnonzero(pose_valid[1:] & pose_valid[:-1]) + 1
    rstep[adjacent] = np.rad2deg(Rotation.from_matrix(
        rotation[adjacent - 1].transpose(0, 2, 1) @ rotation[adjacent]).magnitude())
    close(d['rotation_step_deg'], rstep, 'rotation step', 1e-10)
    aspeed = np.full(n, np.nan); aspeed[svalid] = rstep[svalid] / delta[svalid]
    close(d['angular_speed_deg_s'], aspeed, 'angular speed', 1e-9)
    close(d['gripper_open_fraction'] + d['gripper_closure_fraction'], np.ones(n), 'open+closure')
    assert (0 <= d['gripper_open_fraction'][d['aperture_valid']]).all()
    assert (d['gripper_open_fraction'][d['aperture_valid']] <= 1).all()
    a7 = np.full((n, 7), np.nan); a10 = np.full((n, 10), np.nan)
    a7[action_valid] = np.c_[xyz[action_valid], d['rpy_xyz_unwrapped_rad'][action_valid],
                            d['gripper_closure_fraction'][action_valid]]
    a10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6),
                             d['gripper_closure_fraction'][action_valid]]
    close(d['action_camera_xyz_rpy_closure'], a7, '7D actions')
    close(d['action_camera_10d_closure'], a10, '10D actions')
    assert (d['invalid_reason'][action_valid] == '').all()
    assert (d['invalid_reason'][~action_valid] != '').all()
    assert not bool(d['robot_base_calibrated']) and str(d['camera_name']) == 'zed_left'
    assert str(d['hand']) == 'right' and 'T_base_tcp' not in d
    md = json.loads(str(d['metadata_json']))
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    assert float(md['max_gap_s']) == MAX_GAP
    stage = 'raw' if path.stem.endswith('_raw') else 'smoothed'
    assert float(md['sigma_s']) == (0 if stage == 'raw' else SIGMA)
    assert abs(float(md['support_s']) - (0 if stage == 'raw' else SUPPORT)) < 1e-12
    assert bool(md['offline_future_frames_used']) == (stage == 'smoothed')
    audit_serialization(path, d)
    return d, dict(variant=path.stem, frames=n, valid_positions=int(source_valid.sum()),
                   valid_actions=int(action_valid.sum()),
                   compared_to_v1_orientation_and_aperture_arrays='bitwise_equal',
                   restored_vs_old_cross_model_mask=int((action_valid & ~ref['comparison_valid']).sum()),
                   position_step_mm=stats(pstep * 1000),
                   speed_m_s=stats(speed))


def audit(data_root, reference_root, output_root, snapshot=None):
    mapping = audit_mapping()
    episodes = sorted(p.parent for p in data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    assert len(episodes) == 3
    reports = []
    global_sources = {}
    for ep in episodes:
        out = output_root / ep.name
        prediction = load(ep / 'hand_pose_wilor_official.npz')
        fused = load(ep / 'sapiens2_depth_fused_actions.npz')
        refs = {stage: load(reference_root / ep.name / f'wilor_{stage}.npz') for stage in ('raw', 'smoothed')}
        joints = prediction['keypoints_camera_m'][:, 1].astype(np.float64)
        n = len(joints)
        assert prediction['joint_order'].item().startswith('HumanEgo MPS 21')
        same(fused['keypoints_wilor_camera_m'], joints, 'official raw skeleton provenance')
        translation = fused['translation_offset_m']
        same(fused['keypoints_fused_camera_m'], joints + translation[:, None], 'final uniform translation')
        centers1 = joints[:, [0, 1]].mean(axis=1) + translation
        centers2 = joints[:, MPS_IDS].mean(axis=1) + translation
        close(refs['raw']['position_camera_m'], centers1, 'v1 final tip midpoint')
        close(fused['T_camera_gripper'][:, :3, 3], centers1, 'fused final offset includes tip branch')
        position_valid = refs['raw']['position_valid']
        assert position_valid.all(), 'These three source sequences are fully depth-fused'
        assert prediction['output_present'][:, 1].all()
        assert np.isfinite(joints[:, MPS_IDS]).all() and (joints[:, MPS_IDS, 2] > 0).all()
        assert not (fused['position_source'] == 'wilor_fallback').any()
        records = [json.loads(s) for s in (ep / 'frames.jsonl').read_text().splitlines() if s.strip()]
        ids = np.asarray([r['index'] for r in records])
        zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
        host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], dtype=np.int64)
        same(fused['frame_index'], ids, 'capture ids')
        same(fused['zed_image_timestamp_ns'], zed_ns, 'exposure time')
        same(refs['raw']['zed_host_timestamp_unix_ns'], host_ns, 'reception time')
        same(prediction['timestamp_unix_ns'], host_ns, 'official inference time')
        same(prediction['zed_image_timestamp_ns'], zed_ns, 'official exposure time')
        same(prediction['camera_matrix'], fused['camera_matrix'], 'K')
        time = refs['raw']['time_s']
        close(time, (zed_ns - zed_ns[0]) * 1e-9, 'float seconds from integer exposure time')
        smooth2 = independent_gaussian(time, centers2, position_valid)
        close(refs['smoothed']['position_camera_m'], independent_gaussian(time, centers1, position_valid), 'v1 filter reference')
        variants = []
        output_hashes = {}
        for stage, xyz in (('raw', centers2), ('smoothed', smooth2)):
            path = out / f'wilor_v2_{stage}.npz'
            data, report = audit_variant(path, refs[stage], xyz, position_valid)
            same(data['selected_joint_ids'], MPS_IDS, 'selected IDs')
            same(data['selected_joint_names'], MPS_NAMES, 'selected anatomical names')
            same(data['fused_selected_joints_camera_m'], (joints + translation[:, None])[:, MPS_IDS], 'selected raw fused joints')
            same(data['translation_offset_m'], translation, 'V2 final translation')
            same(data['position_source'], fused['position_source'], 'V2 inherited palm/tip branch')
            md = json.loads(str(data['metadata_json']))
            for rel, recorded in md['source_sha256'].items():
                assert digest(ROOT / rel) == recorded
            variants.append(report)
            for ext in ('.npz', '.csv', '.json'):
                p = path.with_suffix(ext); output_hashes[p.name] = digest(p)
        comp_path = out / 'center_comparison.npz'
        comp = load(comp_path)
        audit_comparison(comp, refs, centers1, centers2, smooth2, translation, joints, fused)
        output_hashes[comp_path.name] = digest(comp_path)
        files = [ep / name for name in ('sapiens2_depth_fused_actions.npz', 'hand_pose_wilor_official.npz', 'frames.jsonl')]
        files += [reference_root / ep.name / f'wilor_{stage}{ext}' for stage in ('raw', 'smoothed') for ext in ('.npz', '.csv', '.json')]
        source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in files}
        for stage in ('raw', 'smoothed'):
            inherited = json.loads(str(refs[stage]['metadata_json']))['source_sha256']
            for name in ('sapiens2_depth_fused_actions.npz', 'hand_pose_wilor_official.npz', 'frames.jsonl'):
                assert digest(ep / name) == inherited[name], f'V1 provenance {name}'
        global_sources.update(source_hashes)
        shift = centers2 - centers1
        reports.append(dict(episode=ep.name, frames=n, source_sha256=source_hashes,
                            output_sha256=output_hashes,
                            inherited_depth_position_sources={s: int((fused['position_source'] == s).sum()) for s in ('palm_depth', 'tip_depth', 'wilor_fallback')},
                            center_shift_mm=stats(np.linalg.norm(shift, axis=1) * 1000),
                            center_shift_camera_xyz_mm={axis: stats(shift[:, j] * 1000) for j, axis in enumerate('xyz')},
                            invalid_action_frames=[], variants=variants))
    # Check task-start source snapshot, in addition to v1 metadata hashes.
    snapshot_checked = False
    if snapshot is not None:
        expected = json.loads(snapshot.read_text())
        assert global_sources == expected, 'Original source/trajectory files changed since task-start snapshot'
        snapshot_checked = True
    report = dict(status='passed', episodes=reports, unique_frames=sum(r['frames'] for r in reports),
                  variants=6, total_variant_rows=2 * sum(r['frames'] for r in reports),
                  joint_mapping=mapping,
                  sigma_s=SIGMA, support_s=SUPPORT, max_gap_s=MAX_GAP,
                  independent_smoothing_recomputed_from_v2_raw=True,
                  source_snapshot_checked=snapshot_checked,
                  no_original_inputs_or_v1_trajectories_modified=True,
                  actual_robot_commands_sent=False,
                  checks=['official MPS anatomical ordering and final depth-fusion translation',
                          'V1 fingertip midpoint and V2 four-point terminal-phalanx midpoint',
                          'independent Gaussian XYZ over contiguous valid frames',
                          'per-stage V1 rotation, quaternion, Euler and continuous aperture unchanged',
                          'single-method action validity rather than old cross-model comparison mask',
                          'SO(3), pose transforms, 7D/10D actions, steps and rates',
                          'CSV/JSON numerical round trips and exact integer nanosecond timestamps',
                          'all source and output SHA256 hashes'],
                  limitation='Internal numerical QA does not establish 3D accuracy, contact location, or calibrated robot pad/TCP compensation.')
    destination = output_root / 'independent_qa.json'
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


def audit_comparison(comp, refs, center1, center2, smooth2, translation, joints, fused):
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix'):
        same(comp[key], refs['raw'][key], f'comparison {key}')
    close(comp['v1_raw_xyz_m'], center1, 'comparison v1 raw')
    same(comp['v1_smoothed_xyz_m'], refs['smoothed']['position_camera_m'], 'comparison v1 smoothed')
    close(comp['v2_raw_xyz_m'], center2, 'comparison v2 raw')
    close(comp['v2_smoothed_xyz_m'], smooth2, 'comparison v2 smoothed')
    same(comp['position_valid'], refs['raw']['position_valid'], 'comparison position validity')
    same(comp['selected_joint_ids'], MPS_IDS, 'comparison joint IDs')
    same(comp['selected_joint_names'], MPS_NAMES, 'comparison anatomical names')
    selected = (joints + translation[:, None])[:, MPS_IDS]
    same(comp['fused_selected_joints_camera_m'], selected, 'comparison raw fused selected joints')
    close(comp['thumb_segment_midpoint_camera_m'], selected[:, :2].mean(axis=1), 'thumb segment midpoint')
    close(comp['index_segment_midpoint_camera_m'], selected[:, 2:].mean(axis=1), 'index segment midpoint')
    same(comp['translation_offset_m'], translation, 'comparison final translation')
    same(comp['position_source'], fused['position_source'], 'comparison branch provenance')
    close(comp['raw_center_shift_m'], center2 - refs['raw']['position_camera_m'], 'comparison raw center shift')
    close(comp['smoothed_center_shift_m'], smooth2 - refs['smoothed']['position_camera_m'], 'comparison smoothed center shift')
    for stage in ('raw', 'smoothed'):
        ref = refs[stage]
        same(comp[f'{stage}_rotation_matrix'], ref['T_camera_gripper'][:, :3, :3], f'comparison {stage} R')
        same(comp[f'gripper_open_{stage}'], ref['gripper_open_fraction'], f'comparison {stage} opening')
        same(comp[f'{stage}_rotation_valid'], ref['rotation_valid'], f'comparison {stage} R mask')
        same(comp[f'{stage}_action_valid'], ref['action_valid'], f'comparison {stage} action mask')
        same(comp[f'v1_{stage}_action_valid'], ref['action_valid'], f'comparison v1 {stage} action mask')
    md = json.loads(str(comp['metadata_json']))
    assert not md['actual_robot_commands_sent'] and not md['robot_base_calibrated']
    assert not md['physical_gripper_thickness_calibrated']
    same(md['selected_joint_ids'], MPS_IDS, 'comparison metadata IDs')
    assert md['sigma_s'] == SIGMA and abs(md['support_s'] - SUPPORT) < 1e-12
    assert md['max_gap_s'] == MAX_GAP
    for rel, recorded in md['source_sha256'].items():
        assert digest(ROOT / rel) == recorded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    p.add_argument('--reference-root', type=Path, default=ROOT / 'new_data/model_gripper_comparison')
    p.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v2')
    p.add_argument('--source-snapshot', type=Path, help='Optional task-start source SHA dictionary')
    args = p.parse_args()
    audit(args.data_root.resolve(), args.reference_root.resolve(), args.output_root.resolve(), args.source_snapshot)


if __name__ == '__main__':
    main()
