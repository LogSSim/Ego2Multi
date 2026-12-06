#!/usr/bin/env python3
"""Export calibrated robot targets offline; no SDK imports or hardware commands.

Input positions are ZED-left camera-frame metres. Calibration must explicitly
specify measured transforms and continuous gripper endpoint positions. Every
input row is retained; targets outside comparison_valid & action_valid are NaN.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from convert_wilor_to_robot_actions import (
    calibration_for_episode, continuous_quaternions, validate_transform,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'new_data/model_gripper_comparison'
REQUIRED = ('T_camera_gripper', 'action_valid', 'comparison_valid', 'time_s',
            'frame_index', 'zed_image_timestamp_ns', 'gripper_closure_fraction')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load_source(path):
    with np.load(path, allow_pickle=False) as z:
        missing = set(REQUIRED) - set(z.files)
        if missing:
            raise ValueError(f'{path}: missing fields {sorted(missing)}')
        data = {key: z[key].copy() for key in REQUIRED}
        if 'camera_name' in z and str(z['camera_name']) != 'zed_left':
            raise ValueError(f'{path}: expected camera_name=zed_left')
    n = len(data['frame_index'])
    if not n:
        raise ValueError(f'{path}: empty sequence')
    for key in REQUIRED[1:]:
        if data[key].shape != (n,):
            raise ValueError(f'{path}: {key} must have shape [N]')
    if data['T_camera_gripper'].shape != (n, 4, 4):
        raise ValueError(f'{path}: T_camera_gripper must have shape [N,4,4]')
    for key in ('frame_index', 'zed_image_timestamp_ns'):
        if data[key].dtype.kind not in 'iu' or not (np.diff(data[key]) > 0).all():
            raise ValueError(f'{path}: {key} must contain strictly increasing integers')
    if not np.isfinite(data['time_s']).all() or not (np.diff(data['time_s']) > 0).all():
        raise ValueError(f'{path}: time_s must be finite and strictly increasing')
    for key in ('action_valid', 'comparison_valid'):
        if data[key].dtype.kind != 'b':
            raise ValueError(f'{path}: {key} must be a boolean array')
    active = data['action_valid']
    opening = data['gripper_closure_fraction'][active]
    if not np.isfinite(opening).all() or ((opening < 0) | (opening > 1)).any():
        raise ValueError(f'{path}: valid closure fractions must lie in [0,1]')
    for i in np.flatnonzero(active):
        validate_transform(data['T_camera_gripper'][i], f'{path}: T_camera_gripper[{i}]')
    return data


def convert(data, config, episode):
    calibration = calibration_for_episode(
        config, episode, data['frame_index'], data['zed_image_timestamp_ns'])
    if calibration is None:
        raise ValueError('Explicit measured calibration is required')
    valid = data['action_valid'] & data['comparison_valid']
    n = len(valid)
    target = np.full((n, 4, 4), np.nan)
    target[valid] = (calibration['T_base_camera'][valid]
                     @ data['T_camera_gripper'][valid]
                     @ np.linalg.inv(calibration['T_tcp_gripper']))
    pose6 = np.full((n, 6), np.nan)
    pose6[valid, :3] = target[valid, :3, 3]
    if valid.any():
        pose6[valid, 3:] = Rotation.from_matrix(target[valid, :3, :3]).as_euler('xyz')
    command = np.full(n, np.nan)
    command[valid] = (calibration['gripper_open_position']
                      + data['gripper_closure_fraction'][valid]
                      * (calibration['gripper_closed_position'] - calibration['gripper_open_position']))
    out = {key: data[key].copy() for key in REQUIRED if key != 'T_camera_gripper'}
    out.update(target_valid=valid, T_base_tcp=target, xyz_rpy_m_rad=pose6,
               quaternion_xyzw=continuous_quaternions(target, valid),
               gripper_position=command, T_base_camera=calibration['T_base_camera'],
               T_tcp_gripper=calibration['T_tcp_gripper'],
               gripper_position_unit=np.asarray(calibration['gripper_position_unit']),
               camera_name=np.asarray('zed_left'), actual_robot_commands_sent=np.asarray(False))
    return out, calibration


def export_all(input_root, output_root, calibration_path):
    input_root, output_root, calibration_path = map(Path, (input_root, output_root, calibration_path))
    if input_root.resolve() == output_root.resolve():
        raise ValueError('Use a separate output directory to preserve comparison sources')
    config = json.loads(calibration_path.read_text())
    if not isinstance(config, dict):
        raise ValueError('Calibration must be a JSON object')
    episodes = sorted(p for p in input_root.glob('episode_*') if p.is_dir())
    if not episodes:
        raise ValueError(f'No episode_* input directories found in {input_root}')
    # Validate every sequence and every calibration before writing any targets.
    pending = []
    for episode in episodes:
        sources = sorted(episode.glob('*.npz'))
        if len(sources) != 4:
            raise ValueError(f'{episode}: expected exactly four comparison NPZ files, found {len(sources)}')
        reference = None
        for path in sources:
            data = load_source(path)
            if reference is not None:
                for key in ('frame_index', 'zed_image_timestamp_ns', 'time_s', 'comparison_valid'):
                    if not np.array_equal(data[key], reference[key]):
                        raise ValueError(f'{episode}: variants disagree on {key}')
            reference = data
            out, cal = convert(data, config, episode.name)
            pending.append((path, out, cal))
    report = dict(schema_version=1, input_root=str(input_root.resolve()),
                  calibration_file=str(calibration_path.resolve()), calibration_sha256=digest(calibration_path),
                  actual_robot_commands_sent=False, outputs=[])
    headers = ['frame_index', 'zed_image_timestamp_ns', 'time_s', 'action_valid',
               'comparison_valid', 'target_valid', 'x_m', 'y_m', 'z_m',
               'roll_rad', 'pitch_rad', 'yaw_rad', 'qx', 'qy', 'qz', 'qw',
               'gripper_closure_fraction', 'gripper_position']
    for path, out, cal in pending:
        target_dir = output_root / path.parent.name
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = path.stem + '_robot_targets'
        meta = dict(schema_version=1, episode=path.parent.name, variant=path.stem,
                    source_file=str(path.resolve()), source_sha256=digest(path),
                    calibration_file=report['calibration_file'], calibration_sha256=report['calibration_sha256'],
                    formula='T_base_tcp = T_base_camera @ T_camera_gripper @ inverse(T_tcp_gripper)',
                    coordinates='Robot base frame; translation metres; column-vector T_a_b maps b to a',
                    rpy_convention='SciPy extrinsic xyz, radians: R=Rz(yaw) @ Ry(pitch) @ Rx(roll)',
                    quaternion_order='xyzw, continuous signs within consecutive valid rows',
                    validity='comparison_valid & action_valid; invalid target rows are NaN; no rows dropped',
                    gripper_closure_convention='0=open, 1=closed, continuous in between',
                    gripper_mapping='open_position + closure_fraction * (closed_position - open_position)',
                    gripper_open_position=cal['gripper_open_position'],
                    gripper_closed_position=cal['gripper_closed_position'],
                    gripper_position_unit=cal['gripper_position_unit'], calibration_mode=cal['mode'],
                    temporal_interpolation=False, filtering_applied_by_exporter=False,
                    actual_robot_commands_sent=False, valid_targets=int(out['target_valid'].sum()),
                    frames=len(out['frame_index']))
        out['metadata_json'] = np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False))
        np.savez_compressed(target_dir / (stem + '.npz'), **out)
        with (target_dir / (stem + '.csv')).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for i in range(len(out['frame_index'])):
                writer.writerow([int(out['frame_index'][i]), int(out['zed_image_timestamp_ns'][i]),
                                 float(out['time_s'][i]), bool(out['action_valid'][i]),
                                 bool(out['comparison_valid'][i]), bool(out['target_valid'][i]),
                                 *out['xyz_rpy_m_rad'][i], *out['quaternion_xyzw'][i],
                                 out['gripper_closure_fraction'][i], out['gripper_position'][i]])
        write_json(target_dir / (stem + '.json'), meta)
        report['outputs'].append(dict(episode=path.parent.name, variant=path.stem,
                                     frames=meta['frames'], valid_targets=meta['valid_targets'],
                                     npz=str((target_dir / (stem + '.npz')).resolve()),
                                     csv=str((target_dir / (stem + '.csv')).resolve())))
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / 'export_summary.json', report)
    return report


def self_test(report_path):
    """Synthetic calibration checks, including transform order and mid openings."""
    def matrix(angles, translation):
        result = np.eye(4)
        result[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
        result[:3, 3] = translation
        return result
    n = 5
    base = matrix([.3, -.2, .7], [.6, -.1, .9])
    tcp = matrix([-.4, .2, -.3], [.02, -.03, .11])
    poses = np.stack([matrix([.1 + i * .07, .2, -.15], [.2, .3 + i * .01, .5]) for i in range(n)])
    data = dict(T_camera_gripper=poses, action_valid=np.array([True, True, True, False, True]),
                comparison_valid=np.array([True, True, True, True, False]), time_s=np.arange(n) * .07,
                frame_index=np.arange(n, dtype=np.int64),
                zed_image_timestamp_ns=1720000000000000000 + np.arange(n, dtype=np.int64) * 70000000,
                gripper_closure_fraction=np.array([0., .25, 1., .5, .75]))
    config = dict(camera_name='zed_left', translation_unit='m', T_base_camera=base.tolist(),
                  T_tcp_gripper=tcp.tolist(), gripper_open_position=850., gripper_closed_position=20.,
                  gripper_position_unit='synthetic_native_units')
    out, _ = convert(data, config, 'episode_synthetic')
    expected_valid = np.array([True, True, True, False, False])
    np.testing.assert_array_equal(out['target_valid'], expected_valid)
    np.testing.assert_allclose(out['gripper_position'][:3], [850., 642.5, 20.], atol=1e-12)
    # Independent point-chain reference: TCP point -> gripper -> camera -> base.
    point_tcp = np.array([.013, -.04, .09])
    point_gripper = tcp[:3, :3].T @ (point_tcp - tcp[:3, 3])
    for i in np.flatnonzero(expected_valid):
        point_camera = poses[i, :3, :3] @ point_gripper + poses[i, :3, 3]
        expected = base[:3, :3] @ point_camera + base[:3, 3]
        actual = out['T_base_tcp'][i, :3, :3] @ point_tcp + out['T_base_tcp'][i, :3, 3]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(out['quaternion_xyzw'][i]).as_matrix(),
                                   out['T_base_tcp'][i, :3, :3], atol=1e-12)
    for key in ('T_base_tcp', 'xyz_rpy_m_rad', 'quaternion_xyzw', 'gripper_position'):
        assert np.isnan(out[key][~expected_valid]).all(), key
    per_frame = dict(config, T_base_camera=np.repeat(base[None], n, axis=0).tolist(),
                     frame_index=data['frame_index'].tolist(),
                     zed_image_timestamp_ns=data['zed_image_timestamp_ns'].tolist())
    moved = np.asarray(per_frame['T_base_camera'])
    moved[:, 0, 3] += np.arange(n) * .03
    per_frame['T_base_camera'] = moved.tolist()
    dynamic, _ = convert(data, per_frame, 'episode_synthetic')
    np.testing.assert_allclose(dynamic['T_base_tcp'][:3, 0, 3] - out['T_base_tcp'][:3, 0, 3],
                               np.arange(3) * .03, atol=1e-12)
    reversed_limits, _ = convert(data, dict(config, gripper_open_position=10., gripper_closed_position=90.), 'episode_synthetic')
    np.testing.assert_allclose(reversed_limits['gripper_position'][:3], [10., 30., 90.], atol=1e-12)
    rejected = []
    failures = [('no_calibration', None)]
    failures += [(f'null_{key}', dict(config, **{key: None})) for key in (
        'T_base_camera', 'T_tcp_gripper', 'gripper_open_position', 'gripper_closed_position')]
    failures += [('equal_endpoints', dict(config, gripper_closed_position=850.)),
                 ('timestamp_misalignment', dict(per_frame, zed_image_timestamp_ns=(data['zed_image_timestamp_ns'] + 1).tolist())),
                 ('frame_misalignment', dict(per_frame, frame_index=(data['frame_index'] + 1).tolist())),
                 ('float_timestamps', dict(per_frame, zed_image_timestamp_ns=data['zed_image_timestamp_ns'].astype(float).tolist())),
                 ('wrong_units', dict(config, translation_unit='mm'))]
    for label, bad in failures:
        try:
            convert(data, bad, 'episode_synthetic')
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(f'Expected rejection: {label}')
    with tempfile.TemporaryDirectory(prefix='humanego-calibration-qa-') as folder:
        folder = Path(folder)
        inp, target = folder / 'input', folder / 'output'
        ep = inp / 'episode_synthetic'
        ep.mkdir(parents=True)
        for variant in ('wilor_raw', 'wilor_smoothed', 'egoforce_raw', 'egoforce_smoothed'):
            np.savez_compressed(ep / (variant + '.npz'), **data)
        cal_path = folder / 'measured_synthetic.json'
        write_json(cal_path, config)
        report = export_all(inp, target, cal_path)
        assert len(report['outputs']) == 4
        for item in report['outputs']:
            with np.load(item['npz'], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['frame_index'], data['frame_index'])
                np.testing.assert_array_equal(saved['zed_image_timestamp_ns'], data['zed_image_timestamp_ns'])
                np.testing.assert_array_equal(saved['target_valid'], expected_valid)
                np.testing.assert_allclose(saved['gripper_position'][:3], [850., 642.5, 20.], atol=1e-12)
            with Path(item['csv']).open(newline='') as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == n
            assert [int(row['zed_image_timestamp_ns']) for row in rows] == data['zed_image_timestamp_ns'].tolist()
            assert float(rows[1]['gripper_position']) == 642.5
            assert np.isnan(float(rows[3]['x_m'])) and np.isnan(float(rows[4]['gripper_position']))
    result = dict(status='passed', validation_kind='synthetic offline checks; no real calibration supplied',
                  transform_order_checked_with_independent_point_chain=True,
                  nontrivial_rotation_and_tcp_offset=True, continuous_middle_opening_preserved=True,
                  increasing_and_decreasing_gripper_endpoints_checked=True,
                  aligned_per_frame_camera_transform_checked=True, invalid_rows_preserved_with_nan_targets=True,
                  four_variant_npz_csv_roundtrip_checked=True, exact_integer_timestamps_preserved=True,
                  rejected_invalid_calibrations=rejected, actual_robot_commands_sent=False,
                  script_sha256=digest(Path(__file__)))
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/model_gripper_robot_targets')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--self-test', action='store_true', help='Run synthetic checks only; no real targets exported')
    parser.add_argument('--qa-report', type=Path, default=DEFAULT_INPUT / 'calibration_export_qa.json')
    args = parser.parse_args()
    if args.self_test:
        result = self_test(args.qa_report)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.calibration is None:
        parser.error('--calibration is required and must contain measured values')
    try:
        report = export_all(args.input_root, args.output_root, args.calibration)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Calibration export refused: {exc}\n')
    print(json.dumps(dict(episodes=len({x['episode'] for x in report['outputs']}),
                         variants=len(report['outputs']), output_root=str(args.output_root.resolve()),
                         actual_robot_commands_sent=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
