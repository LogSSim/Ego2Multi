"""Estimate moving head and constant fix stereo poses of a metric desk AprilTag."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


UNIT_SQUARE = np.asarray([[-.5, .5, 0], [.5, .5, 0], [.5, -.5, 0], [-.5, -.5, 0]], float)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def project(points, matrix):
    return (points @ matrix.T)[:, :2] / points[:, 2:3]


def pose(parameters):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(parameters[:3]).as_matrix()
    transform[:3, 3] = parameters[3:6]
    return transform


def parameters(transform):
    return np.r_[Rotation.from_matrix(transform[:3, :3]).as_rotvec(), transform[:3, 3]]


def residual(values, corners, matrices, baseline, side_m):
    transform = pose(values)
    points = UNIT_SQUARE * side_m @ transform[:3, :3].T + transform[:3, 3]
    right = points - [baseline, 0, 0]
    return np.r_[(project(points, matrices[0]) - corners[0]).ravel(),
                 (project(right, matrices[1]) - corners[1]).ravel()]


def seeds(corners, matrices, baseline, side_m):
    result = []
    for eye in range(2):
        success, rotations, translations, _ = cv2.solvePnPGeneric(
            UNIT_SQUARE * side_m, np.asarray(corners[eye], float), matrices[eye], None,
            flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if success:
            for rotation, translation in zip(rotations, translations):
                result.append(np.r_[rotation.ravel(), translation.ravel() + [baseline * eye, 0, 0]])
    return result


def fit_stereo(corners, matrices, baseline, side_m):
    candidates = []
    for initial in seeds(corners, matrices, baseline, side_m):
        fit = least_squares(residual, initial, args=(corners, matrices, baseline, side_m), method='lm', max_nfev=100)
        transform = pose(fit.x)
        points = UNIT_SQUARE * side_m @ transform[:3, :3].T + transform[:3, 3]
        if not fit.success or not np.isfinite(transform).all() or (points[:, 2] <= .05).any():
            continue
        error = float(np.sqrt(np.mean(residual(fit.x, corners, matrices, baseline, side_m).reshape(-1, 2)**2) * 2))
        candidates.append((error, transform))
    if not candidates:
        return None, np.nan, np.nan
    candidates.sort(key=lambda value: value[0])
    best_error, best = candidates[0]
    alternatives = []
    for error, transform in candidates[1:]:
        angle = np.rad2deg(Rotation.from_matrix(best[:3, :3].T @ transform[:3, :3]).magnitude())
        if angle > 5:
            alternatives.append(error - best_error)
    return best, best_error, min(alternatives) if alternatives else np.inf


def episode_inputs(episode, hand_role='head', object_role='fix'):
    roles = {'head': hand_role}
    if object_role != 'none':
        roles['fix'] = object_role
    if len(set(roles.values())) != len(roles):
        raise ValueError('Moving hand and fixed object cameras must be different roles')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', role) for role in roles.values()):
        raise ValueError('Camera roles must be recorder field prefixes')
    metadata = json.loads((episode / 'metadata.json').read_text())
    records = [json.loads(line) for line in (episode / 'frames.jsonl').read_text().splitlines() if line.strip()]
    indices = np.asarray([row['index'] for row in records], np.int64)
    if not len(records) or (np.diff(indices) <= 0).any():
        raise ValueError('Require nonempty, strictly increasing frame indices')
    if 'saved_pairs' in metadata and len(records) != int(metadata['saved_pairs']):
        raise ValueError('frames.jsonl count differs from saved_pairs')
    for record in records:
        path = (episode / record['file']).resolve()
        if not path.is_relative_to(episode.resolve()) or path.suffix != '.npz':
            raise ValueError('Frame path must identify an NPZ inside the source episode')
    for source_role in roles.values():
        camera = metadata['cameras'][source_role]
        if not (camera['left']['rectified'] and camera['right']['rectified']):
            raise ValueError('Only rectified stereo supported')
        baseline = float(camera['stereo_baseline_m'])
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError('Require a positive finite stereo baseline in metres')
        for eye in ('left', 'right'):
            matrix = np.asarray(camera[eye]['K'], float)
            size = np.asarray(camera[eye]['image_size'], int)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or min(matrix[0, 0], matrix[1, 1]) <= 0
                    or not np.allclose(matrix[2], [0, 0, 1])
                    or size.shape != (2,) or (size <= 0).any()):
                raise ValueError('Invalid calibrated rectified pinhole camera')
        if camera['left']['image_size'] != camera['right']['image_size']:
            raise ValueError('Require equal rectified stereo image dimensions')
        timestamps = np.asarray([row[source_role]['image_timestamp_ns'] for row in records], np.int64)
        if (np.diff(timestamps) <= 0).any():
            raise ValueError(f'Non-increasing image timestamps for {source_role}')
    return metadata, records, roles


def detect_episode(episode, records, roles=None, cameras=None, dictionary='DICT_APRILTAG_36h11'):
    roles = roles or {'head': 'head', 'fix': 'fix'}
    if not dictionary.startswith('DICT_') or not hasattr(cv2.aruco, dictionary):
        raise ValueError('Unknown OpenCV marker dictionary: ' + dictionary)
    detector_parameters = cv2.aruco.DetectorParameters()
    detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), detector_parameters)
    observations = {role: [] for role in roles}
    source_hashes = []
    for index, record in enumerate(records):
        path = episode / record['file']
        source_hashes.append(dict(frame_index=record['index'], file=record['file'], sha256=digest(path)))
        with np.load(path, allow_pickle=False) as frame:
            for role in observations:
                eyes = []
                for eye in ('left', 'right'):
                    rgb = frame[f'{roles[role]}_{eye}_rgb']
                    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                        raise ValueError('Require uint8 RGB images')
                    if cameras is not None:
                        width, height = cameras[roles[role]][eye]['image_size']
                        if rgb.shape != (height, width, 3):
                            raise ValueError('Frame resolution differs from calibrated intrinsics')
                    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
                    eyes.append({int(tag): corner.reshape(4, 2) for tag, corner in zip([] if ids is None else ids.ravel(), corners)})
                observations[role].append(eyes)
        if index % 30 == 0 or index == len(records) - 1:
            print('Marker detections', index + 1, '/', len(records), flush=True)
    return observations, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-episode', type=Path, required=True)
    parser.add_argument('--marker-size-m', type=float, required=True)
    parser.add_argument('--marker-id', type=int, default=0)
    parser.add_argument('--size-source', type=Path)
    parser.add_argument('--size-note', default='Explicit black-square side; verify the physical printed scale')
    parser.add_argument('--dictionary', default='DICT_APRILTAG_36h11')
    parser.add_argument('--hand-camera-role', default='head')
    parser.add_argument('--object-camera-role', default='fix', help='Stationary camera role, or none')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-rms-px', type=float, default=2.)
    args = parser.parse_args()
    if not 0 < args.marker_size_m < 1:
        parser.error('Require the measured black-square side in metres')
    if not np.isfinite(args.max_rms_px) or args.max_rms_px <= 0:
        parser.error('--max-rms-px must be positive and finite')
    if (not args.dictionary.startswith('DICT_') or not hasattr(cv2.aruco, args.dictionary)
            or args.marker_id < 0):
        parser.error('Require a valid OpenCV dictionary and nonnegative marker ID')
    dictionary_size = len(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary)).bytesList)
    if args.marker_id >= dictionary_size:
        parser.error('Marker ID is outside the selected dictionary')
    if args.output.exists():
        raise FileExistsError('Choose a new geometry output directory')
    metadata_path = args.raw_episode / 'metadata.json'
    records_path = args.raw_episode / 'frames.jsonl'
    metadata, records, roles = episode_inputs(args.raw_episode, args.hand_camera_role, args.object_camera_role)
    observations, source_hashes = detect_episode(args.raw_episode, records, roles, metadata['cameras'], args.dictionary)
    payload = dict(frame_index=np.asarray([row['index'] for row in records], np.int32),
                   head_image_timestamp_ns=np.asarray([row[roles['head']]['image_timestamp_ns'] for row in records], np.int64),
                   marker_size_m=np.asarray(args.marker_size_m), reference_marker_id=np.asarray(args.marker_id))
    if 'fix' in roles:
        payload['fix_image_timestamp_ns'] = np.asarray([row[roles['fix']]['image_timestamp_ns'] for row in records], np.int64)
    report = dict(marker_id=args.marker_id, marker_size_m=args.marker_size_m, dictionary=args.dictionary,
                  camera_role_mapping=roles, cameras={})
    for role, rows in observations.items():
        camera = metadata['cameras'][roles[role]]
        matrices = [np.asarray(camera[eye]['K'], float) for eye in ('left', 'right')]
        baseline = float(camera['stereo_baseline_m'])
        count = len(records)
        transforms = np.full((count, 4, 4), np.nan)
        errors = np.full(count, np.nan)
        ambiguity = np.full(count, np.nan)
        corners = np.full((count, 2, 4, 2), np.nan)
        valid = np.zeros(count, bool)
        detection_counts = {str(tag): [sum(tag in row[eye] for row in rows) for eye in range(2)]
                            for tag in sorted(set(tag for row in rows for eye in row for tag in eye))}
        for index, row in enumerate(rows):
            if all(args.marker_id in eye for eye in row):
                corners[index] = [eye[args.marker_id] for eye in row]
                transform, error, gap = fit_stereo(corners[index], matrices, baseline, args.marker_size_m)
                errors[index], ambiguity[index] = error, gap
                if transform is not None and error <= args.max_rms_px and (not np.isfinite(gap) or gap > .05):
                    transforms[index] = transform
                    valid[index] = True
        payload[f'{role}_marker_valid'] = valid
        payload[f'T_{role}_marker_measured'] = transforms
        payload[f'{role}_marker_rms_px'] = errors
        payload[f'{role}_marker_branch_gap_px'] = ambiguity
        payload[f'{role}_marker_corners_px'] = corners
        payload[f'K_{role}'] = matrices[0]
        good = np.flatnonzero(valid)
        if not len(good):
            raise ValueError(f'No usable stereo marker pose in {role} camera')
        if role == 'head':
            payload['T_head_marker'] = transforms
        else:
            initial = transforms[good[np.argmin(errors[good])]]
            def fixed_residual(values):
                return np.concatenate([residual(values, corners[index], matrices, baseline, args.marker_size_m) for index in good])
            fit = least_squares(fixed_residual, parameters(initial), loss='soft_l1', f_scale=.7, max_nfev=100)
            fixed_transform = pose(fit.x)
            per_frame = np.asarray([np.sqrt(np.mean(residual(fit.x, corners[index], matrices, baseline, args.marker_size_m)**2) * 2) for index in good])
            inliers = per_frame <= args.max_rms_px
            if inliers.sum() < 10:
                raise ValueError('Constant fixed-camera marker pose has insufficient support')
            payload['T_fix_marker'] = fixed_transform
            payload['fix_constant_fit_inlier'] = np.isin(np.arange(count), good[inliers])
            report['fixed_camera_constant_fit'] = dict(inlier_frames=int(inliers.sum()),
                median_rms_px=float(np.median(per_frame)), max_rms_px=float(per_frame.max()),
                position_scatter_p95_mm=float(np.percentile(np.linalg.norm(transforms[good, :3, 3] - fixed_transform[:3, 3], axis=1), 95) * 1000),
                rotation_scatter_p95_deg=float(np.percentile(np.rad2deg(Rotation.from_matrix(
                    fixed_transform[:3, :3].T @ transforms[good, :3, :3]).magnitude()), 95)))
        report['cameras'][role] = dict(detected_frames_by_id_left_right=detection_counts,
            source_role=roles[role],
            valid_frames=int(valid.sum()), invalid_frames=payload['frame_index'][~valid].tolist(),
            median_rms_px=float(np.nanmedian(errors)), max_rms_px=float(np.nanmax(errors)))
        print(role, report['cameras'][role], flush=True)
    report.update(coordinate_definition='OpenCV square: origin black square center; +X right, +Y up in decoded upright marker, +Z outward; right-handed, metres',
                  transform_convention='T_A_B maps coordinates from B into A',
                  size_source=str(args.size_source) if args.size_source else 'explicit --marker-size-m',
                  size_source_sha256=digest(args.size_source) if args.size_source else None,
                  size_note=args.size_note,
                  head_pose_method='Independent per-frame known-size square stereo joint reprojection, all IPPE seeds',
                  fix_pose_method='One robust constant stereo fit across accepted recording frames' if 'fix' in roles else None,
                  missing_marker_policy='invalid with NaN; no hold, interpolation, extrapolation or hand-derived pose',
                  marker_frame_action_safe_for_replay=False,
                  physical_robot_calibration_applied=False,
                  source_metadata_sha256=digest(metadata_path), source_records_sha256=digest(records_path),
                  source_frame_sha256=source_hashes, code_sha256=digest(Path(__file__)))
    payload['metadata_json'] = np.asarray(json.dumps(report, ensure_ascii=False, allow_nan=False))
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / 'geometry.npz', **payload)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print('Saved', args.output / 'geometry.npz', flush=True)


if __name__ == '__main__':
    main()
