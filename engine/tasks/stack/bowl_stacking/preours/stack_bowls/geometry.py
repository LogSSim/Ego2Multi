"""Calibrate a moving HEAD stereo pair in the tabletop AprilTag frame."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from head_marker_geometry import fit_stereo
from skill_marker_geometry import consensus, primary_from_backup

MARKER_SIZE_M = 0.10
PRIMARY = 0
BACKUP = 1
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def detect(frames, camera):
    """Return independent stereo observations and reprojection errors for both tags."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(DICTIONARY, params)
    matrices = [np.asarray(camera[eye]['K'], float) for eye in ('left', 'right')]
    baseline = camera['stereo_baseline_m']
    transforms, errors = [], []
    for left, right in frames:
        detections = []
        for image in (left, right):
            points, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
            detections.append({int(tag): points[i].reshape(4, 2)
                               for i, tag in enumerate(ids.ravel())} if ids is not None else {})
        transforms_row = np.full((2, 4, 4), np.nan)
        errors_row = np.full(2, np.nan)
        for k, tag in enumerate((PRIMARY, BACKUP)):
            if all(tag in observed for observed in detections):
                corners = np.stack([eye[tag] for eye in detections])
                pose, error, alternative = fit_stereo(corners, matrices, baseline, MARKER_SIZE_M)
                errors_row[k] = error
                if pose is not None and error <= 2. and (not np.isfinite(alternative) or alternative > .05):
                    transforms_row[k] = pose
        transforms.append(transforms_row)
        errors.append(errors_row)
    return np.stack(transforms), np.stack(errors)


def marker_pose(transforms, known_relation=None):
    visible = np.isfinite(transforms).all(axis=(2, 3))
    both = visible.all(axis=1)
    if both.sum() >= 3:
        relation, evidence = consensus(np.linalg.inv(transforms[both, 0]) @ transforms[both, 1])
        if known_relation is not None:
            delta = np.linalg.inv(known_relation) @ relation
            if np.linalg.norm(delta[:3, 3]) > .025:
                raise ValueError('HEAD sequence uses a different backup-tag arrangement')
    elif known_relation is not None:
        relation, evidence = known_relation, dict(samples=int(both.sum()), borrowed_batch_relation=True)
    else:
        raise ValueError('Fewer than three co-visible stereo tag pairs')
    use_backup = ~visible[:, 0] & visible[:, 1]
    selected = transforms[:, 0].copy()
    selected[use_backup] = primary_from_backup(transforms[use_backup, 1], relation)
    source = np.where(visible[:, 0], 1, np.where(use_backup, 2, 0)).astype('u1')
    return selected, source, relation, evidence


def optical_points(depth, rows, cols, intrinsic, marker_from_camera):
    z = depth[rows, cols]
    rays = np.column_stack((cols, rows, np.ones(len(rows)))) @ np.linalg.inv(intrinsic).T
    points = z[:, None] * rays
    return points @ marker_from_camera[:3, :3].T + marker_from_camera[:3, 3]
