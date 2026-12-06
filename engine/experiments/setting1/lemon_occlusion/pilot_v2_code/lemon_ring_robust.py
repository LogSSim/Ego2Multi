"""Estimate a tabletop ring center from visible blue RGB-D arcs."""

import numpy as np


NOMINAL_RADIUS_M = .113
ANNULUS_TOLERANCE_M = .008
MIN_CANDIDATE_ANGLE_DEG = 38.


def ring_cloud(rgb, depth, camera, intrinsic):
    """Return color-selected, near-table points in the calibrated marker frame."""
    from rgb_masks import semantic_masks

    if rgb is None or depth is None:
        return np.empty((0, 3))
    blue = semantic_masks(rgb)[1] > 0
    valid = blue & np.isfinite(depth) & (depth > .12) & (depth < 2.)
    y, x = np.nonzero(valid)
    if not len(x):
        return np.empty((0, 3))
    pixels = np.column_stack((x, y, np.ones(len(x))))
    rays = pixels @ np.linalg.inv(intrinsic).T
    points = (rays * depth[valid, None]) @ camera[:3, :3].T + camera[:3, 3]
    return points[(points[:, 2] >= .001) & (points[:, 2] <= .017)]


def _arc_degrees(points, center):
    angles = np.sort(np.arctan2(*(points - center).T[::-1]))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    return float(np.rad2deg(2 * np.pi - max(gaps)))


def _refine(points, center, nominal_radius_m):
    center = np.array(center, copy=True)
    for _ in range(7):
        delta = center - points
        radius = np.linalg.norm(delta, axis=1)
        error = radius - nominal_radius_m
        inliers = (np.abs(error) < ANNULUS_TOLERANCE_M) & (radius > 1e-6)
        if np.count_nonzero(inliers) < 8:
            break
        direction = delta[inliers] / radius[inliers, None]
        weight = np.sqrt(np.minimum(1., .003 / np.maximum(np.abs(error[inliers]), 1e-6)))
        step = np.linalg.lstsq(direction * weight[:, None], -error[inliers] * weight, rcond=None)[0]
        if np.linalg.norm(step) > .015:
            break
        center += step
        if np.linalg.norm(step) < 1e-5:
            break
    error = np.abs(np.linalg.norm(points - center, axis=1) - nominal_radius_m)
    inliers = error < ANNULUS_TOLERANCE_M
    score = np.maximum(0., 1. - error / ANNULUS_TOLERANCE_M).sum()
    return center, inliers, score


def estimate_ring(rgb, depth, camera, intrinsic, nominal_radius_m=NOMINAL_RADIUS_M, *, prior_xy=None):
    """Estimate a 4×4 ring translation or return None on ambiguous/missing arcs.

    The optional prior is a previous camera estimate, expressed in the same
    marker frame. It may break ambiguity only when visible depth points still
    support the ring. No nominal world-frame center is used.
    """
    if not np.isfinite(nominal_radius_m) or nominal_radius_m <= 0:
        raise ValueError('The nominal ring radius must be positive')
    points = ring_cloud(rgb, depth, camera, intrinsic)[:, :2]
    if len(points) < 12:
        return None
    # Sample the visible arc rather than the image's arbitrary pixel density.
    _, unique = np.unique(np.floor(points / .003).astype(np.int32), axis=0, return_index=True)
    points = points[unique[np.linspace(0, len(unique) - 1, min(112, len(unique)), dtype=int)]]
    if len(points) < 10:
        return None
    sample = points[np.linspace(0, len(points) - 1, min(28, len(points)), dtype=int)]
    i, j = np.triu_indices(len(sample), 1)
    a, b = sample[i], sample[j]
    chord = b - a
    distance = np.linalg.norm(chord, axis=1)
    spanning = (distance >= .20 * nominal_radius_m) & (distance <= 2 * nominal_radius_m)
    a, b, chord, distance = a[spanning], b[spanning], chord[spanning], distance[spanning]
    if not len(a):
        return None
    normal = chord[:, [1, 0]] * [-1., 1.] / distance[:, None]
    offset = normal * np.sqrt(nominal_radius_m**2 - (distance / 2)**2)[:, None]
    candidates = np.concatenate(((a + b) / 2 + offset, (a + b) / 2 - offset))

    prior = None if prior_xy is None else np.asarray(prior_xy, dtype=float)
    if prior is not None and prior.shape == (2,) and np.isfinite(prior).all():
        candidates = np.vstack((candidates, prior))
    else:
        prior = None
    error = np.abs(np.linalg.norm(candidates[:, None] - points, axis=2) - nominal_radius_m)
    score = np.maximum(0., 1. - error / ANNULUS_TOLERANCE_M).sum(axis=1)
    proposed = []
    for index in np.argsort(score)[::-1]:
        candidate = candidates[index]
        if any(np.linalg.norm(candidate - current) < .023 for current, *_ in proposed):
            continue
        proposed.append((candidate, *_refine(points, candidate, nominal_radius_m)))
        if len(proposed) == 5:
            break

    valid = [(c, score) for _, c, inliers, score in proposed
             if np.count_nonzero(inliers) >= max(10, .62 * len(points))
             and _arc_degrees(points[inliers], c) >= MIN_CANDIDATE_ANGLE_DEG]
    if not valid:
        return None
    valid.sort(key=lambda item: item[1], reverse=True)
    center, best = valid[0]
    alternative = next((candidate for candidate, score in valid[1:]
                        if score >= best * .93 and np.linalg.norm(candidate - center) > .016), None)
    if alternative is not None:
        if prior is None:
            return None
        nearest = min((center, alternative), key=lambda candidate: np.linalg.norm(candidate - prior))
        farthest = alternative if nearest is center else center
        if np.linalg.norm(nearest - prior) > .025 or np.linalg.norm(farthest - prior) < .040:
            return None
        center = nearest
    pose = np.eye(4)
    pose[:2, 3] = center
    return pose
