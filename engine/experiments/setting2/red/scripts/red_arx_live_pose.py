"""Estimate resting red-cube yaw and center from calibrated color and depth."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CubePose:
    center_m: np.ndarray
    yaw_rad: float
    support: float


def cube_axis_near(yaw_rad, reference_rad):
    """Resolve the cube's 90-degree symmetry near an existing grip heading."""
    turn = np.pi / 2
    return reference_rad + (yaw_rad - reference_rad + turn / 2) % turn - turn / 2


def fit_red_cube(views, edge_m):
    """Fit horizontal cube edges from (RGB, depth, world-camera, K) views.

    Call on a resting cube before closing. ``support`` is the smaller fitted
    span divided by the real edge. A missing or incomplete visible top returns
    None, so the caller can retain its existing color/depth estimate.
    """
    from red_observations import segment, unproject

    clouds = []
    for rgb, depth, camera, intrinsics in views:
        if rgb is None or depth is None:
            continue
        red = segment(rgb)[0] > 0
        valid = red & np.isfinite(depth) & (depth > .12) & (depth < 2.)
        y, x = np.nonzero(valid)
        if len(x) < 30:
            continue
        clouds.append(unproject(np.column_stack((x, y)), depth[valid], camera, intrinsics))
    if not clouds:
        return None

    # A high Z mode near the red depth silhouette is the upper face of a
    # resting cube. Nearby side-edge pixels give the same horizontal support.
    levels = np.array([np.quantile(cloud[:, 2], .95) for cloud in clouds])
    top_z = float(np.median(levels))
    tolerance_m = min(.004, .09 * edge_m)
    tops = []
    for cloud in clouds:
        face = cloud[np.abs(cloud[:, 2] - top_z) <= tolerance_m]
        if len(face) >= 24:
            tops.append(face)
    if not tops:
        return None
    top = np.concatenate(tops)
    xy = np.ascontiguousarray(top[:, :2], dtype=np.float32)
    center, (width, height), angle = cv2.minAreaRect(xy)
    support = min(width, height) / edge_m
    if support < .71 or max(width, height) > 1.18 * edge_m:
        return None
    yaw = cube_axis_near(np.deg2rad(angle), 0.)
    center_m = np.r_[center, np.median(top[:, 2]) - edge_m / 2]
    return CubePose(center_m=center_m, yaw_rad=float(yaw), support=float(support))
