"""Recover red-block and bowl reset geometry from the original HEAD stereo pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry import MARKER_SIZE_M, detect, optical_points

ANGLES = np.linspace(0, 2*np.pi, 32, endpoint=False)
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)
UNIT_BOX = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1)])
COLORS = {
    "red": (((0, 150, 55), (12, 255, 255)), ((173, 150, 55), (179, 255, 255))),
    "green": (((38, 140, 55), (85, 255, 255)),),
    "bowl": (((76, 31, 61), (98, 190, 255)),),
    "lemon": (((18, 125, 85), (43, 255, 255)),),
    "grapes": (((139, 35, 24), (179, 236, 125)), ((0, 49, 24), (9, 236, 105))),
}


def contours(image, name):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in COLORS[name]:
        mask |= cv2.inRange(hsv, np.asarray(low), np.asarray(high))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel if name != "grapes" else np.ones((7, 7), np.uint8))
    blobs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted((blob for blob in blobs if cv2.contourArea(blob) >= 160),
                  key=cv2.contourArea, reverse=True)


def cloud_for(image, contour, depth, intrinsics, world_from_eye):
    mask = cv2.drawContours(np.zeros(depth.shape, np.uint8), [contour], 0, 1, -1)
    rows, cols = np.where((mask > 0) & np.isfinite(depth) & (depth > .10) & (depth < 1.6))
    if len(rows) < 100:
        return None
    stride = max(1, len(rows) // 2500)
    rows, cols = rows[::stride], cols[::stride]
    xyz = optical_points(depth, rows, cols, intrinsics, world_from_eye)
    inside = (xyz[:, 0] > -.68) & (xyz[:, 0] < .17) & (abs(xyz[:, 1] - .26) < .62) & (abs(xyz[:, 2] - .07) < .14)
    if np.count_nonzero(inside) < 100:
        return None
    return xyz[inside], image[rows[inside], cols[inside]]


def pose_views(left, right, depth, camera, stereo_pose, name):
    intrinsics = [np.asarray(camera[side]["K"]) for side in ("left", "right")]
    observations, points, colors = [], [], []
    for left_eye, right_eye, dep, primary in zip(left, right, depth, stereo_pose):
        if not np.isfinite(primary).all():
            continue
        found = [contours(img, name) for img in (left_eye, right_eye)]
        if not found[0]:
            continue
        selected = None
        for candidate in found[0]:
            selected = cloud_for(left_eye, candidate, dep, intrinsics[0], np.linalg.inv(primary))
            if selected is not None:
                break
        if selected is None:
            continue
        xyz, rgb = selected
        points.append(xyz)
        colors.append(rgb)
        if not found[1] or name not in ("red", "green", "bowl"):
            continue
        # Rectified ZED cameras share orientation and are separated along optical X.
        right_pose = primary.copy()
        right_pose[0, 3] -= camera["stereo_baseline_m"]
        for shape, eye, K in zip((candidate, found[1][0]), (primary, right_pose), intrinsics):
            pix = shape[:, 0]
            support = (pix @ DIRECTIONS.T).max(axis=0)
            observations.append((K @ eye[:3], support))
    if not points:
        return np.empty((0, 3)), np.empty((0, 3)), []
    return np.concatenate(points), np.concatenate(colors), observations


def pixel_support(points, projection):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ projection.T
    uv = homogeneous[:, :2] / homogeneous[:, 2:]
    return (uv @ DIRECTIONS.T).max(axis=0)


def box_vertices(params):
    x, y, bottom_z, edge, yaw = params
    ct, st = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[ct, st, 0], [-st, ct, 0], [0, 0, 1]])
    return UNIT_BOX @ rotation * edge + (x, y, bottom_z)


def rim_vertices(params):
    x, y, height, radius = params
    return np.column_stack((x + radius * DIRECTIONS[:, 0],
                            y + radius * DIRECTIONS[:, 1], np.full(len(DIRECTIONS), height)))


def fit_shape(points, observations, name, stacked=False):
    if len(observations) < 2:
        return None
    center = np.median(points, axis=0)
    if name == "bowl":
        starts = [[*center[:2], float(np.clip(np.quantile(points[:, 2], .95), .035, .065)), .061]]
        lower, upper = [-.67, -.24, .020, .039], [.16, .70, .088, .090]
        vertices = rim_vertices
    else:
        bottom = .050 if stacked and name == "red" else 0.
        starts = [[*center[:2], bottom, .051, yaw] for yaw in (.01, np.pi/6, np.pi/3)]
        lower, upper = [-.67, -.24, -.034, .035, -np.pi], [.16, .70, .095, .073, np.pi]
        vertices = box_vertices

    def residual(params):
        geometry = vertices(params)
        return np.concatenate([pixel_support(geometry, camera) - reference for camera, reference in observations])

    fits = [least_squares(residual, p, bounds=(lower, upper), max_nfev=55, loss="soft_l1",
                          f_scale=1.5, diff_step=1e-4) for p in starts]
    solution = min(fits, key=lambda fit: fit.cost)
    return dict(parameters=solution.x.tolist(), mean_contour_error_px=float(np.abs(solution.fun).mean()),
                rms_contour_error_px=float(np.sqrt(np.mean(solution.fun**2))),
                stereo_pairs=len(observations)//2)


def principal_extent(points):
    center = np.median(points, axis=0)
    axis = np.linalg.eigh(np.cov(points[:, :2].T))[1][:, -1]
    basis = np.stack([axis, [-axis[1], axis[0]]], axis=1)
    projected = points[:, :2] @ basis
    low, high = np.quantile(projected, [.025, .975], axis=0)
    center[:2] = (low + high) / 2 @ basis.T
    return center, float(np.arctan2(axis[1], axis[0])), high - low


def reconstruct(left, right, depth, camera):
    expected, errors = detect(zip(left, right), camera)
    n = len(expected)
    primary = expected[:, 0]
    if len(primary) < 2 or not np.isfinite(primary).all(axis=(1, 2)).any():
        raise ValueError("Primary AprilTag has no stereo observations at reset")
    result = {"tag": dict(known_edge_m=MARKER_SIZE_M, sampled_frames=n,
                          stereo_valid_frames=int(np.isfinite(primary).all(axis=(1, 2)).sum()),
                          stereo_median_error_px=float(np.nanmedian(errors[:, 0])))}
    cloud, color, views = {}, {}, {}
    for name in COLORS:
        cloud[name], color[name], views[name] = pose_views(left, right, depth, camera, primary, name)
    for important in ("red", "green", "bowl"):
        if len(cloud[important]) == 0:
            raise ValueError(f"No valid RGB-D points for {important}")
    # Estimate support from the measured elevations and lateral overlap before fitting.
    stacked = (np.linalg.norm(np.median(cloud["red"], axis=0)[:2] -
                              np.median(cloud["green"], axis=0)[:2]) < .058 and
               np.quantile(cloud["red"][:, 2], .5) - np.quantile(cloud["green"][:, 2], .65) > .036)
    result["stacked"] = bool(stacked)
    for name in COLORS:
        pts = cloud[name]
        if len(pts) == 0:
            result[name] = None
            continue
        center, yaw, extent = principal_extent(pts)
        fit = fit_shape(pts, views[name], name, stacked) if name in ("red", "green", "bowl") else None
        result[name] = dict(initial_xyz_depth_m=center.tolist(), yaw_depth_rad=yaw, horizontal_extent_m=extent.tolist(),
                            xyz_depth_p05_m=np.quantile(pts, .05, axis=0).tolist(),
                            xyz_depth_p95_m=np.quantile(pts, .95, axis=0).tolist(),
                            fit=fit, observed_points=len(pts), color_rgb=np.median(color[name], axis=0).astype(int).tolist())
    red_fit = result["red"]["fit"]
    if red_fit is not None:
        red_bottom = red_fit["parameters"][2]
        support_distance = np.linalg.norm(np.asarray(red_fit["parameters"][:2]) -
                                          np.asarray(result["green"]["initial_xyz_depth_m"][:2]))
        # The visible green side can have a biased depth elevation when the
        # red cube occludes its top. Stereo silhouette height supplies a
        # second independent observation of the raised placement.
        elevated = red_bottom > .033 and support_distance < .058 and red_fit["mean_contour_error_px"] < 3.
        result["stacked"] = bool(result["stacked"] or elevated)
        result["support_evidence"] = dict(red_bottom_m=red_bottom, green_visible_center_distance_m=support_distance,
                                          stereo_silhouette_height_supports_stack=bool(elevated))
    first_valid = np.flatnonzero(np.isfinite(primary).all(axis=(1, 2)))[0]
    result["camera"] = dict(K=camera["left"]["K"], T_marker_camera=np.linalg.inv(primary[first_valid]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    inventory = json.loads(args.inventory.read_text())["episodes"]
    if args.samples is not None:
        npz = np.load(args.samples)
        result = {}
        for key in npz.files:
            if not key.endswith("_name"):
                continue
            i, ep = key.split("_")[0], str(npz[key])
            camera = inventory[ep]["metadata"]["cameras"]["head"]
            rgbd = [npz[f"{i}_head_{suffix}"] for suffix in ("left_rgb", "right_rgb", "depth_m")]
            result[ep] = reconstruct(*rgbd, camera)
    else:
        import h5py

        ep = args.capture.parent.name
        camera = inventory[ep]["metadata"]["cameras"]["head"]
        with h5py.File(args.capture, "r") as file:
            data = [file["data/head_" + suffix][[0, 2, 4, 6, 8, 10]]
                    for suffix in ("left_rgb", "right_rgb", "depth_m")]
        result = reconstruct(*data, camera)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
