#!/usr/bin/env python3
"""Robust RGB-D alignment of the saved WiLoR MANO reconstruction.

This is an intentionally conservative offline optimizer.  WiLoR's MANO
articulation (global orientation, hand pose and shape) is kept fixed.  The
only fitted variable per frame is a global translation along the optical ray
through the WiLoR virtual gripper centre.  The scalar translation is estimated
from robust depth residuals at projected MANO mesh vertices.  Moving along that
ray preserves the WiLoR virtual-gripper-centre 2-D projection while correcting the monocular depth
 scale.  A short Savitzky--Golay filter is exported as a second trajectory; the
unfiltered result is retained for auditing.

The script never sends robot commands and never edits source episodes.  It
expects the official WiLoR NPZ generated in ``work_v6`` and writes a separate
``wilor_rgbd_mano`` tree.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "our_data/20261023/work_v6/episodes"
DEFAULT_OUTPUT = ROOT / "our_data/20261023/wilor_rgbd_mano"
EPISODES = (
    "episode_20261023_174416_266780_b13ac5",
    "episode_20261023_174433_555011_78cef7",
)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def safe(value):
    if isinstance(value, np.ndarray):
        return [safe(x) for x in value.tolist()]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, list):
        return [safe(x) for x in value]
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    return value


def project(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = xyz[..., :2] / xyz[..., 2:3]
    uv = uv * np.asarray([K[0, 0], K[1, 1]]) + np.asarray([K[0, 2], K[1, 2]])
    uv[~np.isfinite(uv)] = np.nan
    return uv


def sample_patch(depth: np.ndarray, u: float, v: float) -> tuple[float, float, int]:
    """Return median Z, MAD and number of valid samples in a 3x3 patch."""
    x, y = int(round(float(u))), int(round(float(v)))
    if x < 1 or y < 1 or x >= depth.shape[1] - 1 or y >= depth.shape[0] - 1:
        return np.nan, np.nan, 0
    z = depth[y - 1:y + 2, x - 1:x + 2]
    z = z[np.isfinite(z) & (z > 0.2) & (z < 3.0)]
    if z.size < 3:
        return np.nan, np.nan, int(z.size)
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    return med, mad, int(z.size)


def depth_observations(vertices: np.ndarray, depth: np.ndarray, K: np.ndarray,
                       max_residual: float = 0.18) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect robust RGB-D residual observations for one MANO mesh.

    A depth sample is retained only when it is close enough to the predicted
    MANO surface to reject table/background and very distant objects.  A second
    robust MAD gate removes the remaining occluding-object mode.
    """
    uv = project(vertices, K)
    rows = []
    for j, (point, pixel) in enumerate(zip(vertices, uv)):
        if not np.isfinite(point).all() or point[2] <= 0.2 or not np.isfinite(pixel).all():
            continue
        z, mad, count = sample_patch(depth, pixel[0], pixel[1])
        if not np.isfinite(z) or abs(z - float(point[2])) > max_residual:
            continue
        # A high local MAD is usually an edge between the fingers and the
        # object.  Keep low-support samples, but give them a lower weight.
        weight = 1.0 / max(0.004, 0.004 + 3.0 * mad)
        weight *= min(1.0, count / 6.0)
        rows.append((j, z, mad, weight))
    if len(rows) < 12:
        return (np.empty(0, np.int32), np.empty(0), np.empty(0))
    values = np.asarray([r[1] - vertices[r[0], 2] for r in rows], float)
    # The foreground hand mode is compact.  Iterative MAD gating keeps a
    # surface at a different depth from dominating when fingers occlude an
    # object; the fallback leaves all samples for a genuinely broad mode.
    centre = float(np.median(values))
    mad = float(np.median(np.abs(values - centre)))
    radius = max(0.025, 3.0 * mad)
    keep = np.abs(values - centre) <= radius
    if int(keep.sum()) < 12:
        keep[:] = True
    rows = [r for r, ok in zip(rows, keep) if ok]
    return (np.asarray([r[0] for r in rows], np.int32),
            np.asarray([r[1] for r in rows], float),
            np.asarray([r[3] for r in rows], float))


def optimize_depth_shift(vertices: np.ndarray, indices: np.ndarray, observed: np.ndarray,
                         weights: np.ndarray, limit: float = 0.16) -> tuple[float, float]:
    """Fit a scalar optical-Z shift with robust loss and a weak zero prior."""
    if not len(indices):
        return 0.0, 0.0
    predicted = vertices[indices, 2].astype(float)
    # Pixel-aligned MANO has a known weak monocular scale prior.  The 12 cm
    # prior prevents an accidental object surface from becoming a large jump.
    def residual(q):
        dz = float(q[0])
        data = (observed - predicted - dz) / 0.025
        data = data * np.sqrt(np.maximum(weights, 1e-3) / np.max(weights))
        return np.r_[data, dz / 0.12]
    result = least_squares(residual, np.zeros(1), bounds=(-limit, limit), loss="soft_l1", f_scale=1.0)
    dz = float(result.x[0])
    residual_abs = np.abs(observed - predicted - dz)
    confidence = float(np.clip(np.median(np.exp(-residual_abs / 0.04)) * min(1.0, len(indices) / 80.0), 0., 1.))
    return dz, confidence


def smooth_series(raw: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = raw.copy()
    good = np.asarray(valid, bool) & np.isfinite(raw)
    if good.sum() < 5:
        return out
    ids = np.arange(len(raw))
    filled = np.interp(ids, ids[good], raw[good])
    window = min(9, len(raw) if len(raw) % 2 else len(raw) - 1)
    if window < 5:
        return out
    filtered = savgol_filter(filled, window_length=window, polyorder=2, mode="interp")
    # Preserve rejected frames as zero correction and clamp filter overshoot.
    filtered = np.clip(filtered, np.nanmin(raw[good]) - .015, np.nanmax(raw[good]) + .015)
    out[good] = filtered[good]
    return out


def pose_actions(transforms: np.ndarray, grasp: np.ndarray, valid: np.ndarray):
    n = len(valid)
    a10 = np.full((n, 10), np.nan)
    a7 = np.full((n, 7), np.nan)
    q = np.full((n, 4), np.nan)
    for i in np.flatnonzero(valid):
        a10[i, :3] = transforms[i, :3, 3]
        a10[i, 3:9] = transforms[i, :3, :2].reshape(-1)
        a10[i, 9] = grasp[i]
        a7[i, :3] = transforms[i, :3, 3]
        a7[i, 3:6] = Rotation.from_matrix(transforms[i, :3, :3]).as_euler("xyz")
        a7[i, 6] = grasp[i]
        q[i] = Rotation.from_matrix(transforms[i, :3, :3]).as_quat()
    return a10, a7, q


def process_episode(source_ep: Path, output_ep: Path) -> dict:
    wilor_path = source_ep / "hand_pose_wilor_official.npz"
    actions_path = source_ep / "wilor_robot_actions.npz"
    wilor = load_npz(wilor_path)
    original = load_npz(actions_path)
    slot = 0 if str(wilor.get("operation_hand", "left")) == "left" else 1
    xyz = wilor["keypoints_camera_m"][:, slot].astype(float)
    vertices = wilor["vertices_camera_m"][:, slot].astype(float)
    K = np.asarray(wilor["camera_matrix"], float)
    n = len(xyz)
    valid = np.asarray(original["valid"], bool) & np.asarray(wilor["output_present"][:, slot], bool)
    raw_dz = np.full(n, np.nan)
    confidence = np.zeros(n, float)
    support = np.zeros(n, np.int32)
    robust_mad = np.full(n, np.nan)
    for i, frame_path in enumerate(sorted((source_ep / "frames").glob("*.npz"))):
        if not valid[i]:
            continue
        with np.load(frame_path, allow_pickle=False) as frame:
            depth = np.asarray(frame["zed_depth_m"], np.float32)
        ids, observed, weights = depth_observations(vertices[i], depth, K)
        support[i] = len(ids)
        if len(ids):
            residual = observed - vertices[i, ids, 2]
            robust_mad[i] = float(np.median(np.abs(residual - np.median(residual))))
        raw_dz[i], confidence[i] = optimize_depth_shift(vertices[i], ids, observed, weights)
    raw_dz[~np.isfinite(raw_dz)] = 0.0
    smooth_dz = smooth_series(raw_dz, valid & (support >= 12))
    # Keep the centre on its original optical ray.  This makes the 2-D
    # projection invariant to the fitted depth shift.
    centre = ((xyz[:, 0] + xyz[:, 1]) * 0.5)
    ray = centre / np.maximum(centre[:, 2:3], 1e-6)
    raw_shift = ray * raw_dz[:, None]
    smooth_shift = ray * smooth_dz[:, None]
    key_raw = xyz + raw_shift[:, None, :]
    key_smooth = xyz + smooth_shift[:, None, :]
    vert_raw = vertices + raw_shift[:, None, :]
    vert_smooth = vertices + smooth_shift[:, None, :]
    pose_raw = np.asarray(original["T_camera_gripper"], float).copy()
    pose_smooth = pose_raw.copy()
    pose_raw[:, :3, 3] += raw_shift
    pose_smooth[:, :3, 3] += smooth_shift
    a10_raw, a7_raw, q_raw = pose_actions(pose_raw, original["grasp_state"], valid)
    a10_smooth, a7_smooth, q_smooth = pose_actions(pose_smooth, original["grasp_state"], valid)
    output_ep.mkdir(parents=True, exist_ok=True)
    metadata = {
        "method": "WiLoR ViT-H/16 MANO + robust RGB-D mesh depth alignment",
        "source": str(source_ep.resolve()),
        "source_wilor_sha256": hashlib.sha256(wilor_path.read_bytes()).hexdigest(),
        "source_actions_sha256": hashlib.sha256(actions_path.read_bytes()).hexdigest(),
        "coordinates": "ZED left optical frame; X right, Y down, Z forward; metres",
        "hand": str(wilor.get("operation_hand", "left")),
        "optimization_variables": ["global optical-ray translation dz per frame"],
        "fixed_variables": ["MANO global orientation", "MANO 15-joint hand pose", "MANO shape betas"],
        "depth_observation": "3x3 median Z at projected MANO vertices, valid 0.2-3.0m, residual gate 0.18m, iterative MAD gate",
        "objective": "soft_l1(mesh_depth - (MANO_vertex_z + dz)) / 25mm + dz / 120mm prior",
        "ray_translation": "dx,dy,dz = dz * (gripper_center / gripper_center_z), preserving the WiLoR virtual-gripper-centre 2D projection",
        "smoothing": "Savitzky-Golay window 9, polynomial 2 on dz; raw and smoothed retained",
        "actual_robot_commands_sent": False,
        "robot_base_calibrated": False,
        "frames": int(n),
        "episode": source_ep.name,
    }
    data = {
        "frame_index": original["frame_index"], "timestamp_unix_ns": original["timestamp_unix_ns"],
        "zed_image_timestamp_ns": original["zed_image_timestamp_ns"], "camera_matrix": K,
        "valid": valid, "output_present": original["output_present"], "grasp_state": original["grasp_state"],
        "gripper_open_fraction": original.get("gripper_open_fraction", 1 - original["grasp_state"]),
        "keypoints_wilor_camera_m": xyz, "vertices_wilor_camera_m": vertices,
        "keypoints_rgbd_mano_camera_m_raw": key_raw, "keypoints_rgbd_mano_camera_m_smoothed": key_smooth,
        "vertices_rgbd_mano_camera_m_raw": vert_raw, "vertices_rgbd_mano_camera_m_smoothed": vert_smooth,
        "T_camera_gripper_rgbd_mano_raw": pose_raw, "T_camera_gripper_rgbd_mano_smoothed": pose_smooth,
        "action_camera_10d_rgbd_mano_raw": a10_raw, "action_camera_10d_rgbd_mano_smoothed": a10_smooth,
        "action_camera_xyz_rpy_grasp_rgbd_mano_raw": a7_raw, "action_camera_xyz_rpy_grasp_rgbd_mano_smoothed": a7_smooth,
        "quaternion_xyzw_rgbd_mano_raw": q_raw, "quaternion_xyzw_rgbd_mano_smoothed": q_smooth,
        "depth_shift_z_m_raw": raw_dz, "depth_shift_z_m_smoothed": smooth_dz,
        "translation_shift_camera_m_raw": raw_shift, "translation_shift_camera_m_smoothed": smooth_shift,
        "depth_support_vertices": support, "depth_robust_mad_m": robust_mad,
        "optimization_confidence": confidence,
        "metadata_json": np.asarray(json.dumps(metadata)),
    }
    np.savez_compressed(output_ep / "wilor_rgbd_mano_actions.npz", **data)
    rows = []
    for i in range(n):
        rows.append({
            "frame_index": int(data["frame_index"][i]), "valid": bool(valid[i]),
            "grasp_state": int(data["grasp_state"][i]), "depth_support_vertices": int(support[i]),
            "confidence": float(confidence[i]), "depth_shift_z_m_raw": float(raw_dz[i]),
            "depth_shift_z_m_smoothed": float(smooth_dz[i]),
            "x_m": float(pose_smooth[i, 0, 3]), "y_m": float(pose_smooth[i, 1, 3]),
            "z_m": float(pose_smooth[i, 2, 3]),
        })
    (output_ep / "wilor_rgbd_mano_actions.json").write_text(json.dumps({"metadata": safe(metadata), "frames": rows}, indent=2) + "\n")
    with (output_ep / "wilor_rgbd_mano_actions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = dict(metadata,
        valid_frames=int(valid.sum()), depth_aligned_frames=int(np.sum(support >= 12)),
        median_depth_shift_m=float(np.median(smooth_dz[valid])) if valid.any() else None,
        p05_p95_depth_shift_m=[float(x) for x in np.percentile(smooth_dz[valid], [5, 95])] if valid.any() else [None, None],
        max_raw_step_m=float(np.max(np.linalg.norm(np.diff(key_raw[:, 0], axis=0), axis=1))) if n > 1 else 0.,
        max_smoothed_step_m=float(np.max(np.linalg.norm(np.diff(key_smooth[:, 0], axis=0), axis=1))) if n > 1 else 0.,
        output_npz="wilor_rgbd_mano_actions.npz", output_csv="wilor_rgbd_mano_actions.csv")
    (output_ep / "processing_report.json").write_text(json.dumps(safe(summary), indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episode", action="append", help="episode directory name; repeatable")
    args = parser.parse_args()
    names = args.episode or EPISODES
    summaries = []
    for name in names:
        source = args.source_root / name
        if not (source / "hand_pose_wilor_official.npz").is_file():
            raise FileNotFoundError(source / "hand_pose_wilor_official.npz")
        summaries.append(process_episode(source, args.output_root / "episodes" / name))
        print(json.dumps({k: summaries[-1][k] for k in ("episode" if "episode" in summaries[-1] else "hand", "frames", "valid_frames", "depth_aligned_frames")}, ensure_ascii=False), flush=True)
    report = {"method": "WiLoR + RGB-D MANO robust global translation", "episodes": summaries,
              "total_frames": int(sum(s["frames"] for s in summaries)), "actual_robot_commands_sent": False}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "processing_report.json").write_text(json.dumps(safe(report), indent=2) + "\n")


if __name__ == "__main__":
    main()
