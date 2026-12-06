#!/usr/bin/env python3
"""Independently verify saved continuous-gripper candidates and serialization.

Dataset verification uses a vectorized temporal weight matrix and SVD
projection of mean rotation matrices, independently from the generator.
Small property checks also call the actual smoothing functions at boundaries.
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


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(time, valid, sigma, gap):
    differences = time[:, None] - time[None, :]
    breaks = np.r_[True, ~valid[:-1] | ~valid[1:] | (np.diff(time) > gap)]
    segment = np.cumsum(breaks)
    support = (valid[:, None] & valid[None, :]
               & (segment[:, None] == segment[None, :])
               & (np.abs(differences) <= 3 * sigma + 1e-12))
    raw = np.exp(-0.5 * np.square(differences / sigma)) * support
    sums = raw.sum(axis=1)
    out = np.divide(raw, sums[:, None], out=np.zeros_like(raw), where=sums[:, None] > 0)
    return out


def reference_pose(time, original, valid, sigma, gap):
    w = weights(time, valid, sigma, gap)
    filled = np.where(valid[:, None, None], original, 0)
    means = np.einsum("ij,jkl->ikl", w, filled[:, :3, :3])
    out = np.full_like(original, np.nan)
    out[valid] = np.eye(4)
    for i in np.flatnonzero(valid):
        u, _, vt = np.linalg.svd(means[i])
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(u @ vt)
        out[i, :3, :3] = u @ correction @ vt
    out[valid, :3, 3] = (w @ filled[:, :3, 3])[valid]
    return out


def boundary_checks():
    # The expected behavior is analytical; do not duplicate the filter to
    # obtain expected answers for these tests.
    from make_continuous_gripper_trajectories import smooth_pose, smooth_scalar

    time = np.array([0.0, 0.033, 0.1, 0.233, 0.3])
    constant = np.repeat(np.eye(4)[None], len(time), axis=0)
    constant[:, :3, :3] = Rotation.from_euler("xyz", [37, -21, 115], degrees=True).as_matrix()
    constant[:, :3, 3] = [0.3, -0.2, 0.5]
    valid = np.ones(len(time), bool)
    np.testing.assert_allclose(smooth_pose(time, constant, valid, 0.1, 0.2), constant, atol=1e-12)
    np.testing.assert_allclose(smooth_scalar(time, np.full(len(time), 0.37), valid, 0.1, 0.2), 0.37, atol=1e-12)

    time = np.array([0.0, 0.1, 0.2])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("z", np.array([179, 180, -179])[:, None], degrees=True).as_matrix()
    result = smooth_pose(time, poses, np.ones(3, bool), 0.2, 0.3)
    expected_center = np.diag([-1.0, -1.0, 1.0])
    np.testing.assert_allclose(result[1, :3, :3], expected_center, atol=1e-12)
    # Every result remains near pi, avoiding the incorrect Euler-average zero.
    assert (np.abs(np.rad2deg(np.arctan2(result[:, 1, 0], result[:, 0, 0]))) > 179).all()

    time = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.8, 0.85])
    valid = np.array([True, True, False, True, True, True, True])
    poses = np.repeat(np.eye(4)[None], len(time), axis=0)
    poses[:, 0, 3] = [0, 0, 999, 10, 10, 20, 20]
    poses[:, :3, :3] = Rotation.from_euler("z", np.array([10, 10, -120, 70, 70, 150, 150])[:, None], degrees=True).as_matrix()
    poses[2] = np.nan
    values = np.array([0, 0, np.nan, 0.5, 0.5, 1, 1])
    # The deliberately wide kernel would mix every group if segmentation were
    # absent. The invalid row and the 0.6-second gap must isolate each group.
    np.testing.assert_allclose(smooth_pose(time, poses, valid, 1.0, 0.2), poses, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(smooth_scalar(time, values, valid, 1.0, 0.2), values, atol=1e-12, equal_nan=True)

    time = np.array([0.0])
    pose = constant[:1].copy()
    np.testing.assert_allclose(smooth_pose(time, pose, np.array([True]), 0.1, 0.2), pose, atol=1e-12)
    assert np.isnan(smooth_pose(time, pose, np.array([False]), 0.1, 0.2)).all()
    assert np.isnan(smooth_scalar(time, np.array([0.37]), np.array([False]), 0.1, 0.2)).all()
    return ["constant pose/aperture on irregular timestamps including endpoints",
            "symmetric +179/+180/-179 degree rotations average to pi rather than zero",
            "invalid sample and large timestamp gap isolate otherwise overlapping kernels",
            "singleton pose preserved and invalid-only segment remains NaN"]


def adjacent_motion(pose, valid):
    step = np.full(len(pose), np.nan)
    angle = step.copy()
    ids = np.flatnonzero(valid[:-1] & valid[1:]) + 1
    step[ids] = np.linalg.norm(pose[ids, :3, 3] - pose[ids - 1, :3, 3], axis=1)
    relative = pose[ids - 1, :3, :3].transpose(0, 2, 1) @ pose[ids, :3, :3]
    sine = np.linalg.norm(np.c_[relative[:, 2, 1] - relative[:, 1, 2],
                               relative[:, 0, 2] - relative[:, 2, 0],
                               relative[:, 1, 0] - relative[:, 0, 1]], axis=1) / 2
    cosine = (np.trace(relative, axis1=1, axis2=2) - 1) / 2
    angle[ids] = np.rad2deg(np.arctan2(sine, cosine))
    return step, angle


def compare_statistics(actual, values):
    good = np.asarray(values)[np.isfinite(values)]
    if not len(good):
        assert actual is None
        return
    expected = dict(median=float(np.median(good)), p95=float(np.percentile(good, 95)), maximum=float(good.max()))
    assert set(actual) == set(expected)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-10)


def assert_serialized(row, i, d):
    """Check CSV (string values) and JSON (typed values) by expected semantics."""
    assert int(row["frame_index"]) == int(d["frame_index"][i])
    assert int(row["zed_image_timestamp_ns"]) == int(d["zed_image_timestamp_ns"][i])
    assert str(row["valid"]).lower() == str(bool(d["valid"][i])).lower()
    for key in ("aperture_valid", "action_valid"):
        assert str(row[key]).lower() == str(bool(d[key][i])).lower()
    numerical = {"time_s": d["time_s"][i], **dict(zip(("x_m", "y_m", "z_m"), d["T_camera_gripper"][i, :3, 3])),
                 **dict(zip(("roll_unwrapped_rad", "pitch_unwrapped_rad", "yaw_unwrapped_rad"), d["rpy_xyz_unwrapped_rad"][i])),
                 **dict(zip(("qx", "qy", "qz", "qw"), d["quaternion_xyzw"][i])),
                 "gripper_open_fraction": d["gripper_open_fraction"][i],
                 "gripper_closure_fraction": d["gripper_closure_fraction"][i]}
    for key, expected in numerical.items():
        if np.isfinite(expected):
            np.testing.assert_allclose(float(row[key]), expected, rtol=1e-12, atol=1e-12)
        else:
            assert row[key] in (None, "")
    assert int(row["grasp_state_binary"]) == int(d["grasp_state_binary"][i])
    assert row["raw_position_source"] == str(d["raw_position_source"][i])


def check_episode(ep, out, refs):
    source_path = ep / "sapiens2_depth_fused_actions.npz"
    candidate_path = out / "robot_trajectory_continuous.npz"
    f, c = load(source_path), load(candidate_path)
    metadata = json.loads(str(c["metadata_json"]))
    assert metadata["source_sha256"] == digest(source_path)
    for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s", "camera_matrix"):
        np.testing.assert_array_equal(c[key], f[key])
    assert (np.diff(c["zed_image_timestamp_ns"]) > 0).all()
    valid = f["valid"] & np.isfinite(f["T_camera_gripper"]).all(axis=(1, 2))
    aperture_valid = f["grasp_valid"] & np.isfinite(f["pinch_ratio"])
    np.testing.assert_array_equal(c["valid"], valid)
    np.testing.assert_array_equal(c["aperture_valid"], aperture_valid)
    np.testing.assert_array_equal(c["action_valid"], valid & aperture_valid)
    np.testing.assert_array_equal(c["grasp_state_binary"], f["grasp_state"])
    np.testing.assert_array_equal(c["raw_position_source"], f["position_source"])
    np.testing.assert_array_equal(c["T_camera_gripper_raw"], f["T_camera_gripper"])
    np.testing.assert_array_equal(c["hand_pinch_distance_m"], f["pinch_distance_m"])
    np.testing.assert_array_equal(c["hand_pinch_ratio"], f["pinch_ratio"])
    np.testing.assert_allclose([metadata["observed_low"], metadata["observed_high"]], refs, rtol=0, atol=1e-14)
    sigma, gap, time = metadata["sigma_s"], metadata["max_gap_s"], c["time_s"]
    expected = reference_pose(time, f["T_camera_gripper"], valid, sigma, gap)
    pose = c["T_camera_gripper"]
    np.testing.assert_allclose(pose, expected, atol=1e-11, rtol=0, equal_nan=True)
    r = pose[valid, :3, :3]
    np.testing.assert_allclose(r.transpose(0, 2, 1) @ r, np.broadcast_to(np.eye(3), r.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(r), 1.0, atol=1e-12)
    np.testing.assert_allclose(pose[valid, 3], np.tile([0, 0, 0, 1], (valid.sum(), 1)), atol=0)
    np.testing.assert_allclose(Rotation.from_quat(c["quaternion_xyzw"][valid]).as_matrix(), r, atol=1e-12)
    for key in ("rpy_xyz_rad", "rpy_xyz_unwrapped_rad"):
        np.testing.assert_allclose(Rotation.from_euler("xyz", c[key][valid]).as_matrix(), r, atol=1e-12)
    raw_rotation = f["T_camera_gripper"][valid, :3, :3]
    for key in ("rpy_raw_xyz_rad", "rpy_raw_xyz_unwrapped_rad"):
        np.testing.assert_allclose(Rotation.from_euler("xyz", c[key][valid]).as_matrix(), raw_rotation, atol=1e-12)
    pair = valid[:-1] & valid[1:] & (np.diff(time) <= gap)
    assert (np.sum(c["quaternion_xyzw"][:-1] * c["quaternion_xyzw"][1:], axis=1)[pair] >= -1e-12).all()
    opening_raw = np.full(len(time), np.nan)
    opening_raw[aperture_valid] = np.clip((f["pinch_ratio"][aperture_valid] - refs[0]) / (refs[1] - refs[0]), 0, 1)
    expected_open = weights(time, aperture_valid, sigma, gap) @ np.nan_to_num(opening_raw)
    expected_open[~aperture_valid] = np.nan
    np.testing.assert_allclose(c["gripper_open_fraction_raw"], opening_raw, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(c["gripper_open_fraction"], expected_open, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(c["gripper_closure_fraction"], 1 - expected_open, atol=1e-12, equal_nan=True)
    assert ((c["gripper_open_fraction"][aperture_valid] >= 0) & (c["gripper_open_fraction"][aperture_valid] <= 1)).all()
    action = c["action_valid"]
    a7, a10 = c["action_camera_xyz_rpy_closure"], c["action_camera_10d_closure"]
    np.testing.assert_allclose(a7[action, :3], pose[action, :3, 3], atol=0)
    np.testing.assert_allclose(a10[action, :3], pose[action, :3, 3], atol=0)
    np.testing.assert_allclose(a7[action, 3:6], c["rpy_xyz_unwrapped_rad"][action], atol=0)
    np.testing.assert_allclose(a10[action, 3:9], pose[action, :3, :2].reshape(-1, 6), atol=0)
    np.testing.assert_allclose(a7[action, 6], c["gripper_closure_fraction"][action], atol=0)
    np.testing.assert_allclose(a10[action, 9], c["gripper_closure_fraction"][action], atol=0)
    assert np.isnan(a7[~action]).all() and np.isnan(a10[~action]).all()
    first = np.flatnonzero(valid)[0]
    np.testing.assert_allclose(c["T_first_gripper"][valid], np.linalg.inv(pose[first]) @ pose[valid], atol=1e-12)
    dt = np.r_[np.nan, np.diff(f["zed_image_timestamp_ns"]) * 1e-9]
    np.testing.assert_allclose(c["delta_time_s"], dt, rtol=0, atol=2e-15, equal_nan=True)
    motion_valid = np.r_[False, valid[:-1] & valid[1:]] & (dt > 0) & (dt <= gap)
    np.testing.assert_array_equal(c["step_valid"], motion_valid)
    raw_step, raw_angle = adjacent_motion(f["T_camera_gripper"], valid)
    new_step, new_angle = adjacent_motion(pose, valid)
    for key, expected_steps in (("translation_step_raw_m", raw_step), ("translation_step_m", new_step),
                                ("rotation_step_raw_deg", raw_angle), ("rotation_step_deg", new_angle)):
        np.testing.assert_allclose(c[key], expected_steps, rtol=1e-10, atol=1e-10, equal_nan=True)
    speed_values = {}
    for key, steps in (("translation_speed_raw_m_s", raw_step), ("translation_speed_m_s", new_step),
                       ("angular_speed_raw_deg_s", raw_angle), ("angular_speed_deg_s", new_angle)):
        speed = np.full(len(time), np.nan)
        speed[motion_valid] = steps[motion_valid] / dt[motion_valid]
        np.testing.assert_allclose(c[key], speed, rtol=1e-10, atol=1e-9, equal_nan=True)
        speed_values[key] = speed
    summary = json.loads((out / "summary.json").read_text())
    for key, values in (("raw_translation_step_mm", raw_step * 1000), ("new_translation_step_mm", new_step * 1000),
                        ("raw_rotation_step_deg", raw_angle), ("new_rotation_step_deg", new_angle),
                        ("raw_translation_speed_m_s", speed_values["translation_speed_raw_m_s"]),
                        ("new_translation_speed_m_s", speed_values["translation_speed_m_s"]),
                        ("raw_angular_speed_deg_s", speed_values["angular_speed_raw_deg_s"]),
                        ("new_angular_speed_deg_s", speed_values["angular_speed_deg_s"])):
        compare_statistics(summary[key], values)
    maximum_index = int(np.nanargmax(new_step))
    peak = summary["largest_new_translation_step"]
    assert peak["frame_index"] == int(f["frame_index"][maximum_index])
    np.testing.assert_allclose(peak["dt_s"], dt[maximum_index], rtol=0, atol=2e-15)
    np.testing.assert_allclose([peak["raw_mm"], peak["new_mm"]],
                               [raw_step[maximum_index] * 1000, new_step[maximum_index] * 1000], atol=1e-12)
    with (out / "robot_trajectory_continuous.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    json_data = json.loads((out / "robot_trajectory_continuous.json").read_text())
    assert json_data["metadata"] == metadata
    assert len(csv_rows) == len(json_data["frames"]) == len(time)
    for i, (csv_row, json_row) in enumerate(zip(csv_rows, json_data["frames"])):
        assert_serialized(csv_row, i, c)
        assert_serialized(json_row, i, c)
    return dict(episode=ep.name, frames=len(time), status="passed",
                pose_valid_frames=int(valid.sum()), action_valid_frames=int(action.sum()),
                independent_svd_max_matrix_abs_error=float(np.nanmax(abs(pose - expected))),
                independent_aperture_max_abs_error=float(np.nanmax(abs(c["gripper_open_fraction"] - expected_open))),
                continuous_intermediate_opening_frames=int(np.sum((expected_open > 0) & (expected_open < 1))),
                maximum_translation_speed_raw_m_s=float(np.nanmax(speed_values["translation_speed_raw_m_s"])),
                maximum_translation_speed_new_m_s=float(np.nanmax(speed_values["translation_speed_m_s"])),
                largest_new_translation_step=peak,
                raw_source_sha256=digest(source_path), candidate_sha256=digest(candidate_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "new_data/sapiens2_continuous_gripper")
    args = parser.parse_args()
    properties = boundary_checks()
    episodes = sorted(p.parent for p in args.data_root.glob("episode_*/sapiens2_depth_fused_actions.npz"))
    assert episodes
    inputs = [load(ep / "sapiens2_depth_fused_actions.npz") for ep in episodes]
    pooled = np.concatenate([f["pinch_ratio"][f["grasp_valid"] & np.isfinite(f["pinch_ratio"])] for f in inputs])
    refs = np.percentile(pooled, [5, 95])
    reports = [check_episode(ep, args.candidate_root / ep.name, refs) for ep in episodes]
    audit_path = args.data_root / "gripper_transition_diagnostics/audit.json"
    audit = json.loads(audit_path.read_text())
    checked_sources = 0
    for entry in audit["episodes"]:
        for source in entry["source_files"]:
            path = Path(source["path"])
            assert path.stat().st_size == source["bytes"] and digest(path) == source["sha256"]
            checked_sources += 1
    report = dict(status="passed", total_frames=sum(r["frames"] for r in reports),
                  reference_method="Independent dense temporal weights; chordal rotation mean via SVD projection onto SO(3)",
                  opening_reference_ratio=refs.tolist(), original_files_unchanged=checked_sources,
                  smoothing_boundary_checks=properties,
                  checks=["frame/timestamp/intrinsic alignment", "independent position/rotation/aperture recomputation",
                          "rotation determinant/orthogonality", "quaternion signs and matrix equivalence",
                          "wrapped/unwrapped Euler equivalence", "7D/10D continuous-action encoding",
                          "binary events retained", "first-frame-relative transform", "CSV/JSON/NPZ correspondence",
                          "valid/aperture_valid/action_valid explicitly serialized",
                          "timestamp-based step validity, translation/angular speeds, and summary extrema",
                          "source SHA256 unchanged from audit"], episodes=reports)
    dest = args.candidate_root / "independent_qa.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
