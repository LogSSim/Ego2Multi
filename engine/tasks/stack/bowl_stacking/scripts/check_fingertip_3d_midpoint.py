#!/usr/bin/env python3
"""Independently verify fingertip-depth backprojection and 3D averaging.

This verifier reads original captures and never imports the extraction or
sampling implementation. Numerical validity does not certify surface identity
or true grasp-center accuracy.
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
METHODS = ("baseline", "center", "patch")
FINGERS = ("thumb", "index")


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_reference(depth, uv, valid_2d, intrinsic):
    """Scalar nearest-even pixel and independent full 7x7 depth reference."""
    out = dict(pixel=np.array([-1, -1]), center=np.nan, center_valid=False,
               patch=np.nan, patch_valid=False, count=0, span=np.nan, mad=np.nan,
               center_xyz=np.full(3, np.nan), patch_xyz=np.full(3, np.nan),
               center_status="invalid_2d", patch_status="invalid_2d")
    if not valid_2d or not np.isfinite(uv).all():
        return out
    x, y = int(round(float(uv[0]))), int(round(float(uv[1])))
    out["pixel"] = np.array([x, y])
    h, w = depth.shape
    if not (0 <= x < w and 0 <= y < h):
        out["center_status"] = out["patch_status"] = "image_border"
        return out
    center = float(depth[y, x])
    if np.isfinite(center) and 0.2 < center < 3.0:
        out["center"] = center
        out["center_valid"] = True
        out["center_status"] = "center_depth_pass"
    else:
        out["center_status"] = "invalid_center_depth"
    ray = np.linalg.solve(intrinsic, np.array([float(uv[0]), float(uv[1]), 1]))
    if out["center_valid"]:
        out["center_xyz"] = ray * center
    if not (3 <= x < w - 3 and 3 <= y < h - 3):
        out["patch_status"] = "image_border"
        return out
    values = depth[y - 3:y + 4, x - 3:x + 4].reshape(-1)
    values = values[np.isfinite(values) & (values > 0.2) & (values < 3.0)]
    out["count"] = int(len(values))
    if len(values):
        lo, hi = np.quantile(values, [0.1, 0.9])
        out["span"] = float(hi - lo)
        median = float(np.median(values))
        out["mad"] = float(np.median(np.abs(values - median)))
    if len(values) < 20:
        out["patch_status"] = "insufficient_depth"
    elif out["span"] > 0.04:
        out["patch_status"] = "depth_discontinuity"
    else:
        out["patch_valid"] = True
        out["patch_status"] = "local_depth_pass"
        out["patch"] = median
        out["patch_xyz"] = ray * median
    return out


def smoothing_reference(time, xyz, valid, sigma, max_gap):
    """Dense normalized Gaussian; support is independently segmented."""
    valid = np.asarray(valid, bool)
    diff = time[:, None] - time[None, :]
    boundaries = np.r_[True, ~valid[:-1] | ~valid[1:] | (np.diff(time) > max_gap)]
    segment = np.cumsum(boundaries)
    support = (valid[:, None] & valid[None, :] & (segment[:, None] == segment[None, :])
               & (np.abs(diff) <= 3 * sigma + 1e-12))
    weight = np.exp(-0.5 * (diff / sigma) ** 2) * support
    row_sum = weight.sum(axis=1)
    normalized = np.divide(weight, row_sum[:, None], out=np.zeros_like(weight), where=row_sum[:, None] > 0)
    result = normalized @ np.where(valid[:, None], xyz, 0)
    result[~valid] = np.nan
    return result


def check_projected(xyz, uv, intrinsic, valid):
    assert np.isnan(xyz[~valid]).all()
    assert np.isfinite(xyz[valid]).all()
    camera = xyz[valid] @ intrinsic.T
    projected = camera[:, :2] / camera[:, 2, None]
    np.testing.assert_allclose(projected, uv[valid], rtol=0, atol=1e-9)
    return float(np.max(abs(projected - uv[valid]))) if valid.any() else 0.0


def finite_plain(value):
    if isinstance(value, np.ndarray):
        return finite_plain(value.tolist())
    if isinstance(value, np.generic):
        return finite_plain(value.item())
    if isinstance(value, dict):
        return {key: finite_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_plain(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def assert_statistics(actual, values):
    values = np.asarray(values)
    good = values[np.isfinite(values)]
    if not len(good):
        assert actual is None
        return
    expected = dict(median=float(np.median(good)), p95=float(np.percentile(good, 95)), maximum=float(good.max()))
    assert set(actual) == set(expected)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-9)


def reference_motion(time, xyz, valid, gap):
    dt = np.r_[np.nan, np.diff(time)]
    pair = np.r_[False, valid[:-1] & valid[1:]] & (dt > 0) & (dt <= gap)
    steps = np.full(len(time), np.nan)
    speeds = steps.copy()
    all_steps = np.r_[np.nan, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    steps[pair] = all_steps[pair]
    speeds[pair] = steps[pair] / dt[pair]
    return steps, speeds, pair


def assert_scalar_serialization(value, expected):
    if isinstance(expected, (np.bool_, bool)):
        assert str(value).lower() == str(bool(expected)).lower()
    elif isinstance(expected, (str, np.str_)):
        assert value == str(expected)
    elif np.isfinite(expected):
        np.testing.assert_allclose(float(value), expected, rtol=0, atol=1e-12)
    else:
        assert value in ("", None)


def expected_columns(data):
    """Independent map from saved arrays to scalar tabular fields."""
    columns = {key: data[key] for key in (
        "frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s",
        "source_frame_file", "source_depth_array_sha256", "midpoint_2d_valid",
        "rotation_valid", "aperture_valid", "gripper_open_fraction", "gripper_closure_fraction",
        "baseline_position_source")}
    for finger in FINGERS:
        for j, axis in enumerate("uv"):
            columns[f"{finger}_{axis}_px"] = data[f"uv_{finger}_px"][:, j]
        for suffix in ("2d_valid", "2d_score"):
            columns[f"{finger}_{suffix}"] = data[f"{finger}_{suffix}"]
    for j, axis in enumerate("uv"):
        columns[f"midpoint_2d_{axis}_px"] = data["uv_midpoint_px"][:, j]
    for method in METHODS:
        for suffix in ("valid", "action_valid", "step_m", "speed_m_s", "step_valid",
                       "step_smoothed_m", "speed_smoothed_m_s"):
            columns[f"{method}_{suffix}"] = data[f"{method}_{suffix}"]
        for j, axis in enumerate("xyz"):
            columns[f"{method}_{axis}_m"] = data[f"{method}_xyz_m"][:, j]
            columns[f"{method}_{axis}_smoothed_m"] = data[f"{method}_xyz_smoothed_m"][:, j]
        for j, axis in enumerate("uv"):
            columns[f"{method}_projected_{axis}_px"] = data[f"{method}_midpoint_projected_uv_px"][:, j]
        if method == "baseline":
            continue
        columns[f"{method}_pinch_distance_m"] = data[f"{method}_pinch_distance_m"]
        for finger in FINGERS:
            for suffix in ("depth_m", "valid", "status"):
                columns[f"{method}_{finger}_{suffix}"] = data[f"{method}_{finger}_{suffix}"]
            for j, axis in enumerate("xyz"):
                columns[f"{method}_{finger}_{axis}_m"] = data[f"{method}_{finger}_xyz_m"][:, j]
            if method == "patch":
                for suffix in ("count", "span_m", "mad_m"):
                    columns[f"patch_{finger}_{suffix}"] = data[f"patch_{finger}_{suffix}"]
    for j, axis in enumerate(("qx", "qy", "qz", "qw")):
        columns[axis] = data["quaternion_xyzw"][:, j]
    for j, axis in enumerate(("roll_rad", "pitch_rad", "yaw_rad")):
        columns[axis] = data["rpy_xyz_rad"][:, j]
        columns[axis.replace("_rad", "_unwrapped_rad")] = data["rpy_xyz_unwrapped_rad"][:, j]
    for i in range(3):
        for j in range(3):
            columns[f"R{i}{j}"] = data["orientation_matrix"][:, i, j]
    return columns


def check_episode(ep, candidate_root, model_root):
    out = candidate_root / ep.name
    candidate_path = out / "fingertip_3d_midpoint.npz"
    data = load(candidate_path)
    pred = load(ep / "hand_pose_sapiens2.npz")
    baseline = load(ep / "sapiens2_depth_fused_actions.npz")
    common_path = model_root / ep.name / "wilor_raw.npz"
    common = load(common_path)
    metadata = json.loads(str(data["metadata_json"]))
    summary = json.loads((out / "summary.json").read_text())
    capture = json.loads((ep / "metadata.json").read_text())["cameras"]["zed"]
    records = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
    assert capture["left"]["rectified"] and "optical Z in meters" in capture["saved_depth"]
    K = np.asarray(capture["left"]["K"], np.float64)
    np.testing.assert_array_equal(data["camera_matrix"], K)
    expected_shape = tuple(capture["left"]["image_size"])[::-1]
    n = len(records)
    assert metadata["frames"] == n == summary["frames"]
    assert metadata["episode"] == ep.name == summary["episode"]
    assert metadata["robot_base_calibrated"] is False and metadata["actual_robot_commands_sent"] is False
    assert str(data["camera_name"]) == "zed_left" and str(data["hand"]) == "right"
    assert not bool(data["robot_base_calibrated"])
    for filename, expected_hash in metadata["source_sha256"].items():
        assert digest(ep / filename) == expected_hash, filename
    assert digest(common_path) == metadata["common_orientation_opening_sha256"]
    for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "camera_matrix"):
        for source in (pred, baseline, common):
            np.testing.assert_array_equal(data[key], source[key])
    np.testing.assert_array_equal(data["frame_index"], [r["index"] for r in records])
    np.testing.assert_array_equal(data["zed_image_timestamp_ns"], [r["zed"]["image_timestamp_ns"] for r in records])
    np.testing.assert_array_equal(data["source_frame_file"], [r["file"] for r in records])
    time = (data["zed_image_timestamp_ns"] - data["zed_image_timestamp_ns"][0]) / 1e9
    assert (np.diff(time) > 0).all()
    np.testing.assert_allclose(data["time_s"], time, rtol=0, atol=1e-12)
    tips_uv = pred["keypoints_2d_px"][:, [4, 8]].astype(np.float64)
    tips_valid = pred["keypoint_valid"][:, [4, 8]] & np.isfinite(tips_uv).all(axis=2)
    for j, finger in enumerate(FINGERS):
        np.testing.assert_array_equal(data[f"uv_{finger}_px"], tips_uv[:, j])
        np.testing.assert_array_equal(data[f"{finger}_2d_valid"], tips_valid[:, j])
        np.testing.assert_array_equal(data[f"{finger}_2d_score"], pred["keypoint_scores"][:, [4, 8][j]])
    np.testing.assert_array_equal(data["uv_midpoint_px"], tips_uv.mean(axis=1))
    np.testing.assert_array_equal(data["midpoint_2d_valid"], tips_valid.all(axis=1))
    expected = []
    for i, record in enumerate(records):
        with np.load(ep / record["file"], allow_pickle=False) as raw:
            depth = raw["zed_depth_m"]
            assert depth.shape == raw["zed_left_rgb"].shape[:2]
        assert depth.dtype == np.float32 and depth.shape == expected_shape
        assert hashlib.sha256(depth.tobytes(order="C")).hexdigest() == str(data["source_depth_array_sha256"][i])
        expected.append([sample_reference(depth, tips_uv[i, j], tips_valid[i, j], K) for j in range(2)])
    expected = {key: np.stack([[value[key] for value in frame] for frame in expected]) for key in expected[0][0]}
    tip_reports = {}
    for method in ("center", "patch"):
        for j, finger in enumerate(FINGERS):
            for suffix, expected_key in (("depth_m", method), ("valid", f"{method}_valid"), ("xyz_m", f"{method}_xyz")):
                np.testing.assert_allclose(data[f"{method}_{finger}_{suffix}"], expected[expected_key][:, j], rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_array_equal(data[f"{method}_{finger}_status"], expected[f"{method}_status"][:, j])
            if method == "patch":
                for suffix, expected_key in (("count", "count"), ("span_m", "span"), ("mad_m", "mad")):
                    np.testing.assert_allclose(data[f"patch_{finger}_{suffix}"], expected[expected_key][:, j], rtol=0, atol=1e-12, equal_nan=True)
            valid = expected[f"{method}_valid"][:, j]
            tip_reports[f"{method}_{finger}"] = dict(valid_frames=int(valid.sum()),
                max_reprojection_error_px=check_projected(data[f"{method}_{finger}_xyz_m"], tips_uv[:, j], K, valid))
        pair_valid = expected[f"{method}_valid"].all(axis=1)
        np.testing.assert_array_equal(data[f"{method}_valid"], pair_valid)
        midpoint = expected[f"{method}_xyz"].mean(axis=1)
        midpoint[~pair_valid] = np.nan
        np.testing.assert_allclose(data[f"{method}_xyz_m"], midpoint, rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(data[f"{method}_depth_m"], midpoint[:, 2], rtol=0, atol=1e-12, equal_nan=True)
        pinch = np.linalg.norm(expected[f"{method}_xyz"][:, 1] - expected[f"{method}_xyz"][:, 0], axis=1)
        pinch[~pair_valid] = np.nan
        np.testing.assert_allclose(data[f"{method}_pinch_distance_m"], pinch, rtol=0, atol=1e-12, equal_nan=True)
        statuses = [f"{method}_both_tip_depth_pass" if pair_valid[i] else
                    f"thumb:{expected[f'{method}_status'][i, 0]};index:{expected[f'{method}_status'][i, 1]}" for i in range(n)]
        np.testing.assert_array_equal(data[f"{method}_status"], statuses)
    np.testing.assert_array_equal(data["baseline_xyz_m"], baseline["T_camera_gripper"][:, :3, 3])
    np.testing.assert_array_equal(data["baseline_xyz_m"], common["position_camera_m"])
    np.testing.assert_array_equal(data["baseline_valid"], common["position_valid"])
    np.testing.assert_array_equal(data["baseline_position_source"], baseline["position_source"])
    np.testing.assert_array_equal(data["orientation_matrix"], common["T_camera_gripper"][:, :3, :3])
    for key in ("rotation_valid", "aperture_valid", "gripper_open_fraction", "gripper_closure_fraction",
                "quaternion_xyzw", "rpy_xyz_rad", "rpy_xyz_unwrapped_rad"):
        np.testing.assert_array_equal(data[key], common[key])
    np.testing.assert_allclose(data["gripper_closure_fraction"], 1 - data["gripper_open_fraction"], rtol=0, atol=1e-12)
    rotation = data["orientation_matrix"][data["rotation_valid"]]
    np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation, np.broadcast_to(np.eye(3), rotation.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-12)
    np.testing.assert_allclose(Rotation.from_quat(data["quaternion_xyzw"][data["rotation_valid"]]).as_matrix(), rotation, atol=1e-12)
    sigma, max_gap = metadata["sigma_s"], metadata["max_gap_s"]
    assert metadata["support_s"] == 3 * sigma
    method_reports = {}
    for method in METHODS:
        xyz, valid = data[f"{method}_xyz_m"], data[f"{method}_valid"]
        assert np.isnan(xyz[~valid]).all() and np.isfinite(xyz[valid]).all()
        camera = xyz @ K.T
        projected = camera[:, :2] / camera[:, 2, None]
        np.testing.assert_allclose(data[f"{method}_midpoint_projected_uv_px"], projected, rtol=0, atol=1e-9, equal_nan=True)
        smooth = smoothing_reference(time, xyz, valid, sigma, max_gap)
        np.testing.assert_allclose(data[f"{method}_xyz_smoothed_m"], smooth, rtol=0, atol=1e-12, equal_nan=True)
        assert np.isnan(data[f"{method}_xyz_smoothed_m"][~valid]).all()
        action_valid = valid & data["rotation_valid"] & data["aperture_valid"]
        np.testing.assert_array_equal(data[f"{method}_action_valid"], action_valid)
        for suffix, expected_xyz in (("", xyz), ("_smoothed_position", smooth)):
            transform = data[f"T_camera_gripper_{method}{suffix}"]
            np.testing.assert_array_equal(transform[:, :3, :3], common["T_camera_gripper"][:, :3, :3])
            np.testing.assert_allclose(transform[:, :3, 3], expected_xyz, rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_array_equal(transform[:, 3], np.tile([0, 0, 0, 1], (n, 1)))
        step, speed, pair = reference_motion(time, xyz, valid, max_gap)
        smooth_step, smooth_speed, smooth_pair = reference_motion(time, smooth, valid, max_gap)
        for key, values in (("step_m", step), ("speed_m_s", speed), ("step_valid", pair),
                            ("step_smoothed_m", smooth_step), ("speed_smoothed_m_s", smooth_speed)):
            np.testing.assert_allclose(data[f"{method}_{key}"], values, rtol=0, atol=1e-10, equal_nan=True)
        np.testing.assert_array_equal(smooth_pair, pair)
        entry = summary["methods"][method]
        assert entry["valid_frames"] == int(valid.sum())
        np.testing.assert_array_equal(entry["invalid_frames"], data["frame_index"][~valid])
        delta = np.linalg.norm(xyz - data["baseline_xyz_m"], axis=1)
        delta_z = xyz[:, 2] - data["baseline_xyz_m"][:, 2]
        delta[~(valid & data["baseline_valid"])] = np.nan
        delta_z[~(valid & data["baseline_valid"])] = np.nan
        for stat_name, values in (("adjacent_step_mm", step * 1000), ("speed_m_s", speed),
                                  ("smoothed_step_mm", smooth_step * 1000), ("difference_from_fusion_mm", delta * 1000),
                                  ("z_signed_difference_from_fusion_m", delta_z)):
            assert_statistics(entry[stat_name], values)
        assert entry["abs_z_difference_over_5cm_frames"] == int(np.sum(np.abs(delta_z) > .05))
        method_reports[method] = dict(valid_frames=int(valid.sum()), invalid_frames=data["frame_index"][~valid].tolist(),
            independent_smoothing_max_abs_error_m=float(np.nanmax(abs(smooth - data[f"{method}_xyz_smoothed_m"]))),
            depth_validity_meaning="finite local numerical sample only; not hand/contact or accuracy validation")
    assert summary["both_tip_2d_valid_frames"] == int(tips_valid.all(axis=1).sum())
    status_counts = {f"{method}_{finger}": {str(status): int(np.sum(expected[f"{method}_status"][:, j] == status))
                    for status in np.unique(expected[f"{method}_status"][:, j])}
                    for method in ("center", "patch") for j, finger in enumerate(FINGERS)}
    assert summary["tip_status_counts"] == status_counts
    with (out / "fingertip_3d_midpoint.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    json_output = json.loads((out / "fingertip_3d_midpoint.json").read_text())
    assert json_output["metadata"] == metadata
    assert len(csv_rows) == len(json_output["frames"]) == n
    columns = expected_columns(data)
    for i, (csv_row, json_row) in enumerate(zip(csv_rows, json_output["frames"])):
        assert set(csv_row) == set(json_row) == set(columns)
        for key in ("timestamp_unix_ns", "zed_image_timestamp_ns"):
            assert isinstance(json_row[key], str)
            assert int(csv_row[key]) == int(json_row[key]) == int(data[key][i])
        for key, array in columns.items():
            if key in ("timestamp_unix_ns", "zed_image_timestamp_ns"):
                continue
            assert_scalar_serialization(csv_row[key], array[i])
            assert_scalar_serialization(json_row[key], array[i])
    return dict(episode=ep.name, frames=n, status="passed", source_depth_hashes_checked=n,
                fixed_rotation_and_opening_equal_to_wilor_raw=True, tips=tip_reports, methods=method_reports,
                output_sha256=digest(candidate_path)), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "new_data/fingertip_3d_midpoint")
    parser.add_argument("--model-root", type=Path, default=ROOT / "new_data/model_gripper_comparison")
    args = parser.parse_args()
    candidates = sorted(args.candidate_root.glob("episode_*/fingertip_3d_midpoint.npz"))
    assert candidates
    reports, summaries = [], []
    for candidate in candidates:
        result, summary = check_episode(args.data_root / candidate.parent.name, args.candidate_root, args.model_root)
        reports.append(result)
        summaries.append(summary)
        print(f"{result['episode']}: passed {result['frames']} original depth frames", flush=True)
    global_summary = json.loads((args.candidate_root / "summary.json").read_text())
    assert global_summary["total_frames"] == sum(entry["frames"] for entry in reports)
    assert global_summary["episodes"] == summaries
    report = dict(status="passed", total_frames=sum(entry["frames"] for entry in reports),
                  total_center_valid=sum(entry["methods"]["center"]["valid_frames"] for entry in reports),
                  total_patch_valid=sum(entry["methods"]["patch"]["valid_frames"] for entry in reports),
                  checks=["Input file and every original optical-Z array SHA256",
                          "Frame identity, intrinsics, exact nanosecond timestamps and standard joints 4/8",
                          "Independent per-fingertip nearest-even center sampling and full 7x7 median/count/span/MAD policy",
                          "Each fingertip inverse-intrinsic backprojection and pixel reprojection",
                          "3D midpoint arithmetic mean of independently backprojected points; no UV-midpoint depth sample",
                          "Current fused baseline XYZ and saved WiLoR orientation/quaternion/RPY/opening preserved",
                          "Invalid tip observations and midpoints remain NaN without fallback or interpolation",
                          "Independent dense Gaussian XYZ averaging respects invalid samples and timestamp gaps",
                          "Saved transforms, validity, motion, diagnostic statistics, CSV/JSON/NPZ correspondence"],
                  interpretation="Numerical depth support and consistency only. Tip pixels can be occluded or sample incorrect surfaces. No ground-truth accuracy claim.",
                  episodes=reports)
    destination = args.candidate_root / "independent_qa.json"
    destination.write_text(json.dumps(finite_plain(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps(finite_plain(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
