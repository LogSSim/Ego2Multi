#!/usr/bin/env python3
"""Verify direct midpoint-depth observations against original ZED depth frames.

The reference sampler does not import the extraction implementation. Its
validity checks concern finite local depth observations, not hand identity,
contact, or ground-truth position accuracy.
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
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_reference(depth, uv, valid_2d, intrinsic):
    """Reference full 7x7 and nearest-even center sampling at one 2D point."""
    out = dict(pixel=np.array([-1, -1]), center=np.nan, center_valid=False,
               patch=np.nan, patch_valid=False, count=0, span=np.nan, mad=np.nan,
               center_xyz=np.full(3, np.nan), patch_xyz=np.full(3, np.nan),
               center_status="invalid_2d", patch_status="invalid_2d")
    if not valid_2d or not np.isfinite(uv).all():
        return out
    # Python round implements nearest-even ties, as required by pixel policy.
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
        out["center_status"] = "depth_pass"
    else:
        out["center_status"] = "invalid_depth"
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


def check_row(row, i, data):
    assert int(row["frame_index"]) == int(data["frame_index"][i])
    assert int(row["zed_image_timestamp_ns"]) == int(data["zed_image_timestamp_ns"][i])
    expected = {"time_s": data["time_s"][i], "midpoint_u_px": data["uv_midpoint_px"][i, 0],
                "midpoint_v_px": data["uv_midpoint_px"][i, 1]}
    for key in ("midpoint_2d_valid", "center_depth_m", "patch_depth_m", "patch_status", "patch_count", "patch_span_m", "palm_reference_depth_m"):
        expected[key] = data[key][i]
    for method in ("baseline", "center", "patch"):
        for key in ("valid", "step_m", "action_valid"):
            expected[f"{method}_{key}"] = data[f"{method}_{key}"][i]
        for j, coord in enumerate("xyz"):
            expected[f"{method}_{coord}_m"] = data[f"{method}_xyz_m"][i, j]
    assert set(row) == set(expected) | {"frame_index", "zed_image_timestamp_ns"}
    for key, value in expected.items():
        assert_scalar_serialization(row[key], value)


def check_episode(ep, candidate_root, model_root):
    out = candidate_root / ep.name
    candidate_path = out / "midpoint_depth_comparison.npz"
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
    for key in ("frame_index", "zed_image_timestamp_ns", "camera_matrix"):
        for source in (pred, baseline, common):
            np.testing.assert_array_equal(data[key], source[key])
    np.testing.assert_array_equal(data["timestamp_unix_ns"], pred["timestamp_unix_ns"])
    np.testing.assert_array_equal(data["frame_index"], [r["index"] for r in records])
    np.testing.assert_array_equal(data["zed_image_timestamp_ns"], [r["zed"]["image_timestamp_ns"] for r in records])
    np.testing.assert_array_equal(data["source_frame_file"], [r["file"] for r in records])
    time = (data["zed_image_timestamp_ns"] - data["zed_image_timestamp_ns"][0]) * 1e-9
    assert (np.diff(time) > 0).all()
    np.testing.assert_array_equal(data["time_s"], time)
    thumb, index = pred["keypoints_2d_px"][:, 4], pred["keypoints_2d_px"][:, 8]
    # This preserves the source prediction dtype for the midpoint arithmetic.
    uv = np.mean(np.stack((thumb, index)), axis=0)
    valid_2d = pred["keypoint_valid"][:, 4] & pred["keypoint_valid"][:, 8] & np.isfinite(uv).all(axis=1)
    np.testing.assert_array_equal(data["uv_thumb_px"], thumb)
    np.testing.assert_array_equal(data["uv_index_px"], index)
    np.testing.assert_array_equal(data["uv_midpoint_px"], uv)
    np.testing.assert_array_equal(data["midpoint_2d_valid"], valid_2d)
    np.testing.assert_array_equal(data["midpoint_2d_score"], np.minimum(pred["keypoint_scores"][:, 4], pred["keypoint_scores"][:, 8]))
    expected = []
    palm_depth = np.full((n, 4), np.nan)
    anchors = (0, 2, 5, 9)
    for i, record in enumerate(records):
        with np.load(ep / record["file"], allow_pickle=False) as raw:
            depth = raw["zed_depth_m"]
        assert depth.dtype == np.float32 and depth.shape == expected_shape
        assert hashlib.sha256(depth.tobytes(order="C")).hexdigest() == str(data["source_depth_array_sha256"][i])
        expected.append(sample_reference(depth, uv[i], valid_2d[i], K))
        for column, joint in enumerate(anchors):
            sample = sample_reference(depth, pred["keypoints_2d_px"][i, joint], pred["keypoint_valid"][i, joint], K)
            palm_depth[i, column] = sample["patch"]
    expected = {key: np.stack([value[key] for value in expected]) for key in expected[0]}
    for actual_key, expected_key in (("center_depth_m", "center"), ("patch_depth_m", "patch"),
                                     ("center_valid", "center_valid"), ("patch_valid", "patch_valid"),
                                     ("patch_count", "count"), ("patch_span_m", "span"), ("patch_mad_m", "mad"),
                                     ("center_xyz_m", "center_xyz"), ("patch_xyz_m", "patch_xyz")):
        np.testing.assert_allclose(data[actual_key], expected[expected_key], rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(data["patch_status"], expected["patch_status"])
    center_status = np.full(n, "invalid_2d", dtype="<U24")
    center_status[valid_2d] = "invalid_center_depth"
    center_status[expected["center_valid"]] = "center_depth_pass"
    np.testing.assert_array_equal(data["center_status"], center_status)
    np.testing.assert_allclose(data["palm_anchor_depth_m"], palm_depth, atol=1e-12, equal_nan=True)
    palm_reference = np.full(n, np.nan)
    for i in range(n):
        values = palm_depth[i, np.isfinite(palm_depth[i])]
        if len(values) >= 2:
            palm_reference[i] = np.median(values)
    np.testing.assert_allclose(data["palm_reference_depth_m"], palm_reference, atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(data["baseline_xyz_m"], baseline["T_camera_gripper"][:, :3, 3])
    np.testing.assert_array_equal(data["baseline_xyz_m"], common["position_camera_m"])
    np.testing.assert_array_equal(data["baseline_valid"], common["position_valid"])
    np.testing.assert_array_equal(data["baseline_position_source"], baseline["position_source"])
    np.testing.assert_array_equal(data["orientation_matrix"], common["T_camera_gripper"][:, :3, :3])
    np.testing.assert_array_equal(data["rotation_valid"], common["rotation_valid"])
    np.testing.assert_array_equal(data["aperture_valid"], common["aperture_valid"])
    np.testing.assert_array_equal(data["gripper_open_fraction"], common["gripper_open_fraction"])
    np.testing.assert_array_equal(data["gripper_closure_fraction"], 1 - common["gripper_open_fraction"])
    rotation = data["orientation_matrix"][data["rotation_valid"]]
    np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation, np.broadcast_to(np.eye(3), rotation.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-12)
    sigma, max_gap = metadata["sigma_s"], metadata["max_gap_s"]
    method_reports = {}
    for method in ("baseline", "center", "patch"):
        xyz, valid = data[f"{method}_xyz_m"], data[f"{method}_valid"]
        assert np.isnan(xyz[~valid]).all() and np.isfinite(xyz[valid]).all()
        projection_error = check_projected(xyz, uv, K, valid) if method != "baseline" else None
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
        steps, speed, pair = reference_motion(time, xyz, valid, max_gap)
        smooth_steps, smooth_speed, smooth_pair = reference_motion(time, smooth, valid, max_gap)
        for key, values in (("step_m", steps), ("speed_m_s", speed), ("step_valid", pair),
                            ("step_smoothed_m", smooth_steps), ("speed_smoothed_m_s", smooth_speed)):
            np.testing.assert_allclose(data[f"{method}_{key}"], values, rtol=0, atol=1e-10, equal_nan=True)
        np.testing.assert_array_equal(smooth_pair, pair)
        entry = summary["methods"][method]
        assert entry["local_depth_valid_frames"] == int(valid.sum())
        np.testing.assert_array_equal(entry["invalid_frames"], data["frame_index"][~valid])
        delta = np.linalg.norm(xyz - data["baseline_xyz_m"], axis=1)
        delta_z = xyz[:, 2] - data["baseline_xyz_m"][:, 2]
        for stat_name, values in (("adjacent_step_mm", steps * 1000), ("speed_m_s", speed),
                                  ("smoothed_step_mm", smooth_steps * 1000), ("difference_from_fusion_mm", delta * 1000),
                                  ("z_signed_difference_from_fusion_m", delta_z)):
            assert_statistics(entry[stat_name], values)
        assert entry["abs_z_difference_over_5cm_frames"] == int(np.sum(valid & data["baseline_valid"] & (np.abs(delta_z) > .05)))
        assert entry["abs_z_difference_from_palm_over_5cm_frames"] == int(np.sum(valid & np.isfinite(palm_reference) & (np.abs(xyz[:, 2] - palm_reference) > .05)))
        method_reports[method] = dict(valid_frames=int(valid.sum()), invalid_frames=data["frame_index"][~valid].tolist(),
                                      max_reprojection_error_px=projection_error,
                                      independent_smoothing_max_abs_error_m=float(np.nanmax(abs(smooth - data[f"{method}_xyz_smoothed_m"]))),
                                      depth_validity_meaning="finite local numerical sample only; not hand/contact or accuracy validation")
    assert summary["midpoint_2d_valid_frames"] == int(valid_2d.sum())
    assert summary["patch_status_counts"] == {str(status): int(np.sum(expected["patch_status"] == status)) for status in np.unique(expected["patch_status"])}
    with (out / "midpoint_depth_comparison.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    json_output = json.loads((out / "midpoint_depth_comparison.json").read_text())
    assert json_output["metadata"] == metadata
    assert len(csv_rows) == len(json_output["frames"]) == n
    for i, (csv_row, json_row) in enumerate(zip(csv_rows, json_output["frames"])):
        assert isinstance(json_row["zed_image_timestamp_ns"], str)
        check_row(csv_row, i, data)
        check_row(json_row, i, data)
    return dict(episode=ep.name, frames=n, status="passed", source_depth_hashes_checked=n,
                fixed_rotation_and_opening_equal_to_wilor_raw=True, methods=method_reports,
                output_sha256=digest(candidate_path)), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "new_data/midpoint_depth_comparison")
    parser.add_argument("--model-root", type=Path, default=ROOT / "new_data/model_gripper_comparison")
    args = parser.parse_args()
    candidates = sorted(args.candidate_root.glob("episode_*/midpoint_depth_comparison.npz"))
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
                          "Frame identity, camera intrinsics, timestamps, and pixel midpoint of standard joints 4/8",
                          "Independent nearest-even center sampling and full 7x7 median/count/span/MAD policy",
                          "Inverse-intrinsic backprojection and pixel reprojection",
                          "Independent palm-depth diagnostic sampling; no validity masking by palm agreement",
                          "Original fused baseline XYZ and WiLoR raw orientation/opening preserved",
                          "Invalid direct observations remain NaN without fallback or interpolation",
                          "Independent Gaussian position averaging respects invalid samples and timestamp gaps",
                          "Saved transforms, validity, motion, diagnostic statistics, CSV/JSON/NPZ correspondence"],
                  interpretation="Numerical depth support and consistency only; midpoint may sample background or object surface. No ground-truth accuracy claim.",
                  episodes=reports)
    destination = args.candidate_root / "independent_qa.json"
    destination.write_text(json.dumps(finite_plain(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps(finite_plain(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
