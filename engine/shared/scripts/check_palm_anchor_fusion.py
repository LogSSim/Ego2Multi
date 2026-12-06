#!/usr/bin/env python3
"""Independent numerical and provenance QA for multi-palm-anchor fusion.

Reads the original captures; does not import the extractor or depth sampler.
Numerical agreement cannot certify which visible surface supplied a depth.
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
STANDARD_ANCHORS = np.array([0, 2, 5, 9, 13, 17])
MPS_ANCHORS = np.array([5, 6, 8, 11, 14, 17])
ANCHOR_NAMES = ("wrist", "thumb_mcp", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def equal(actual, expected, atol=1e-12):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype.kind in "OUSbiu" or expected.dtype.kind in "OUSbiu":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=True)


def reference_sample(depth, uv, valid, intrinsic):
    result = dict(depth_m=np.nan, depth_xyz_m=np.full(3, np.nan), depth_valid=False,
                  count=0, span_m=np.nan, mad_m=np.nan, status="invalid_2d")
    if not valid or not np.isfinite(uv).all():
        return result
    x, y = int(round(float(uv[0]))), int(round(float(uv[1])))
    height, width = depth.shape
    if not (3 <= x < width - 3 and 3 <= y < height - 3):
        result["status"] = "image_border"
        return result
    patch = depth[y - 3:y + 4, x - 3:x + 4].reshape(-1)
    retained = patch[np.isfinite(patch) & (patch > .2) & (patch < 3.)]
    result["count"] = len(retained)
    if len(retained):
        median = float(np.median(retained))
        quantiles = np.quantile(retained, [.1, .9])
        result["span_m"] = float(quantiles[1] - quantiles[0])
        result["mad_m"] = float(np.median(abs(retained - median)))
    if len(retained) < 20:
        result["status"] = "insufficient_depth"
    elif result["span_m"] > .04:
        result["status"] = "depth_discontinuity"
    else:
        result["depth_m"] = median
        result["depth_xyz_m"] = np.linalg.solve(intrinsic, [float(uv[0]), float(uv[1]), 1.]) * median
        result["depth_valid"] = True
        result["status"] = "local_depth_pass"
    return result


def smoothing_reference(time, xyz, valid, sigma, max_gap):
    """Dense Gaussian matrix independent of extractor segment iteration."""
    valid = np.asarray(valid, bool)
    separation = time[:, None] - time[None, :]
    boundaries = np.r_[True, ~valid[:-1] | ~valid[1:] | (np.diff(time) > max_gap)]
    labels = np.cumsum(boundaries)
    support = (valid[:, None] & valid[None, :] & (labels[:, None] == labels[None, :])
               & (abs(separation) <= 3 * sigma + 1e-12))
    weight = np.exp(-.5 * (separation / sigma) ** 2) * support
    sum_weight = weight.sum(1)
    normalized = np.divide(weight, sum_weight[:, None], out=np.zeros_like(weight), where=sum_weight[:, None] > 0)
    result = normalized @ np.where(valid[:, None], xyz, 0)
    result[~valid] = np.nan
    return result


def motion_reference(time, xyz, valid, max_gap):
    dt = np.r_[np.nan, np.diff(time)]
    pair = np.r_[False, valid[:-1] & valid[1:]] & (dt > 0) & (dt <= max_gap)
    step = np.full(len(time), np.nan)
    speed = step.copy()
    step[pair] = np.r_[np.nan, np.linalg.norm(np.diff(xyz, axis=0), axis=1)][pair]
    speed[pair] = step[pair] / dt[pair]
    return step, speed, pair


def statistics(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    return dict(median=float(np.median(finite)), p95=float(np.percentile(finite, 95)), maximum=float(finite.max()))


def assert_statistics(actual, expected_values):
    expected = statistics(expected_values)
    if expected is None:
        assert actual is None
    else:
        assert set(actual) == set(expected)
        for key in expected:
            equal(actual[key], expected[key], atol=1e-9)


def assert_scalar(value, expected):
    if isinstance(expected, (np.bool_, bool)):
        assert str(value).lower() == str(bool(expected)).lower()
    elif isinstance(expected, (str, np.str_)):
        assert value == str(expected)
    elif isinstance(expected, (np.integer, int)):
        assert int(value) == int(expected)
    elif np.isfinite(expected):
        equal(float(value), expected)
    else:
        assert value in ("", None)


def check_sources(ep, data, model_root):
    prediction = load(ep / "hand_pose_sapiens2.npz")
    official = load(ep / "hand_pose_wilor_official.npz")
    old = load(ep / "sapiens2_depth_fused_actions.npz")
    common_path = model_root / ep.name / "wilor_raw.npz"
    common = load(common_path)
    capture = json.loads((ep / "metadata.json").read_text())["cameras"]["zed"]
    records = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
    n = len(records)
    assert capture["left"]["rectified"] and "optical Z in meters" in capture["saved_depth"]
    assert "aligned to rectified left" in capture["saved_depth"]
    intrinsic = np.asarray(capture["left"]["K"], np.float64)
    equal(data["camera_matrix"], intrinsic, atol=0)
    assert str(data["camera_name"]) == "zed_left" and str(data["hand"]) == "right"
    assert not bool(data["robot_base_calibrated"])
    equal(data["anchor_joint_ids"], STANDARD_ANCHORS, atol=0)
    equal(data["anchor_model_joint_ids"], MPS_ANCHORS, atol=0)
    for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "camera_matrix"):
        for source in (prediction, official, old, common):
            equal(data[key], source[key], atol=0)
    equal(data["frame_index"], [record["index"] for record in records], atol=0)
    equal(data["zed_image_timestamp_ns"], [record["zed"]["image_timestamp_ns"] for record in records], atol=0)
    equal(data["source_frame_file"], [record["file"] for record in records], atol=0)
    time = (data["zed_image_timestamp_ns"] - data["zed_image_timestamp_ns"][0]) / 1e9
    assert (np.diff(time) > 0).all()
    equal(data["time_s"], time)
    source_model = official["keypoints_camera_m"][:, 1].astype(np.float64)
    equal(data["source_keypoints_camera_m"], source_model, atol=0)
    equal(common["source_keypoints_camera_m"], source_model, atol=0)
    equal(old["keypoints_wilor_camera_m"], source_model, atol=0)
    equal(data["model_tip_midpoint_camera_m"], source_model[:, [0, 1]].mean(1), atol=0)
    equal(data["baseline_xyz_m"], old["T_camera_gripper"][:, :3, 3], atol=0)
    equal(data["baseline_xyz_m"], common["position_camera_m"], atol=0)
    equal(data["baseline_valid"], common["position_valid"], atol=0)
    equal(data["baseline_position_source"], old["position_source"], atol=0)
    equal(data["orientation_matrix"], common["T_camera_gripper"][:, :3, :3], atol=0)
    for key in ("rotation_valid", "aperture_valid", "quaternion_xyzw", "rpy_xyz_rad", "rpy_xyz_unwrapped_rad",
                "gripper_open_fraction", "gripper_closure_fraction"):
        equal(data[key], common[key], atol=0)
    equal(data["gripper_closure_fraction"], 1 - data["gripper_open_fraction"])
    valid_rotation = data["orientation_matrix"][data["rotation_valid"]]
    equal(valid_rotation.transpose(0, 2, 1) @ valid_rotation, np.broadcast_to(np.eye(3), valid_rotation.shape))
    equal(np.linalg.det(valid_rotation), np.ones(len(valid_rotation)))
    equal(Rotation.from_quat(data["quaternion_xyzw"][data["rotation_valid"]]).as_matrix(), valid_rotation)
    uv = prediction["keypoints_2d_px"][:, STANDARD_ANCHORS].astype(np.float64)
    valid_uv = prediction["keypoint_valid"][:, STANDARD_ANCHORS] & np.isfinite(uv).all(2)
    equal(data["anchor_uv_px"], uv, atol=0)
    equal(data["anchor_2d_valid"], valid_uv, atol=0)
    return dict(prediction=prediction, official=official, old=old, common=common, common_path=common_path,
                intrinsic=intrinsic, records=records, n=n, time=time, uv=uv, valid_uv=valid_uv,
                expected_depth_shape=tuple(capture["left"]["image_size"])[::-1])


def robust_reference(offsets, available, threshold):
    """Use index lists and recursive monotone rejection, not extractor code."""
    first = np.full(3, np.nan)
    final = first.copy()
    first_error = np.full(6, np.nan)
    final_error = first_error.copy()
    chosen = np.zeros(6, bool)
    ids = list(np.flatnonzero(available))
    iterations = 0
    if ids:
        first = np.median(offsets[ids], axis=0)
        first_error[ids] = np.sqrt(np.sum((offsets[ids] - first) ** 2, axis=1))
        ids = [j for j in ids if first_error[j] <= threshold]
        while ids:
            iterations += 1
            final = np.median(offsets[ids], axis=0)
            source_ids = np.flatnonzero(available)
            final_error[source_ids] = np.sqrt(np.sum((offsets[source_ids] - final) ** 2, axis=1))
            next_ids = [j for j in ids if final_error[j] <= threshold]
            if next_ids == ids:
                break
            ids = next_ids
        chosen[ids] = True
        if not ids:
            final[:] = np.nan
    assert iterations <= 7
    return first, final, first_error, final_error, chosen, iterations


def expected_columns(data):
    """Explicit, independent scalar map; detect dropped or renamed columns."""
    columns = {key: data[key] for key in (
        "frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s",
        "source_frame_file", "source_depth_array_sha256", "model_valid", "rotation_valid", "aperture_valid",
        "gripper_open_fraction", "gripper_closure_fraction", "baseline_position_source", "multi_status",
        "multi_depth_anchor_count", "multi_inlier_count", "multi_inlier_mcp_count", "robust_iterations", "quality_confidence")}
    n = len(data["frame_index"])
    for method in ("baseline", "multi"):
        for suffix in ("valid", "action_valid", "step_m", "speed_m_s", "step_valid", "step_smoothed_m", "speed_smoothed_m_s"):
            columns[f"{method}_{suffix}"] = data[f"{method}_{suffix}"]
        for j, axis in enumerate("xyz"):
            columns[f"{method}_{axis}_m"] = data[f"{method}_xyz_m"][:, j]
            columns[f"{method}_{axis}_smoothed_m"] = data[f"{method}_xyz_smoothed_m"][:, j]
    for array_name, column_prefix in (
            ("model_tip_midpoint_camera_m", "model_tip_midpoint_camera"),
            ("model_alignment_translation_m", "model_alignment_translation"),
            ("robust_seed_translation_m", "robust_seed_translation"),
            ("robust_candidate_translation_m", "robust_candidate_translation")):
        for j, axis in enumerate("xyz"):
            columns[f"{column_prefix}_{axis}_m"] = data[array_name][:, j]
    for j, label in enumerate(("inlier_fraction", "pixel_support_fraction", "local_depth_consistency", "translation_consistency")):
        columns[f"quality_{label}"] = data["quality_confidence_components"][:, j]
    for j, label in enumerate(("wrist", "thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP")):
        columns[f"{label}_standard21_id"] = np.full(n, STANDARD_ANCHORS[j])
        columns[f"{label}_wilor_mps21_id"] = np.full(n, MPS_ANCHORS[j])
        for axis, k in (("u", 0), ("v", 1)):
            columns[f"{label}_{axis}_px"] = data["anchor_uv_px"][:, j, k]
        for suffix in ("2d_valid", "2d_score", "depth_valid", "depth_m", "count", "span_m", "mad_m", "status", "available", "inlier", "seed_residual_m", "residual_m"):
            columns[f"{label}_{suffix}"] = data[f"anchor_{suffix}"][:, j]
        for k, axis in enumerate("xyz"):
            columns[f"{label}_observed_{axis}_m"] = data["anchor_depth_xyz_m"][:, j, k]
            columns[f"{label}_translation_{axis}_m"] = data["anchor_translation_m"][:, j, k]
    for j, label in enumerate(("qx", "qy", "qz", "qw")):
        columns[label] = data["quaternion_xyzw"][:, j]
    for j, label in enumerate(("roll_rad", "pitch_rad", "yaw_rad")):
        columns[label] = data["rpy_xyz_rad"][:, j]
        columns[label.replace("_rad", "_unwrapped_rad")] = data["rpy_xyz_unwrapped_rad"][:, j]
    for i in range(3):
        for j in range(3):
            columns[f"R{i}{j}"] = data["orientation_matrix"][:, i, j]
    return columns


def check_episode(ep, candidate_root, model_root):
    output = candidate_root / ep.name
    candidate = output / "palm_anchor_fusion.npz"
    data = load(candidate)
    meta = json.loads(str(data["metadata_json"]))
    summary = json.loads((output / "summary.json").read_text())
    source = check_sources(ep, data, model_root)
    n, time, intrinsic = source["n"], source["time"], source["intrinsic"]
    assert meta["episode"] == summary["episode"] == ep.name
    assert meta["frames"] == summary["frames"] == n
    assert not meta["robot_base_calibrated"] and not meta["actual_robot_commands_sent"]
    assert meta.get("has_3d_ground_truth", False) is False
    assert meta["source_sha256"] == summary["source_sha256"]
    for filename, saved_sha in meta["source_sha256"].items():
        assert digest(ep / filename) == saved_sha
    assert digest(source["common_path"]) == meta["common_orientation_opening_sha256"]
    assert digest(candidate) == summary["file_sha256"]
    assert meta["patch_policy"] == dict(radius_px=3, width_px=7, min_valid_pixels=20,
        min_depth_m=.2, max_depth_m=3., max_p90_p10_m=.04, full_window_required=True)
    assert meta["sapiens_anchor_ids"] == STANDARD_ANCHORS.tolist()
    assert meta["wilor_anchor_ids"] == MPS_ANCHORS.tolist()
    equal(data["anchor_2d_score"], source["prediction"]["keypoint_scores"][:, STANDARD_ANCHORS], atol=0)
    expected_samples = []
    for i, record in enumerate(source["records"]):
        with np.load(ep / record["file"], allow_pickle=False) as raw:
            depth = raw["zed_depth_m"]
            assert raw["zed_left_rgb"].shape[:2] == depth.shape == source["expected_depth_shape"]
        assert depth.dtype == np.float32
        assert hashlib.sha256(depth.tobytes(order="C")).hexdigest() == str(data["source_depth_array_sha256"][i])
        expected_samples.append([reference_sample(depth, uv, valid, intrinsic)
            for uv, valid in zip(source["uv"][i], source["valid_uv"][i])])
    expected_samples = {key: np.stack([[sample[key] for sample in row] for row in expected_samples])
                        for key in expected_samples[0][0]}
    for key, expected in expected_samples.items():
        equal(data[f"anchor_{key}"], expected)
    local_valid = expected_samples["depth_valid"]
    points = expected_samples["depth_xyz_m"]
    projection = points[local_valid] @ intrinsic.T
    projected_uv = projection[:, :2] / projection[:, 2, None]
    equal(projected_uv, source["uv"][local_valid], atol=1e-9)
    model = source["official"]["keypoints_camera_m"][:, 1].astype(np.float64)
    model_valid = source["official"]["output_present"][:, 1] & np.isfinite(model).all((1, 2)) & (model[:, [0, 1, *MPS_ANCHORS], 2] > 0).all(1)
    equal(data["model_valid"], model_valid)
    available = local_valid & model_valid[:, None] & np.isfinite(model[:, MPS_ANCHORS]).all(2)
    offsets = points - model[:, MPS_ANCHORS]
    offsets[~available] = np.nan
    equal(data["anchor_translation_m"], offsets)
    equal(data["anchor_available"], available)
    threshold = meta["residual_threshold_m"]
    min_inliers, min_mcp = meta["min_inliers"], meta["min_mcp_inliers"]
    robust = [robust_reference(offsets[i], available[i], threshold) for i in range(n)]
    seed, final, seed_error, final_error, inlier, iterations = [np.stack(values) for values in zip(*robust)]
    for key, expected in (("robust_seed_translation_m", seed), ("robust_candidate_translation_m", final),
            ("anchor_seed_residual_m", seed_error), ("anchor_residual_m", final_error),
            ("anchor_inlier", inlier), ("robust_iterations", iterations)):
        equal(data[key], expected)
    assert (inlier <= available).all()
    assert (final_error[inlier] <= threshold).all()
    counts, mcp_counts = inlier.sum(1), inlier[:, 1:].sum(1)
    valid = model_valid & (counts >= min_inliers) & (mcp_counts >= min_mcp)
    alignment = final.copy()
    alignment[~valid] = np.nan
    for key, expected in (("multi_valid", valid), ("model_alignment_translation_m", alignment),
            ("multi_translation_m", alignment), ("multi_depth_anchor_count", available.sum(1)),
            ("multi_inlier_count", counts), ("multi_inlier_mcp_count", mcp_counts), ("multi_mcp_inlier_count", mcp_counts)):
        equal(data[key], expected)
    shifted = model + alignment[:, None]
    multi = shifted[:, [0, 1]].mean(1)
    # Both equivalent formulas must hold. Every joint receives exactly one
    # common translation; no single-joint motion or scale fitting is hidden.
    equal(data["multi_xyz_m"], model[:, [0, 1]].mean(1) + alignment)
    equal(data["multi_xyz_m"], multi)
    equal(data["translated_model_tip_midpoint_camera_m"], multi)
    equal(data["model_keypoints_aligned_camera_m"], shifted)
    equal(data["multi_thumb_tip_camera_m"], shifted[:, 0])
    equal(data["multi_index_tip_camera_m"], shifted[:, 1])
    equal(data["model_relative_to_wrist_m"], model - model[:, 5:6])
    relative_error = shifted[valid] - shifted[valid, 5:6] - (model[valid] - model[valid, 5:6])
    equal(relative_error, np.zeros_like(relative_error))
    expected_status = []
    for i in range(n):
        if not model_valid[i]:
            expected_status.append("invalid_model")
        elif available[i].sum() < min_inliers:
            expected_status.append("insufficient_depth_anchors")
        elif counts[i] < min_inliers:
            expected_status.append("inconsistent_anchor_offsets")
        elif mcp_counts[i] < min_mcp:
            expected_status.append("insufficient_mcp_inliers")
        else:
            expected_status.append("multi_anchor_pass")
    equal(data["multi_status"], expected_status)
    quality = np.full((n, 4), np.nan)
    for i in np.flatnonzero(valid):
        ids = np.flatnonzero(inlier[i])
        quality[i] = [len(ids) / 6, expected_samples["count"][i, ids].mean() / 49,
            np.clip(1 - np.median(expected_samples["span_m"][i, ids]) / .04, 0, 1),
            np.clip(1 - np.median(final_error[i, ids]) / threshold, 0, 1)]
    equal(data["quality_confidence_components"], quality)
    equal(data["quality_confidence"], quality.mean(1))
    equal(data["multi_support_score"], quality.mean(1))
    equal(data["quality_confidence_component_names"], ["inlier_fraction", "pixel_support_fraction", "local_depth_consistency", "translation_consistency"])
    sigma, gap = meta["sigma_s"], meta["max_gap_s"]
    assert meta["support_s"] == 3 * sigma
    method_reports = {}
    for method in ("baseline", "multi"):
        xyz, method_valid = data[f"{method}_xyz_m"], data[f"{method}_valid"]
        assert np.isfinite(xyz[method_valid]).all() and np.isnan(xyz[~method_valid]).all()
        smooth = smoothing_reference(time, xyz, method_valid, sigma, gap)
        equal(data[f"{method}_xyz_smoothed_m"], smooth)
        equal(data[f"{method}_action_valid"], method_valid & data["rotation_valid"] & data["aperture_valid"])
        for suffix, expected_xyz in (("", xyz), ("_smoothed_position", smooth)):
            transform = data[f"T_camera_gripper_{method}{suffix}"]
            equal(transform[:, :3, :3], data["orientation_matrix"], atol=0)
            equal(transform[:, :3, 3], expected_xyz)
            equal(transform[:, 3], np.tile([0, 0, 0, 1], (n, 1)), atol=0)
        step, speed, pair = motion_reference(time, xyz, method_valid, gap)
        smooth_step, smooth_speed, smooth_pair = motion_reference(time, smooth, method_valid, gap)
        equal(smooth_pair, pair)
        for suffix, expected in (("step_m", step), ("speed_m_s", speed), ("step_valid", pair),
                ("step_smoothed_m", smooth_step), ("speed_smoothed_m_s", smooth_speed)):
            equal(data[f"{method}_{suffix}"], expected, atol=1e-10)
        entry = summary["methods"][method]
        assert entry["valid_frames"] == int(method_valid.sum())
        equal(entry["invalid_frames"], data["frame_index"][~method_valid])
        common_valid = method_valid & data["baseline_valid"]
        delta = np.linalg.norm(xyz - data["baseline_xyz_m"], axis=1)
        dz = xyz[:, 2] - data["baseline_xyz_m"][:, 2]
        delta[~common_valid] = dz[~common_valid] = np.nan
        for key, values in (("adjacent_step_mm", step * 1000), ("speed_m_s", speed),
                ("smoothed_step_mm", smooth_step * 1000), ("difference_from_fusion_mm", delta * 1000),
                ("z_signed_difference_from_fusion_m", dz)):
            assert_statistics(entry[key], values)
        method_reports[method] = dict(valid_frames=int(method_valid.sum()), invalid_frames=data["frame_index"][~method_valid].tolist(),
            independent_smoothing_max_abs_error_m=float(np.nanmax(abs(smooth - data[f"{method}_xyz_smoothed_m"]))),
            validity_meaning="Numerical support only; not true visible hand surface identity or accuracy")
    assert summary["anchor_local_depth_valid_counts"] == {label: int(local_valid[:, j].sum())
        for j, label in enumerate(("wrist", "thumb_MCP", "index_MCP", "middle_MCP", "ring_MCP", "pinky_MCP"))}
    assert summary["depth_available_anchor_count_distribution"] == {str(k): int((available.sum(1) == k).sum()) for k in range(7)}
    assert summary["inlier_count_distribution"] == {str(k): int((counts == k).sum()) for k in range(7)}
    assert summary["status_counts"] == {str(status): int((data["multi_status"] == status).sum()) for status in np.unique(data["multi_status"])}
    assert_statistics(summary["residual_seed_mm"], seed_error * 1000)
    assert_statistics(summary["retained_residual_mm"], final_error[inlier] * 1000)
    assert_statistics(summary["quality_confidence"], quality.mean(1))
    for sweep in summary["robust_threshold_diagnostic"]:
        sweep_masks = np.stack([robust_reference(offsets[i], available[i], sweep["threshold_m"])[4] for i in range(n)])
        sweep_valid = model_valid & (sweep_masks.sum(1) >= min_inliers) & (sweep_masks[:, 1:].sum(1) >= min_mcp)
        assert sweep["valid_frames"] == int(sweep_valid.sum())
    with (output / "palm_anchor_fusion.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    json_output = json.loads((output / "palm_anchor_fusion.json").read_text())
    assert json_output["metadata"] == meta
    assert len(csv_rows) == len(json_output["frames"]) == n
    columns = expected_columns(data)
    for i, (csv_row, json_row) in enumerate(zip(csv_rows, json_output["frames"])):
        assert set(csv_row) == set(json_row) == set(columns)
        for key in ("timestamp_unix_ns", "zed_image_timestamp_ns"):
            assert isinstance(json_row[key], str)
            assert int(csv_row[key]) == int(json_row[key]) == int(data[key][i])
        for key, values in columns.items():
            if key not in ("timestamp_unix_ns", "zed_image_timestamp_ns"):
                assert_scalar(csv_row[key], values[i])
                assert_scalar(json_row[key], values[i])
    return dict(episode=ep.name, frames=n, status="passed", has_3d_ground_truth=False,
        output_sha256=digest(candidate), source_depth_hashes_checked=n,
        max_anchor_reprojection_error_px=float(np.max(abs(projected_uv - source["uv"][local_valid]))) if local_valid.any() else 0.,
        max_relative_geometry_error_m=float(np.max(abs(relative_error))) if valid.any() else 0.,
        source_model_exactly_matches_official_right_hand_mps21=True,
        fixed_wilor_rotation_and_continuous_opening_equal=True,
        methods=method_reports), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "new_data/palm_anchor_fusion")
    parser.add_argument("--model-root", type=Path, default=ROOT / "new_data/model_gripper_comparison")
    args = parser.parse_args()
    candidates = sorted(args.candidate_root.glob("episode_*/palm_anchor_fusion.npz"))
    assert candidates
    reports, summaries = [], []
    for candidate in candidates:
        report, summary = check_episode(args.data_root / candidate.parent.name, args.candidate_root, args.model_root)
        reports.append(report)
        summaries.append(summary)
        print(f"{report['episode']}: passed {report['frames']} original captures", flush=True)
    global_summary = json.loads((args.candidate_root / "summary.json").read_text())
    assert global_summary["total_frames"] == sum(report["frames"] for report in reports)
    assert global_summary["valid_frames"] == sum(report["methods"]["multi"]["valid_frames"] for report in reports)
    assert global_summary["episodes"] == summaries
    report = dict(status="passed", total_frames=sum(item["frames"] for item in reports),
        valid_multi_frames=sum(item["methods"]["multi"]["valid_frames"] for item in reports), has_3d_ground_truth=False,
        checks=["Input file hashes and original per-frame optical-depth array SHA256",
                "Exact frame identity, integer nanosecond timestamps, rectified optical-Z units, inverse K",
                "WiLoR source skeleton equals uncorrected official right-hand MPS21; explicit standard21/MPS21 anchor map",
                "Independent six-anchor complete 7x7 median/count/p90-p10/MAD policy and reprojection",
                "Independent median-seeded monotone pruning with support and MCP count requirements",
                "Whole-hand translation only; exact relative model geometry, rotation and continuous aperture preserved",
                "Invalid new positions remain NaN without old-baseline substitution, interpolation or tip-depth fallback",
                "Numerical support score independently recomputed; not accuracy probability",
                "Independent dense Gaussian with missing-frame and temporal-gap boundaries",
                "Transforms, motion, summaries, threshold diagnostic and NPZ/CSV/JSON correspondence"],
        limitations=["No 3D ground truth; coverage and agreement are diagnostics only",
                     "Depth measures visible surfaces while WiLoR joints are internal; no thickness correction",
                     "No segmentation or depth-based scale/nonrigid fitting; coherent incorrect surfaces can pass"],
        episodes=reports)
    destination = args.candidate_root / "independent_qa.json"
    destination.write_text(json.dumps(plain(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps(plain(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

