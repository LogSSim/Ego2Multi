#!/usr/bin/env python3
"""Independently verify the four model/temporal-processing trajectory variants.

Source hand frames are reconstructed geometrically without importing the
production frame builder. Temporal rotation means use a matrix SVD reference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from check_continuous_gripper_trajectories import adjacent_motion, weights

ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = {"wilor": ("hand_pose_wilor_official.npz", "keypoints_camera_m"),
                "egoforce": ("hand_pose_egoforce.npz", "keypoints_camera_raw_m")}


def load(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source_alignment(ep, shared, model, prediction):
    records = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(prediction["frame_index"], [r["index"] for r in records])
    np.testing.assert_array_equal(prediction["frame_index"], shared["frame_index"])
    np.testing.assert_array_equal(shared["zed_image_timestamp_ns"], [r["zed"]["image_timestamp_ns"] for r in records])
    np.testing.assert_allclose(shared["time_s"], (shared["zed_image_timestamp_ns"] - shared["zed_image_timestamp_ns"][0]) * 1e-9,
                               rtol=0, atol=1e-14)
    if model == "egoforce":
        np.testing.assert_array_equal(prediction["timestamp_unix_ns"], [r["zed"]["host_unix_ns"] for r in records])
    else:
        np.testing.assert_array_equal(prediction["timestamp_unix_ns"], shared["timestamp_unix_ns"])
        np.testing.assert_array_equal(prediction["zed_image_timestamp_ns"], shared["zed_image_timestamp_ns"])
    assert str(prediction["camera_name"]) == "zed_left"
    # Frames are uniquely ordered; no time-nearest matching or reordering.
    assert len({r["file"] for r in records}) == len(records)
    assert [r["file"] for r in records] == [f"frames/{int(i):06d}.npz" for i in shared["frame_index"]]


def hand_geometry(points, present, time, max_gap=0.2):
    """Independent palm frame, ratio, and geometric validity from raw MPS21."""
    p = np.asarray(points, np.float64)
    needed = p[:, [0, 1, 5, 6, 8, 11]]
    finite = np.asarray(present, bool) & np.isfinite(needed).all(axis=(1, 2))
    front = finite & (needed[..., 2] > 0).all(axis=1)
    gap = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    palm = np.linalg.norm(p[:, 11] - p[:, 5], axis=1)
    aperture_valid = finite & (palm > 0.01)
    ratio = np.full(len(p), np.nan)
    ratio[aperture_valid] = gap[aperture_valid] / palm[aperture_valid]
    rotations = np.full((len(p), 3, 3), np.nan)
    unchecked = rotations.copy()
    orientation_valid = np.zeros(len(p), bool)
    fallback = np.zeros(len(p), bool)
    sign_flip = np.zeros(len(p), bool)
    previous = None
    for i in range(len(p)):
        if i and time[i] - time[i - 1] > max_gap:
            previous = None
        if not finite[i]:
            previous = None
            continue
        across = p[i, 8] - p[i, 6]
        arm = (p[i, 8] + p[i, 6]) / 2 - p[i, 5]
        if np.linalg.norm(across) < 1e-6 or np.linalg.norm(arm) < 1e-5:
            fallback[i] = True
            if previous is not None:
                unchecked[i] = previous
            previous = None
            continue
        x = across / np.linalg.norm(across)
        projected = arm - (arm @ x) * x
        if np.linalg.norm(projected) < 1e-6:
            fallback[i] = True
            if previous is not None:
                unchecked[i] = previous
            previous = None
            continue
        y = projected / np.linalg.norm(projected)
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        if previous is not None and previous[:, 0] @ x < 0:
            x, y = -x, -y
            z = np.cross(x, y)
            sign_flip[i] = True
        rotation = np.column_stack((x, y, z))
        unchecked[i] = rotation
        if not front[i]:
            previous = None
            continue
        rotations[i] = rotation
        orientation_valid[i] = True
        previous = rotation
    return dict(points=p, finite=finite, in_front=front, gap=gap, palm=palm,
                ratio=ratio, aperture_valid=aperture_valid,
                rotation=rotations, unchecked=unchecked, fallback=fallback,
                sign_flip=sign_flip, orientation_valid=orientation_valid)


def rotation_reference(time, rotations, valid, sigma, max_gap):
    weight = weights(time, valid, sigma, max_gap)
    means = np.einsum("ij,jkl->ikl", weight, np.where(valid[:, None, None], rotations, 0))
    result = np.full_like(rotations, np.nan)
    for i in np.flatnonzero(valid):
        u, _, vt = np.linalg.svd(means[i])
        correction = np.diag([1, 1, np.linalg.det(u @ vt)])
        result[i] = u @ correction @ vt
    return result


def scalar_reference(time, values, valid, sigma, max_gap):
    result = weights(time, valid, sigma, max_gap) @ np.where(valid, values, 0)
    result[~valid] = np.nan
    return result


def position_reference(time, points, valid, sigma, max_gap):
    result = weights(time, valid, sigma, max_gap) @ np.where(valid[:, None], points, 0)
    result[~valid] = np.nan
    return result


def assert_rotation_encodings(data, valid):
    rotation = data["T_camera_gripper"][valid, :3, :3]
    np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation,
                               np.broadcast_to(np.eye(3), rotation.shape), atol=1e-11)
    np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-11)
    np.testing.assert_allclose(Rotation.from_quat(data["quaternion_xyzw"][valid]).as_matrix(), rotation, atol=1e-11)
    for key in ("rpy_xyz_rad", "rpy_xyz_unwrapped_rad"):
        np.testing.assert_allclose(Rotation.from_euler("xyz", data[key][valid]).as_matrix(), rotation, atol=1e-11)


def original_source_check(baseline_path):
    baseline = json.loads(baseline_path.read_text())
    for item in baseline["files"]:
        p = ROOT / item["relative_path"] if "relative_path" in item else Path(item["path"])
        assert p.stat().st_size == item["bytes"] and digest(p) == item["sha256"], p
    return len(baseline["files"])


def check_serialized(row, i, d):
    assert int(row["frame_index"]) == int(d["frame_index"][i])
    assert int(row["zed_image_timestamp_ns"]) == int(d["zed_image_timestamp_ns"][i])
    for key in ("position_valid", "rotation_valid", "aperture_valid", "valid", "action_valid", "comparison_valid"):
        assert str(row[key]).lower() == str(bool(d[key][i])).lower()
    numeric = {"time_s": d["time_s"][i],
               **dict(zip(("x_m", "y_m", "z_m"), d["position_camera_m"][i])),
               **dict(zip(("qx", "qy", "qz", "qw"), d["quaternion_xyzw"][i])),
               **dict(zip(("roll_unwrapped_rad", "pitch_unwrapped_rad", "yaw_unwrapped_rad"), d["rpy_xyz_unwrapped_rad"][i])),
               "gripper_open_fraction": d["gripper_open_fraction"][i],
               "gripper_closure_fraction": d["gripper_closure_fraction"][i]}
    for key, expected in numeric.items():
        if np.isfinite(expected):
            np.testing.assert_allclose(float(row[key]), expected, rtol=0, atol=1e-12)
        else:
            assert row[key] in (None, "")
    assert row["invalid_reason"] == str(d["invalid_reason"][i])


def compare_summary_statistics(value, data):
    good = np.asarray(data)[np.isfinite(data)]
    if not len(good):
        assert value is None
        return
    expected = {"median": np.median(good), "p95": np.percentile(good, 95), "maximum": good.max()}
    assert set(value) == set(expected)
    for key in expected:
        np.testing.assert_allclose(value[key], expected[key], atol=1e-9, rtol=1e-10)


def check_variant(ep, out, name, stage, shared, geometry, refs, common_valid, sigma, max_gap):
    stem = out / f"{name}_{stage}"
    d = load(stem.with_suffix(".npz"))
    meta = json.loads(str(d["metadata_json"]))
    summary = next(v for v in json.loads((out / "summary.json").read_text())["variants"] if v["variant"] == f"{name}_{stage}")
    assert meta["model"] == name and meta["stage"] == stage and meta["variant"] == f"{name}_{stage}"
    assert meta["model_source_file"] == MODEL_SOURCE[name][0]
    assert meta["model_source_field"] == MODEL_SOURCE[name][1]
    assert meta["egoforce_builtin_kalman_used"] is False
    assert meta["robot_base_calibrated"] is False and meta["actual_robot_commands_sent"] is False
    np.testing.assert_allclose([meta["opening_reference_low"], meta["opening_reference_high"]], refs, atol=1e-14, rtol=0)
    assert meta["sigma_s"] == (0 if stage == "raw" else sigma)
    assert meta["max_gap_s"] == max_gap
    assert meta["offline_future_frames_used"] == (stage == "smoothed")
    assert (meta["temporal_filter"] == "none") == (stage == "raw")
    for file, sha in meta["source_sha256"].items():
        assert digest(ep / file) == sha
    assert meta["source_sha256"] == summary["source_sha256"]
    assert summary["file_sha256"] == digest(stem.with_suffix(".npz"))
    for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s", "camera_matrix"):
        np.testing.assert_array_equal(d[key], shared[key])
    records = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(d["zed_host_timestamp_unix_ns"], [r["zed"]["host_unix_ns"] for r in records])
    time = shared["time_s"]
    position = shared["T_camera_gripper"][:, :3, 3]
    position_valid = shared["valid"] & np.isfinite(position).all(axis=1)
    rotation_valid, aperture_valid = geometry["orientation_valid"], geometry["aperture_valid"]
    valid = position_valid & rotation_valid
    action_valid = valid & aperture_valid
    for key, expected in (("position_valid", position_valid), ("rotation_valid", rotation_valid),
                          ("aperture_valid", aperture_valid), ("valid", valid),
                          ("action_valid", action_valid), ("comparison_valid", common_valid)):
        np.testing.assert_array_equal(d[key], expected)
    for key, expected in (("source_keypoints_camera_m", geometry["points"]),
                          ("hand_pinch_ratio", geometry["ratio"]),
                          ("hand_pinch_distance_m", geometry["gap"]),
                          ("hand_palm_length_m", geometry["palm"]),
                          ("source_hand_front_of_camera", geometry["in_front"]),
                          ("frame_geometry_degenerate", geometry["fallback"]),
                          ("frame_sign_corrected", geometry["sign_flip"])):
        np.testing.assert_allclose(d[key], expected, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(d["source_rotation_unchecked"], geometry["unchecked"], rtol=0, atol=1e-12, equal_nan=True)
    unchecked_pose = np.repeat(np.eye(4)[None], len(time), axis=0)
    unchecked_pose[:, :3, :3] = geometry["unchecked"]
    _, unchecked_angles = adjacent_motion(unchecked_pose, np.isfinite(geometry["unchecked"]).all(axis=(1, 2)))
    np.testing.assert_allclose(d["source_rotation_step_unchecked_deg"], unchecked_angles, rtol=1e-10, atol=1e-9, equal_nan=True)
    opening = np.full(len(time), np.nan)
    opening[aperture_valid] = np.clip((geometry["ratio"][aperture_valid] - refs[0]) / (refs[1] - refs[0]), 0, 1)
    rotation = geometry["rotation"]
    if stage == "smoothed":
        position = position_reference(time, position, position_valid, sigma, max_gap)
        rotation = rotation_reference(time, rotation, rotation_valid, sigma, max_gap)
        opening = scalar_reference(time, opening, aperture_valid, sigma, max_gap)
    np.testing.assert_allclose(d["position_camera_m"], position, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(d["T_camera_gripper"][:, :3, 3], position, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(d["T_camera_gripper"][:, :3, :3], rotation, rtol=0, atol=1e-11, equal_nan=True)
    np.testing.assert_allclose(d["T_camera_gripper"][:, 3], np.tile([0, 0, 0, 1], (len(time), 1)), atol=0)
    np.testing.assert_allclose(d["gripper_open_fraction"], opening, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_allclose(d["gripper_closure_fraction"], 1 - opening, atol=1e-12, rtol=0, equal_nan=True)
    assert ((opening[aperture_valid] >= -1e-12) & (opening[aperture_valid] <= 1 + 1e-12)).all()
    assert_rotation_encodings(d, valid)
    assert np.isnan(d["quaternion_xyzw"][~valid]).all()
    assert np.isnan(d["rpy_xyz_unwrapped_rad"][~valid]).all()
    for i in np.flatnonzero(valid[:-1] & valid[1:] & (np.diff(time) <= max_gap)):
        assert d["quaternion_xyzw"][i] @ d["quaternion_xyzw"][i + 1] >= -1e-12
    a7, a10 = d["action_camera_xyz_rpy_closure"], d["action_camera_10d_closure"]
    np.testing.assert_allclose(a7[action_valid, :3], position[action_valid], atol=1e-12)
    np.testing.assert_allclose(a10[action_valid, :3], position[action_valid], atol=1e-12)
    np.testing.assert_allclose(a7[action_valid, 3:6], d["rpy_xyz_unwrapped_rad"][action_valid], atol=0)
    np.testing.assert_allclose(a10[action_valid, 3:9], rotation[action_valid, :, :2].reshape(-1, 6), atol=1e-11)
    np.testing.assert_allclose(a7[action_valid, 6], 1 - opening[action_valid], atol=1e-12)
    np.testing.assert_allclose(a10[action_valid, 9], 1 - opening[action_valid], atol=1e-12)
    assert np.isnan(a7[~action_valid]).all() and np.isnan(a10[~action_valid]).all()
    dt = np.r_[np.nan, np.diff(shared["zed_image_timestamp_ns"]) * 1e-9]
    step_valid = np.r_[False, valid[:-1] & valid[1:]] & (dt > 0) & (dt <= max_gap)
    position_step_valid = np.r_[False, position_valid[:-1] & position_valid[1:]] & (dt > 0) & (dt <= max_gap)
    np.testing.assert_allclose(d["delta_time_s"], dt, rtol=0, atol=2e-15, equal_nan=True)
    np.testing.assert_array_equal(d["step_valid"], step_valid)
    np.testing.assert_array_equal(d["position_step_valid"], position_step_valid)
    pstep = np.r_[np.nan, np.linalg.norm(np.diff(position, axis=0), axis=1)]
    _, angle = adjacent_motion(d["T_camera_gripper"], valid)
    pspeed = np.full(len(time), np.nan)
    rspeed = pspeed.copy()
    pspeed[position_step_valid] = pstep[position_step_valid] / dt[position_step_valid]
    rspeed[step_valid] = angle[step_valid] / dt[step_valid]
    for key, values in (("translation_step_m", pstep), ("rotation_step_deg", angle),
                        ("translation_speed_m_s", pspeed), ("angular_speed_deg_s", rspeed)):
        np.testing.assert_allclose(d[key], values, rtol=1e-10, atol=1e-9, equal_nan=True)
    for key, values in (("rotation_step_deg", angle), ("translation_speed_m_s", pspeed), ("angular_speed_deg_s", rspeed)):
        compare_summary_statistics(summary[key], values)
    assert summary["frames"] == len(time)
    assert summary["valid_actions"] == int(action_valid.sum())
    assert summary["common_comparison_frames"] == int(common_valid.sum())
    np.testing.assert_array_equal(summary["invalid_frame_indices"], shared["frame_index"][~action_valid])
    with stem.with_suffix(".csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    json_value = json.loads(stem.with_suffix(".json").read_text())
    assert json_value["metadata"] == meta
    assert len(csv_rows) == len(json_value["frames"]) == len(time)
    for i, (csv_row, json_row) in enumerate(zip(csv_rows, json_value["frames"])):
        assert isinstance(json_row["zed_image_timestamp_ns"], str)
        check_serialized(csv_row, i, d)
        check_serialized(json_row, i, d)
    return d, dict(variant=f"{name}_{stage}", frames=len(time), action_valid=int(action_valid.sum()),
                   invalid_frame_indices=shared["frame_index"][~action_valid].tolist(),
                   independent_rotation_max_abs_error=float(np.nanmax(abs(rotation - d["T_camera_gripper"][:, :3, :3]))),
                   independent_position_max_abs_error=float(np.nanmax(abs(position - d["position_camera_m"]))),
                   independent_aperture_max_abs_error=float(np.nanmax(abs(opening - d["gripper_open_fraction"]))),
                   npz_sha256=digest(stem.with_suffix(".npz")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--candidate-root", type=Path, default=ROOT / "new_data/model_gripper_comparison")
    args = parser.parse_args()
    global_summary = json.loads((args.candidate_root / "summary.json").read_text())
    sigma, max_gap = global_summary["sigma_s"], 0.2
    paths = sorted(args.data_root.glob("episode_*/sapiens2_depth_fused_actions.npz"))
    assert paths
    inputs = []
    for path in paths:
        ep, shared = path.parent, load(path)
        metadata = json.loads(str(load(args.candidate_root / ep.name / "wilor_smoothed.npz")["metadata_json"]))
        max_gap = metadata["max_gap_s"]
        models = {}
        for name, (file, key) in MODEL_SOURCE.items():
            prediction = load(ep / file)
            check_source_alignment(ep, shared, name, prediction)
            models[name] = hand_geometry(prediction[key][:, 1], prediction["output_present"][:, 1], shared["time_s"], max_gap)
        inputs.append((ep, shared, models, max_gap))
    pooled = np.concatenate([g["ratio"][g["aperture_valid"] & g["orientation_valid"]]
                             for _, _, models, _ in inputs for g in models.values()])
    refs = np.percentile(pooled, [5, 95])
    np.testing.assert_allclose(global_summary["opening_reference_ratio"], refs, rtol=0, atol=1e-14)
    reports = []
    common_total = 0
    for ep, shared, models, max_gap in inputs:
        position_valid = shared["valid"] & np.isfinite(shared["T_camera_gripper"][:, :3, 3]).all(axis=1)
        common = position_valid.copy()
        for g in models.values():
            common &= g["aperture_valid"] & g["orientation_valid"]
        common_total += int(common.sum())
        versions, variant_reports = {}, []
        for name, g in models.items():
            for stage in ("raw", "smoothed"):
                d, report = check_variant(ep, args.candidate_root / ep.name, name, stage, shared, g, refs, common, sigma, max_gap)
                versions[f"{name}_{stage}"] = d
                variant_reports.append(report)
        for stage in ("raw", "smoothed"):
            np.testing.assert_array_equal(versions[f"wilor_{stage}"]["position_camera_m"], versions[f"egoforce_{stage}"]["position_camera_m"])
            np.testing.assert_array_equal(versions[f"wilor_{stage}"]["T_camera_gripper"][:, :3, 3], versions[f"egoforce_{stage}"]["T_camera_gripper"][:, :3, 3])
        np.testing.assert_array_equal(versions["wilor_raw"]["position_camera_m"], shared["T_camera_gripper"][:, :3, 3])
        previous = load(args.data_root / "sapiens2_continuous_gripper" / ep.name / "robot_trajectory_continuous.npz")
        np.testing.assert_allclose(versions["wilor_raw"]["T_camera_gripper"], shared["T_camera_gripper"], atol=1e-12)
        np.testing.assert_allclose(versions["wilor_smoothed"]["T_camera_gripper"], previous["T_camera_gripper"], atol=1e-11)
        previous_open_diff = np.nanmax(abs(versions["wilor_smoothed"]["gripper_open_fraction"] - previous["gripper_open_fraction"]))
        twice_position = position_reference(shared["time_s"], versions["wilor_smoothed"]["position_camera_m"], position_valid, sigma, max_gap)
        reports.append(dict(episode=ep.name, frames=len(shared["frame_index"]), common_valid=int(common.sum()),
                            common_excluded_frame_indices=shared["frame_index"][~common].tolist(), variants=variant_reports,
                            position_identical_across_models=True,
                            wilor_raw_pose_matches_previous_sapiens2_fusion=True,
                            wilor_smoothed_pose_matches_previous_continuous=True,
                            wilor_opening_max_difference_from_previous=float(previous_open_diff),
                            opening_difference_reason="New references are pooled across both models; prior version used only WiLoR",
                            once_vs_twice_filtered_position_max_abs_difference_m=float(np.nanmax(abs(twice_position - versions["wilor_smoothed"]["position_camera_m"])))))
    source_count = original_source_check(args.candidate_root / "qa_source_baseline.json")
    assert global_summary["unique_source_frames"] == sum(r["frames"] for r in reports)
    assert global_summary["total_variant_rows"] == sum(r["frames"] * 4 for r in reports)
    assert global_summary["common_valid_source_frames"] == common_total
    report = dict(status="passed", unique_frames=sum(r["frames"] for r in reports),
                  variant_rows=sum(r["frames"] * 4 for r in reports), common_valid_source_frames=common_total,
                  source_files_unchanged=source_count, shared_opening_reference=refs.tolist(),
                  opening_reference_sample_count=len(pooled),
                  checks=["Manifest frame order and distinct SDK-image versus host timestamp semantics",
                          "Shared raw and once-smoothed position identical across both models",
                          "Raw MPS joint geometry independently reconstructs each model rotation and aperture",
                          "EgoForce raw field retained; built-in Kalman output never used",
                          "Shared pooled references exclude invalid rotation/aperture geometry",
                          "Independent dense Gaussian weights and SVD rotation mean; no second filtering",
                          "Position/rotation/aperture/action validity and common comparison mask",
                          "Invalid rotation remains NaN and filtering does not cross it",
                          "Matrix/quaternion/RPY and continuous 7D/10D action encodings",
                          "Step durations, motion, speed, and summary consistency",
                          "CSV/JSON/NPZ agreement and exact string nanosecond timestamps in JSON",
                          "Prior Sapiens2/fused and continuous WiLoR poses agree; changed aperture references explicitly accounted for",
                          "Original input and prior output SHA256 preserved"], episodes=reports)
    destination = args.candidate_root / "independent_qa.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
