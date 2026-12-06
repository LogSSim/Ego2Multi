#!/usr/bin/env python3
"""Independently audit WiLoR/ZED depth fusion without modifying input data.

The numerical checks verify representation and source provenance. They do not
measure physical accuracy: no ground-truth hand poses are available here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = np.asarray([5, 6, 8, 11])

# Independent constants for the declared estimator. This checker does not call
# the estimator to produce its expected values on captured data.
PATCH_RADIUS = 3
MIN_DEPTH_M, MAX_DEPTH_M = .2, 3.
MIN_PATCH_PIXELS = 20
MAX_PATCH_SPREAD_M = .04
ANCHOR_RADIUS_M = .04
MIN_ANCHOR_COUNT = 3
MAX_TRANSLATION_M = .25
TIP_TOLERANCE_M = .03


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def audit_source_integrity(root):
    baseline_path = root / "wilor_depth_fusion_source_baseline.json"
    baseline = json.loads(baseline_path.read_text())
    for name, record in baseline.items():
        path = root / name
        stat = path.stat()
        assert stat.st_size == record["size"], f"Source size changed: {path}"
        assert stat.st_mtime_ns == record["mtime_ns"], f"Source modification time changed: {path}"
        assert digest(path) == record["sha256"], f"Source contents changed: {path}"
    return {"files_checked": len(baseline), "size_mtime_sha256_unchanged": True,
            "baseline": str(baseline_path.resolve())}


def check_transforms(transforms, valid):
    pose = np.asarray(transforms)[valid]
    assert np.isfinite(pose).all(), "Non-finite valid transform"
    rotation = pose[:, :3, :3]
    orthogonal_error = float(np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))))
    determinant_error = float(np.max(np.abs(np.linalg.det(rotation) - 1)))
    assert orthogonal_error < 3e-6, orthogonal_error
    assert determinant_error < 3e-6, determinant_error
    np.testing.assert_allclose(pose[:, 3], np.tile([0, 0, 0, 1], (len(pose), 1)), atol=1e-12)
    return {"maximum_orthogonality_error": orthogonal_error,
            "maximum_rotation_determinant_error": determinant_error}


def check_pose_encodings(data):
    valid = np.asarray(data["valid"], dtype=bool)
    for pose_name, action_name, rpy_name in (
        ("T_camera_gripper", "action_camera_10d", "action_camera_xyz_rpy_grasp"),
        ("T_first_gripper", "relative_first_action_10d", "relative_first_xyz_rpy_grasp"),
    ):
        pose = data[pose_name][valid]
        action = data[action_name][valid]
        np.testing.assert_allclose(action[:, :3], pose[:, :3, 3], atol=1e-12)
        np.testing.assert_allclose(action[:, 3:9], pose[:, :3, :2].reshape(-1, 6), atol=1e-12)
        np.testing.assert_array_equal(action[:, 9], data["grasp_state"][valid])
        rpy = data[rpy_name][valid]
        np.testing.assert_allclose(rpy[:, :3], pose[:, :3, 3], atol=1e-12)
        np.testing.assert_allclose(Rotation.from_euler("xyz", rpy[:, 3:6]).as_matrix(),
                                   pose[:, :3, :3], atol=1e-12)
        np.testing.assert_array_equal(rpy[:, 6], data["grasp_state"][valid])
    np.testing.assert_allclose(Rotation.from_quat(data["quaternion_xyzw"][valid]).as_matrix(),
                               data["T_camera_gripper"][valid, :3, :3], atol=1e-12)
    first = np.flatnonzero(valid)[0]
    np.testing.assert_allclose(data["T_camera_gripper"][first] @ data["T_first_gripper"][valid],
                               data["T_camera_gripper"][valid], atol=1e-12)
    np.testing.assert_allclose(data["T_first_gripper"][first], np.eye(4), atol=1e-12)


def reference_depth_observations(depth, image_points, camera):
    """Read only raw sensor depth and independently perform pinhole lifting."""
    number = len(image_points)
    samples = np.full(number, np.nan)
    mad = np.full(number, np.nan)
    valid = np.zeros(number, dtype=bool)
    xyz = np.full((number, 3), np.nan)
    counts = np.zeros(number, dtype=int)
    h, w = depth.shape
    for index, point in enumerate(image_points):
        if not np.isfinite(point).all():
            continue
        x, y = np.rint(point).astype(int)
        if not (PATCH_RADIUS <= x < w - PATCH_RADIUS and PATCH_RADIUS <= y < h - PATCH_RADIUS):
            continue
        patch = depth[max(0, y - PATCH_RADIUS):min(h, y + PATCH_RADIUS + 1),
                      max(0, x - PATCH_RADIUS):min(w, x + PATCH_RADIUS + 1)]
        retained = patch[np.isfinite(patch) & (patch > MIN_DEPTH_M) & (patch < MAX_DEPTH_M)]
        counts[index] = len(retained)
        if len(retained) < MIN_PATCH_PIXELS:
            continue
        z = float(np.median(retained))
        mad[index] = float(np.median(np.abs(retained - z)))
        if np.percentile(retained, 90) - np.percentile(retained, 10) > MAX_PATCH_SPREAD_M:
            continue
        samples[index] = z
        valid[index] = True
        xyz[index] = [(point[0] - camera[0, 2]) * z / camera[0, 0],
                      (point[1] - camera[1, 2]) * z / camera[1, 1], z]
    return samples, valid, mad, xyz, counts


def reference_position(points_wilor, points_depth, depth_valid, midpoint):
    """Enumerate coherent palm clusters without importing fusion helpers."""
    indices = ANCHORS[depth_valid[ANCHORS]]
    inliers = np.zeros(21, dtype=bool)
    primary = np.asarray([5, 6])
    offset = None
    if depth_valid[primary].all():
        primary_offsets = points_depth[primary] - points_wilor[primary]
        seed = primary_offsets.mean(axis=0)
        if np.linalg.norm(primary_offsets[0] - primary_offsets[1]) <= ANCHOR_RADIUS_M and np.linalg.norm(seed) <= MAX_TRANSLATION_M:
            retained = [5, 6]
            for index in (8, 11):
                if depth_valid[index] and np.linalg.norm(points_depth[index] - points_wilor[index] - seed) <= ANCHOR_RADIUS_M:
                    retained.append(index)
            offset = np.median(points_depth[retained] - points_wilor[retained], axis=0)
            inliers[retained] = True
    if offset is None:
        if len(indices) < MIN_ANCHOR_COUNT:
            return midpoint.copy(), np.zeros(3), inliers, "wilor_fallback"
        offsets = points_depth[indices] - points_wilor[indices]
        distances = np.linalg.norm(offsets[:, None] - offsets[None, :], axis=-1)
        choices = []
        for index in range(len(indices)):
            members = distances[index] <= ANCHOR_RADIUS_M
            choices.append((-int(members.sum()), float(distances[index, members].sum()), index, members))
        _, _, _, members = min(choices, key=lambda item: item[:3])
        if members.sum() < MIN_ANCHOR_COUNT:
            return midpoint.copy(), np.zeros(3), inliers, "wilor_fallback"
        offset = np.median(offsets[members], axis=0)
        inliers[indices[members]] = True
    if np.linalg.norm(offset) > MAX_TRANSLATION_M:
        return midpoint.copy(), np.zeros(3), np.zeros(21, dtype=bool), "wilor_fallback"
    if depth_valid[:2].all() and (np.linalg.norm(
            points_depth[:2] - points_wilor[:2] - offset, axis=1) <= TIP_TOLERANCE_M).all():
        position = np.mean(points_depth[:2], axis=0)
        return position, position - midpoint, inliers, "tip_depth"
    return midpoint + offset, offset, inliers, "palm_depth"


def check_episode(episode):
    original_path = episode / "wilor_robot_actions.npz"
    fused_path = episode / "wilor_depth_fused_actions.npz"
    old = read_npz(original_path)
    fused = read_npz(fused_path)
    prediction = read_npz(episode / "hand_pose_wilor_official.npz")
    metadata = json.loads((episode / "metadata.json").read_text())
    left = metadata["cameras"]["zed"]["left"]
    assert left["rectified"] is True
    assert "optical Z in meters" in metadata["cameras"]["zed"]["saved_depth"]
    camera = np.asarray(left["K"], dtype=float)
    np.testing.assert_array_equal(camera, old["camera_matrix"])
    same_fields = ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "camera_matrix",
                   "time_s", "valid", "grasp_valid", "grasp_state_raw", "grasp_state_smoothed_pass1",
                   "grasp_state", "gripper_open_fraction", "camera_name", "hand", "robot_base_calibrated")
    for name in same_fields:
        np.testing.assert_array_equal(fused[name], old[name], err_msg=f"Changed original field {name}")
    np.testing.assert_array_equal(fused["T_camera_gripper_wilor"], old["T_camera_gripper"])
    np.testing.assert_array_equal(fused["T_camera_gripper"][:, :3, :3], old["T_camera_gripper"][:, :3, :3])
    assert not bool(fused["robot_base_calibrated"])
    for name in ("T_base_tcp", "xarm_xyz_mm_rpy_rad", "gripper_position"):
        assert name not in fused, f"Uncalibrated robot-base field: {name}"
    check_pose_encodings(fused)
    geometry = check_transforms(fused["T_camera_gripper"], fused["valid"])
    records = [json.loads(line) for line in (episode / "frames.jsonl").read_text().splitlines() if line.strip()]
    n = len(records)
    assert n == len(old["valid"])
    points = prediction["keypoints_camera_m"][:, 1].astype(float)
    # 2D inputs are the existing WiLoR projections, not a new 2D detector.
    image_points = prediction["keypoints_projection_px"][:, 1].astype(float)
    np.testing.assert_array_equal(fused["keypoints_wilor_camera_m"], points)
    np.testing.assert_array_equal(fused["keypoints_projection_px_wilor"], image_points)
    np.testing.assert_allclose(fused["keypoints_fused_camera_m"], points + fused["translation_offset_m"][:, None], atol=1e-12)
    for joint, field in ((0, "thumb_tip_camera_m"), (1, "index_tip_camera_m")):
        np.testing.assert_array_equal(fused[field + "_wilor"], old[field])
        np.testing.assert_allclose(fused[field], fused["keypoints_fused_camera_m"][:, joint], atol=1e-12)
    np.testing.assert_allclose((fused["thumb_tip_camera_m"] + fused["index_tip_camera_m"]) / 2,
                               fused["T_camera_gripper"][:, :3, 3], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(fused["thumb_tip_camera_m"] - fused["index_tip_camera_m"], axis=-1),
                               old["pinch_distance_m"], atol=1e-12)
    support_counts = []
    source_counts = {name: 0 for name in ("tip_depth", "palm_depth", "wilor_fallback")}
    accepted_points = 0
    accepted_tips = 0
    sources = fused["position_source"].astype(str)
    for frame, record in enumerate(records):
        assert int(record["index"]) == int(fused["frame_index"][frame])
        assert int(record["zed"]["image_timestamp_ns"]) == int(fused["zed_image_timestamp_ns"][frame])
        with np.load(episode / record["file"], allow_pickle=False) as capture:
            depth = capture["zed_depth_m"]
            assert depth.shape == tuple(reversed(left["image_size"]))
        sample, sample_valid, mad, point_depth, counts = reference_depth_observations(depth, image_points[frame], camera)
        np.testing.assert_array_equal(fused["depth_sample_valid"][frame], sample_valid)
        np.testing.assert_allclose(fused["depth_sample_m"][frame, sample_valid], sample[sample_valid], atol=1e-7, rtol=0)
        np.testing.assert_allclose(fused["keypoints_depth_camera_m"][frame, sample_valid], point_depth[sample_valid], atol=1e-7, rtol=0)
        comparable_mad = np.isfinite(fused["depth_patch_mad_m"][frame]) & np.isfinite(mad)
        np.testing.assert_allclose(fused["depth_patch_mad_m"][frame, comparable_mad], mad[comparable_mad], atol=1e-7, rtol=0)
        np.testing.assert_allclose(fused["depth_patch_mad_m"][frame, sample_valid], mad[sample_valid], atol=1e-7, rtol=0)
        expected_t, expected_offset, inliers, expected_source = reference_position(
            points[frame], point_depth, sample_valid, old["T_camera_gripper"][frame, :3, 3])
        assert sources[frame] == expected_source, (episode.name, frame, sources[frame], expected_source)
        np.testing.assert_array_equal(fused["anchor_inlier"][frame], inliers)
        assert int(fused["depth_support_count"][frame]) == int(inliers.sum())
        np.testing.assert_allclose(fused["T_camera_gripper"][frame, :3, 3], expected_t, atol=1e-7, rtol=0)
        np.testing.assert_allclose(fused["translation_offset_m"][frame], expected_offset, atol=1e-7, rtol=0)
        if expected_source == "wilor_fallback":
            np.testing.assert_array_equal(fused["T_camera_gripper"][frame], old["T_camera_gripper"][frame])
        source_counts[expected_source] += 1
        support_counts.append(int(inliers.sum()))
        accepted_points += int(sample_valid.sum())
        accepted_tips += int(sample_valid[:2].sum())
    np.testing.assert_array_equal(fused["fused_valid"], sources != "wilor_fallback")
    corrections = np.linalg.norm(fused["translation_offset_m"], axis=-1)
    original_steps = np.linalg.norm(np.diff(old["T_camera_gripper"][:, :3, 3], axis=0), axis=-1)
    fused_steps = np.linalg.norm(np.diff(fused["T_camera_gripper"][:, :3, 3], axis=0), axis=-1)
    return {"episode": episode.name, "frames": n, "valid": int(fused["valid"].sum()),
            "position_sources": source_counts, "depth_supported_frames": int(fused["fused_valid"].sum()),
            "accepted_depth_points": accepted_points, "total_depth_point_candidates": n * 21,
            "accepted_fingertip_depth_points": accepted_tips,
            "maximum_palm_support": max(support_counts),
            "translation_correction_median_m": float(np.median(corrections)),
            "translation_correction_maximum_m": float(corrections.max()),
            "original_step_median_m": float(np.median(original_steps)),
            "fused_step_median_m": float(np.median(fused_steps)),
            "original_step_p95_m": float(np.percentile(original_steps, 95)),
            "fused_step_p95_m": float(np.percentile(fused_steps, 95)),
            "original_step_maximum_m": float(original_steps.max()),
            "fused_step_maximum_m": float(fused_steps.max()),
            "maximum_fused_step_frame_index": int(fused["frame_index"][np.argmax(fused_steps) + 1]),
            "position_source_switches": int(np.count_nonzero(sources[1:] != sources[:-1])),
            "rotation_and_grasp_exactly_preserved": True,
            "raw_depth_sampling_backprojection_and_source_logic_verified": True,
            "pose_encodings_and_relative_transform_verified": True,
            "uncalibrated_robot_fields_absent": True,
            "fused_actions_sha256": digest(fused_path), **geometry}


def check_synthetic(reference_episode):
    """Exercise missing depth, background, invalid poses, and both anchor paths."""
    specification = importlib.util.spec_from_file_location(
        "depth_fusion_under_audit", ROOT / "scripts/fuse_wilor_zed_depth_actions.py")
    fusion = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(fusion)
    camera = np.array([[100., 0, 32.], [0, 100., 32.], [0, 0, 1.]])
    uv = np.tile([32.25, 32.75], (21, 1))
    flat = np.full((64, 64), .75, np.float32)
    samples, points, valid, mad = fusion.sample_depth(flat, uv, camera)
    assert valid.all()
    np.testing.assert_allclose(samples, .75)
    np.testing.assert_allclose(points, np.tile([.25 * .75 / 100, .75 * .75 / 100, .75], (21, 1)))
    np.testing.assert_array_equal(mad, 0.)
    sample_cases = 1
    for bad_value in (np.nan, np.inf, -np.inf, 0., .2, 3., 4.):
        assert not fusion.sample_depth(np.full_like(flat, bad_value), uv, camera)[2].any()
        sample_cases += 1
    for count, expected in ((19, False), (20, True)):
        sparse = np.full_like(flat, np.nan)
        sparse[30:37, 29:36].flat[:count] = .75
        # rint([32.25, 32.75]) is [32, 33].
        assert bool(fusion.sample_depth(sparse, uv, camera)[2].all()) is expected
        sample_cases += 1
    spread = flat.copy()
    spread[30:37, 29:36].flat[:25] = 1.
    assert not fusion.sample_depth(spread, uv, camera)[2].any()
    sample_cases += 1
    for coordinate in ((2., 32.), (61., 32.), (32., 2.), (32., 61.), (np.nan, 32.)):
        assert not fusion.sample_depth(flat, np.tile(coordinate, (21, 1)), camera)[2].any()
        sample_cases += 1

    model_points = np.zeros((21, 3)); model_points[:, 2] = .7
    model_points[0] = [-.1, 0, .7]; model_points[1] = [.1, 0, .7]
    model_points[5] = [-.03, .1, .7]; model_points[6] = [.03, .1, .7]
    model_points[8] = [-.03, .06, .7]; model_points[11] = [.03, .06, .7]
    true_offset = np.array([.01, -.02, .05])
    sensed = model_points + true_offset
    flags = np.zeros(21, bool); flags[[5, 6]] = True
    measured, inliers = fusion.anchor_offset(sensed, flags, model_points)
    np.testing.assert_allclose(measured, true_offset)
    np.testing.assert_array_equal(np.flatnonzero(inliers), [5, 6])
    flags[[8, 11]] = True
    sensed[8] += [.2, 0, 0]
    measured, inliers = fusion.anchor_offset(sensed, flags, model_points)
    np.testing.assert_allclose(measured, true_offset)
    np.testing.assert_array_equal(np.flatnonzero(inliers), [5, 6, 11])
    sensed = model_points + true_offset
    sensed[5] += [.2, 0, 0]
    measured, inliers = fusion.anchor_offset(sensed, flags, model_points)
    np.testing.assert_allclose(measured, true_offset)
    np.testing.assert_array_equal(np.flatnonzero(inliers), [6, 8, 11])
    flags[:] = False; flags[[5, 8]] = True
    assert fusion.anchor_offset(model_points + true_offset, flags, model_points)[0] is None
    flags[ANCHORS] = True
    assert fusion.anchor_offset(model_points + [0., 0., .3], flags, model_points)[0] is None
    anchor_cases = 5

    original = read_npz(reference_episode / "wilor_robot_actions.npz")
    n = len(original["valid"])
    small = {key: value[:4].copy() if value.ndim and len(value) == n else value.copy()
             for key, value in original.items() if key != "metadata_json"}
    small["camera_matrix"] = camera
    small["valid"][:] = [True, True, True, False]
    small["T_camera_gripper"][:] = np.eye(4)
    small["T_camera_gripper"][:, :3, 3] = [0, 0, .7]
    small["T_camera_gripper"][3] = np.nan
    small["thumb_tip_camera_m"][:] = model_points[0]
    small["index_tip_camera_m"][:] = model_points[1]
    image_points = model_points[:, :2] / model_points[:, 2:3] * 100 + 32
    source_points = np.full((4, 2, 21, 3), np.nan)
    source_points[:, 1] = model_points
    source_uv = np.full((4, 2, 21, 2), np.nan)
    source_uv[:, 1] = image_points
    with tempfile.TemporaryDirectory(prefix="wilor-depth-qa-") as tmp:
        episode = Path(tmp)
        (episode / "frames").mkdir()
        (episode / "metadata.json").write_text(json.dumps({"cameras": {"zed": {
            "left": {"rectified": True, "K": camera.tolist(), "image_size": [64, 64]},
            "saved_depth": "float32 optical Z in meters, aligned to rectified left; NaN/Inf invalid"}}}))
        np.savez(episode / "wilor_robot_actions.npz", **small)
        np.savez(episode / "hand_pose_wilor_official.npz", frame_index=small["frame_index"],
                 zed_image_timestamp_ns=small["zed_image_timestamp_ns"], camera_matrix=camera,
                 keypoints_camera_m=source_points, keypoints_projection_px=source_uv)
        records = []
        for frame in range(4):
            depth = flat.copy()
            if frame == 1:
                u, v = np.rint(image_points[1]).astype(int)
                depth[v-3:v+4, u-3:u+4] = 1.2
            if frame == 2:
                depth[:] = np.nan
            filename = f"frames/{frame:06d}.npz"
            np.savez(episode / filename, zed_depth_m=depth, zed_left_rgb=np.zeros((64, 64, 3), np.uint8))
            records.append({"index": int(small["frame_index"][frame]), "file": filename,
                            "zed": {"image_timestamp_ns": int(small["zed_image_timestamp_ns"][frame])}})
        manifest = episode / "frames.jsonl"
        manifest.write_text("\n".join(json.dumps(item) for item in records) + "\n")
        result, metadata = fusion.build_episode(episode)
        np.testing.assert_array_equal(result["position_source"], ["tip_depth", "palm_depth", "wilor_fallback", "wilor_fallback"])
        np.testing.assert_array_equal(result["fused_valid"], [True, True, False, False])
        np.testing.assert_array_equal(result["T_camera_gripper"][2], small["T_camera_gripper"][2])
        np.testing.assert_array_equal(result["translation_offset_m"][2], 0.)
        assert np.isnan(result["T_camera_gripper"][3]).all()
        assert np.isnan(result["translation_offset_m"][3]).all()
        assert not result["depth_sample_valid"][3].any()
        np.testing.assert_array_equal(result["grasp_state"], small["grasp_state"])
        np.testing.assert_array_equal(result["T_camera_gripper"][:, :3, :3], small["T_camera_gripper"][:, :3, :3])
        assert metadata["actual_robot_commands_sent"] is False
        records[0]["zed"]["image_timestamp_ns"] += 1
        manifest.write_text("\n".join(json.dumps(item) for item in records) + "\n")
        try:
            fusion.build_episode(episode)
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched image/depth timestamp was accepted")
    return {"depth_patch_cases": sample_cases, "anchor_cases": anchor_cases,
            "tip_palm_fallback_invalid_pose_paths_verified": True,
            "invalid_depth_and_background_rejected": True,
            "subpixel_optical_z_backprojection_verified": True,
            "frame_timestamp_misalignment_rejected": True,
            "synthetic_data_only_in_temporary_directory": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--skip-source-integrity", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    episodes = sorted(path.parent for path in args.data_root.glob("episode_*/wilor_depth_fused_actions.npz"))
    assert episodes, "No fused action files found"
    reports = [check_episode(episode) for episode in episodes]
    synthetic = check_synthetic(episodes[0])
    source = ({"skipped": True, "reason": "Explicit --skip-source-integrity", "files_checked": 0}
              if args.skip_source_integrity else audit_source_integrity(args.data_root))
    result = {"passed": True, "total_frames": sum(report["frames"] for report in reports),
              "episodes": reports, "source_integrity": source,
              "synthetic_tests": synthetic,
              "checker_sha256": digest(__file__),
              "scope": "Numerical fusion, representation, and source provenance only. No ground-truth physical accuracy, robot calibration, contact, or reachability evaluation.",
              "2d_keypoint_origin": "Existing WiLoR projected 3D joints; no separate 2D detector was run",
              "temporal_smoothing": False}
    output = args.output or args.data_root / "wilor_depth_fusion_independent_qa.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
