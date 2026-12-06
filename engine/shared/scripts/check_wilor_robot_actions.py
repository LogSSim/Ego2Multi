#!/usr/bin/env python3
"""Independent numerical audit of HumanEgo actions derived from WiLoR.

Uses the original repository geometry/grasp implementations as references.
It reads predictions and action exports; only the QA report is written.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.AriaHandsTypes import MidpointFrameBuilder


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def reference_function(relative_path, function_name, class_name=None):
    """Load the exact pure function AST without importing model dependencies."""
    path = ROOT / relative_path
    tree = ast.parse(path.read_text(), filename=str(path))
    scope = tree.body
    if class_name:
        scope = next(node.body for node in scope if isinstance(node, ast.ClassDef)
                     and node.name == class_name)
    func = next(node for node in scope if isinstance(node, ast.FunctionDef)
                and node.name == function_name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                        names=[ast.alias(name="annotations")], level=0), func], type_ignores=[])
    namespace = {"np": np}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[function_name]


ORIGINAL_GRASP_PASS = reference_function(
    "preprocess/WiLoRHands.py", "_smooth_grasp_detection", "WiLoRHandsGenerator")
ORIGINAL_ROT6D = reference_function("utils/utils_math.py", "rotmat_to_o6d")
ORIGINAL_ROT6D_DECODE = reference_function("utils/utils_math.py", "o6d_to_rotmat")


def reference_grasp(raw, valid, window, flicker, passes=2):
    frames = [SimpleNamespace(hand_r=SimpleNamespace(grasp_state=int(value)) if ok else None,
                              hand_l=None) for value, ok in zip(raw, valid)]
    sequence = SimpleNamespace(hands=frames)
    cfg = SimpleNamespace(grasp_flicker_max_len=flicker)
    for _ in range(passes):
        ORIGINAL_GRASP_PASS(SimpleNamespace(cfg=cfg), sequence, size=window)
    return np.asarray([frame.hand_r.grasp_state if frame.hand_r else -1 for frame in frames])


def assert_pose_geometry(transforms, valid, tolerance=3e-6):
    transforms = np.asarray(transforms)[valid]
    assert np.isfinite(transforms).all()
    r = transforms[:, :3, :3].astype(np.float64)
    orth_error = float(np.max(np.abs(r.transpose(0, 2, 1) @ r - np.eye(3))))
    det_error = float(np.max(np.abs(np.linalg.det(r) - 1)))
    assert orth_error < tolerance, orth_error
    assert det_error < tolerance, det_error
    np.testing.assert_allclose(transforms[:, 3], np.tile([0, 0, 0, 1], (len(r), 1)), atol=1e-7)
    return {"max_orthogonality_error": orth_error, "max_determinant_error": det_error}


def check_source_unchanged(root):
    baseline_path = root / "wilor_robot_actions_source_baseline.json"
    baseline = json.loads(baseline_path.read_text())
    count = 0
    for episode, files in baseline.items():
        for name, info in files.items():
            path = root / episode / name
            assert path.stat().st_size == info["size"], str(path)
            assert path.stat().st_mtime_ns == info["mtime_ns"], str(path)
            assert sha256(path) == info["sha256"], str(path)
            count += 1
    return {"files_checked": count, "size_mtime_sha256_unchanged": True,
            "baseline": str(baseline_path.resolve())}


def check_episode(ep):
    with np.load(ep / "hand_pose_wilor_official.npz", allow_pickle=False) as archive:
        source = {k: archive[k] for k in archive.files}
    with np.load(ep / "wilor_robot_actions.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    metadata = json.loads(str(data["metadata_json"]))
    assert str(data["camera_name"]) == "zed_left" and str(data["hand"]) == "right"
    assert not bool(data["robot_base_calibrated"])
    assert metadata["robot_base_calibrated"] is False
    assert metadata["actual_robot_commands_sent"] is False
    assert metadata["geometry_smoothing"] is False
    assert metadata["keypoint_interpolation"] is False
    for name in ("T_base_tcp", "xarm_xyz_mm_rpy_rad", "gripper_position"):
        assert name not in data, f"Uncalibrated robot field exists: {name}"
    assert metadata["source_sha256"] == sha256(ep / "hand_pose_wilor_official.npz")
    p = source["keypoints_camera_m"][:, 1].astype(np.float64)
    n = len(p)
    valid = data["valid"]
    needed = p[:, [0, 1, 5, 6, 8, 11]]
    hand_valid = source["output_present"][:, 1] & np.isfinite(needed).all((1, 2)) & (needed[..., 2] > 0).all(1)
    np.testing.assert_array_equal(data["grasp_valid"], hand_valid)
    for field in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "camera_matrix"):
        np.testing.assert_array_equal(data[field], source[field])
    midpoint = (p[:, 0] + p[:, 1]) / 2
    expected = np.full((n, 4, 4), np.nan)
    builder = MidpointFrameBuilder()
    previous = None
    for i in range(n):
        if not hand_valid[i]:
            previous = None
            continue
        r = builder.build(p[i, 0], p[i, 1], p[i, 6], p[i, 8], p[i, 5], midpoint[i], previous)
        if r is None:
            previous = None
            continue
        expected[i] = np.eye(4)
        expected[i, :3, :3] = r
        expected[i, :3, 3] = midpoint[i]
        previous = r
    np.testing.assert_array_equal(valid, np.isfinite(expected).all((1, 2)))
    np.testing.assert_allclose(data["T_camera_gripper"], expected, atol=1e-12)
    geometry = assert_pose_geometry(expected, valid)
    gap = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    palm = np.linalg.norm(p[:, 11] - p[:, 5], axis=1)
    raw = np.full(n, -1)
    raw[hand_valid] = np.where(palm[hand_valid] > .01,
                              gap[hand_valid] / palm[hand_valid] < 1,
                              gap[hand_valid] < .105).astype(int)
    np.testing.assert_array_equal(data["grasp_state_raw"], raw)
    np.testing.assert_allclose(data["pinch_distance_m"], gap, atol=1e-12)
    np.testing.assert_allclose(data["palm_length_m"], palm, atol=1e-12)
    for passes, field in ((1, "grasp_state_smoothed_pass1"), (2, "grasp_state")):
        np.testing.assert_array_equal(data[field], reference_grasp(raw, hand_valid, 5, 5, passes))
    np.testing.assert_array_equal(data["gripper_open_fraction"][hand_valid],
                                  1 - data["grasp_state"][hand_valid])
    first = np.flatnonzero(valid)[0]
    np.testing.assert_allclose(expected[first] @ data["T_first_gripper"][valid], expected[valid], atol=1e-12)
    np.testing.assert_allclose(data["T_first_gripper"][first], np.eye(4), atol=1e-12)
    for pose_key, action_key, rpy_key in (
        ("T_camera_gripper", "action_camera_10d", "action_camera_xyz_rpy_grasp"),
        ("T_first_gripper", "relative_first_action_10d", "relative_first_xyz_rpy_grasp")):
        t = data[pose_key][valid]
        a = data[action_key][valid]
        expected6 = np.stack([ORIGINAL_ROT6D(r) for r in t[:, :3, :3]])
        np.testing.assert_allclose(a[:, 3:9], expected6, atol=4e-8)
        decoded = np.stack([ORIGINAL_ROT6D_DECODE(six) for six in a[:, 3:9]])
        np.testing.assert_allclose(decoded, t[:, :3, :3], atol=3e-7)
        np.testing.assert_allclose(a[:, :3], t[:, :3, 3], atol=1e-12)
        np.testing.assert_array_equal(a[:, 9], data["grasp_state"][valid])
        rpy = data[rpy_key][valid]
        np.testing.assert_allclose(Rotation.from_euler("xyz", rpy[:, 3:6]).as_matrix(),
                                  t[:, :3, :3], atol=1e-12)
        np.testing.assert_allclose(rpy[:, :3], t[:, :3, 3], atol=1e-12)
        np.testing.assert_array_equal(rpy[:, 6], data["grasp_state"][valid])
        assert np.isnan(data[action_key][~valid]).all()
    np.testing.assert_allclose(Rotation.from_quat(data["quaternion_xyzw"][valid]).as_matrix(),
                              expected[valid, :3, :3], atol=1e-12)
    return {"episode": ep.name, "frames": n, "valid": int(valid.sum()),
            "action_npz_sha256": sha256(ep / "wilor_robot_actions.npz"),
            "midpoint_matches_repository_builder": True,
            "grasp_matches_original_WiLoRHands_both_passes": True,
            "grasp_0_open_1_closed": True, "rot6d_matches_original_encoder_decoder": True,
            "rpy_and_quaternion_roundtrip": True,
            "uncalibrated_robot_base_fields_absent": True,
            "closed_frames": int((data["grasp_state"] == 1).sum()), **geometry}


def expect_rejected(function, *args):
    try:
        function(*args)
    except (ValueError, TypeError):
        return
    raise AssertionError(f"Invalid input accepted by {function.__name__}")


def transform(euler, translation):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", euler).as_matrix()
    t[:3, 3] = translation
    return t


def check_synthetic(converter, ep):
    with np.load(ep / "hand_pose_wilor_official.npz") as archive:
        indices = archive["frame_index"].copy()
        timestamps = archive["zed_image_timestamp_ns"].copy()
        source = {k: archive[k].copy() for k in archive.files}
    base = transform([.31, -.72, .56], [.4, -.3, .2])
    tcp = transform([-.22, .34, -.67], [.07, -.015, .05])
    config = dict(camera_name="zed_left", translation_unit="m", T_base_camera=base.tolist(),
                  T_tcp_gripper=tcp.tolist(), gripper_open_position=850., gripper_closed_position=20.,
                  gripper_position_unit="synthetic_native")
    # Exercise conversion in memory: no calibrated exports replace real results.
    data, metadata = converter.build_episode(ep, config)
    valid = data["valid"]
    assert metadata["robot_base_calibrated"] and not metadata["actual_robot_commands_sent"]
    # A non-origin point in gripper coordinates reaches the same base position
    # through either camera-gripper or TCP-gripper composition.
    point_gripper = np.array([.04, -.02, .11, 1.])
    point_tcp = tcp @ point_gripper
    via_camera = (base @ data["T_camera_gripper"][valid]) @ point_gripper
    via_tcp = data["T_base_tcp"][valid] @ point_tcp
    np.testing.assert_allclose(via_tcp, via_camera, atol=1e-12)
    np.testing.assert_allclose(data["T_base_tcp"][valid] @ tcp,
                              base @ data["T_camera_gripper"][valid], atol=1e-12)
    assert_pose_geometry(data["T_base_tcp"], valid)
    np.testing.assert_allclose(data["xarm_xyz_mm_rpy_rad"][valid, :3] / 1000,
                              data["T_base_tcp"][valid, :3, 3], atol=1e-12)
    np.testing.assert_allclose(Rotation.from_euler("xyz", data["xarm_xyz_mm_rpy_rad"][valid, 3:]).as_matrix(),
                              data["T_base_tcp"][valid, :3, :3], atol=1e-12)
    np.testing.assert_array_equal(data["gripper_position"][valid & (data["grasp_state"] == 0)], 850.)
    np.testing.assert_array_equal(data["gripper_position"][valid & (data["grasp_state"] == 1)], 20.)
    moving = np.repeat(base[None], len(indices), axis=0)
    moving[:, 0, 3] += np.linspace(0, .25, len(indices))
    dynamic = dict(config, T_base_camera=moving.tolist(), frame_index=indices.tolist(),
                   zed_image_timestamp_ns=timestamps.tolist())
    moving_data, _ = converter.build_episode(ep, dynamic)
    np.testing.assert_allclose(moving_data["T_base_tcp"][valid] @ tcp,
                              moving[valid] @ moving_data["T_camera_gripper"][valid], atol=1e-12)
    # Explicitly verify malformed, ambiguous, and temporally misaligned calibration refusal.
    invalid = [dict(config, camera_name="zed_right"), dict(config, translation_unit="mm"),
               dict(config, episode="wrong_episode"), dict(config, T_base_camera=None),
               dict(config, T_tcp_gripper=None), dict(config, T_base_camera=np.eye(3).tolist()),
               dict(config, T_tcp_gripper=(np.eye(4) * 2).tolist()),
               dict(config, gripper_open_position=20.), dict(config, gripper_open_position=True),
               dict(config, gripper_open_position="850"), dict(config, gripper_closed_position=float("inf")),
               dict(config, gripper_position_unit=""), dict(config, episodes={}),
               dict(dynamic, frame_index=(indices + 1).tolist()),
               dict(dynamic, zed_image_timestamp_ns=(timestamps + 1).tolist()),
               dict(dynamic, frame_index=indices.astype(float).tolist()),
               dict(dynamic, zed_image_timestamp_ns=timestamps.astype(float).tolist())]
    reflection = np.eye(4); reflection[0, 0] = -1
    nan_transform = np.eye(4); nan_transform[0, 3] = np.nan
    scaled = np.eye(4); scaled[0, 0] = 1.1
    invalid += [dict(config, T_tcp_gripper=reflection.tolist()),
                dict(config, T_base_camera=nan_transform.tolist()),
                dict(config, T_base_camera=scaled.tolist())]
    for bad in invalid:
        expect_rejected(converter.calibration_for_episode, bad, ep.name, indices, timestamps)
    # Edge/flicker tests use the real upstream routine as an independent oracle.
    rng = np.random.default_rng(1977)
    tested_sequences = 0
    for length in (1, 2, 5, 6, 11, 40, 120):
        for _ in range(8):
            raw = rng.integers(0, 2, length)
            present = rng.random(length) > .15
            for window in (1, 3, 5):
                actual = raw.copy()
                for passes in (1, 2):
                    actual = converter.smooth_grasp_like_wilor(actual, present, window, 5)
                    expected = reference_grasp(raw, present, window, 5, passes)
                    np.testing.assert_array_equal(actual, expected)
                tested_sequences += 1
    # Missing/negative depth outputs remain invalid and do not become robot coordinates.
    with tempfile.TemporaryDirectory(prefix="wilor_actions_qa_") as tmp:
        fixture = Path(tmp) / "synthetic_episode"
        fixture.mkdir()
        subset = {k: source[k][:8].copy() if source[k].ndim > 0 and len(source[k]) == len(indices)
                  else source[k] for k in source}
        subset["output_present"][0, 1] = False
        subset["keypoints_camera_m"][1, 1, :, 2] = -.1
        subset["keypoints_camera_m"][2, 1, 6] = subset["keypoints_camera_m"][2, 1, 8]
        subset["keypoints_camera_m"][4, 1, 6] = subset["keypoints_camera_m"][4, 1, 8]
        np.savez_compressed(fixture / "hand_pose_wilor_official.npz", **subset)
        fixture_data, _ = converter.build_episode(fixture, config)
        np.testing.assert_array_equal(fixture_data["valid"][:5], [False, False, False, True, True])
        assert fixture_data["pose_orientation_fallback"][4]
        for field in ("T_base_tcp", "xarm_xyz_mm_rpy_rad", "gripper_position", "action_camera_10d"):
            assert np.isnan(fixture_data[field][~fixture_data["valid"]]).all()
    return {"noncommuting_calibration_composition_verified": True,
            "per_frame_calibration_alignment_verified": True, "xarm_mm_and_radians_verified": True,
            "decreasing_gripper_endpoints_verified": True, "rejected_invalid_calibrations": len(invalid),
            "grasp_edge_and_flicker_sequences": tested_sequences,
            "missing_negative_and_degenerate_pose_handling_verified": True,
            "calibrated_results_only_in_memory": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--skip-source-integrity", action="store_true",
                        help="Skip the complete raw-capture size/mtime/SHA256 audit for a lightweight export; numerical action and prediction checks still run")
    parser.add_argument("--output", type=Path,
                        help="Write the QA report to this path instead of DATA_ROOT/wilor_robot_actions_independent_qa.json")
    args = parser.parse_args()
    specification = importlib.util.spec_from_file_location("wilor_action_converter",
                        ROOT / "scripts/convert_wilor_to_robot_actions.py")
    converter = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(converter)
    episodes = sorted(p.parent for p in args.data_root.glob("episode_*/wilor_robot_actions.npz"))
    assert episodes, "No action exports found"
    reports = [check_episode(ep) for ep in episodes]
    synthetic = check_synthetic(converter, episodes[0])
    if args.skip_source_integrity:
        source = {
            "skipped": True,
            "reason": "Explicit --skip-source-integrity: the complete raw-capture size, mtime and SHA256 audit was not run; use the default mode with original capture files to perform it",
            "files_checked": 0,
        }
    else:
        source = check_source_unchanged(args.data_root)
    result = {"passed": True, "independent_reference": "Original MidpointFrameBuilder and AST-executed WiLoRHands/rotation encoder",
              "converter_sha256": sha256(ROOT / "scripts/convert_wilor_to_robot_actions.py"),
              "checker_sha256": sha256(Path(__file__)),
              "total_frames": sum(r["frames"] for r in reports), "episodes": reports,
              "synthetic_tests": synthetic, "source_integrity": source,
              "scope": "Numerical representation and conversion only; does not validate physical hand accuracy, grasp contact, robot calibration or reachability"}
    destination = args.output if args.output is not None else args.data_root / "wilor_robot_actions_independent_qa.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
