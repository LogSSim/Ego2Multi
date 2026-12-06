#!/usr/bin/env python3
"""Attach post-processed trajectory fields to the existing nn_v5 review assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def json_value(value):
    value = np.asarray(value)
    if value.ndim == 0:
        value = value.item()
        return value if isinstance(value, (bool, int, str)) else (float(value) if np.isfinite(value) else None)
    if value.dtype.kind in "biu":
        return value.tolist()
    if value.dtype.kind in "OUS":
        return value.tolist()
    return [[json_value(item) for item in row] if np.asarray(row).ndim else json_value(row)
            for row in value]


def finite_point(point):
    point = np.asarray(point, float)
    return point.tolist() if point.shape == (3,) and np.isfinite(point).all() else None


def atomic_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def attach(viewer_output: Path, post_root: Path):
    index_path = viewer_output / "index.json"
    index = json.loads(index_path.read_text())
    attached, skipped = [], []
    for summary in index.get("episodes", []):
        detail_path = viewer_output / summary["data_url"]
        post_path = post_root / summary["name"] / "trajectory.npz"
        if not post_path.is_file() or not detail_path.is_file():
            skipped.append(summary["name"])
            continue
        detail = json.loads(detail_path.read_text())
        with np.load(post_path, allow_pickle=False) as result:
            required = {"frame_index", "position_camera_m", "original_position_camera_m",
                        "processing_mask", "phase", "position_repaired", "rotation_repaired",
                        "object_far_diagnostic", "review_required"}
            missing = required - set(result.files)
            if missing:
                raise ValueError(f"{post_path}: missing fields {sorted(missing)}")
            frame_index = np.asarray(result["frame_index"])
            viewer_indices = np.asarray([frame["index"] for frame in detail["frames"]])
            np.testing.assert_array_equal(frame_index, viewer_indices)
            if len(frame_index) != len(detail["frames"]):
                raise ValueError(f"Frame count mismatch for {summary['name']}")
            positions = np.asarray(result["position_camera_m"], float)
            original = np.asarray(result["original_position_camera_m"], float)
            object_position = np.asarray(result["object_positions_camera_m"], float) if "object_positions_camera_m" in result else None
            object_valid = np.asarray(result["object_valid"], bool) if "object_valid" in result else None
            if object_position is None:
                object_path = post_path.with_name("object_positions.npz")
                if object_path.is_file():
                    with np.load(object_path, allow_pickle=False) as objects:
                        object_position = np.asarray(objects["position_camera_m"], float)
                        object_valid = np.asarray(objects["constraint_valid"], bool)
            if object_valid is None:
                object_valid = np.zeros(len(frame_index), bool)
            for row, row_index in zip(detail["frames"], range(len(frame_index))):
                row.update(
                    post_position=finite_point(positions[row_index]),
                    post_original_position=finite_point(original[row_index]),
                    post_processing_mask=bool(result["processing_mask"][row_index]),
                    post_phase=str(result["phase"][row_index]),
                    post_position_repaired=bool(result["position_repaired"][row_index]),
                    post_rotation_repaired=bool(result["rotation_repaired"][row_index]),
                    post_object_valid=bool(object_valid[row_index]),
                    post_object_position=(finite_point(object_position[row_index])
                                          if object_position is not None and object_valid[row_index]
                                          else None),
                    post_object_far=bool(result["object_far_diagnostic"][row_index]),
                    post_review_required=bool(result["review_required"][row_index]),
                )
            metadata = json.loads(str(result["metadata_json"])) if "metadata_json" in result else {}
        detail["post_process"] = dict(source=str(post_path), source_sha256=sha256(post_path),
            trajectory_version=metadata.get("schema_version", 1), phase_selection=metadata.get("phase_selection"),
            excluded_trajectory_exactly_preserved=metadata.get("excluded_trajectory_exactly_preserved"),
            current_coordinate_frame="zed_left_rectified_optical", current_point="grasp_center")
        atomic_json(detail_path, detail)
        summary["post_process"] = dict(available=True, source_sha256=sha256(post_path),
                                        source=str(post_path), phase_selection=metadata.get("phase_selection"))
        attached.append(summary["name"])
    index["post_process"] = dict(root=str(post_root), attached_episodes=attached,
                                  skipped_episodes=skipped, coordinate_frame="ZED left optical")
    index["updated_unix_s"] = __import__("time").time()
    atomic_json(index_path, index)
    return dict(attached=attached, skipped=skipped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer-output", type=Path, default=ROOT / "visualize/grasp_nn_v5/output")
    parser.add_argument("--post-root", type=Path, default=ROOT / "best_post_process/results_first_cycle_v2")
    args = parser.parse_args()
    result = attach(args.viewer_output.resolve(), args.post_root.resolve())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
