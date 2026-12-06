"""Package qualified HEAD observations for the released HumanEgo camera-frame baseline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

import reproduce_humanego_lemon as paper
from transport import digest, json_write


def contour_mask(image, center, intrinsic, entity):
    height, width = image.shape[:2]
    u, v = paper.project(center[None], intrinsic)[0]
    radius = .055 * intrinsic[0, 0] / center[2]
    left, top = np.maximum(np.floor([u - radius, v - radius]).astype(int), 0)
    right, bottom = np.minimum(np.ceil([u + radius, v + radius]).astype(int), [width, height])
    mask = np.zeros((height, width), np.uint8)
    if right > left and bottom > top:
        sample = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        if entity == "obj1":
            color = cv2.inRange(sample, (0, 103, 48), (13, 255, 255)) | cv2.inRange(
                sample, (163, 103, 48), (179, 255, 255))
        else:
            color = cv2.inRange(sample, (36, 112, 48), (85, 255, 255))
        mask[top:bottom, left:right] = color
    return mask


def measured_objects(record):
    objects = {}
    for i, color in enumerate(("green", "red"), 1):
        pose = np.eye(4)
        pose[:3, 3] = record[color + "_xyz_m"]
        pose[:3, :3] = Rotation.from_euler("z", record["yaw_rad"][color]).as_matrix()
        objects[f"obj{i}"] = dict(name=color + "_block", T_obj_to_world=pose.tolist())
    return objects


def export_session(job):
    out, upstream, name, trial = job
    cv2.setNumThreads(1)
    source = out / "actions" / name / "actions_marker_ours.npz"
    if digest(source) != trial["source_actions_sha256"]:
        raise ValueError(f"Source actions have changed: {name}")
    with np.load(source, allow_pickle=False) as f:
        ids, ns, time, valid, pose, grasp = [f[key] for key in (
            "frame_index", "head_image_timestamp_ns", "time_s", "action_valid", "T_marker_grasp", "grasp_state")]
    with np.load(out / "baseline" / "episodes" / name / "head" / "geometry.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["frame_index"], ids)
        np.testing.assert_array_equal(f["head_image_timestamp_ns"], ns)
        cameras = np.linalg.inv(f["T_head_marker"])
        k_native = f["K_head"]
    visual = out / "visual" / (name + ".h5")
    receipt = json.loads(visual.with_suffix(".json").read_text())
    if digest(visual) != receipt["sha256"]:
        raise ValueError(f"Source visual data failed validation: {name}")
    with h5py.File(visual, "r") as f:
        np.testing.assert_array_equal(f["frame_index"][:], ids)
        np.testing.assert_array_equal(f["head_image_timestamp_ns"][:], ns)
        rgb = f["rgb"][:]
    objects = measured_objects(json.loads((out / "replay" / name / "reconstruction.json").read_text()))
    target = out / "humanego_input"
    cleaned = target / "clean" / name
    cleaned.mkdir(exist_ok=True, parents=True)
    np.savez(cleaned / "cleaned_rgb.npz", rgb=rgb[:, None], frame_index=ids)
    first = next(c.tolist() for c in cameras if np.isfinite(c).all())
    sx = rgb.shape[2] / 1280
    sy = rgb.shape[1] / 720
    intrinsic = (np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ k_native).tolist()
    source_dir = target / "source" / "sessions" / name / "preprocess" / "all_data"
    for i, (frame, seconds, stamp) in enumerate(zip(ids, time, ns)):
        camera = cameras[i].tolist() if np.isfinite(cameras[i]).all() else None
        hands = {"left": dict(T_hand_to_world=pose[i].tolist(), grasp=int(grasp[i]))} if valid[i] else {}
        meta = dict(idx=i, original_frame_index=int(frame), image_timestamp_ns=int(stamp), time_s=float(seconds),
                    w=rgb.shape[2], h=rgb.shape[1], k=intrinsic, c2w=camera, anchor_key="obj1",
                    world_transforms=dict(cam0=first, virtual_static_anchor=np.eye(4).tolist()),
                    is_finished=int(i == len(ids) - 1), complete_valid_future_steps=0,
                    world_frame="desk_marker", camera_role="head", image_eye="left",
                    recipe_id="ours_hawor_pinch_v1")
        frame_dir = source_dir / f"{i:05d}"
        frame_dir.mkdir(exist_ok=True, parents=True)
        paper.write_json(frame_dir / "training_data.json", dict(
            metadata=meta, entities=dict(hands=hands, objects=objects), obs={}))
    paper.contour_mask = contour_mask
    return paper.prepare_session((target / "source", target / "clean", target / "overlay",
                                  upstream / "cfg" / "preprocess" / "base", name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = args.out
    tasks = json.loads((out / "replay" / "summary.json").read_text())
    if not tasks["training_qualified"] or tasks["successes"] * 100 < tasks["total"] * 95:
        raise ValueError("Recorded replay is below the 95% training requirement")
    split = json.loads((out / "split.json").read_text())
    rows = {row["episode"]: row for row in tasks["results"] if row["success"]}
    fit = {part: [ep for ep in split[part] if ep in rows] for part in ("train", "validation")}
    if not all(fit.values()) or set(fit["train"] + fit["validation"]) & set(split["test"]):
        raise ValueError("Train, validation, and held-out captures must be disjoint")
    target = out / "humanego_input"
    rendered = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(out, args.upstream, ep, rows[ep]) for ep in fit["train"] + fit["validation"]]
        for ep, counts in pool.map(export_session, jobs):
            rendered[ep] = counts
            print(ep, counts, flush=True)
    paper.write_json(target / "overlay" / "split.json", fit)
    paper.write_json(target / "overlay" / "dataset.json",
                     dict(source="verified 1118 and synchronized cleaned HEAD", sessions=rendered))
    paper.retime(SimpleNamespace(previous=target / "overlay", dataset=target / "cam0",
                                camera_reference="first", workers=args.workers))
    json_write(target / "cam0" / "comparison_split.json", dict(**fit, test=split["test"]))


if __name__ == "__main__":
    main()
