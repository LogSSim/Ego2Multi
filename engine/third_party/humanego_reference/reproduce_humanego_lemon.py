#!/usr/bin/env python3
"""Train the published HumanEgo recipe on the 1118 head-left lemon demos."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from functools import lru_cache, partial
import json
from pathlib import Path

import cv2
import numpy as np


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


def project(points, intrinsic):
    pixels = points @ intrinsic.T
    return pixels[:, :2] / pixels[:, 2:]


def contour_mask(image, center, intrinsic, entity):
    height, width = image.shape[:2]
    u, v = project(center[None], intrinsic)[0]
    radius = (0.065 if entity == "obj1" else 0.10) * intrinsic[0, 0] / center[2]
    left, top = np.maximum(np.floor([u - radius, v - radius]).astype(int), 0)
    right, bottom = np.minimum(np.ceil([u + radius, v + radius]).astype(int), [width, height])
    mask = np.zeros((height, width), np.uint8)
    if right <= left or bottom <= top:
        return mask
    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    limits = ((18, 70, 50), (45, 255, 255)) if entity == "obj1" else ((90, 65, 35), (140, 255, 255))
    mask[top:bottom, left:right] = cv2.inRange(hsv, *limits)
    return mask


def prepare_session(job):
    from preprocess.KptsSelector import KeypointsSelectorEngine
    from preprocess.VisualKpts import VisualKptsEngine

    source, cleaned, output, cfg_root, name = job
    cv2.setNumThreads(1)
    selector = KeypointsSelectorEngine(str(cfg_root / "KptsSelector.yaml"))
    visual = VisualKptsEngine(str(cfg_root / "VisualKpts.yaml"))
    source = source / "sessions" / name / "preprocess" / "all_data"
    output = output / "sessions" / name / "preprocess" / "all_data"
    cleaned = cleaned / name / "cleaned_rgb.npz"
    with np.load(cleaned) as data:
        images = data["rgb"][:, 0]
        original_frame_indices = data["frame_index"]
    frames = sorted(source.glob("*/training_data.json"))
    if len(frames) != len(images):
        raise ValueError(f"Image count differs from label count for {name}")
    counts = {"frames": len(frames), "valid_windows": 0, "obj1_rendered": 0, "obj2_rendered": 0,
              "latched_frames": 0, "gripper_rendered": 0}
    latch = last_lemon = local_keypoints = None
    for row, path in enumerate(frames):
        record = json.loads(path.read_text())
        metadata = record["metadata"]
        if metadata["original_frame_index"] != int(original_frame_indices[row]):
            raise ValueError(f"Image and pose index differ at {path}")
        if row and original_frame_indices[row] != original_frame_indices[row - 1] + 1:
            latch = last_lemon = local_keypoints = None
        image = cv2.cvtColor(images[row], cv2.COLOR_RGB2BGR)
        if image.shape[:2] != (metadata["h"], metadata["w"]):
            raise ValueError(f"Image and calibrated intrinsics differ at {path}")
        objects = record["entities"]["objects"]
        # HumanEgo's manipulated object is the anchor and receives motion supervision.
        record["entities"]["objects"] = {
            key: objects[previous] for key, previous in (("obj1", "obj2"), ("obj2", "obj1")) if previous in objects
        }
        objects = record["entities"]["objects"]
        metadata["anchor_key"] = "obj1"
        hand = record["entities"]["hands"].get("left")
        closed = hand is not None and hand["grasp"] > 0.5
        if metadata["c2w"] is not None:
            cam_from_world = np.linalg.inv(metadata["c2w"])
            intrinsic = np.asarray(metadata["k"])
            if closed:
                hand_world = np.asarray(hand["T_hand_to_world"])
                if latch is None:
                    observed = np.asarray(objects["obj1"]["T_obj_to_world"]) if "obj1" in objects else last_lemon
                    if observed is not None:
                        latch = np.linalg.solve(hand_world, observed)
                if latch is not None:
                    objects["obj1"] = {"name": "lemon", "T_obj_to_world": (hand_world @ latch).tolist()}
                    counts["latched_frames"] += 1
            else:
                latch = None
                if "obj1" in objects:
                    last_lemon = np.asarray(objects["obj1"]["T_obj_to_world"])

            keypoints = {}
            for key in ("obj1", "obj2"):
                if key not in objects:
                    continue
                pose = cam_from_world @ objects[key]["T_obj_to_world"]
                if pose[2, 3] <= 0.05:
                    continue
                if key == "obj1" and latch is not None and local_keypoints is not None:
                    points = local_keypoints @ pose[:3, :3].T + pose[:3, 3]
                    uv = project(points[points[:, 2] > 0.05], intrinsic)
                else:
                    mask = contour_mask(image, pose[:3, 3], intrinsic, key)
                    if mask.any():
                        # The recorded RGB is quarter resolution. Sample the thin ring outline
                        # before the released selector's fixed-pixel erosion removes it.
                        dense = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                        uv = (np.asarray(selector.select_points(dense)) + 0.5) / 3 - 0.5
                    else:
                        uv = np.empty((0, 2))
                    if key == "obj1" and len(uv):
                        rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(intrinsic).T
                        local_keypoints = (rays * pose[2, 3] - pose[:3, 3]) @ pose[:3, :3]
                if len(uv):
                    keypoints[key] = uv.tolist()
                    counts[f"{key}_rendered"] += 1
            for rank, key in enumerate(("obj1", "obj2")):
                if key in keypoints:
                    image = visual.process_single_obj(image, np.asarray(keypoints[key]), visual.cfg.obj_colors[rank])
            if hand is not None:
                pose_cam = cam_from_world @ hand["T_hand_to_world"]
                image = visual.process_single_gripper(image, pose_cam, closed, intrinsic)
                counts["gripper_rendered"] += 1
            record["obs"]["objects_kpts"] = {key: {"uv": uv} for key, uv in keypoints.items()}
        else:
            latch = last_lemon = local_keypoints = None

        frame = output / path.parent.name
        frame.mkdir(parents=True, exist_ok=True)
        image_file = frame / "rgb_WoArm_WArmObjKpts.png"
        if not cv2.imwrite(str(image_file), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(image_file)
        record["obs"]["rgb_WoArm_WArmObjKpts_path"] = str(image_file)
        counts["valid_windows"] += int(metadata["complete_valid_future_steps"] >= 50)
        write_json(frame / "training_data.json", record)
    return name, counts


def prepare(args):
    split = json.loads((args.previous / "split.json").read_text())
    names = split["train"] + split["validation"]
    if len(set(names)) != 50 or len(split["train"]) != 49:
        raise ValueError("Expected the existing disjoint 49/1 demonstration split")
    args.dataset.mkdir(parents=True, exist_ok=True)
    jobs = [(args.previous, args.cleaned, args.dataset, args.upstream / "cfg" / "preprocess" / "base", name)
            for name in names]
    receipts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, receipt in pool.map(prepare_session, jobs):
            receipts[name] = receipt
            print(name, receipt, flush=True)
    write_json(args.dataset / "split.json", split)
    write_json(args.dataset / "dataset.json", {
        "source": str(args.previous), "cleaned_head_left": str(args.cleaned), "sessions": receipts,
        "hand_source": "1118 stereo pinch midpoint and HaWoR; same measured depth object labels",
        "object_preprocessing": "HumanEgo contour overlays on LaMa-cleaned RGB, RGB-D pose labels, lemon latch",
    })


def midpoint_pose(first, second):
    from utils.utils_math import interpolate_pose

    first, second = np.asarray(first), np.asarray(second)
    pos, rotation = interpolate_pose(first[:3, 3], first[:3, :3], second[:3, 3], second[:3, :3], 0.5)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, pos
    return result.tolist()


def midpoint_record(first, second, reference):
    a, b = first["metadata"], second["metadata"]
    meta = dict(a, time_s=(a["time_s"] + b["time_s"]) / 2,
                image_timestamp_ns=(a["image_timestamp_ns"] + b["image_timestamp_ns"]) // 2,
                recorded_observation=False, is_finished=0, complete_valid_future_steps=0)
    meta["c2w"] = midpoint_pose(a["c2w"], b["c2w"]) if a["c2w"] is not None and b["c2w"] is not None else None
    meta["world_transforms"] = dict(a["world_transforms"], cam0=reference if reference is not None else meta["c2w"])
    entities = {}
    for group, field in (("hands", "T_hand_to_world"), ("objects", "T_obj_to_world")):
        left, right = first["entities"][group], second["entities"][group]
        entities[group] = {k: dict(left[k], **{field: midpoint_pose(left[k][field], right[k][field])})
                           for k in left if k in right}
    return dict(first, metadata=meta, entities=entities)


def retime_session(job):
    source, output, name, fixed_reference = job
    suffix = Path("sessions") / name / "preprocess" / "all_data"
    original = [json.loads(path.read_text()) for path in sorted((source / suffix).glob("*/training_data.json"))]
    valid = np.array([record["metadata"]["c2w"] is not None and "left" in record["entities"]["hands"]
                      for record in original])
    reference = (next(record["metadata"]["c2w"] for record in original if record["metadata"]["c2w"] is not None)
                 if fixed_reference else None)
    if fixed_reference:
        # Match DatasetGen's fixed cam0 and one-shot object initialization. The
        # frame-specific c2w remains available for reprojection and the image.
        objects = {}
        for key in ("obj1", "obj2"):
            objects[key] = next(record["entities"]["objects"][key] for record in original
                                if key in record["entities"]["objects"])
        latch = None
        for record in original:
            entities = record["entities"]
            hand = entities["hands"].get("left")
            if hand is not None and hand["grasp"] > 0.5:
                hand_world = np.asarray(hand["T_hand_to_world"])
                if latch is None:
                    latch = np.linalg.solve(hand_world, objects["obj1"]["T_obj_to_world"])
                objects["obj1"] = dict(objects["obj1"], T_obj_to_world=(hand_world @ latch).tolist())
            else:
                latch = None
            entities["objects"] = dict(objects)
            record["metadata"]["world_transforms"]["cam0"] = reference
    indices = np.array([item["metadata"]["original_frame_index"] for item in original])
    times = np.array([item["metadata"]["time_s"] for item in original])
    continuity = (np.diff(indices) == 1) & (np.abs(np.diff(times) - 1 / 15) < 0.025)
    left_positions = []
    horizons = []
    destination = output / suffix
    for row, record in enumerate(original):
        meta = record["metadata"]
        valid_horizon = row + 25 < len(original) and valid[row:row+26].all() and continuity[row:row+25].all()
        meta.update(recorded_observation=True, complete_valid_future_steps=50 if valid_horizon else 0, idx=2 * row)
        if valid_horizon:
            hand = record["entities"]["hands"]["left"]["T_hand_to_world"]
            left_positions.append(np.linalg.solve(meta["world_transforms"]["cam0"], hand)[:3, 3].tolist())
            horizons.append(float(times[row+25] - times[row]))
        records = [record]
        if row + 1 < len(original):
            between = midpoint_record(record, original[row+1], reference)
            between["metadata"]["idx"] = 2 * row + 1
            records.append(between)
        for item in records:
            frame = destination / f"{item['metadata']['idx']:05d}"
            frame.mkdir(parents=True, exist_ok=True)
            write_json(frame / "training_data.json", item)
    return name, left_positions, horizons


def retime(args):
    split = json.loads((args.previous / "split.json").read_text())
    args.dataset.mkdir(parents=True, exist_ok=True)
    jobs = [(args.previous, args.dataset, name, args.camera_reference == "first")
            for name in split["train"] + split["validation"]]
    positions, horizons, counts = [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, sample_positions, seconds in pool.map(retime_session, jobs):
            counts[name] = len(sample_positions)
            if name in split["train"]:
                positions.extend(sample_positions)
                horizons.extend(seconds)
    points = np.asarray(positions)
    if not all(counts.values()) or abs(float(np.median(horizons)) - 50 / 30) > 0.02:
        raise ValueError("Expected all episodes and an approximately 1.67-second action horizon")
    write_json(args.dataset / "split.json", split)
    write_json(args.dataset / "normalization.json", dict(
        pos=dict(mean=points.mean(axis=0).tolist(), std=np.maximum(points.std(axis=0), 1e-4).tolist()),
        fit_recordings=split["train"], validation_excluded=True))
    write_json(args.dataset / "dataset.json", dict(
        source=str(args.previous), source_camera_rate_hz=15, action_label_rate_hz=30,
        reference_camera=args.camera_reference, kinematic_latch_from_initial_scene=args.camera_reference == "first",
        sources="Real frames as sample starts; interpolation between adjacent calibrated poses",
        valid_windows=counts, median_50_step_horizon_s=float(np.median(horizons))))
    print(f"{len(positions)} training windows, median 50-step horizon {np.median(horizons):.4f} s", flush=True)


def train(args):
    import torch
    import yaml
    import training.FlowMatchingDataloader as data
    import training.FlowMatchingTrainer as trainer

    class LemonDataset(data.FlowMatchingDataloader):
        def _frame_has_required_fields(self, record):
            return (super()._frame_has_required_fields(record)
                    and record["metadata"].get("recorded_observation", True)
                    and record["metadata"]["complete_valid_future_steps"] >= self.pred_horizon)

        def __getitem__(self, index):
            result = super().__getitem__(index)
            record = data.read_json(self.samples[index])
            meta = record["metadata"]
            uv = np.full(2, 0.5, np.float32)
            anchor = record["entities"]["objects"].get(meta["anchor_key"])
            if anchor is not None:
                pose = np.linalg.solve(meta["c2w"], anchor["T_obj_to_world"])
                if pose[2, 3] > 0.05:
                    pixel = project(pose[:3, 3][None], np.asarray(meta["k"]))[0] / [meta["w"], meta["h"]]
                    uv = np.clip(pixel, 0, 1).astype(np.float32)
            result["anchor_uv"] = torch.from_numpy(uv)
            return result

    data.read_json = lru_cache(maxsize=15000)(data.read_json)
    trainer.FlowMatchingDataloader = LemonDataset
    trainer.DataLoader = partial(torch.utils.data.DataLoader, persistent_workers=args.workers > 0)
    split = json.loads((args.dataset / "split.json").read_text())
    normalization = json.loads((args.normalization or args.dataset / "normalization.json").read_text())
    if normalization["fit_recordings"] != split["train"] or not normalization["validation_excluded"]:
        raise ValueError("Position statistics must come from exactly the training demonstrations")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "dataset_stats.json", {"pos": normalization["pos"]})
    release = yaml.safe_load((args.upstream / "cfg" / "training" / "serve_bread" / "HumanEgo.yaml").read_text())
    names = {field.name for field in fields(trainer.TrainConfig)}
    options = {key: value for key, value in release.items() if key in names}
    options.update(
        model_horizon_weighting=release["model_h_weighting"], model_horizon_beta=release["model_h_beta"],
        task=None, data_sources=None, out_dir=str(args.out), single_hand_side="left",
        use_aux_obj_dynamics=True, use_aux_visual_foresight=True, use_aux_temporal_contrastive=True,
        use_state_noise=True, state_grasp_noise_std=0.02, make_video=False,
        num_workers=args.workers, epochs=args.epochs,
        MPS_PATHS_TRAIN=[str(args.dataset / "sessions" / name) for name in split["train"]],
        MPS_PATHS_EVAL=[str(args.dataset / "sessions" / name) for name in split["validation"]],
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected an H20 with bfloat16 support")
    trainer.main(trainer.TrainConfig(**options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="stage", required=True)
    prep = subcommands.add_parser("prepare")
    prep.add_argument("--previous", type=Path, required=True)
    prep.add_argument("--cleaned", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=8)
    timing = subcommands.add_parser("retime")
    timing.add_argument("--previous", type=Path, required=True)
    timing.add_argument("--camera-reference", choices=("first", "current"), default="first")
    timing.add_argument("--workers", type=int, default=8)
    training = subcommands.add_parser("train")
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--normalization", type=Path)
    training.add_argument("--epochs", type=int, default=400)
    training.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    {"prepare": prepare, "retime": retime, "train": train}[args.stage](args)


if __name__ == "__main__":
    main()
