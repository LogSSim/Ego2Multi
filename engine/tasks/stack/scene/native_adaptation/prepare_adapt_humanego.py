"""Package the native-arm traces in the released HumanEgo camera-frame format."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import preprocess

# Match the original simulator evaluator's upstream plus shared renderer imports.
preprocess.__path__.append("/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess")
sys.path.append("/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/runtime")
import reproduce_humanego_lemon as paper
from native_stack import NativeStackRig, load
from prepare_stack_humanego import contour_mask
from red_observations import resized_intrinsics, set_camera
from stack_policy_env import scene_cameras, segment
from transport import digest, json_write


def camera_path(args, episode, variant, rig, frames):
    if variant:
        return (np.broadcast_to(rig.cameras[0], (frames, 4, 4)), rig.native_k[0],
                "calibrated_FIX")
    source = args.prior / "baseline" / "episodes" / episode / "head/geometry.npz"
    with np.load(source, allow_pickle=False) as geometry:
        transforms = geometry["T_head_marker"]
        valid = np.isfinite(transforms).all(axis=(1, 2))
        indices = np.flatnonzero(valid)
        if len(indices) < 2:
            raise ValueError(f"No calibrated HEAD path for {episode}")
        rows = np.linspace(indices[0], indices[-1], frames)
        nearest = np.argmin(np.abs(rows[:, None] - indices), axis=1)
        transforms = np.linalg.inv(transforms[indices[nearest]])
        intrinsic = geometry["K_head"]
    return transforms, intrinsic, "recorded_HEAD_poses_on_native_renders"


def pose(body):
    transform = np.eye(4)
    transform[:3, :3] = body.xmat.reshape(3, 3)
    transform[:3, 3] = body.xpos
    return transform.tolist()


def render_session(job):
    args, record, spec = job
    cv2.setNumThreads(1)
    name, source, variant = (record[key] for key in ("name", "source_episode", "variant"))
    folder = args.optimized / "replay" / source
    target = args.out / "humanego_input"
    evidence = target / "receipts" / (name + ".json")
    if evidence.is_file():
        row = load(evidence)
        assert row["native_trace_sha256"] == record["trace_sha256"]
        assert row["native_augmentation_receipt_sha256"] == digest(args.out / "ours_input/receipts.json")
        return name, row
    model_path = args.out / spec["model"]
    trace_path = args.out / record["trace"]
    assert digest(model_path) == spec["model_sha256"] and digest(trace_path) == record["trace_sha256"]
    model = mujoco.MjModel.from_binary_path(str(model_path))
    rig = NativeStackRig(folder, spec["robot"], model, scene_cameras(folder, args.calibration, args.reference_scene))
    with np.load(trace_path, allow_pickle=False) as trace:
        positions, commands = trace["qpos"], trace["commands"]
    cameras, intrinsic, camera_source = camera_path(args, source, variant, rig, len(positions))
    small_k = resized_intrinsics(intrinsic, .25)
    drawable = np.ones((5, 5), np.uint8)
    labels = target / "source" / "sessions" / name / "preprocess/all_data"
    staging = target / "clean" / name
    staging.mkdir(parents=True, exist_ok=True)
    frames = []
    try:
        rig.set_texture(rig.fixed_texture)
        for i, (qpos, camera) in enumerate(zip(positions, cameras, strict=True)):
            if variant == 0:
                set_camera(model, "head", camera, intrinsic, 1280, 720)
            rig.set_qpos(qpos)
            rgb, _, arm = rig.view(rig.front, "head")
            remove = cv2.dilate(arm, drawable)
            red, green = segment(rgb)
            remove[(red > 0) | (green > 0)] = 0
            cleaned = cv2.inpaint(rgb, remove, 3, cv2.INPAINT_TELEA) if remove.any() else rgb
            frames.append(cleaned)
            hand = rig.hand_pose(rig.data)
            grasp = int(commands[i - 1, -1]) if i else 0
            # The released packer assigns the manipulated object to obj1.
            objects = {f"obj{rank}": dict(name=color + "_block", T_obj_to_world=pose(rig.data.body(color + "_body")))
                       for rank, color in enumerate(("green", "red"), 1)}
            meta = dict(idx=i, original_frame_index=i, image_timestamp_ns=round(i * 1e9 / 15),
                        time_s=i / 15, w=rgb.shape[1], h=rgb.shape[0], k=small_k.tolist(),
                        c2w=camera.tolist(), anchor_key="obj1",
                        world_transforms=dict(cam0=cameras[0].tolist(), virtual_static_anchor=np.eye(4).tolist()),
                        is_finished=int(i == len(positions) - 1), complete_valid_future_steps=0,
                        world_frame="desk_marker", camera_role=camera_source, image_eye="left")
            frame_dir = labels / f"{i:05d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            paper.write_json(frame_dir / "training_data.json",
                             dict(metadata=meta, entities=dict(hands={"left": dict(T_hand_to_world=hand.tolist(),
                                                                                   grasp=grasp)}, objects=objects), obs={}))
    finally:
        rig.close()
    np.savez(staging / "cleaned_rgb.npz", rgb=np.asarray(frames)[:, None], frame_index=np.arange(len(frames)))
    paper.contour_mask = contour_mask
    _, counts = paper.prepare_session((target / "source", target / "clean", target / "overlay",
                                      args.upstream / "cfg/preprocess/base", name))
    result = dict(source_episode=source, camera=camera_source, counts=counts,
                  native_trace_sha256=record["trace_sha256"],
                  native_augmentation_receipt_sha256=digest(args.out / "ours_input/receipts.json"))
    evidence.parent.mkdir(parents=True, exist_ok=True)
    json_write(evidence, result)
    print(name, camera_source, counts, flush=True)
    return name, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "optimized", "prior", "calibration", "reference-scene", "upstream"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-variants", type=int, default=3)
    ap.add_argument("--val-variants", type=int, default=2)
    args = ap.parse_args()
    gate = load(args.out / "replay_gate.json")
    assert gate["training_qualified"]
    spec = {r["episode"]: r for r in gate["results"]}
    receipts = load(args.out / "ours_input/receipts.json")
    split = {role: sorted(k for k, r in receipts.items()
                          if r["role"] == role and r["variant"] < cap)
             for role, cap in (("train", args.train_variants), ("validation", args.val_variants))}
    assert len(split["train"]) == len(gate["split"]["train"]) * args.train_variants
    assert len(split["validation"]) == len(gate["split"]["validation"]) * args.val_variants
    jobs = [(args, receipts[k], spec[receipts[k]["source_episode"]]) for k in split["train"] + split["validation"]]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        prepared = dict(pool.map(render_session, jobs))
    target = args.out / "humanego_input"
    assert {r["source_episode"] for r in prepared.values()}.isdisjoint(gate["split"]["test"])
    paper.write_json(target / "overlay/split.json", split)
    paper.retime(SimpleNamespace(previous=target / "overlay", dataset=target / "cam0",
                                camera_reference="first", workers=args.workers))
    data = load(target / "cam0/dataset.json")
    data.update(sources="Native ALOHA renders; calibrated HEAD poses on nominal replays and FIX on augmentations",
                split=split, physical_replay_gate_sha256=digest(args.out / "replay_gate.json"),
                receipts=prepared, held_out=gate["split"]["test"])
    json_write(target / "cam0/dataset.json", data)


if __name__ == "__main__":
    main()
