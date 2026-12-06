"""Build and consume paired front/side depth observations on frozen Stack Blocks replays."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil

import cv2
import h5py
import numpy as np

from pose_source import SOURCE_IDS, front_first
from red_observations import hand_state, paint_patch
from stack_policy_env import StackRig, depth_center, scene_cameras, segment
from transport import digest, json_write


LEGACY_PROTOCOL = "front_side_rgbd_equal_weight_cube_centers_v1"
PROTOCOL = "front_first_visible_rgbd_cube_centers_v1"


def centers(rgb, depth, env, view):
    red, green = segment(rgb)
    k = env.k[0] if view == 0 else env.native_k[1]
    return tuple(depth_center(mask, depth, env.cameras[view], k, env.edge) for mask in (green, red))


def fuse(front, side):
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    valid = []
    for index, pair in enumerate(zip(front, side, strict=True)):
        points = [p for p in pair if p is not None]
        valid.append(bool(points))
        if points:
            poses[index, :3, 3] = np.mean(points, axis=0)
    return poses, np.array(valid)


def choose(front, side):
    selected, sources = front_first(front, side)
    poses = np.repeat(np.eye(4)[None], len(selected), axis=0)
    for index, center in enumerate(selected):
        if center is not None:
            poses[index, :3, 3] = center
    return poses, np.array([p is not None for p in selected]), sources


def observe(env, trial, stats, dual, depth, protocol=PROTOCOL):
    if not (dual and depth):
        raise ValueError("The dual RGB-D policy needs both depth maps")
    env.data = trial.data
    hand = env.hand_pose(env.data)
    state = hand_state(hand, trial.grasp)
    front, z0, mask0 = env.view(env.front, "head", depth=True)
    side, z1, mask1 = env.view(env.right, "side", depth=True)
    if trial.patch is not None:
        front = paint_patch(front, *trial.patch)
        z0 = paint_patch(z0, trial.patch[0], 0)
    seen0, seen1 = centers(front, z0, env, 0), centers(side, z1, env, 1)
    sources = {}
    if protocol == PROTOCOL:
        poses, valid, choice = choose(seen0, seen1)
        sources = dict(pose_sources=dict(zip(("green","red"), choice, strict=True)),
                       view_valid=dict(front=[p is not None for p in seen0], side=[p is not None for p in seen1]))
    elif protocol == LEGACY_PROTOCOL:
        poses, valid = fuse(seen0, seen1)
    else:
        raise ValueError(f"Unknown pose protocol {protocol}")
    front_clean = env.clean(front, mask0, 0, state)
    if trial.patch is not None:
        front_clean = paint_patch(front_clean, *trial.patch)
    images = np.stack((front_clean, env.clean(side, mask1, 1, state)))
    tokens, mask, uv = env.tokens(hand, trial.grasp, poses, valid, trial.world_to_board, stats, (0, 1))
    # Simulator position is recorded only after constructing the policy inputs.
    error = float(1000 * np.linalg.norm(poses[1, :3, 3] - trial.fruit.qpos[:3])) if valid[1] else None
    trial.obs_log.append(dict(frame=trial.frames, green_visible=bool(valid[0]), cube_visible=bool(valid[1]),
                              cube_visible_front=seen0[1] is not None, right_depth_valid=seen1[1] is not None,
                              front_depth_valid=seen0[1] is not None, cube_center_error_mm=error, **sources))
    return images, tokens, mask, uv


def rebuild(job):
    source, output, scene, names, calibration, reference, stats = job
    cv2.setNumThreads(1)
    rig = StackRig(scene, scene_cameras(scene, calibration, reference))
    receipts = {}
    try:
        for name in names:
            target = output / (name + ".h5")
            temp = target.with_suffix(".partial")
            shutil.copyfile(source / (name + ".h5"), temp)
            with h5py.File(temp, "r+") as item:
                rig.set_board(item["board_true"][:])
                to_board = np.linalg.inv(item["board_est"][:])
                qpos, commands = item["qpos"][:], item["commands"][:]
                blocks = {k: item[k][:] for k in ("ict", "mask", "uv", "visibility", "object_valid")}
                source_ids = np.full(blocks["object_valid"].shape, -1, dtype=np.int8)
                source_ids[:,0] = np.where(blocks["object_valid"][:,0], SOURCE_IDS["front"], SOURCE_IDS["missing"])
                for i, frame in enumerate(item["frames"][:]):
                    rig.set_qpos(qpos[frame])
                    hand = rig.hand_pose(rig.data)
                    grasp = int(commands[frame - 1, -1]) if frame else 0
                    front, z0, mask0 = rig.view(rig.front, "head", depth=True)
                    side, z1, mask1 = rig.view(rig.right, "side", depth=True)
                    if i == 0:
                        state = hand_state(hand, grasp)
                        rendered = np.stack((rig.clean(front, mask0, 0, state), rig.clean(side, mask1, 1, state)))
                        if not np.array_equal(rendered, item["rgb"][i]):
                            raise ValueError(f"Stored and re-rendered RGB differ for {name}")
                    patch = item["front_patch"][i]
                    side_centers = centers(side, z1, rig, 1)
                    visible_front = centers(front, z0, rig, 0)
                    masked_front = centers(paint_patch(front, patch, (0, 0, 0)), paint_patch(z0, patch, 0), rig, 0)
                    for layout, front_centers in enumerate((visible_front, masked_front, (None, None)), 1):
                        poses, valid, sources = choose(front_centers, side_centers)
                        source_ids[i, layout] = [SOURCE_IDS[s] for s in sources]
                        tokens, mask, uv = rig.tokens(hand, grasp, poses, valid, to_board, stats, (0, 1))
                        if layout == 3:
                            uv[0] = np.nan
                        for key, value in (("ict", tokens), ("mask", mask), ("uv", uv), ("object_valid", valid),
                                           ("visibility", (front_centers[1] is not None, side_centers[1] is not None))):
                            blocks[key][i, layout] = value
                for key, value in blocks.items():
                    item[key][:] = value
                item.create_dataset("rgbd_pose_source", data=source_ids)
                item.attrs["dual_rgbd_pose"] = PROTOCOL
            temp.replace(target)
            receipts[name] = digest(target)
    finally:
        rig.close()
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "output", "metadata", "calibration", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source = args.source / "ours_input"
    if args.output.resolve() == source.resolve():
        parser.error("The derived dataset needs a separate output directory")
    manifest = json.loads((source / "manifest.json").read_text())
    receipts = json.loads((source / "receipts.json").read_text())
    stats = json.loads(args.metadata.read_text())["dataset_stats"]["pos"]
    stats = tuple(np.asarray(stats[k], dtype=np.float32) for k in ("mean", "std"))
    episodes = defaultdict(list)
    for name in manifest["counts"]:
        episodes[receipts[name]["source_episode"]].append(name)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(source, args.output, args.source / "replay" / episode, names, args.calibration, args.reference, stats)
            for episode, names in episodes.items()]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for batch in pool.map(rebuild, jobs):
            for name, sha in batch.items():
                receipts[name].update(h5_sha256=sha, dual_rgbd_pose=PROTOCOL)
            print("Regenerated", len(batch), "replays", flush=True)
    json_write(args.output / "receipts.json", receipts)
    manifest.update(dual_rgbd_pose=PROTOCOL, source_manifest_sha256=digest(source / "manifest.json"),
                    dual_rgbd_source_sha256=digest(Path(__file__)), pose_source_ids=SOURCE_IDS)
    json_write(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
