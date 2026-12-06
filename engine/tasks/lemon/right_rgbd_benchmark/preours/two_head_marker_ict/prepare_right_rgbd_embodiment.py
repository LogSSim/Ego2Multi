"""Add calibrated right RGB-D geometry and front occlusions to the native replay split."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from camera_rig import screen_patch
from embodiment_tokens import ARM_NAMES, NATIVE_VIEW_LAYOUTS, RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS
from eval_embodiment import make_env
from eval_fixed_dual import continuous_axis
from replay_dataset import SIZE, write_json
from rgb_masks import largest_component, semantic_masks


def randomized_patch(env, rng):
    reference, _ = screen_patch("fixed_black", env.cameras[0], env.all_k[0], SIZE[::-1])
    x0, y0, x1, y1 = reference
    x = (x0 + x1) // 2 + int(rng.integers(-26, 27))
    y = (y0 + y1) // 2 + int(rng.integers(-18, 19))
    width = int(rng.integers(46, 102))
    height = int(rng.integers(30, 72))
    box = (max(0, x-width//2), max(0, y-height//2), min(SIZE[0], x+(width+1)//2), min(SIZE[1], y+(height+1)//2))
    if box == reference:
        return x0+1, y0, x1+1, y1
    return box


def record_rgbd(env, source, patch, stats):
    data = env.scene.data
    texture = env.table.texture_for(source["board_true"][:])
    env.table.display(texture)
    board = source["board_est"][:]
    world_to_board = np.linalg.inv(board)
    qpos, commands = source["qpos"][:], source["commands"][:]
    frames = source["frames"][:]
    original_mask = source["mask"][:,0]
    original_tokens = source["ict"][:,0]
    original_uv = source["uv"][:,0]
    front_visible = source["visibility"][:,0]
    ict = np.empty((len(frames), 4, *original_tokens.shape[1:]), dtype=np.float32)
    masks = np.empty((len(frames), 4, *original_mask.shape[1:]), dtype=bool)
    anchors = np.empty((len(frames), 4, 2, 2), dtype=np.float32)
    visible = np.zeros((len(frames), 4, 2), dtype=bool)
    ict[:,0], masks[:,0], anchors[:,0] = original_tokens, original_mask, original_uv
    visible[:,0,0] = front_visible
    priors = [None, None, None]
    axes = [board[:3,1].copy() for _ in priors]
    reset_ring = None
    right_depth_count = 0
    x0, y0, x1, y1 = patch
    for i, frame in enumerate(frames):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(env.model, data)
        front = env.scene.rgb("head")
        right, _ = env.right_rgb(texture)
        has_depth = env.right_depth_lemon is not None
        right_depth_count += has_depth
        masked = front.copy()
        masked[y0:y1, x0:x1] = 0
        hand = env.hand_pose(data)
        cameras = env.camera_poses(hand)
        grasp = int(commands[frame-1,-1]) if frame else 0
        for index, (layout, images) in enumerate((("fix_right", [front, right]),
                                                   ("fix_right", [masked, right]), ("right", [right]))):
            poses, valid, priors[index] = env.detect(images, layout, cameras, priors[index], grasp)
            if index == 0 and i == 0 and valid[0]:
                reset_ring = poses[0].copy()
            if index == 2 and not valid[0] and reset_ring is not None:
                poses[0], valid[0] = reset_ring, True
            if valid[1]:
                rotation = continuous_axis(poses[1, :3, :3], axes[index])
                poses[1, :3, :3], axes[index] = rotation, rotation[:,0].copy()
            state, mask, uv = env.tokens(world_to_board, hand, grasp, poses, valid, cameras, "fix_right", *stats)
            if index == 2:
                uv[0] = np.nan
            ict[i,index+1], masks[i,index+1], anchors[i,index+1] = state, mask, uv
        visible[i,1] = (front_visible[i], has_depth)
        visible[i,2] = (np.count_nonzero(largest_component(semantic_masks(masked)[0])) >= 22, has_depth)
        visible[i,3,1] = has_depth
    return dict(ict=ict, mask=masks, uv=anchors, visibility=visible,
                front_patch=np.repeat(np.asarray(patch, dtype=np.int32)[None], len(frames), axis=0)), right_depth_count


def prepare_shard(args, stats, robot, young, episodes):
    cv2.setNumThreads(1)
    env = make_env(args.scene, args.calibration, args.menagerie, robot, young, "dual_axis")
    env.arm_conditioning = True
    env.enable_right_rgbd()
    records = []
    try:
        for episode in episodes:
            destination = args.out/(episode+".h5")
            if destination.is_file():
                with h5py.File(destination, "r") as existing:
                    if existing.attrs["right_rgbd_pose"] != RIGHT_RGBD_POSE:
                        raise ValueError(f"Incompatible RGB-D replay {destination}")
                    frames = len(existing["frames"])
                    found = int(existing.attrs["right_depth_windows"])
                records.append(dict(episode=episode, windows=frames, right_depth_windows=found))
                continue
            example = int(episode.rsplit("_", 1)[-1])
            rng = np.random.default_rng([args.seed, ARM_NAMES.index(robot), int(young is not None), example])
            with h5py.File(args.base/(episode+".h5"), "r") as original:
                inputs, found = record_rgbd(env, original, randomized_patch(env, rng), stats)
                partial = destination.with_suffix(".partial")
                with h5py.File(partial, "w") as target:
                    target.attrs.update(original.attrs)
                    target.attrs["right_rgbd_pose"] = RIGHT_RGBD_POSE
                    target.attrs["right_depth_windows"] = found
                    for name in original:
                        if name not in inputs:
                            original.copy(name, target)
                    for name, values in inputs.items():
                        target.create_dataset(name, data=values)
                partial.replace(destination)
            records.append(dict(episode=episode, windows=len(inputs["mask"]), right_depth_windows=found))
    finally:
        env.close()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "scene", "calibration", "menagerie", "metadata", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--seed", type=int, default=58431)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_per_split is not None and args.limit_per_split < 1):
        parser.error("Expected positive worker and episode counts")
    source = json.loads((args.base/"manifest.json").read_text())
    metadata = json.loads(args.metadata.read_text())
    if tuple(source["layouts"]) != NATIVE_VIEW_LAYOUTS or metadata["reference_sha256"] != source["init_sha256"]:
        raise ValueError("Original replay manifest and normalization metadata must match")
    stats = tuple(np.asarray(metadata["dataset_stats"]["pos"][name], dtype="f4") for name in ("mean", "std"))
    jobs, splits = [], {name: [] for name in source["splits"]}
    for robot in source["robots"]:
        for material, young in source["materials"].items():
            start = f"{robot}_{material}_"
            episodes = []
            for mode, names in source["splits"].items():
                group = [name for name in names if name.startswith(start)][:args.limit_per_split]
                splits[mode].extend(group)
                episodes.extend(group)
            jobs.extend((robot, young, episodes[i::3]) for i in range(min(3, len(episodes))))
    for mode, names in splits.items():
        selected = set(names)
        splits[mode] = [name for name in source["splits"][mode] if name in selected]
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(source=str(args.base.resolve()), seed=args.seed, splits=splits,
                right_rgbd_pose=RIGHT_RGBD_POSE, layouts=list(RGBD_VIEW_LAYOUTS),
                front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:], RGBD_DUAL_VIEW_PROBABILITIES)),
                                        mask="random black rectangle held for the replay",
                                        dropout="front RGB zeroed, front excluded from geometry, ring can use the clear reset"))
    plan_path = args.out/"plan.json"
    if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Existing RGB-D replay data belongs to a different plan")
    write_json(plan_path, plan)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(prepare_shard, args, stats, *job) for job in jobs]
        for result in as_completed(pending):
            records.extend(result.result())
            print(dict(episodes=len(records), planned=sum(map(len, splits.values())),
                       depth_windows=sum(row["right_depth_windows"] for row in records)), flush=True)
    counts = {row["episode"]: row["windows"] for row in records}
    expected = {name: source["counts"][name] for names in splits.values() for name in names}
    if counts != expected:
        raise ValueError("RGB-D preparation changed the replay or window counts")
    manifest = dict(source, **plan, counts=counts)
    write_json(args.out/"manifest.json", manifest)
    write_json(args.out/"depth_coverage.json", sorted(records, key=lambda row: row["episode"]))


if __name__ == "__main__":
    main()
