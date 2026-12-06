"""Rebuild masked object tokens from the front camera along the frozen training replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2
import h5py
import mujoco
import numpy as np

from select49 import read, sha
from setting2000 import CALIBRATION, LEMON_SCENE, RED_NEW, RED_OLD, REFERENCE_META, REPO, STACK_SOURCE, fixed_inputs_sha, task_data

import preprocess
preprocess.__path__.append(str(REPO / "repo/preprocess"))
from eval_fixed_dual import ExperimentalRig, continuous_axis
from red_observations import RedRig, camera_setup, paint_patch
from replay_dataset import Scene
from stack_policy_env import StackRig, scene_cameras

DATA = Path("/opt/ego2multi/workspace/data/humanego/ego_49_1_front_20261202")


def prepare(job):
    task, name, expected, retargeted = job
    cv2.setNumThreads(1)
    target = DATA / task / (name + ".npz")
    path = task_data(task) / (name + ".h5")
    if sha(path) != expected:
        raise ValueError(f"Frozen replay changed: {name}")
    if target.is_file():
        with np.load(target) as previous:
            if str(previous["record_sha256"]) != expected:
                raise ValueError(f"Cached geometry differs: {name}")
        return name
    with h5py.File(path) as h:
        source = name.split("__")[0]
        if task == "stack":
            directory = STACK_SOURCE / "replay" / source
            env = StackRig(directory, scene_cameras(directory, CALIBRATION, LEMON_SCENE / "reconstruction.json"))
        elif task == "red":
            directory = next(p / source for p in (RED_OLD, RED_NEW) if (p / source / "scene.xml").is_file())
            env = RedRig(directory, camera_setup(CALIBRATION, LEMON_SCENE / "reconstruction.json", retargeted))
        else:
            env = ExperimentalRig(Scene(LEMON_SCENE, 320), LEMON_SCENE, CALIBRATION)
        try:
            create_arrays(env, task, h, target, expected)
        finally:
            env.close()
    return name


def create_arrays(env, task, data, target, expected):
    pos = read(REFERENCE_META)["dataset_stats"]["pos"]
    stats = tuple(np.array(pos[k], dtype=np.float32) for k in ("mean", "std"))
    board = data["board_est"][:]
    inverse = np.linalg.inv(board)
    frames, commands, poses = (data[key][:] for key in ("frames", "commands", "qpos"))
    patches = data["front_patch"][:]
    lemon = task == "lemon"
    if lemon:
        texture = env.table.texture_for(data["board_true"][:])
    else:
        env.set_board(data["board_true"][:])
    priors = [None, None]
    axes = [board[:3, 1].copy() for _ in priors]
    memory = None
    records = {k: [] for k in ("ict", "mask", "uv", "visibility")}
    for index, frame in enumerate(frames):
        if lemon:
            env.scene.data.qpos[:] = poses[frame]
            mujoco.mj_forward(env.model, env.scene.data)
            hand = env.hand_pose(env.scene.data)
        else:
            env.set_qpos(poses[frame])
            hand = env.hand_pose(env.data)
        grasp = int(commands[frame-1, -1]) if frame else 0
        if lemon:
            cameras = env.camera_poses(hand)
            (front,), _ = env.capture(hand, grasp, (0,), texture)
        else:
            front, _, right, depth, _ = env.capture(right=False, depth=False)
            if right is not None or depth is not None:
                raise ValueError("Unexpected right camera")
        masked = paint_patch(front, patches[index], (0, 0, 0))
        states, masks, anchors, vis = [], [], [], []
        for mode, rgb in enumerate((front, masked, None)):
            if lemon:
                if rgb is None:
                    objects = np.repeat(np.eye(4)[None], 2, axis=0)
                    valid = np.zeros(2, bool)
                    if memory is not None:
                        objects[0], valid[0] = memory, True
                else:
                    objects, valid, priors[mode] = env.detect([rgb], "fix", cameras, priors[mode], grasp)
                    if valid[1]:
                        chosen = continuous_axis(objects[1, :3, :3], axes[mode])
                        objects[1, :3, :3] = chosen
                        axes[mode] = chosen[:, 0].copy()
                if index == 0 and mode == 0 and valid[0]:
                    memory = objects[0].copy()
                ict, mask, uv = env.tokens(inverse, hand, grasp, objects, valid, cameras, "fix", *stats)
                ict[6, [0, 1, 19]], mask[6] = [5., 1., -1.], True
                seen = [bool(valid[1]), False]
            else:
                objects, valid, seen = env.objects(rgb, None, None, hand, grasp, memory if mode == 2 else None)
                if index == 0 and mode == 0 and valid[0]:
                    memory = objects[0, :3, 3].copy()
                ict, mask, uv = env.tokens(hand, grasp, objects, valid, inverse, stats, (0,))
            if mode == 0:
                np.testing.assert_array_equal(mask, data["mask"][index, 0])
                np.testing.assert_allclose(ict, data["ict"][index, 0], atol=2e-5, rtol=1e-5)
                np.testing.assert_allclose(uv, data["uv"][index, 0, :1], atol=2e-5, rtol=1e-5, equal_nan=True)
                continue
            if mode == 2:
                uv[:] = np.nan
            states.append(ict)
            masks.append(mask)
            anchors.append(uv)
            vis.append(seen)
        for key, values in zip(records, (states, masks, anchors, vis), strict=True):
            records[key].append(values)
    partial = target.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **{k: np.asarray(v) for k, v in records.items()},
                            record_sha256=expected, preparation_sha256=sha(Path(__file__)))
    partial.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "lemon", "red"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    folder = task_data(args.task)
    m = read(folder / "manifest.json")
    assert sha(folder / "manifest.json") == fixed_inputs_sha(args.task)
    (DATA / args.task).mkdir(parents=True, exist_ok=True)
    jobs = [(args.task, n, m["training_and_validation_replays"][n]["sha256"], m["preparation"]["retargeted"])
            for n in m["splits"]["train"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, name in enumerate(pool.map(prepare, jobs), 1):
            print(index, name, flush=True)
