"""Prepare HumanEgo's front camera inputs from the exact 49/1 replay IDs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import importlib
import multiprocessing
from pathlib import Path
import sys

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from select49 import read, sha, write
from setting49 import (
    CALIBRATION, LEMON_SCENE, OUT, PAPER_RUNTIME, RED_NEW, RED_OLD, REPO, STACK_SOURCE, UPSTREAM, task_data,
)

sys.path.append(str(PAPER_RUNTIME))
import preprocess

preprocess.__path__.append(str(REPO / "repo/preprocess"))
from preprocess.KptsSelector import KeypointsSelectorEngine
from preprocess.VisualKpts import VisualKptsEngine


def hdata(task):
    return OUT / "data" / f"{task}_humanego"


def pose(data, body):
    matrix = np.eye(4)
    matrix[:3, :3] = data.body(body).xmat.reshape(3, 3)
    matrix[:3, 3] = data.body(body).xpos
    return matrix


def make_rig(task, source, manifest):
    from red_observations import camera_setup
    from stack_policy_env import scene_cameras, StackRig
    from red_observations import RedRig

    reference = LEMON_SCENE / "reconstruction.json"
    if task == "stack":
        scene = STACK_SOURCE / "replay" / source
        rig = StackRig(scene, scene_cameras(scene, CALIBRATION, reference))
        return rig, ("red_body", "green_body"), rig.cameras[0], rig.k[0]
    if task == "red":
        scene = next(root / source for root in (RED_OLD, RED_NEW) if (root / source / "trace.npz").exists())
        setup = camera_setup(CALIBRATION, reference, manifest["preparation"]["retargeted"])
        rig = RedRig(scene, setup)
        return rig, ("red_body", "bowl_body"), rig.cameras[0], rig.k[0]
    from eval_fixed_dual import ExperimentalRig
    from replay_dataset import Scene

    rig = ExperimentalRig(Scene(LEMON_SCENE, 320), LEMON_SCENE, CALIBRATION)
    return rig, ("lemon_body", None), rig.cameras[0], rig.all_k[0]


@lru_cache(maxsize=1)
def keypoint_engines():
    cfg = UPSTREAM / "cfg/preprocess/base"
    return (KeypointsSelectorEngine(str(cfg / "KptsSelector.yaml")),
            VisualKptsEngine(str(cfg / "VisualKpts.yaml")))


def contour(task):
    if task == "stack":
        return importlib.import_module("prepare_stack_humanego").contour_mask
    if task == "red":
        return importlib.import_module("prepare_red_humanego").contour_mask
    return importlib.import_module("reproduce_humanego_lemon").contour_mask


def paint(image, camera_hand, grasp, camera_objects, k, mask_for):
    selector, visual = keypoint_engines()
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for i, obj in enumerate(camera_objects):
        if obj[2, 3] < .05:
            continue
        mask = mask_for(image, obj[:3, 3], k, f"obj{i + 1}")
        if mask is not None and mask.any():
            enlarged = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            uv = np.asarray(selector.select_points(enlarged), np.float32)
            if uv.size:
                image = visual.process_single_obj(image, (uv + .5) / 3 - .5, visual.cfg.obj_colors[i])
    image = visual.process_single_gripper(image, camera_hand, grasp, k)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def interleave(poses):
    size = len(poses)
    tm = np.arange(size)
    doubled = np.arange(2 * size - 1) / 2
    result = np.repeat(np.eye(4)[None], len(doubled), axis=0)
    result[:, :3, :3] = Slerp(tm, Rotation.from_matrix(poses[:, :3, :3]))(doubled).as_matrix()
    result[::2, :3, 3] = poses[:, :3, 3]
    result[1::2, :3, 3] = (poses[1:, :3, 3] + poses[:-1, :3, 3]) / 2
    return result


def latch_pose(hand, target, grasp):
    result = np.repeat(target[:1], len(target), axis=0)
    latched, estimate = None, target[0]
    for i, (state, closed) in enumerate(zip(hand, grasp, strict=True)):
        if closed:
            if latched is None:
                latched = np.linalg.solve(state, estimate)
            estimate = state @ latched
        else:
            latched = None
        result[i] = estimate
    return result


def pack(job):
    task, name, manifest = job
    cv2.setNumThreads(1)
    output = hdata(task) / (name + ".npz")
    record = manifest["training_and_validation_replays"][name]
    h5 = task_data(task) / (name + ".h5")
    with h5py.File(h5, "r") as file:
        frames, qpos, commands, board = (file[key][:] for key in ("frames", "qpos", "commands", "board_true"))
    rig, bodies, cam, k = make_rig(task, record["source_episode"], manifest)
    try:
        data = mujoco.MjData(rig.model)
        if data.qpos.shape != qpos.shape[1:]:
            raise ValueError(f"Source simulator differs for {task}/{name}")
        rig.data = data
        if task in ("red", "stack"):
            rig.set_board(board)
        else:
            rig.scene.data = data
            rig.table.display(rig.table.texture_for(board))
        renderer = rig.scene.renderer if task == "lemon" else rig.front
        option = mujoco.MjvOption()
        option.geomgroup[5] = 0
        rig.model.geom_group[list(rig.hand_geoms)] = 5
        world_to_cam = np.linalg.inv(cam)
        hand, objects = [], []
        render_map = {}
        samples = set(frames.tolist())
        for index, values in enumerate(qpos):
            data.qpos[:] = values
            mujoco.mj_forward(rig.model, data)
            hand.append(rig.hand_pose(data))
            objs = [pose(data, body) if body else np.eye(4) for body in bodies]
            if bodies[1] is None:
                objs[1][:3, 3] = [*rig.ring, 0.]
            objects.append(objs)
            if index in samples:
                renderer.update_scene(data, camera="head", scene_option=option)
                render_map[index] = renderer.render().copy()
        hand = np.asarray(hand)
        objects = np.asarray(objects)
        grasp = np.r_[0., commands[:, -1]]
        observed = objects.copy()
        observed[:, 0] = latch_pose(hand, objects[:, 0], grasp)
        observed[:, 1] = objects[0, 1]
        mask_for = contour(task)
        rgb = [paint(render_map[row], world_to_cam @ hand[row], bool(grasp[row]),
                     world_to_cam @ observed[row], k, mask_for) for row in frames]
        next_pose = np.repeat(np.eye(4)[None], len(commands) + 1, axis=0)
        next_pose[0] = hand[0]
        next_pose[1:, :3, :3] = Rotation.from_quat(commands[:, 3:7]).as_matrix()
        next_pose[1:, :3, 3] = commands[:, :3]
        future_cmd = interleave(next_pose)
        future_physics = interleave(objects[:, 0])
        future_grasp = np.repeat(grasp, 2)[:-1]
        future_hand = interleave(hand)
        future_observed = latch_pose(future_hand, future_physics, future_grasp)
        tmp = output.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, rgb=np.asarray(rgb), frames=frames, hand=hand[frames], observed=observed[frames],
                     hand30=future_hand, cmd30=future_cmd, grasp30=future_grasp, anchor30=future_physics,
                     observed_anchor30=future_observed, w2c=world_to_cam, k=k, source_sha=record["sha256"])
        tmp.replace(output)
        return name, len(frames)
    finally:
        rig.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "red", "lemon"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source = task_data(args.task) / "manifest.json"
    manifest = read(source)
    root = hdata(args.task)
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = [pool.submit(pack, (args.task, name, manifest))
                   for name in manifest["splits"]["train"] + manifest["splits"]["validation"]]
        for item in as_completed(pending):
            name, n = item.result()
            counts[name] = n
            print(args.task, len(counts), name, n, flush=True)
    write(root / "dataset.json", dict(source_manifest_sha256=sha(source), splits=manifest["splits"], counts=counts,
                                     source_unique=manifest["source_episode_split"], label_hz=30,
                                     shared_observation_starts=True, input_keypoint_format="HumanEgo"))


if __name__ == "__main__":
    main()
