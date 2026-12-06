"""Calibrate the Red R5 base placement on training scenes before retesting."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from replay_native import OUT, free_pose, options_for
from select49 import read, sha, write
from setting2000 import MENAGERIE, RED_NEW, RED_OLD, task_data


def source_folder(episode):
    candidates = [home / episode for home in (RED_OLD, RED_NEW) if (home / episode / "trace.npz").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous scene for {episode}")
    return candidates[0]


def calibration_sources():
    manifest = read(task_data("red") / "manifest.json")
    captures = sorted({manifest["training_and_validation_replays"][episode]["source_episode"]
                       for episode in manifest["splits"]["train"]})
    folders = [source_folder(episode) for episode in captures]
    table = [read(folder / "reconstruction.json") for folder in folders]
    positions = np.asarray([meta["red_xyz_m"][:2] + meta["bowl_xyz_m"][:2] for meta in table])
    distance = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    chosen = [int(np.argmin(np.linalg.norm(positions - np.median(positions, axis=0), axis=1)))]
    while len(chosen) < 6:
        chosen.append(int(np.argmax(distance[chosen].min(axis=0))))
    return [folders[index] for index in chosen]


def recorded_start(folder):
    with np.load(folder / "trace.npz", allow_pickle=False) as source:
        xyz, rotation = free_pose(folder / "scene.xml", source["qpos"][0])
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = xyz, rotation
    return pose


def set_aligned_start(rig, start, seed):
    arm = rig.controller
    mujoco.mj_resetData(rig.model, arm.ik_data)
    arm.ik_data.qpos[arm.robot_qpos_start:] = arm.home.qpos[arm.robot_qpos_start:]
    _, q, distance, angle = arm.solve(seed, start[:3, 3], start[:3, :3], iterations=100)
    scratch = arm.ik_data
    scratch.qpos[arm.qpos] = q
    mujoco.mj_forward(rig.model, scratch)
    if distance <= .004 and angle <= np.deg2rad(4) and not any(c.dist < -.003 for c in scratch.contact):
        arm.reset_q = q
        return
    arm.prepare_reset(start)


def known_pose_at_start(module, rig, start):
    constructor = module.BlockTrial
    module.BlockTrial = lambda env, index, default: constructor(env, index, start)
    try:
        return module.red_plan(rig, 0)
    finally:
        module.BlockTrial = constructor


def probe(job):
    location, yaw, sources, offset, seed = job
    import native_red as native

    native.TABLE_MOUNT = np.asarray(location)
    native.MOUNT_YAW_DEG = yaw
    rows = []
    for folder in sources:
        env = native.NativeRedRig(folder, "arx_r5", MENAGERIE, offset)
        try:
            start = recorded_start(folder)
            try:
                set_aligned_start(env, start, seed)
                trial = known_pose_at_start(native, env, start)
            except ValueError as error:
                rows.append(dict(capture=folder.name, success=False, reachable=False, reason=str(error)))
                continue
            measured = trial.pose_trace[0]
            state = mujoco.MjData(env.model)
            state.qpos[:] = measured
            mujoco.mj_forward(env.model, state)
            pose = env.hand_pose(state)
            reset_error = np.linalg.norm(pose[:3, 3] - start[:3, 3])
            rows.append(dict(capture=folder.name, success=bool(trial.success and not trial.data.warning.number.any()),
                             reachable=True, tracking_miss_mm=float(1000*reset_error),
                             max_lift_mm=1000*trial.max_lift, ik_misses=env.controller.ik_misses,
                             reset_q=env.controller.reset_q.tolist()))
        finally:
            env.close()
    return dict(mount_xyz_m=list(location), mount_yaw_deg=yaw, training_controls=rows)


def main():
    opts, bank = options_for("red", "arx_r5")
    geometry = read(opts["--geometry"])
    base = np.asarray(geometry["r5_mount_xyz_m"])
    yaw = geometry["r5_mount_yaw_deg"]
    start = np.asarray(read(opts["--geometry"].parent / "arx_r5.json")["reset_joints"])
    sources = calibration_sources()
    positions = list(product((-.035, 0., .045), (.025, .075, .120), (0., .06)))
    candidates = [(base, yaw)]
    candidates.extend((base + np.asarray(offset), yaw + turn) for offset in positions for turn in (-22, 0, 27))
    arguments = ((tuple(pos), turn, sources, geometry["offset_m"], start) for pos, turn in candidates)
    results = []
    with ProcessPoolExecutor(max_workers=18, mp_context=multiprocessing.get_context("fork")) as pool:
        for row in pool.map(probe, arguments):
            results.append(row)
            controls = row["training_controls"]
            print(row["mount_xyz_m"], row["mount_yaw_deg"], sum(item["success"] for item in controls),
                  sum(item["reachable"] for item in controls), flush=True)

    def score(row):
        controls = row["training_controls"]
        return (-sum(item["success"] for item in controls), -sum(item["reachable"] for item in controls),
                sum(item.get("ik_misses", 250) for item in controls),
                np.linalg.norm(np.asarray(row["mount_xyz_m"]) - base))

    selected = min(results, key=score)
    write(OUT / "r5_mount_calibration.json", dict(placement_bank_sha256=sha(bank), selected=selected,
                                                 training_captures=[path.name for path in sources], trials=results))
    print("Selected", selected["mount_xyz_m"], selected["mount_yaw_deg"], -score(selected)[0], flush=True)


if __name__ == "__main__":
    main()
