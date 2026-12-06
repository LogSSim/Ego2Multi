"""Find native start joints that match the virtual two-finger reset."""
import argparse
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from replay_native import OUT, free_pose, options_for, red_case
from select49 import read, sha, write
from setting2000 import OUT as ORIGINAL, ROBOTS, task_data


def representative_poses():
    root = task_data("red")
    capture = read(root / "manifest.json")["splits"]["train"][0]
    with h5py.File(root / (capture + ".h5"), "r") as archive:
        commands = archive["commands"][8::12]
    reference = np.repeat(np.eye(4)[None], len(commands), axis=0)
    reference[:, :3, :3] = Rotation.from_quat(commands[:, 3:7]).as_matrix()
    reference[:, :3, 3] = commands[:, :3]
    return reference


def target_pose(base, position, rotation, translation_fraction, rotation_fraction):
    goal = np.eye(4)
    goal[:3, 3] = base[:3, 3] + translation_fraction * (position - base[:3, 3])
    blend = Slerp([0., 1.], Rotation.from_matrix(np.stack([base[:3, :3], rotation])))
    goal[:3, :3] = blend([rotation_fraction]).as_matrix()[0]
    return goal


def solve_case(index, case, reference):
    from replay_block import BlockTrial

    rig = case.rig
    baseline = case.reset()
    original = rig.hand_pose(baseline.data)
    virtual = ORIGINAL / "virtual/final/red/ours/fixed"
    offset = (index // 20) * 20
    with np.load(virtual / f"{offset:03d}-{offset+20:03d}" / (case.file + ".npz")) as trace:
        target_xyz, target_rot = free_pose(case.free_scene, trace["qpos"][0])
    arm = rig.controller
    initial_q = arm.reset_q.copy()
    arm.reference = reference
    failures = []
    candidates = ((1., 1.), (.9, .9), (.8, .8), (.7, .7), (1., .5), (1., .25),
                  (1., 0.), (.8, .4), (.8, 0.), (.6, .4), (.6, 0.), (.45, 0.), (.3, 0.))
    for translation, rotation in candidates:
        goal = target_pose(original, target_xyz, target_rot, translation, rotation)
        mujoco.mj_resetData(rig.model, arm.ik_data)
        arm.ik_data.qpos[arm.robot_qpos_start:] = arm.home.qpos[arm.robot_qpos_start:]
        try:
            arm.prepare_reset(goal)
        except ValueError as error:
            _, q, distance, angle = arm.solve(initial_q, goal[:3, 3], goal[:3, :3], iterations=120)
            arm.ik_data.qpos[arm.qpos] = q
            mujoco.mj_forward(rig.model, arm.ik_data)
            if distance > .006 or angle > np.deg2rad(4) or any(c.dist < -.003 for c in arm.ik_data.contact):
                failures.append([translation, rotation, str(error)])
                continue
            arm.reset_q = q
        trial = BlockTrial(rig, index, goal)
        initial = rig.hand_pose(trial.data)
        position_miss = np.linalg.norm(initial[:3, 3] - goal[:3, 3])
        rotation_miss = Rotation.from_matrix(initial[:3, :3].T @ goal[:3, :3]).magnitude()
        if position_miss > .015 or rotation_miss > np.deg2rad(6) or trial.data.warning.number.any():
            failures.append([translation, rotation,
                             f"Physical reset miss {position_miss:.4f} m / {np.degrees(rotation_miss):.2f} deg"])
            continue
        np.testing.assert_allclose(trial.settled, baseline.settled, rtol=0, atol=1e-9)
        return dict(reset_q=arm.reset_q.tolist(), initial=goal.tolist(), measured=initial.tolist(),
                    matched_fraction=translation, rotation_fraction=rotation, scope="matched free gripper start",
                    actual_error_to_free_mm=float(1000 * np.linalg.norm(initial[:3, 3] - target_xyz)),
                    actual_error_to_free_deg=float(np.degrees(Rotation.from_matrix(
                        initial[:3, :3].T @ target_rot).magnitude())),
                    initial_source_scene_sha256=sha(case.free_scene), attempts=failures)
    raise RuntimeError(f"No collision-free adjusted Red start for layout {case.file}: {failures}")


def run(robot):
    options, bank = options_for("red", robot)
    rows = read(bank)["placements"]
    sources = {}
    for case in rows:
        sources.setdefault(case["source_episode"], case["index"])
    records = {}
    reference = representative_poses()
    for source, index in sources.items():
        case = red_case(robot, index, options, bank)
        try:
            records[source] = solve_case(index, case, reference)
            row = records[source]
            print(robot, source, row["matched_fraction"], round(row["actual_error_to_free_mm"], 2),
                  round(row["actual_error_to_free_deg"], 2), flush=True)
        finally:
            case.rig.close()
    target = OUT / "red_reset"
    target.mkdir(parents=True, exist_ok=True)
    write(target / (robot + ".json"), dict(placements_sha256=sha(bank), sources=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    run(parser.parse_args().robot)
