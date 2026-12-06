"""Check physical solvability of the held-out virtual layouts with known poses."""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from replay_native import OUT
from select49 import read, write
from setting2000 import LEMON_SCENE, OUT as ORIGINAL, PREVIOUS, RED_NEW, RED_OLD, RED_BANK, RED_CODE, STACK_SOURCE


def stack_controls(first, stop):
    from stack_physics import StackScene, scripted
    from stack_test_bank import set_spawn

    bank = read(ORIGINAL / "free_stack_placements.json")["placements"]
    rows = []
    for case in bank[first:stop]:
        env = StackScene(STACK_SOURCE / "replay" / case["source_episode"])
        try:
            set_spawn(env, case["red_spawn_xy_m"], case["green_spawn_xy_m"])
            trial = scripted(env, case["index"])
            rows.append(dict(trial.report(env), trial=case["index"], source=case["source_episode"]))
        finally:
            env.close()
    return rows


def red_controls(first, stop):
    sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
    from red100_placements import locate, set_spawn
    from replay_block import BlockScene, scripted

    bank = read(RED_BANK)["placements"]
    rows = []
    for case in bank[first:stop]:
        env = BlockScene(locate((RED_OLD, RED_NEW), case["source_episode"]))
        try:
            set_spawn(env, case["red_spawn_xy_m"], case["bowl_spawn_xy_m"])
            trial = scripted(env, case["index"])
            rows.append(dict(trial.report(env), trial=case["index"], source=case["source_episode"]))
        finally:
            env.close()
    return rows


def lemon_controls(first, stop):
    from physical_replay import scripted_controls

    positions = np.asarray(read(PREVIOUS / "lemon_placements.json")["positions_m"])[first:stop]
    model = mujoco.MjModel.from_xml_path(str(LEMON_SCENE / "scene.xml"))
    q = mujoco.MjData(model).joint("lemon_free").qpos
    pose = np.eye(4)
    pose[:3, 3] = q[:3]
    pose[:3, :3] = Rotation.from_quat(q[3:][[1, 2, 3, 0]]).as_matrix()
    starts = np.repeat(pose[None], len(positions), axis=0)
    starts[:, :2, 3] = positions
    rows = scripted_controls(LEMON_SCENE, starts)
    return [dict(row, trial=first + row["trial"], success=row["passed"]) for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "red", "lemon"))
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    args = parser.parse_args()
    controls = {"stack": stack_controls, "red": red_controls, "lemon": lemon_controls}
    rows = controls[args.task](args.first, args.stop)
    # Stack and Red already report the global trial ID.
    for index, row in enumerate(rows, start=args.first):
        if row["trial"] != index:
            raise ValueError("Virtual control changed the trial bank order")
    path = OUT / "virtual_replay" / args.task
    path.mkdir(parents=True, exist_ok=True)
    write(path / f"{args.first:03d}.json", rows)
    print(args.task, args.first, sum(row["success"] for row in rows), len(rows), flush=True)
