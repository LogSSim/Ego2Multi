"""Compare Red policy rollouts with action playback in the same native resets."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from eval49 import invocation
from select49 import read, sha, write
from setting2000 import MENAGERIE, OUT, RED_BANK, RED_NEW, RED_OLD, ROBOTS


def trial_pose(directory, trace):
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    data.qpos[:] = trace["qpos"][0]
    mujoco.mj_forward(model, data)
    body = data.body("gripper")
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def run(robot):
    _, arguments, paths, _, _ = invocation("red", robot, "ours", "fixed", 0, 20, OUT)
    sys.path[:0] = list(map(str, paths))
    if robot == "piper":
        from piper49 import register

        register()
    from native_red import HOME, NativeRedRig, red_plan
    from replay_block import BlockTrial

    options = dict(zip(arguments[::2], arguments[1::2], strict=True))
    folder = Path(options["--models"])
    geometry = Path(options["--geometry"])
    reset = np.asarray(read(geometry.parent / (robot + ".json"))["reset_joints"])
    mount = read(geometry)
    receipt = read(folder / "resets.json")
    if receipt["placements_sha256"] != sha(RED_BANK) or receipt["geometry_sha256"] != sha(geometry):
        raise ValueError("Reset bank differs from the native evaluation")
    bank = read(RED_BANK)["placements"]
    cell = OUT / "virtual/final/red/ours/fixed/000-020"
    results = []
    for index in (0, 5, 10, 15, 19):
        row = bank[index]
        directories = [root / row["source_episode"] for root in (RED_OLD, RED_NEW)
                       if (root / row["source_episode"] / "scene.xml").is_file()]
        if len(directories) != 1:
            raise ValueError("Ambiguous Red replay scene")
        directory = directories[0]
        recorded = receipt["robots"][robot][row["id"]]
        if recorded["scene_sha256"] != sha(directory / "scene.xml"):
            raise ValueError("Native replay source changed")
        rig = NativeRedRig(directory, robot, MENAGERIE, mount["offset_m"],
                           model_path=Path(recorded["model"]), reset_q=reset)
        try:
            rig.set_scene(row["red_spawn_xy_m"], row["bowl_spawn_xy_m"])
            playback = BlockTrial(rig, index, HOME)
            np.testing.assert_allclose(playback.settled, recorded["red"], atol=1e-9, rtol=0)
            pose = rig.hand_pose(playback.data)
            with np.load(cell / (row["id"] + ".npz"), allow_pickle=False) as trace:
                free_position, free_rotation = trial_pose(directory, trace)
                commands = trace["commands"].copy()
            angle = Rotation.from_matrix(free_rotation.T @ pose[:3, :3]).magnitude()
            for command in commands:
                rotation = Rotation.from_quat(command[3:7]).as_matrix()
                playback.advance(rig, command[:3], rotation, bool(command[7]))
            for _ in range(18):
                playback.advance(rig, commands[-1, :3], rotation, False)
            reference = red_plan(rig, index)
            results.append(dict(trial=index, free_tcp_xyz_m=free_position.tolist(), native_tcp_xyz_m=pose[:3, 3].tolist(),
                                native_minus_free_tcp_mm=((pose[:3, 3] - free_position) * 1000).tolist(),
                                native_vs_free_rotation_deg=float(np.degrees(angle)),
                                playback=playback.report(rig), reference=reference.report(rig)))
        finally:
            rig.close()
    target = OUT / "native_diagnostic"
    target.mkdir(parents=True, exist_ok=True)
    write(target / (robot + ".json"), results)
    for mode in ("playback", "reference"):
        print(robot, mode, sum(row[mode]["success"] for row in results), len(results),
              "lifted", sum(row[mode]["lifted"] for row in results), flush=True)
    print(robot, "initial TCP mismatch mm", results[0]["native_minus_free_tcp_mm"],
          "rotation deg", results[0]["native_vs_free_rotation_deg"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=ROBOTS)
    run(parser.parse_args().robot)
