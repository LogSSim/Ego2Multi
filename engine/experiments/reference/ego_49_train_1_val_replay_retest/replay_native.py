"""Replay fixed, successful two-finger commands on the certified native fixtures."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from eval49 import invocation
from select49 import read, sha, write
from setting2000 import (
    CALIBRATION, LEMON_PARENT, LEMON_SCENE, LEMON_SOURCE, MENAGERIE, OUT as ORIGINAL,
    PREVIOUS, RED_BANK, RED_NEW, RED_OLD, ROBOTS, TASKS, task_data,
)

OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_replay_retest_20261202")


@dataclass
class Case:
    rig: object
    reset: object
    scripted: object
    file: str
    free_scene: Path
    layout: object


def options_for(task, robot):
    _, flags, paths, _, placement = invocation(task, robot, "ours", "fixed", 0, 100, OUT)
    sys.path[:0] = list(map(str, paths))
    if robot == "piper" and task != "lemon":
        from piper49 import register

        register()
    if robot == "arx_r5" and task == "stack":
        from arx_r5 import register
        from setting2000 import REPO

        register(REPO / "arx_r5_assets_20261201")
    return {name: Path(item) for name, item in zip(flags[::2], flags[1::2], strict=True)}, placement


def stack_case(robot, index, options, placement):
    from native_stack import NativeStackRig, create_trial, known_pose_trial

    bank = read(placement)
    case = bank["placements"][index]
    source = options["--source"] / "replay" / case["source_episode"]
    model_info = bank["native_models"][robot][case["source_episode"]]
    binary = placement.parent / model_info["native_model"]
    if sha(binary) != model_info["native_model_sha256"]:
        raise ValueError("Stack model differs from the closed-loop evaluation")
    model = mujoco.MjModel.from_binary_path(str(binary))
    rig = NativeStackRig(source, robot, model)
    rig.controller.reset_q = np.asarray(model_info["reset_q"])
    initial = np.asarray(model_info["initial"])
    offset = np.asarray(model_info["source_offset_tcp_m"])
    return Case(rig, lambda: create_trial(rig, case, initial),
                lambda: known_pose_trial(rig, case, initial, offset), case["id"], source / "scene.xml", case)


def red_case(robot, index, options, placement):
    from native_red import HOME, NativeRedRig, red_plan
    from replay_block import BlockTrial

    case = read(placement)["placements"][index]
    candidates = [base / case["source_episode"] for base in (RED_OLD, RED_NEW)
                  if (base / case["source_episode"] / "scene.xml").is_file()]
    if len(candidates) != 1:
        raise ValueError("Red scene is ambiguous")
    source = candidates[0]
    geometry = options["--geometry"]
    control = read(geometry.parent / (robot + ".json"))
    receipt = read(options["--models"] / "resets.json")
    if (receipt["geometry_sha256"], receipt["placements_sha256"]) != (sha(geometry), sha(RED_BANK)):
        raise ValueError("Red calibration differs from the closed-loop evaluation")
    model = receipt["robots"][robot][case["id"]]
    if model["scene_sha256"] != sha(source / "scene.xml"):
        raise ValueError("Red model and scene differ")
    rig = NativeRedRig(source, robot, MENAGERIE, read(geometry)["offset_m"],
                       model_path=Path(model["model"]), reset_q=np.asarray(control["reset_joints"]))
    rig.set_scene(case["red_spawn_xy_m"], case["bowl_spawn_xy_m"])
    return Case(rig, lambda: BlockTrial(rig, index, HOME), lambda: red_plan(rig, index),
                case["id"], source / "scene.xml", case)


def lemon_cases(robot):
    from eval_camera_mix import LEMON_SEED
    from eval_embodiment import make_env
    from eval_rollout import Trial
    from embodiment_waypoints import WaypointProfile, grasp_rotation, grasp_waypoints, replay_waypoints
    from native_lemon49 import apply_native_grip, evaluation_reference, positions, r5_config, register_robot

    register_robot(robot)
    env = make_env(LEMON_SCENE, CALIBRATION, MENAGERIE, robot, None, "dual_axis")
    reference = evaluation_reference(robot)
    env.controller.reference = reference[8::8]
    if robot == "piper":
        data = read(PREVIOUS / "calibration/lemon/control.json")
        env.controller.reset_q = np.asarray(data["eval_reset_joints"])
        env.controller.reference_ik_score = data["eval_ik_reference_score"]
        config = dict(tilt_deg=data["profile"], grasp_height_offset_mm=data["grasp_height_offset_mm"])
    elif robot == "arx_r5":
        config = r5_config()["waypoint_profile"]
    else:
        config = read(LEMON_PARENT / "waypoint_profiles.json")[robot]
    apply_native_grip(env, robot)
    profile = WaypointProfile(**config)
    capture = read(task_data("lemon") / "manifest.json")["splits"]["train"][0]
    with h5py.File(LEMON_SOURCE / (capture + ".h5"), "r") as recorded:
        closing = np.flatnonzero(recorded["grasp_state"][:])[0]
        hand = recorded["T_marker_grasp"][closing, :3, :3]
        fruit_axis = recorded["T_marker_lemon_replay"][0, :2, 0]
    orientation = grasp_rotation(hand, fruit_axis, profile.tilt_deg)
    xy = positions()

    def for_index(index):
        def reset():
            return Trial(env, index, xy[index], reference[0], LEMON_SEED)

        def scripted():
            trial = reset()
            plan = grasp_waypoints(env, xy[index], orientation, profile)
            replay_waypoints(env, trial, reference[0], plan, profile)
            return trial

        return Case(env, reset, scripted, f"trace_{index:02d}", LEMON_SCENE / "scene.xml", xy[index].tolist())

    return env, for_index


def free_pose(scene, positions):
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    data.qpos[:] = positions
    mujoco.mj_forward(model, data)
    gripper = data.body("gripper")
    return gripper.xpos.copy(), gripper.xmat.reshape(3, 3).copy()


def replay_actions(rig, trial, commands):
    for command in commands:
        rotation = Rotation.from_quat(command[3:7]).as_matrix()
        trial.advance(rig, command[:3], rotation, bool(command[7]))
    for _ in range(18):
        trial.advance(rig, commands[-1, :3], rotation, False)
    return trial


def result(trial, rig):
    if trial.data.warning.number.any():
        raise RuntimeError("MuJoCo reported a numerical warning during replay")
    report = trial.report(rig)
    return {key: report[key] for key in ("success", "closed_at_least_once", "two_finger_contact", "lifted",
                                        "placed_stable", "max_lift_mm", "stable_release_s",
                                        "closest_preclose_xy_mm", "max_gripper_tracking_error_mm")}


def run(task, robot, first, stop, output):
    options, placement = options_for(task, robot)
    if task == "lemon":
        env, make_case = lemon_cases(robot)
    elif task == "red":
        make_case = lambda index: red_case(robot, index, options, placement)
    else:
        make_case = lambda index: stack_case(robot, index, options, placement)
    virtual = ORIGINAL / "virtual/final" / task / "ours/fixed"
    virtual_trials = {row["trial"]: row for file in virtual.glob("*/trials.json") for row in read(file)}
    rows = []
    try:
        for index in range(first, stop):
            case = make_case(index)
            try:
                native = case.reset()
                initial = case.rig.hand_pose(native.data)
                shard_first = (index // 20) * 20
                trace = virtual / f"{shard_first:03d}-{shard_first+20:03d}" / (case.file + ".npz")
                with np.load(trace, allow_pickle=False) as archive:
                    position, rotation = free_pose(case.free_scene, archive["qpos"][0])
                    commands = archive["commands"].copy()
                turn = Rotation.from_matrix(rotation.T @ initial[:3, :3]).magnitude()
                truth = virtual_trials[index]
                if task == "stack":
                    reset_row = case.layout["initial_by_robot"][robot]
                    np.testing.assert_allclose(native.settled, reset_row["red_settled_xyz_m"], rtol=0, atol=1e-9)
                elif task == "red":
                    np.testing.assert_allclose(native.settled, truth["reset"]["red_initial_xyz_m"], rtol=0, atol=1e-8)
                record = dict(trial=index, source_virtual_success=bool(truth["success"]),
                              reset_position_delta_mm=1000 * float(np.linalg.norm(initial[:3, 3] - position)),
                              reset_angle_delta_deg=float(np.degrees(turn)),
                              playback=None, reference=None)
                if truth["success"]:
                    played = replay_actions(case.rig, native, commands)
                    record["playback"] = result(played, case.rig)
                record["reference"] = result(case.scripted(), case.rig)
                rows.append(record)
            finally:
                if task != "lemon":
                    case.rig.close()
    finally:
        if task == "lemon":
            env.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("robot", choices=ROBOTS)
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.task, args.robot, args.first, args.stop, args.output)
