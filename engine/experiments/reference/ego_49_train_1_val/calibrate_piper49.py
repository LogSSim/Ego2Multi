"""Freeze PiPER TCP, fixture mount and reset state with independent known-pose controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import h5py
import mujoco
import numpy as np

from piper49 import CALIBRATED_MODEL, register
from select49 import read, sha, write
from setting49 import (CALIBRATION, LEMON_SCENE, LEMON_SOURCE, MENAGERIE, OUT,
                       PIPER_XML, RED_BANK, RED_NEW, RED_OLD, RED_OUT, STACK_BANK, STACK_SOURCE, task_data)


MOUNTS = [
    (-.60, .39, .00), (-.55, .43, .00), (-.52, .48, .00), (-.56, .48, .07),
    (-.58, .47, .13), (-.54, .47, .14), (-.50, .49, .14), (-.55, .50, .19),
    (-.60, .48, .17), (-.57, .33, .11), (-.61, .42, .08), (-.53, .31, .10),
]

CALIBRATION_POSES = [(mount, -38) for mount in MOUNTS]
CALIBRATION_POSES.extend((mount, yaw) for mount in (MOUNTS[2], MOUNTS[5], MOUNTS[6], MOUNTS[-1])
                         for yaw in (-12, 12, -62))


def prepare_model():
    """Keep the official link, contact mesh, joint limits and force limits."""
    xml = ET.parse(PIPER_XML)
    xml.find("compiler").set("meshdir", str(PIPER_XML.parent / "assets"))
    gains = ((170, 14), (210, 18), (200, 16), (115, 11), (65, 7), (45, 6), (500, 7))
    for actuator, (kp, kv) in zip(xml.findall("actuator/position"), gains, strict=True):
        actuator.set("kp", str(kp))
        actuator.set("kv", str(kv))
    output = CALIBRATED_MODEL.with_suffix(".partial")
    xml.write(output, encoding="unicode")
    output.replace(CALIBRATED_MODEL)


def stack_mount_sample(mount, yaw, episode, case=None, destination=None, cases=None):
    import native_stack
    from native_stack import NativeStackRig, create_trial, initial_pose, known_pose_trial, native_model, training_reference

    native_stack.MOUNT_YAW_DEG = yaw
    source = STACK_SOURCE / "replay" / episode
    initial = initial_pose(source)
    name, ref = training_reference(STACK_SOURCE, initial)
    offset = np.asarray(read(STACK_BANK / "training_tcp_offset.json")["offset_tcp_m"])
    model = native_model(source, "piper", MENAGERIE, offset, mount=np.asarray(mount))
    rig = NativeStackRig(source, "piper", model)
    rig.controller.reference = ref
    try:
        if cases is None:
            trial = known_pose_trial(rig, case, initial, offset)
            result = trial.report(rig)
            return dict(success=bool(result["success"] and not trial.data.warning.number.any()),
                        lift_mm=result["max_lift_mm"], ik_misses=rig.controller.ik_misses,
                        stable_release_s=result["stable_release_s"], landed_on_block=result.get("resting_on_green"))
        results = {}
        for row in cases:
            trial = create_trial(rig, row, initial)
            if trial.data.warning.number.any():
                raise ValueError(f"Unstable PiPER reset for {row['id']}")
            results[row["id"]] = dict(red_settled_xyz_m=trial.settled.tolist(),
                                      green_settled_xyz_m=trial.data.body("green_body").xpos.tolist())
            rig.controller.commanded_joints.pop(id(trial.data), None)
        target = destination / "models" / "piper" / episode
        target.mkdir(parents=True, exist_ok=True)
        binary = target / "scene.mjb"
        mujoco.mj_saveModel(model, str(binary), None)
        info = dict(robot="piper", native_model=str(binary.relative_to(destination)),
                    native_model_sha256=sha(binary), source_scene_sha256=sha(source / "scene.xml"),
                    native_nq=model.nq, initial=initial.tolist(), reset_q=rig.controller.reset_q.tolist(),
                    reference_ik_score=list(rig.controller.reference_ik_score), training_reference=name,
                    mount_xyz_m=mount, mount_yaw_deg=yaw, source_offset_tcp_m=offset.tolist())
        return episode, info, results
    finally:
        rig.close()


def red_mount_sample(mount, yaw, geometry):
    import native_red
    from probe_native_red import locate
    from scipy.spatial.transform import Rotation

    native_red.TABLE_MOUNT = np.asarray(mount)
    native_red.MOUNT_YAW_DEG = yaw
    scene = locate(RED_OLD, RED_NEW, geometry["scene_episode"])
    rig = native_red.NativeRedRig(scene, "piper", MENAGERIE, np.asarray(geometry["offset_m"]))
    try:
        archive = task_data("red") / (geometry["scene_episode"] + ".h5")
        with h5py.File(archive, "r") as replay:
            points = replay["commands"][8::12]
        reference = np.repeat(np.eye(4)[None], len(points), axis=0)
        reference[:, :3, :3] = Rotation.from_quat(points[:, 3:7]).as_matrix()
        reference[:, :3, 3] = points[:, :3]
        rig.controller.reference = reference
        trial = native_red.red_plan(rig, 0)
        result = trial.report(rig)
        return dict(success=bool(result["success"] and not trial.data.warning.number.any()),
                    lift_mm=result["max_lift_mm"], ik_misses=rig.controller.ik_misses,
                    reset_joints=rig.controller.reset_q.tolist())
    finally:
        rig.close()


def lemon_mount_sample(mount, yaw, demo):
    import embodiment_scene
    from embodiment_waypoints import (WaypointProfile, grasp_rotation, grasp_waypoints, replay_waypoints)
    from eval_embodiment import make_env
    from eval_rollout import Trial

    embodiment_scene.TABLE_MOUNT[:] = np.asarray(mount)
    embodiment_scene.MOUNT_YAW_DEG = yaw
    with h5py.File(LEMON_SOURCE / (demo + ".h5"), "r") as handle:
        reference = handle["T_marker_grasp"][:]
        source_fruit = handle["T_marker_lemon_replay"][0]
        start = int(np.flatnonzero(handle["grasp_state"][:])[0])
    env = make_env(LEMON_SCENE, CALIBRATION, MENAGERIE, "piper", None, "dual_axis")
    try:
        rows = []
        for degrees, height in ((40, 0), (50, 0), (45, -6), (55, 5)):
            profile = WaypointProfile(tilt_deg=degrees, grasp_height_offset_mm=height)
            axis = grasp_rotation(reference[start, :3, :3], source_fruit[:2, 0], degrees)
            case = grasp_waypoints(env, source_fruit[:2, 3], axis, profile)
            env.controller.reference = case.ik_reference(reference[0])
            env.controller.reset_q = None
            trial = Trial(env, 0, source_fruit[:2, 3], reference[0], 611202)
            replay_waypoints(env, trial, reference[0], case, profile)
            data = trial.report(env)
            rows.append(dict(success=bool(data["success"] and not trial.data.warning.number.any()),
                             lift_mm=data["max_lift_mm"], ik_misses=env.controller.ik_misses, profile=degrees,
                             grasp_height_offset_mm=height))
            if rows[-1]["success"]:
                break
        return max(rows, key=lambda row: (row["success"], row["lift_mm"]))
    finally:
        env.close()


def control(job):
    task, mount, yaw, config = job
    register()
    try:
        if task == "stack":
            result = stack_mount_sample(mount, yaw, *config)
        elif task == "red":
            result = red_mount_sample(mount, yaw, config)
        else:
            result = lemon_mount_sample(mount, yaw, config)
    except (RuntimeError, ValueError, KeyError) as error:
        result = dict(success=False, lift_mm=0., ik_misses=10000, error=str(error))
    data = dict(**result, mount_xyz_m=mount, mount_yaw_deg=yaw)
    print(task, data, flush=True)
    return data


def source_case(task):
    manifest = read(task_data(task) / "manifest.json")
    names = manifest["source_episode_split"]["train"]
    if task == "stack":
        episode = names[len(names) // 2]
        meta = read(STACK_SOURCE / "replay" / episode / "reconstruction.json")
        return episode, dict(index=0, id="calibration_stack", red_spawn_xy_m=meta["red_xyz_m"][:2],
                             green_spawn_xy_m=meta["green_xyz_m"][:2])
    if task == "red":
        geometry = read(RED_OUT / "native_four_20261201/control/geometry.json")
        assert geometry["scene_episode"] in names
        return geometry
    return names[len(names) // 2]


def certify_stack(root, chosen):
    bank = read(STACK_BANK / "placements.json")
    models, states = {}, {}
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        tasks = [pool.submit(stack_mount_sample, chosen["mount_xyz_m"], chosen["mount_yaw_deg"], episode, destination=root,
                             cases=[row for row in bank["placements"] if row["source_episode"] == episode])
                 for episode in bank["source_captures"]]
        for task in as_completed(tasks):
            name, model, matched = task.result()
            models[name] = model
            states.update(matched)
    for row in bank["placements"]:
        row["initial_by_robot"]["piper"] = states[row["id"]]
    bank["native_models"] = {"piper": models}
    bank["parent_placements_sha256"] = sha(STACK_BANK / "placements.json")
    write(root / "placements.json", bank)


def certify_red(root, chosen, geometry):
    import native_red
    from cache_native_red import robot_cache

    native_red.TABLE_MOUNT = np.asarray(chosen["mount_xyz_m"])
    native_red.MOUNT_YAW_DEG = chosen["mount_yaw_deg"]
    control_root = root / "control"
    control_root.mkdir(exist_ok=True)
    geometry_path = control_root / "geometry.json"
    write(geometry_path, dict(geometry, mount_xyz_m=chosen["mount_xyz_m"], mount_yaw_deg=chosen["mount_yaw_deg"]))
    write(control_root / "piper.json", chosen)
    models = root / "models"
    args = SimpleNamespace(geometry=geometry_path, out=models, old=RED_OLD, new=RED_NEW, menagerie=MENAGERIE)
    _, resets = robot_cache(args, "piper", read(RED_BANK), geometry)
    write(models / "resets.json", dict(robots={"piper": resets}, placements_sha256=sha(RED_BANK),
                                       geometry_sha256=sha(geometry_path), mujoco=mujoco.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "red", "lemon", "model"))
    args = parser.parse_args()
    task = args.task
    if task == "model":
        prepare_model()
        return
    root = OUT / "calibration" / task
    root.mkdir(parents=True, exist_ok=True)
    config = source_case(task)
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(control, [(task, position, yaw, config) for position, yaw in CALIBRATION_POSES]))
    chosen = max(results, key=lambda row: (row["success"], -row["ik_misses"], row["lift_mm"]))
    write(root / "probes_servo_calibrated.json", dict(asset_sha256=sha(PIPER_XML),
          calibrated_model_sha256=sha(CALIBRATED_MODEL), source=config, probes=results, selected=chosen))
    if "error" in chosen:
        raise RuntimeError(f"PiPER could not initialize a known-pose {task} from the tested mounts")
    register()
    if task == "stack":
        certify_stack(root, chosen)
    elif task == "red":
        certify_red(root, chosen, config)
    write(root / "control.json", dict(**chosen, prepared=True, asset_sha256=sha(PIPER_XML),
                                      calibrated_model_sha256=sha(CALIBRATED_MODEL)))


if __name__ == "__main__":
    main()
