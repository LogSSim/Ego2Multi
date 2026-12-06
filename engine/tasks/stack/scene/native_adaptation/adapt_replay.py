"""Retarget recorded stack transfers to a native arm and qualify the resulting replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from native_stack import (
    NativeStackRig, TABLE_MOUNT, TCP_SITE, create_trial, initial_pose, native_model,
    training_reference,
)
from stack_physics import replay
from stack_policy_env import spawn
from transport import digest, json_write
from native_stack import load


def install_robot(robot, assets):
    if robot == "arx_r5":
        from arx_r5 import register

        register(assets)


def source_actions(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (
            "T_marker_grasp", "grasp_state", "action_valid", "head_image_timestamp_ns",
        )}


def source_course(actions):
    """Keep the recorded lateral course, bounded around the new pick/drop endpoints."""
    poses = actions["T_marker_grasp"][actions["action_valid"]]
    closed = actions["grasp_state"][actions["action_valid"]].astype(bool)
    changes = np.diff(np.r_[False, closed, False].astype(int))
    starts, stops = np.where(changes == 1)[0], np.where(changes == -1)[0]
    if len(starts):
        span = int(np.argmax(stops - starts))
        points = poses[starts[span]:min(stops[span] + 1, len(poses)), :3, 3]
    else:
        points = poses[:, :3, 3]
    lift = float(np.clip(points[:, 2].max() - points[0, 2], .10, .13))
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    progress = np.array([.25, .50, .75])
    if distances[-1] < .02:
        return np.zeros((3, 2)), lift, bool(len(starts) and stops[span] < len(poses))
    keep = np.r_[True, np.diff(distances) > 1e-8]
    sampled = np.stack([np.interp(progress, distances[keep] / distances[-1], axis[keep])
                        for axis in points[:, :2].T], axis=1)
    deviation = sampled - ((1 - progress[:, None]) * points[0, :2] + progress[:, None] * points[-1, :2])
    deviation *= np.minimum(1., .020 / np.maximum(1e-9, np.linalg.norm(deviation, axis=1)))[:, None]
    return deviation, lift, bool(len(starts) and stops[span] < len(poses))


def advance_to(rig, trial, target, rotation, grasp, frames):
    start = trial.data.mocap_pos[0].copy()
    previous = Rotation.from_quat(trial.data.mocap_quat[0][[1, 2, 3, 0]])
    turn = (previous.inv() * Rotation.from_matrix(rotation)).as_rotvec()
    for step in range(1, frames + 1):
        fraction = step / frames
        axes = (previous * Rotation.from_rotvec(fraction * turn)).as_matrix()
        trial.advance(rig, (1 - fraction) * start + fraction * target, axes, grasp)


def top_grasp(yaw):
    closing_axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    forward = np.array([0., 0., -1.])
    return np.column_stack((closing_axis, forward, np.cross(closing_axis, forward)))


def retarget(rig, case, initial, tcp_offset, course, *, yaw_delta=0., dwell=9, short_course=False):
    """Align the recorded transfer to the cubes and wait for the native jaws at contact."""
    spawn(rig, case["red_spawn_xy_m"], case["green_spawn_xy_m"], (yaw_delta, yaw_delta))
    from stack_physics import StackTrial

    trial = StackTrial(rig, case["index"], initial)
    offset_xy, lift, _ = course
    if short_course:
        offset_xy = offset_xy * .35
    rotation = top_grasp(rig.meta["yaw_rad"]["red"] + yaw_delta)
    pick = trial.settled + [0., 0., .10 * rig.edge] - rotation @ tcp_offset
    hover = pick + [0., 0., lift]
    advance_to(rig, trial, hover, rotation, 0, 32)
    advance_to(rig, trial, pick, rotation, 0, 23)
    advance_to(rig, trial, pick, rotation, 0, dwell)
    advance_to(rig, trial, pick, rotation, 1, 20)
    advance_to(rig, trial, hover, rotation, 1, 25)
    green = trial.data.body("green_body").xpos.copy()
    actual_offset = rig.hand_pose(trial.data)[:3, 3] - trial.fruit.qpos[:3]
    drop = green + [0., 0., rig.edge + .004] + actual_offset
    for i, fraction in enumerate((.25, .5, .75, 1.)):
        xy = (1 - fraction) * hover[:2] + fraction * drop[:2]
        if i < len(offset_xy):
            xy += offset_xy[i]
        advance_to(rig, trial, np.r_[xy, hover[2]], rotation, 1, 9)
    advance_to(rig, trial, drop, rotation, 1, 23)
    advance_to(rig, trial, drop, rotation, 1, 4)
    advance_to(rig, trial, drop, rotation, 0, 18)
    advance_to(rig, trial, drop + [0., 0., .085], rotation, 0, 15)
    return trial


def row_from_trial(rig, trial):
    report = trial.report(rig)
    warnings = int(trial.data.warning.number.sum())
    if warnings:
        report["success"] = False
    report["numeric_warnings"] = warnings
    rig.controller.commanded_joints.pop(id(trial.data), None)
    return report


def write_trace(path, trial):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, qpos=np.asarray(trial.pose_trace),
                        commands=np.asarray(trial.actions), fps=15)
    temporary.replace(path)


def build_nominal(job):
    args, name, role, index, expected = job
    install_robot(args.robot, args.assets)
    folder = args.optimized / "replay" / name
    source = args.optimized / "actions" / name / "actions_marker_ours.npz"
    model_target = args.out / "training_models" / name
    model_target.mkdir(parents=True, exist_ok=True)
    assert digest(folder / "scene.xml") == expected["scene_xml_sha256"]
    assert digest(folder / "trace.npz") == expected["trace_sha256"]
    assert digest(source) == expected["source_actions_sha256"]
    offset = np.asarray(load(args.tcp)["offset_tcp_m"])
    model = native_model(folder, args.robot, args.assets, offset, TABLE_MOUNT + args.mount_delta)
    if args.robot == "aloha2":
        assert model.nu == 7 and all(model.actuator(i).name.startswith("robot_left/") for i in range(model.nu))
        assert all(not model.body(i).name.startswith("robot_right/") for i in range(model.nbody))
    rig = NativeStackRig(folder, args.robot, model)
    _, reference = training_reference(args.prior, initial_pose(folder))
    rig.controller.reference = reference
    actions = source_actions(source)
    course = source_course(actions)
    initial = initial_pose(folder)
    case = dict(index=index, red_spawn_xy_m=rig.meta["red_xyz_m"][:2],
                green_spawn_xy_m=rig.meta["green_xyz_m"][:2])
    ready = None
    try:
        direct, _ = replay(rig, index, actions, measure_table_force=False)
        direct_row = row_from_trial(rig, direct)
        write_trace(model_target / "direct.npz", direct)
    except (RuntimeError, ValueError) as error:
        direct_row = dict(success=False, error=str(error))
    attempts = []
    for lift_adjustment, short_course in ((0., False), (.015, True)):
        try:
            ready = retarget(rig, case, initial, offset,
                             (course[0], course[1] + lift_adjustment, course[2]), short_course=short_course)
            result = row_from_trial(rig, ready)
        except (RuntimeError, ValueError) as error:
            result = dict(success=False, error=str(error))
        result.update(course_scale=.35 if short_course else 1., lift_adjustment_m=lift_adjustment)
        attempts.append(result)
        if result["success"]:
            break
    if ready is not None:
        write_trace(model_target / "retargeted.npz", ready)
    binary = model_target / "scene.mjb"
    mujoco.mj_saveModel(model, str(binary), None)
    row = dict(
        episode=name, role=role, nominal_layout=case, direct=direct_row, retargeted=result,
        attempts=attempts, robot=args.robot, model=str(binary.relative_to(args.out)),
        model_sha256=digest(binary), source_actions_sha256=digest(source),
        source_scene_sha256=digest(folder / "scene.xml"),
        source_release_transition=course[2], source_transport_deviation_xy_m=course[0].tolist(),
        source_lift_height_m=course[1], initial=initial.tolist(),
        reset_q=None if rig.controller.reset_q is None else rig.controller.reset_q.tolist(),
        reference_ik_score=getattr(rig.controller, "reference_ik_score", None),
        tcp_site_pos_m=model.site(TCP_SITE).pos.tolist(),
        retargeted_trace_sha256=digest(model_target / "retargeted.npz") if ready is not None else None,
    )
    json_write(model_target / "receipt.json", row)
    print(name, role, "direct", direct_row.get("success"), "retargeted", result.get("success"),
          "lift", result.get("max_lift_mm"), "release", result.get("stable_release_s"), flush=True)
    return name, row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "optimized", "out", "tcp", "assets"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--robot", choices=("aloha2", "arx_r5"), default="aloha2")
    ap.add_argument("--mount-delta", nargs=3, type=float, default=[0., 0., 0.])
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    args.mount_delta = np.array(args.mount_delta)
    split = load(args.prior / "split.json")
    original = load(args.optimized / "replay/summary.json")
    original_rows = {r["episode"]: r for r in original["results"]}
    names = [(ep, role) for role in ("train", "validation") for ep in split[role]]
    assert len(names) == len(set(ep for ep, _ in names)) == 18
    assert set(ep for ep, _ in names).isdisjoint(split["test"])
    jobs = [(args, ep, role, index, original_rows[ep]) for index, (ep, role) in enumerate(names)]
    rows = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed(pool.submit(build_nominal, job) for job in jobs):
            ep, row = future.result()
            rows[ep] = row
    results = [rows[ep] for ep, _ in names]
    retargeted = sum(r["retargeted"]["success"] for r in results)
    direct = sum(r["direct"]["success"] for r in results)
    summary = dict(robot=args.robot, recordings=len(names), direct_successes=direct,
                   retargeted_successes=retargeted, threshold=.95,
                   training_qualified=100 * retargeted >= 95 * len(names),
                   split={role: split[role] for role in ("train", "validation", "test")},
                   source_replay_sha256=digest(args.optimized / "replay/summary.json"),
                   results=results)
    json_write(args.out / "replay_gate.json", summary)
    print("Qualification", direct, retargeted, "/", len(names), flush=True)
    return int(not summary["training_qualified"])


if __name__ == "__main__":
    raise SystemExit(main())
