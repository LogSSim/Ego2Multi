"""Replay marker-frame lemon demonstrations on a native arm and gripper."""
import argparse
from hashlib import sha256
from pathlib import Path

import h5py
import mujoco
import numpy as np

from eval_camera_mix import LEMON_SEED
from eval_embodiment import TABLE_CLEARANCE_M, make_env
from eval_rollout import FPS, LIFT_HOLD_S, MIN_LIFT_M, RELEASE_HOLD_S, XY_BOUNDS, Trial
from embodiment_scene import CONTACT_SOLIMP, CONTACT_SOLREF, ROBOTS, TCP_SITE
from replay_dataset import write_json


def recorded_path(poses, grasp, source_xy, trial_xy):
    """Retarget pick XY while preserving the home and place poses."""
    close = int(np.flatnonzero(grasp)[0])
    release = close + int(np.flatnonzero(~grasp[close:])[0])
    peak = close + int(np.argmax(poses[close:release, 2, 3]))
    frames = np.arange(len(poses))
    offset_weight = np.interp(frames, [0, close, peak, release], [0., 1., 1., 0.])
    commands = poses.copy()
    commands[:, :2, 3] += offset_weight[:, None] * (trial_xy - source_xy)
    return commands, grasp


def simulate(env, trial_id, xy, poses, grasp, source_xy, out):
    trial = Trial(env, trial_id, xy, poses[0], LEMON_SEED)
    path, commands = recorded_path(poses, grasp, source_xy, xy)
    for pose, closed in zip(path[1:], commands[1:], strict=True):
        trial.advance(env, pose[:3, 3], pose[:3, :3], closed)
        if trial.dropped_off_table:
            break
    if not trial.dropped_off_table:
        for _ in range(8):
            trial.advance(env, path[-1, :3, 3], path[-1, :3, :3], commands[-1])
    np.savez_compressed(out / f"trace_{trial_id:02}.npz", qpos=trial.pose_trace,
                        commands=trial.actions, fps=FPS)
    return {**trial.report(env), "numerical_warnings": trial.data.warning.number.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "menagerie", "demonstration", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--robot", choices=ROBOTS, required=True)
    parser.add_argument("--young-pa", type=float)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100, help="Exclusive final trial ID")
    args = parser.parse_args()
    if not 0 <= args.first_trial < args.trials or args.young_pa is not None and args.young_pa <= 0:
        parser.error("Invalid trial IDs or material stiffness")

    with h5py.File(args.demonstration) as source:
        poses = source["T_marker_grasp"][:]
        grasp = source["grasp_state"][:].astype(bool)
        source_xy = source["T_marker_lemon_replay"][0, :2, 3]
        if not source.attrs["complete"] or not source["action_valid"][:].all():
            parser.error("Incomplete demonstration")
    if grasp[0] or np.count_nonzero(np.diff(grasp)) != 2:
        parser.error("Expected one grasp and release in the demonstration")
    starts = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))
    args.out.mkdir(parents=True, exist_ok=False)
    env = make_env(args.scene, args.calibration, args.menagerie, args.robot, args.young_pa, "single_axis")
    try:
        env.controller.reference = poses[8::8]
        protocol = dict(
            robot=args.robot, young_pa=args.young_pa, demonstration=args.demonstration.name,
            demonstration_sha256=sha256(args.demonstration.read_bytes()).hexdigest(),
            scene_sha256=sha256((args.scene / "scene.xml").read_bytes()).hexdigest(),
            source_frames=len(poses), source_lemon_xy_m=source_xy.tolist(), fps=FPS,
            seed=LEMON_SEED, first_trial=args.first_trial, stop_trial=args.trials,
            table_target_clearance_m=TABLE_CLEARANCE_M, contact_solref=CONTACT_SOLREF,
            contact_solimp=CONTACT_SOLIMP, impratio=env.model.opt.impratio,
            grip_actuator_force_range=env.model.actuator_forcerange[env.controller.gripper].tolist(),
            wrist_tcp_xyz_m=env.model.site(TCP_SITE).pos.tolist(),
            min_lift_m=MIN_LIFT_M, lift_hold_s=LIFT_HOLD_S, release_hold_s=RELEASE_HOLD_S,
            mujoco=mujoco.__version__, timestep_s=env.dt,
        )
        write_json(args.out / "protocol.json", protocol)
        rows = []
        for i in range(args.first_trial, args.trials):
            rows.append(simulate(env, i, starts[i], poses, grasp, source_xy, args.out))
            if len(rows) % 20 == 0:
                print(args.robot, args.young_pa, "replayed", len(rows),
                      "successful", sum(row["success"] for row in rows), flush=True)
        write_json(args.out / "trials.json", rows)
        summary = {
            **protocol, "trials": len(rows), "successes": sum(row["success"] for row in rows),
            "lifts": sum(row["lifted"] for row in rows),
            "two_finger_contacts": sum(row["two_finger_contact"] for row in rows),
            "table_contacts": sum(row["gripper_table_contact"] for row in rows),
        }
        write_json(args.out / "summary.json", summary)
        print(summary, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
