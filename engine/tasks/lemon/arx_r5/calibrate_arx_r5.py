"""Check ARX R5 replay geometry on placements outside the evaluation set."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from arx_r5_experiment import register_arx_r5
from embodiment_waypoints import WaypointProfile, grasp_rotation, grasp_waypoints, replay_waypoints
from eval_camera_mix import LEMON_SEED
from eval_embodiment import make_env
from eval_rollout import XY_BOUNDS, Trial
from replay_dataset import write_json


PILOT_GRID = np.array([
    [.07, .08], [.07, .92], [.92, .08], [.92, .92], [.45, .47], [.54, .83],
])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("arx-model", "scene", "calibration", "menagerie", "demonstration", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--profile", required=True, type=json.loads)
    parser.add_argument("--mount-xyz", type=float, nargs=3)
    parser.add_argument("--mount-yaw-deg", type=float)
    parser.add_argument("--reverse-jaws", action="store_true")
    args = parser.parse_args()
    register_arx_r5(args.arx_model, args.mount_xyz, args.mount_yaw_deg, args.reverse_jaws)
    profile = WaypointProfile(**args.profile)
    starts = XY_BOUNDS[0] + PILOT_GRID * (XY_BOUNDS[1] - XY_BOUNDS[0])
    test = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (100, 2))
    if np.linalg.norm(starts[:, None] - test, axis=-1).min() < .001:
        raise ValueError("A pilot placement overlaps the test set")

    with h5py.File(args.demonstration) as demo:
        poses = demo["T_marker_grasp"][:]
        close = np.flatnonzero(demo["grasp_state"][:])[0]
        lemon_axis = demo["T_marker_lemon_replay"][0, :2, 0]
    orientation = grasp_rotation(poses[close, :3, :3], lemon_axis, profile.tilt_deg)
    env = make_env(args.scene, args.calibration, args.menagerie, "arx_r5", None, "single_axis")
    rows = []
    try:
        for index, xy in enumerate(starts):
            waypoints = grasp_waypoints(env, xy, orientation, profile)
            env.controller.reference = waypoints.ik_reference(poses[0]) if profile.route_ik else poses[8::8]
            if profile.route_ik:
                env.controller.reset_q = None
            trial = Trial(env, index, xy, poses[0], LEMON_SEED)
            stats, _ = replay_waypoints(env, trial, poses[0], waypoints, profile)
            row = dict(trial.report(env), **stats)
            row["numerical_warnings"] = trial.data.warning.number.tolist()
            rows.append(row)
            print(index, row["success"], row["reference_ik_misses"], row["peak_weaker_pinch_force_n"], flush=True)
    finally:
        env.close()
    result = dict(profile=args.profile, mount_xyz=args.mount_xyz, mount_yaw_deg=args.mount_yaw_deg,
                  reverse_jaws=args.reverse_jaws,
                  successes=sum(r["success"] for r in rows),
                  table_contacts=sum(r["gripper_table_contact"] for r in rows), trials=rows)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
