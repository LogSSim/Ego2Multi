"""Evaluate both fixed 49/1 policies on the same native rigid-Lemon resets."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np
import torch

from cache49 import attach, reuse_padding
from select49 import read, sha, write
from setting49 import (
    CALIBRATION, CONDITIONS, LEMON_PARENT, LEMON_SCENE, LEMON_SOURCE, MENAGERIE, OUT,
    PAPER_RUNTIME, REPO, ROBOTS, RUNS, checkpoint, task_data,
)

sys.path.append(str(PAPER_RUNTIME))
import preprocess

preprocess.__path__.append(str(REPO / "repo/preprocess"))


def positions():
    from eval_camera_mix import LEMON_SEED
    from eval_rollout import XY_BOUNDS

    return np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (100, 2))


def r5_config():
    return read(RUNS / "lemon_arx_r5_20261201/config.json")


def register_robot(name):
    if name == "arx_r5":
        from arx_r5_experiment import register_arx_r5

        config = r5_config()
        register_arx_r5(Path(config["model"]), config["mount_xyz"], config["mount_yaw_deg"], config["reverse_jaws"])
    elif name == "piper":
        import embodiment_scene
        from piper49 import register

        register()
        picked = read(OUT / "calibration/lemon/control.json")
        embodiment_scene.TABLE_MOUNT[:] = picked["mount_xyz_m"]
        embodiment_scene.MOUNT_YAW_DEG = picked["mount_yaw_deg"]


def evaluation_reference(robot=None):
    # A fixed arm posture reference, common across robots and methods. Object
    # layouts for evaluation are drawn independently of demonstration poses.
    if robot == "piper":
        capture_id = read(OUT / "calibration/lemon/control.json")["eval_reference_episode"]
    else:
        capture_id = "episode_20261112_163618_958226_93cbe6"
    capture = LEMON_SOURCE / (capture_id + ".h5")
    with h5py.File(capture, "r") as file:
        return file["T_marker_grasp"][:]


def apply_native_grip(env, robot):
    from embodiment_waypoints import WaypointProfile

    if robot == "piper":
        return
    cfg = (r5_config()["waypoint_profile"] if robot == "arx_r5"
           else read(LEMON_PARENT / "waypoint_profiles.json").get(robot))
    if cfg is not None:
        profile = WaypointProfile(**cfg)
        if profile.jaw_target is not None:
            env.controller.grip_profile = profile


def solve_ours(args, env, reference, pts, weight):
    from eval_camera_mix import SOLVER_BATCH, FixedBatchVelocity, evaluate_cell
    from two_view_policy import TwoHeadMarkerICT

    model_file = torch.load(weight, map_location="cpu", weights_only=True)
    identity = model_file["experiment"]
    if (model_file["epoch"], identity["embodiment_conditioning"], identity["data_manifest_sha256"]) != (
            48, "free_gripper_one_hot_v1", sha(task_data("lemon") / "manifest.json")):
        raise ValueError("Unexpected Lemon 49/1 model data")
    cfg = SimpleNamespace(**model_file["cfg"])
    policy = TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(model_file["model"], strict=True)
    attach(policy)
    reuse_padding(FixedBatchVelocity, SOLVER_BATCH)
    env.enable_right_rgbd()
    own_tokens = env.tokens

    def free_tokens(*values):
        ict, mask, uv = own_tokens(*values)
        ict[6, [0, 1, 19]] = [5., 1., -1.]
        mask[6] = True
        return ict, mask, uv

    env.tokens = free_tokens
    return evaluate_cell(env, FixedBatchVelocity(policy).eval(), cfg, model_file["stats"], reference[0],
                         pts[args.first:args.stop], "fix_right", args.condition, args.out, SOLVER_BATCH,
                         first_trial=args.first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=ROBOTS)
    parser.add_argument("--method", choices=("ours", "humanego"))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--freeze-bank", action="store_true")
    args = parser.parse_args()
    from eval_embodiment import make_env

    bank = OUT / "lemon_placements.json"
    pts = positions()
    if args.freeze_bank:
        write(bank, dict(positions_m=pts.tolist(), scene_sha256=sha(LEMON_SCENE / "scene.xml"),
                         frozen_before_policy_rollouts=True))
        return
    if not np.array_equal(np.asarray(read(bank)["positions_m"]), pts):
        raise ValueError("Evaluation resets differ from the frozen bank")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest" if args.method == "humanego" else "high")
    torch.manual_seed(0)
    register_robot(args.robot)
    mode = "humanego" if args.method == "humanego" else "dual_axis"
    reference = evaluation_reference(args.robot)
    weight = checkpoint("lemon", args.method)
    args.out.mkdir(parents=True, exist_ok=False)
    env = make_env(LEMON_SCENE, CALIBRATION, MENAGERIE, args.robot, None, mode)
    try:
        env.controller.reference = reference[8::8]
        if args.robot == "piper":
            receipt = read(OUT / "calibration/lemon/control.json")
            env.controller.reset_q = np.asarray(receipt["eval_reset_joints"], dtype=float)
        apply_native_grip(env, args.robot)
        if args.method == "humanego":
            import eval_humanego_paper as paper

            policy = paper.ICTPolicy({"ckpt": str(weight), "num_inference_steps": 20}, device="cuda")
            if policy.sides != ["left"] or policy.frame_mode != "camera_frame" or policy.use_done_in_flow:
                raise ValueError("Unexpected HumanEgo checkpoint")
            attach(policy.model)
            paper_args = SimpleNamespace(**vars(args), checkpoint=weight, young_pa=None,
                                         first_trial=args.first, trials=args.stop)
            paper.evaluate(paper_args, policy, env, reference)
            result = read(args.out / "summary.json")
            result["successes"] = result["success"]
        else:
            result = solve_ours(args, env, reference, pts, weight)
        for index, row in enumerate(read(args.out / "trials.json"), start=args.first):
            if row["trial"] != index or not np.array_equal(np.asarray(row["initial_xy_m"]), pts[index]):
                raise ValueError("The trial did not use its frozen object placement")
        result.update(condition=args.condition, robot=args.robot, method=args.method, placements_sha256=sha(bank),
                      checkpoint_sha256=sha(weight), right_depth=args.method == "ours")
        write(args.out / "summary.json", result)
    finally:
        env.close()


if __name__ == "__main__":
    main()
