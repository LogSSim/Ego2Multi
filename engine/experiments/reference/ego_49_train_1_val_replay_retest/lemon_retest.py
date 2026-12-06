"""Retest Lemon with an aligned PiPER start or native xArm pinch control."""
import os

import numpy as np

import native_lemon49 as legacy
from replay_native import OUT
from select49 import read, sha
from setting2000 import LEMON_PARENT, PREVIOUS, verified_checkpoint
from virtual2000 import load_ours, solve_lemon_ours

original_reference = legacy.evaluation_reference
original_grip = legacy.apply_native_grip


def reference(robot=None):
    poses = original_reference(robot)
    if robot == "piper":
        poses = poses.copy()
        poses[0] = read(OUT / "lemon_piper_reset.json")["initial"]
    return poses


def configure(env, robot):
    original_grip(env, robot)
    if robot == "piper":
        receipt = read(OUT / "lemon_piper_reset.json")
        env.controller.reset_q = np.asarray(receipt["reset_q"])


def weights(task, method):
    return verified_checkpoint(task, method)[0]


def solve(args, env, poses, locations, weight):
    variant = os.environ.get("EGO_RETEST_VARIANT")
    piper_guide = args.robot == "piper" and variant == "lemon_piper_grasp"
    xarm_lift = args.robot == "xarm7" and variant == "lemon_xarm_lift"
    if args.robot != "xarm7" and not piper_guide:
        row = solve_lemon_ours(args, env, poses, locations, weight)
        if args.robot == "piper":
            row["reset_adapter_sha256"] = sha(OUT / "lemon_piper_reset.json")
        return row

    from embodiment_policy_controls import GuidedGraspTrial
    from embodiment_waypoints import WaypointProfile
    from eval_camera_mix import SOLVER_BATCH, evaluate_cell

    saved, model, cfg = load_ours("lemon", "final", weight)
    env.enable_right_rgbd()
    env.controller.grip_profile = None
    env.grasp_intervention = "xarm_xy"
    trial_type = GuidedGraspTrial
    if piper_guide:
        calibrated = read(PREVIOUS / "calibration/lemon/control.json")
        env.grasp_profile = WaypointProfile(tilt_deg=calibrated["profile"],
                                           grasp_height_offset_mm=calibrated["grasp_height_offset_mm"])

        class PiPERGraspTrial(GuidedGraspTrial):
            def __init__(self, *values):
                super().__init__(*values)
                self.mode = "piper_xy"

            def start_grasp(self, env, point, rotation):
                self.mode = "xarm_xy"
                try:
                    super().start_grasp(env, point, rotation)
                finally:
                    self.mode = "piper_xy"

        trial_type = PiPERGraspTrial
    else:
        env.grasp_profile = WaypointProfile(**read(LEMON_PARENT / "waypoint_profiles.json")["xarm7"])
    if xarm_lift:
        class LiftAfterPinch(GuidedGraspTrial):
            def advance(self, rig, xyz, rotation, grasp):
                if self.phase == "native_lift":
                    current = rig.hand_pose(self.data)[:3, 3]
                    height_rise = current[2] - self.lift_start_position[2]
                    elapsed = self.frames - self.lift_start_frame
                    if height_rise >= .045 or elapsed >= 20:
                        self.phase = "holding"
                        self.attempts[-1]["measured_tcp_rise_mm"] = 1000 * height_rise
                        self.attempts[-1]["native_lift_frames"] = elapsed
                    self.step(rig, self.lift_goal, self.anchor_rotation, True, rig.grasp_profile.jaw_target)
                    return
                previous = self.phase
                super().advance(rig, xyz, rotation, grasp)
                if previous == "pinch" and self.phase == "holding":
                    self.lift_start_frame = self.frames
                    self.lift_start_position = rig.hand_pose(self.data)[:3, 3].copy()
                    self.lift_goal = self.lift_start_position + np.array([0., 0., .055])
                    self.phase = "native_lift"

        trial_type = LiftAfterPinch
    tokens = env.tokens

    def free_tokens(*values):
        ict, mask, uv = tokens(*values)
        ict[6, [0, 1, 19]] = [5., 1., -1.]
        mask[6] = True
        return ict, mask, uv

    env.tokens = free_tokens
    row = evaluate_cell(env, model, cfg, saved["stats"], poses[0], locations[args.first:args.stop],
                        "fix_right", args.condition, args.out, SOLVER_BATCH, first_trial=args.first,
                        trial_type=trial_type)
    row["execution_adapter"] = ("camera-pose alignment, force-confirmed pinch and local native lift"
                                if xarm_lift else "camera-pose alignment and native force-confirmed pinch")
    return row


if __name__ == "__main__":
    legacy.evaluation_reference = reference
    legacy.apply_native_grip = configure
    legacy.checkpoint = weights
    legacy.solve_ours = solve
    legacy.main()
