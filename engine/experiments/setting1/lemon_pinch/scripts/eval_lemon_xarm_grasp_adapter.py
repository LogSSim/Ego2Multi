"""Evaluate a perception-driven upright xArm grasp on the frozen H20 Lemon cell."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired


RUN = paired.H20_OUTPUT / "humanego/lemon_setting1_target_smooth_20261203"
DEFAULT_MANIFEST = Path("/opt/ego2multi/workspace/data/humanego/lemon_setting1_target_smooth_20261203/lemon/free/marker/manifest.json")
MAX_POSE_AGE_S = 0.65
WAIT_FOR_ESTIMATE_S = 0.8
STAGE_TIMEOUT_S = 2.5
PINCH_EXTRA_S = 1.0
INITIAL_LIFT_M = 0.045
INITIAL_LIFT_SPEED_M_S = 0.13
TURN_SPEED_DEG_S = 85.0
ALIGN_POSITION_M = 0.006
ALIGN_ANGLE_DEG = 8.0
RELEASE_HOLD_S = 0.27


def adapter_trial_class(hold_carry):
    import numpy as np
    from scipy.spatial.transform import Rotation

    from embodiment_scene import LEMON_OFFSET_TCP_M
    from embodiment_waypoints import StablePinch, grasp_rotation, grasp_waypoints
    from eval_rollout import FPS, Trial

    class UprightGrasp(Trial):
        def __init__(self, env, *args):
            super().__init__(env, *args)
            self.profile = env.controller.grip_profile
            self.phase = "policy_approach"
            self.observation_frame = None
            self.estimate = None
            self.attempt = None
            self.gate = None

        def observe_estimate(self, pose):
            self.observation_frame = self.frames
            if pose is not None and np.isfinite(pose).all() and np.linalg.norm(pose[:2, 0]) > .25:
                self.estimate = (self.frames, pose.copy())

        def enter(self, phase):
            self.phase = phase
            self.phase_time = float(self.data.time)
            self.attempt["events"].append({"phase": phase, "frame": self.frames, "time_s": self.phase_time})

        def abort(self, reason):
            self.attempt["status"] = reason
            self.enter("aborted")

        def fresh_estimate(self):
            if self.estimate is not None and self.frames - self.estimate[0] <= MAX_POSE_AGE_S * FPS:
                return self.estimate
            return None

        def start_approach(self, env, estimate):
            frame, fruit_pose = estimate
            hand = env.hand_pose(self.data)
            orientation = grasp_rotation(hand[:3, :3], fruit_pose[:2, 0], self.profile.tilt_deg)
            plan = grasp_waypoints(env, fruit_pose[:2, 3], orientation, self.profile)
            # Only use the pickup half of the native plan. Height uses the measured fruit center.
            pick = plan.pick.copy()
            pick[2] = max(
                fruit_pose[2, 3] - (orientation @ LEMON_OFFSET_TCP_M)[2]
                + self.profile.grasp_height_offset_mm / 1000,
                max(plan.floors) + .0005,
            )
            self.pick, self.upright = pick, orientation
            self.clearance_z = max(hand[2, 3], plan.hover[2], pick[2] + .080)
            self.initial_lift = pick + np.array([0., 0., INITIAL_LIFT_M])
            self.approach = [
                ("raise", np.r_[hand[:2, 3], self.clearance_z], hand[:3, :3].copy(), .15),
                ("align", np.r_[pick[:2], self.clearance_z], orientation, .17),
                ("descend", pick, orientation, .08),
            ]
            self.attempt.update(
                estimate_frame=frame, estimated_fruit_center_m=fruit_pose[:3, 3].tolist(),
                estimated_fruit_axis=fruit_pose[:3, 0].tolist(), pick_tcp_m=pick.tolist(),
                pad_floor_m=max(plan.floors), clearance_z_m=self.clearance_z,
                approach_rotation=orientation.tolist(), initial_lift_tcp_m=self.initial_lift.tolist(),
            )
            self.approach_step = 0
            self.approach_settle = 0
            self.enter("raise")

        def approach_goal(self, env, point, rotation):
            hand = env.hand_pose(self.data)
            error = np.linalg.norm(hand[:3, 3] - point)
            angle = Rotation.from_matrix(rotation @ hand[:3, :3].T).magnitude()
            return error <= ALIGN_POSITION_M and angle <= np.deg2rad(ALIGN_ANGLE_DEG)

        def motion(self, env, point, rotation, closed, speed, observe=None):
            start = self.data.mocap_pos[0]
            delta = np.asarray(point) - start
            distance = np.linalg.norm(delta)
            step = start + delta * min(1., (speed / FPS) / max(distance, 1e-12))
            old_rotation = Rotation.from_quat(self.data.mocap_quat[0][[1, 2, 3, 0]])
            correction = (old_rotation.inv() * Rotation.from_matrix(rotation)).as_rotvec()
            angle = np.linalg.norm(correction)
            fraction = min(1., np.deg2rad(TURN_SPEED_DEG_S / FPS) / max(angle, 1e-12))
            attitude = (old_rotation * Rotation.from_rotvec(correction * fraction)).as_matrix()
            super().advance(env, step, attitude, closed, observe_substep=observe, measure_table_force=True)

        def measure_grip(self, data, contacts):
            was_loaded = bool(self.gate.steps)
            self.gate.measure(data, contacts)
            loaded = bool(self.gate.steps)
            if self.attempt.get("force_verified_frame") is not None and was_loaded != loaded:
                event = {"frame": self.frames, "time_s": float(data.time), "phase": self.phase}
                self.attempt["post_verify_force_events"].append({**event, "loaded": loaded})
                if not loaded:
                    self.attempt.setdefault("force_lost", event)

        def start_pinch(self, env):
            self.gate = StablePinch(env, self.data.time)
            span = abs(self.profile.jaw_target - env.controller.robot.opening[0])
            self.ramp_s = span / self.profile.jaw_ramp_per_s
            self.enter("pinch")

        def advance(self, env, xyz, rotation, grasp):
            if self.phase == "policy_approach" and grasp:
                self.attempt = {
                    "requested_close_frame": self.frames, "requested_close_tcp_m": xyz.tolist(),
                    "requested_close_rotation": rotation.tolist(), "status": "running", "events": [],
                    "post_verify_force_events": [],
                }
                self.wait_target = env.hand_pose(self.data).copy()
                self.enter("wait_for_estimate")

            if self.phase == "wait_for_estimate":
                estimate = self.fresh_estimate()
                if estimate is not None:
                    self.start_approach(env, estimate)
                else:
                    if self.data.time - self.phase_time >= WAIT_FOR_ESTIMATE_S:
                        self.abort("no_fresh_rgbd_pose")
                    self.motion(env, self.wait_target[:3, 3], self.wait_target[:3, :3], False, .15)
                    return

            if self.phase in ("raise", "align", "descend"):
                _, goal, attitude, speed = self.approach[self.approach_step]
                settled = self.approach_goal(env, goal, attitude)
                self.approach_settle = self.approach_settle + 1 if settled else 0
                if self.approach_settle >= 2:
                    self.approach_step += 1
                    self.approach_settle = 0
                    if self.approach_step == len(self.approach):
                        self.start_pinch(env)
                    else:
                        phase, goal, attitude, speed = self.approach[self.approach_step]
                        self.enter(phase)
                elif self.data.time - self.phase_time >= STAGE_TIMEOUT_S:
                    self.abort(f"{self.phase}_timeout")
                if self.phase != "pinch":
                    self.motion(env, goal, attitude, False, speed)
                    return

            if self.phase == "pinch":
                self.motion(env, self.pick, self.upright, True, .08, self.measure_grip)
                elapsed = self.data.time - self.gate.start
                if self.gate.ready and elapsed >= self.ramp_s:
                    self.attempt["force_verified_frame"] = self.frames
                    self.attempt["force_verified_delay_s"] = float(elapsed)
                    self.enter("initial_lift")
                elif elapsed >= self.ramp_s + PINCH_EXTRA_S:
                    self.abort("pinch_timeout")
                return

            if self.phase == "initial_lift":
                self.motion(env, self.initial_lift, self.upright, True, INITIAL_LIFT_SPEED_M_S, self.measure_grip)
                if self.approach_goal(env, self.initial_lift, self.upright):
                    self.enter("wait_for_policy")
                    self.await_observation = self.observation_frame
                elif self.data.time - self.phase_time >= STAGE_TIMEOUT_S:
                    self.abort("initial_lift_timeout")
                return

            if self.phase == "wait_for_policy":
                if self.observation_frame == self.await_observation:
                    self.motion(env, self.initial_lift, self.upright, True, INITIAL_LIFT_SPEED_M_S, self.measure_grip)
                    return
                self.attempt["status"] = "returned_to_policy"
                self.enter("learned_carry" if hold_carry else "policy")

            if self.phase == "learned_carry":
                if not grasp:
                    self.enter("learned_opening")
                point = xyz + rotation @ LEMON_OFFSET_TCP_M - self.upright @ LEMON_OFFSET_TCP_M
                super().advance(env, point, self.upright, grasp, measure_table_force=True,
                                observe_substep=self.measure_grip if grasp else None)
                return

            if self.phase == "learned_opening":
                if self.data.time - self.phase_time < RELEASE_HOLD_S:
                    point = xyz + rotation @ LEMON_OFFSET_TCP_M - self.upright @ LEMON_OFFSET_TCP_M
                    super().advance(env, point, self.upright, grasp, measure_table_force=True)
                    return
                self.enter("policy")

            if self.phase == "aborted":
                # Do not close on a failed attempt. Release the local handler once the policy requests open.
                super().advance(env, xyz, rotation, False, measure_table_force=True)
                if not grasp:
                    self.enter("policy")
                return

            super().advance(env, xyz, rotation, grasp, measure_table_force=True)

        def report(self, env):
            report = super().report(env)
            if self.attempt is not None:
                if self.gate is not None:
                    self.attempt.update(
                        first_bilateral_force_s=self.gate.first_loaded_s,
                        first_stable_force_s=self.gate.first_stable_s,
                        peak_weaker_pad_force_n=self.gate.peak_weaker_n,
                    )
                if self.attempt["status"] == "running":
                    self.attempt["status"] = "episode_ended_during_adapter"
            return {
                **report, "peak_table_force_n": self.peak_table_force_n,
                "adapter_final_phase": self.phase, "adapter_attempt": self.attempt,
            }

    return UprightGrasp


def run(args):
    from eval_camera_mix import evaluate_cell
    import eval_camera_mix
    from embodiment_waypoints import FORCE_HOLD_S, NORMAL_FORCE_N

    trial_type = adapter_trial_class(not args.lift_only)
    source_hash = paired.sha256(Path(__file__).resolve())

    def evaluate_adapted(env, model, config, stats, initial, xy, layout, condition, out, batch, *, first_trial=0):
        official_observe = env.observe
        official_tokens = env.tokens
        profile = env.controller.grip_profile
        if profile is None or profile.tilt_deg != 0 or profile.jaw_target is None or profile.jaw_ramp_per_s is None:
            raise ValueError("The evaluated xArm does not have the calibrated upright native profile")

        def observe(trial, mean, std):
            trial.observe_estimate(None)

            def capture_tokens(board_from_world, hand, grasp, objects, valid, cameras, view, mean, std):
                if valid[1]:
                    trial.observe_estimate(objects[1])
                return official_tokens(board_from_world, hand, grasp, objects, valid, cameras, view, mean, std)

            with patch.object(env, "tokens", capture_tokens):
                return official_observe(trial, mean, std)

        env.observe = observe
        summary = evaluate_cell(env, model, config, stats, initial, xy, layout, condition, out, batch,
                                first_trial=first_trial, trial_type=trial_type)
        rows = paired.read_json(out / "trials.json")
        attempts = [row["adapter_attempt"] for row in rows if row["adapter_attempt"] is not None]
        statuses = dict.fromkeys(sorted({item["status"] for item in attempts}), 0)
        for item in attempts:
            statuses[item["status"]] += 1
        paired.write_json(out / "adapter.json", {
            "adapter_source_sha256": source_hash,
            "source": "official dual RGB-D selected fruit estimate",
            "software_table_avoidance": False, "physical_contacts": True,
            "pinch_force_each_finger_n": NORMAL_FORCE_N, "pinch_hold_s": FORCE_HOLD_S,
            "jaw_target": profile.jaw_target, "jaw_ramp_per_s": profile.jaw_ramp_per_s,
            "initial_lift_m": INITIAL_LIFT_M, "carry_orientation_hold": not args.lift_only,
            "opening_orientation_hold_s": 0 if args.lift_only else RELEASE_HOLD_S,
            "attempts": len(attempts), "statuses": statuses,
            "verified_pinch": sum("force_verified_frame" in item for item in attempts),
            "force_loss_after_verification": sum("force_lost" in item for item in attempts),
        })
        return summary

    request = SimpleNamespace(
        robot="xarm7", method="ours", condition="fixed", controller="guard-off",
        model=args.model, first=args.first, stop=args.stop,
        manifest=args.manifest, checkpoint=args.checkpoint, output=args.output,
    )
    with patch.object(eval_camera_mix, "evaluate_cell", evaluate_adapted):
        paired.evaluate(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "marker/policy.pt")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", default="smoothed-xarm-grasp")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--lift-only", action="store_true",
                        help="Hand back rotation with the first learned carry update after the upright lift.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
