"""Run the frozen xArm policy with forecast-triggered grasp and pose-gated release."""

import argparse
from pathlib import Path
from unittest.mock import patch

import eval_lemon_xarm_grasp_adapter as late


LOOKAHEAD_S = 1.2
SUSTAINED_FRAMES = 3
OPEN_SEAT_S = .20
RELEASE_POSITION_M = .010
RELEASE_ANGLE_DEG = 8.
OPEN_CLEARANCE_S = .13
OPEN_LATCH_S = .55
LATE_TRIAL_FACTORY = late.adapter_trial_class


def early_trial_class(hold_carry, wait_release=True):
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    from embodiment_scene import LEMON_OFFSET_TCP_M
    from embodiment_waypoints import pad_tcp_floors
    from eval_rollout import FPS

    parent = LATE_TRIAL_FACTORY(hold_carry)

    class EarlyGrasp(parent):
        def __init__(self, env, *args):
            super().__init__(env, *args)
            self.forecast_frame = -1
            self.forecast = np.zeros(0, dtype=bool)

        def record_forecast(self, grasp, placement, rotation, world_from_board):
            self.forecast_frame = self.frames
            self.forecast = np.asarray(grasp, dtype=bool).copy()
            count = min(len(self.forecast) - SUSTAINED_FRAMES + 1, 1 + round(LOOKAHEAD_S * FPS))
            for frame in range(max(0, count)):
                if self.forecast[frame:frame + SUSTAINED_FRAMES].all():
                    self.forecast_close = (
                        frame, world_from_board[:3, :3] @ placement[frame] + world_from_board[:3, 3],
                        world_from_board[:3, :3] @ rotation[frame],
                    )
                    break
            else:
                self.forecast_close = None

        def start_approach(self, env, estimate):
            super().start_approach(env, estimate)
            hand = env.hand_pose(self.data)
            path = Slerp([0., 1.], Rotation.from_matrix(np.stack([hand[:3, :3], self.upright])))
            floors = [max(pad_tcp_floors(env, orientation)) for orientation in path([0., .33, .67, 1.]).as_matrix()]
            safe_z = max(floors) + .008
            if hand[2, 3] >= safe_z:
                # Reorient and rise together before traversing horizontally.
                self.approach[0] = ("raise", self.approach[0][1], self.upright, .17)
                self.attempt["raise_mode"] = "concurrent_upright"
            else:
                # An initially low wrist gets a short retreat, rather than a full lift at the learned tilt.
                retreat_z = min(self.clearance_z, max(safe_z, hand[2, 3] + .012))
                retreat = np.r_[hand[:2, 3], retreat_z]
                upright = self.approach[0][1]
                self.approach[0] = ("short_retreat", retreat, hand[:3, :3].copy(), .13)
                self.approach.insert(1, ("raise", upright, self.upright, .16))
                self.enter("short_retreat")
                self.attempt["raise_mode"] = "short_retreat_then_upright"

        def start_pinch(self, env):
            self.enter("seat_open")
            self.seat_frames = 0

        def advance(self, env, xyz, rotation, grasp):
            forecast_trigger = (
                self.phase == "policy_approach" and self.forecast_frame == self.frames
                and self.forecast_close is not None and self.fresh_estimate() is not None
            )
            if self.phase == "policy_approach" and (forecast_trigger or grasp):
                lead_frames, close_xyz, close_rotation = (
                    self.forecast_close if forecast_trigger else (0, xyz, rotation)
                )
                self.attempt = {
                    "requested_close_frame": self.frames + lead_frames,
                    "requested_close_tcp_m": close_xyz.tolist(),
                    "requested_close_rotation": close_rotation.tolist(),
                    "trigger_frame": self.frames, "forecast_lead_frames": lead_frames,
                    "trigger": "sustained_forecast" if forecast_trigger else "current_close",
                    "status": "running", "events": [], "post_verify_force_events": [],
                }
                self.wait_target = env.hand_pose(self.data).copy()
                self.enter("wait_for_estimate")
            if self.phase == "wait_for_estimate" and self.fresh_estimate() is not None:
                self.start_approach(env, self.fresh_estimate())

            if self.phase == "short_retreat":
                _, goal, attitude, speed = self.approach[0]
                cleared = env.hand_pose(self.data)[2, 3] >= goal[2] - .005
                if cleared or self.data.time - self.phase_time >= .50:
                    self.attempt["retreat_reached"] = bool(cleared)
                    self.approach_step = 1
                    self.approach_settle = 0
                    self.enter("raise")
                else:
                    self.motion(env, goal, attitude, False, speed)
                    return

            if self.phase == "seat_open":
                if self.approach_goal(env, self.pick, self.upright):
                    self.seat_frames += 1
                else:
                    self.seat_frames = 0
                if self.seat_frames >= round(OPEN_SEAT_S * FPS):
                    self.attempt["seated_before_clamp_frame"] = self.frames
                    super().start_pinch(env)
                elif self.data.time - self.phase_time >= late.STAGE_TIMEOUT_S:
                    self.abort("seat_timeout")
                else:
                    self.motion(env, self.pick, self.upright, False, .08)
                    return

            if self.phase == "wait_for_policy" and self.observation_frame != self.await_observation:
                self.attempt["status"] = "returned_to_policy"
                self.enter("learned_carry")

            if self.phase == "learned_carry" and not grasp:
                offset = self.frames - self.forecast_frame
                next_requests = self.forecast[offset:offset + SUSTAINED_FRAMES]
                if len(next_requests) < SUSTAINED_FRAMES or not next_requests.any():
                    self.release_target = xyz + rotation @ LEMON_OFFSET_TCP_M - self.upright @ LEMON_OFFSET_TCP_M
                    self.attempt.update(
                        requested_open_frame=self.frames,
                        requested_open_tcp_m=xyz.tolist(),
                        compensated_open_tcp_m=self.release_target.tolist(),
                    )
                    if wait_release:
                        self.enter("reach_learned_release")
                    else:
                        self.attempt["actual_open_frame"] = self.frames
                        self.enter("learned_opening")
                else:
                    grasp = True

            if self.phase == "reach_learned_release":
                hand = env.hand_pose(self.data)
                offset = np.linalg.norm(self.release_target - hand[:3, 3])
                angle = Rotation.from_matrix(self.upright @ hand[:3, :3].T).magnitude()
                reached = offset <= RELEASE_POSITION_M and angle <= np.deg2rad(RELEASE_ANGLE_DEG)
                if reached:
                    self.attempt.update(
                        actual_open_frame=self.frames, actual_open_tcp_m=hand[:3, 3].tolist(),
                        release_error_mm=1000 * float(offset),
                    )
                    self.enter("learned_opening")
                    self.motion(env, self.release_target, self.upright, False, .15)
                else:
                    self.motion(env, self.release_target, self.upright, True, .15, self.measure_grip)
                return

            if self.phase == "learned_opening" and hasattr(self, "release_target"):
                elapsed = self.data.time - self.phase_time
                if elapsed < OPEN_LATCH_S:
                    point = self.release_target if elapsed < OPEN_CLEARANCE_S else (
                        xyz + rotation @ LEMON_OFFSET_TCP_M - self.upright @ LEMON_OFFSET_TCP_M
                    )
                    self.motion(env, point, self.upright, False, .15)
                    return
                self.enter("policy")

            super().advance(env, xyz, rotation, grasp)

        def report(self, env):
            if self.phase == "reach_learned_release":
                self.attempt["status"] = "release_not_reached"
            return super().report(env)

    return EarlyGrasp


def run(args):
    import eval_camera_mix

    official_evaluate = eval_camera_mix.evaluate_cell
    root = args.output.resolve()
    source_hash = late.paired.sha256(Path(__file__).resolve())

    def with_forecast(env, model, config, stats, initial, xy, layout, condition, out, batch, **options):
        official_predict = env.predict_group

        def predict(model, trials, rig, config, mean, std, device):
            xyz, rotation, grasp = official_predict(model, trials, rig, config, mean, std, device)
            for i, trial in enumerate(trials):
                trial.record_forecast(grasp[i], xyz[i], rotation[i], trial.world_from_board)
            return xyz, rotation, grasp

        with patch.object(env, "predict_group", predict):
            return official_evaluate(env, model, config, stats, initial, xy, layout, condition, out, batch, **options)

    def configured_trial(hold_carry):
        return early_trial_class(hold_carry, wait_release=not args.no_release_wait)

    with patch.object(late, "adapter_trial_class", configured_trial):
        with patch.object(eval_camera_mix, "evaluate_cell", with_forecast):
            late.run(args)
    rows = late.paired.read_json(root / "trials.json")
    attempts = [row["adapter_attempt"] for row in rows if row["adapter_attempt"] is not None]
    late.paired.write_json(root / "early_adapter.json", {
        "source_sha256": source_hash, "forecast_window_s": LOOKAHEAD_S,
        "sustained_request_frames": SUSTAINED_FRAMES, "open_seating_s": OPEN_SEAT_S,
        "release_wait": not args.no_release_wait, "release_position_tolerance_m": RELEASE_POSITION_M,
        "opening_latched_s": OPEN_LATCH_S,
        "sustained_forecast_triggers": sum(a["trigger"] == "sustained_forecast" for a in attempts),
        "early_triggers": sum(a["forecast_lead_frames"] > 0 for a in attempts),
        "executed_release_after_pose_validation": sum("release_error_mm" in a for a in attempts),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=late.RUN / "marker/policy.pt")
    parser.add_argument("--manifest", type=Path, default=late.DEFAULT_MANIFEST)
    parser.add_argument("--model", default="smoothed-xarm-early")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--no-release-wait", action="store_true", help="Use inherited immediate learned opening.")
    parser.set_defaults(lift_only=False)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
