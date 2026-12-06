"""Native R5 execution adapter for the frozen two-view Red Setting 1 policy."""
from contextlib import contextmanager, ExitStack
from hashlib import file_digest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import red_arx_calibrated_motion as motion
from red_arx_live_pose import fit_red_cube


VARIANT = "calibrated_live_rgbd"
PICK_HORIZON = 18
PICK_STREAK = 3
PICK_TOLERANCE_M = .006
PLACE_TOLERANCE_M = .012
LIFT_VERIFY_S = .17
LIFT_TRACK_TOLERANCE_M = .007
TRIAL_LIFT_M = .025
TRIAL_LIFT_SPEED_M_S = .065


def provenance():
    paths = (Path(__file__), Path(motion.__file__), Path(__file__).with_name("red_arx_live_pose.py"))
    files = {}
    for path in paths:
        with path.open("rb") as stream:
            files[path.name] = file_digest(stream, "sha256").hexdigest()
    return {"files": files, "cube_pose": "live_front_right_rgbd", "bowl_pose": "live_front_right_rgbd",
            "acquire_and_release": "frozen_policy_gripper_forecast", "joint_guard": "original_native_table_guard",
            "physical_success": "original_red_evaluator"}


def adapted_trial_type(block):
    class CalibratedRed(block):
        def __init__(self, env, index, initial):
            super().__init__(env, index, initial)
            self.phase = "policy_approach"
            self.attempts = []
            self.forecast = None
            self.fresh_open_forecast = False
            self.cube = None
            self.bowl = None
            self.monitor = None
            self.force_probe = None
            self.release_pending = False
            self.alignment_streak = 0
            self.unloaded = False
            self.vision_slip_streak = 0
            self.last_used_pose = -1

        def observation(self, env, hand, objects, visible, views):
            if visible[0] and np.isfinite(objects[0, :3, 3]).all():
                self.bowl = (self.frames, objects[0, :3, 3].copy())
            if not (visible[1] and np.isfinite(objects[1, :3, 3]).all()):
                return
            center = objects[1, :3, 3].copy()
            yaw, source = None, "marker_ict_rgbd"
            if self.phase == "policy_approach" and views:
                fitted = fit_red_cube(views, env.edge)
                if fitted is not None and np.linalg.norm(fitted.center_m - center) < .017:
                    center, yaw, source = np.asarray(fitted.center_m), float(fitted.yaw_rad), "rgbd_square_fit"
            self.cube = (self.frames, center, yaw, source, hand[:3, 3].copy())
            if self.phase == "verify" and self.attempt.get("lift_started_with_cube_m") is not None:
                initial_center = np.asarray(self.attempt["lift_started_with_cube_m"])
                initial_hand = np.asarray(self.attempt["lift_started_with_tcp_m"])
                hand_rise = hand[2, 3] - initial_hand[2]
                pronounced_slip = hand_rise >= .019 and center[2] - initial_center[2] < hand_rise - .019
                self.vision_slip_streak = self.vision_slip_streak + 1 if pronounced_slip else 0

        def policy_forecast(self, grasp, rotations):
            ready = np.convolve(grasp[:PICK_HORIZON + PICK_STREAK].astype(int),
                                np.ones(PICK_STREAK, dtype=int), "valid")
            close = np.flatnonzero(ready == PICK_STREAK)
            self.forecast = (self.frames, int(close[0]), self.board_to_world[:3, :3] @ rotations[close[0]]) if len(close) else None
            self.fresh_open_forecast = bool(np.any(ready[:8] == 0))
            if self.phase in ("lift_clear", "carry", "drop_ready") and self.fresh_open_forecast:
                if not self.release_pending:
                    self.attempt["release_intent_frame"] = self.frames
                self.release_pending = True

        def change(self, phase):
            self.phase = phase
            self.alignment_streak = 0
            self.phase_start = float(self.data.time)
            self.attempt["events"].append({"phase": phase, "frame": self.frames, "time_s": self.phase_start})

        def start(self, env, preferred, lead):
            frame, cube, yaw, source, _ = self.cube
            _, bowl = self.bowl
            self.last_used_pose = frame
            self.attempt = {"cube_xyz_m": cube.tolist(), "cube_yaw_rad": yaw, "perception": source,
                            "observed_bowl_xyz_m": bowl.tolist(), "estimate_frame": frame,
                            "forecast_close_lead_frames": lead, "trigger_frame": self.frames, "events": []}
            self.attempts.append(self.attempt)
            self.plan = motion.plan_grasp(env, self.data, cube, cube_yaw_rad=yaw,
                                         preferred_rotation=preferred, bowl_xy=bowl[:2])
            if self.plan is None:
                self.attempt["status"] = "no_guarded_path"
                return False
            self.attempt["plan"] = self.plan.receipt()
            self.attempt["status"] = "active"
            self.monitor = motion.PinchMonitor(env, self.plan.rotation)
            self.change("prepare")
            return True

        def aligned(self, env, target, tolerance):
            hand = env.hand_pose(self.data)
            position_error = float(np.linalg.norm(target - hand[:3, 3]))
            angle_error = float(Rotation.from_matrix(self.plan.rotation @ hand[:3, :3].T).magnitude())
            self.alignment_streak = self.alignment_streak + 1 if position_error <= tolerance and angle_error <= np.deg2rad(10) else 0
            return self.alignment_streak >= 2, position_error, angle_error

        def step(self, env, target, closed, *, joint_name=None):
            self.force_probe = self.monitor.observe if closed else None
            joint_goals = getattr(self.plan, "joints", {})
            q = joint_goals.get(joint_name) if hasattr(joint_goals, "get") else None
            if q is None:
                try:
                    super().advance(env, target, self.plan.rotation, closed)
                finally:
                    self.force_probe = None
                return

            def begin(data, goal, quaternion, grasp):
                intermediate = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
                return motion.guarded_joint_motion(env, data, q, goal, intermediate, grasp)

            try:
                with patch.object(env, "begin_hand_motion", begin):
                    super().advance(env, target, self.plan.rotation, closed)
            finally:
                self.force_probe = None

        def fail(self, reason):
            self.attempt["status"] = reason
            self.change("recover")

        def advance(self, env, xyz, rotation, grasp):
            if self.phase == "policy_approach":
                good_cube = self.cube is not None and self.frames - self.cube[0] <= 8 and self.cube[0] != self.last_used_pose
                good_bowl = self.bowl is not None and self.frames - self.bowl[0] <= 16
                if good_cube and good_bowl and len(self.attempts) < 2 and (self.forecast is not None or grasp):
                    _, lead, preferred = self.forecast or (self.frames, 0, rotation)
                    self.start(env, preferred, lead)
                if self.phase == "policy_approach":
                    super().advance(env, xyz, rotation, grasp)
                    return

            elapsed = float(self.data.time) - self.phase_start
            if self.phase in ("prepare", "hover", "descend", "lift_clear", "carry", "drop_ready"):
                phase, limit, key, following, closed = {
                    "prepare": ("prepare", 2.1, "prepare", "hover", False),
                    "hover": ("hover", 1.7, "hover", "descend", False),
                    "descend": ("seat", 1.8, "seat", "pinch", False),
                    "lift_clear": ("lift", 1.5, "lift", "carry", True),
                    "carry": ("carry", 2.8, "carry", "drop_ready", True),
                    "drop_ready": ("drop", 2.4, "drop", "release", True),
                }[self.phase]
                target = getattr(self.plan, phase)
                self.step(env, target, closed, joint_name=key)
                tolerance = PLACE_TOLERANCE_M if closed else PICK_TOLERANCE_M
                ready, distance, angle = self.aligned(env, target, tolerance)
                if closed and self.monitor.lost:
                    self.fail(self.phase + "_lost_load")
                elif ready and (following != "release" or self.release_pending):
                    self.change(following)
                elif elapsed > limit:
                    self.attempt["timeout_position_error_mm"] = 1000 * distance
                    self.attempt["timeout_angle_error_deg"] = float(np.rad2deg(angle))
                    if self.phase == "drop_ready" and ready:
                        self.fail("no_policy_release_intent")
                    else:
                        self.fail(self.phase + "_timeout")
                return
            if self.phase == "pinch":
                self.step(env, self.plan.seat, True, joint_name="seat")
                if self.monitor.ready:
                    self.attempt["pinch_verified_frame"] = self.frames
                    if self.cube is not None and self.frames - self.cube[0] <= 8:
                        self.attempt["lift_started_with_cube_m"] = self.cube[1].tolist()
                        self.attempt["lift_started_with_tcp_m"] = self.cube[4].tolist()
                    self.change("verify")
                    self.verify_streak = 0.
                elif elapsed > 1.05:
                    self.fail("pinch_timeout")
                return
            if self.phase == "verify":
                target = self.plan.seat + [0., 0., TRIAL_LIFT_M]
                old = self.data.mocap_pos[0]
                delta = target - old
                amount = min(1., TRIAL_LIFT_SPEED_M_S / 15 / max(np.linalg.norm(delta), 1e-12))
                self.step(env, old + amount * delta, True)
                ready, _, _ = self.aligned(env, target, LIFT_TRACK_TOLERANCE_M)
                self.verify_streak = self.verify_streak + 1 / 15 if ready and self.monitor.loaded else 0.
                if self.monitor.lost or self.vision_slip_streak >= 2:
                    self.fail("trial_lift_lost_load")
                elif self.verify_streak >= LIFT_VERIFY_S:
                    self.attempt["trial_lift_verified_frame"] = self.frames
                    self.change("lift_clear")
                elif elapsed > 1.60:
                    self.fail("trial_lift_timeout")
                return
            if self.phase == "release":
                self.attempt["status"] = "released"
                self.step(env, self.plan.drop, False, joint_name="drop")
                if elapsed >= .32:
                    self.change("retreat")
                return
            if self.phase == "retreat":
                self.step(env, self.plan.carry, False, joint_name="carry")
                return
            if self.phase == "recover":
                hold = self.plan.hover if self.plan.carry is None or self.attempt.get("trial_lift_verified_frame") is None else self.plan.carry
                self.step(env, hold, False)
                if elapsed > .65 and len(self.attempts) < 2 and self.frames < 115:
                    self.phase = "policy_approach"
                    self.vision_slip_streak = 0
                    self.release_pending = False
                return
            raise ValueError(f"Unexpected R5 adapter phase {self.phase}")

        def report(self, env):
            row = super().report(env)
            if self.attempts and self.monitor is not None:
                last = next((attempt for attempt in reversed(self.attempts) if "plan" in attempt), None)
                if last is not None:
                    last["pinch_monitor"] = self.monitor.summary()
            row.update(adapter_attempts=self.attempts, adapter_final_phase=self.phase)
            return row

    return CalibratedRed


@contextmanager
def install(flow, replay_block):
    import priority_sensors
    from eval_rollout import Trial

    prior_observe = priority_sensors.red_observe
    prior_predict = flow.predict
    prior_advance = Trial.advance
    trial_type = adapted_trial_type(replay_block.BlockTrial)

    def observe(env, trial, stats, dual, depth):
        original_tokens, original_view = env.tokens, env.view
        views = []

        def view(renderer, camera, use_depth):
            rgb, z, mask = original_view(renderer, camera, use_depth)
            if trial.phase == "policy_approach" and z is not None:
                index = 0 if camera == "head" else 1
                k = env.k[0] if index == 0 else env.native_k[1]
                views.append((rgb, z, env.cameras[index], k))
            return rgb, z, mask

        def tokens(hand, grasp, objects, valid, world_to_board, values, indices):
            trial.observation(env, hand, objects, valid, views)
            return original_tokens(hand, grasp, objects, valid, world_to_board, values, indices)

        with patch.object(env, "view", view), patch.object(env, "tokens", tokens):
            return prior_observe(env, trial, stats, dual, depth)

    def predict(policy, cfg, group, stats, dual, depth, condition):
        positions, rotations, grasps = prior_predict(policy, cfg, group, stats, dual, depth, condition)
        for (_, trial), grasp, rotation in zip(group, grasps, rotations, strict=True):
            trial.policy_forecast(grasp, rotation)
        return positions, rotations, grasps

    def advance(trial, env, xyz, rotation, grasp, *, observe_substep=None, **options):
        probe = getattr(trial, "force_probe", None)
        contact_report = observe_substep
        if probe is not None:
            def observe_substep(data, contacts):
                if contact_report is not None:
                    contact_report(data, contacts)
                probe(data, contacts)
        return prior_advance(trial, env, xyz, rotation, grasp, observe_substep=observe_substep, **options)

    with ExitStack() as edits:
        edits.enter_context(patch.object(priority_sensors, "red_observe", observe))
        edits.enter_context(patch.object(flow, "predict", predict))
        edits.enter_context(patch.object(Trial, "advance", advance))
        edits.enter_context(patch.object(replay_block, "BlockTrial", trial_type))
        yield
