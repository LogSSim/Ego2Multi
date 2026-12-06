"""First-grasp adjustments for the calibrated camera-policy comparison."""
import numpy as np
from scipy.spatial.transform import Rotation

from embodiment_scene import LEMON_OFFSET_TCP_M
from embodiment_waypoints import StablePinch, grasp_rotation, pad_tcp_floors
from eval_rollout import FPS, Trial


XY_LIMIT_M = .050
ALIGN_POS_TOL_M = .008
ALIGN_ANGLE_TOL_RAD = np.deg2rad(10)
ALIGN_TIMEOUT_S = 1.2
MAX_ESTIMATE_AGE_FRAMES = 16
STABLE_PINCH_TIMEOUT_S = 1.


class GuidedGraspTrial(Trial):
    """Keep camera inputs causal while allowing native contact to gate the lift."""
    def __init__(self, env, *args):
        super().__init__(env, *args)
        self.mode = env.grasp_intervention
        self.latest_lemon = None
        self.phase = "policy"
        self.attempts = []

    def observe_lemon(self, center, direction):
        self.latest_lemon = (self.frames, center.copy(), direction.copy())

    def start_grasp(self, env, point, rotation):
        self.anchor = np.array(point)
        self.anchor_rotation = np.array(rotation)
        self.start_align = self.data.time
        self.phase = "pinch"
        self.gate = None
        attempt = dict(requested_frame=self.frames, applied_xy_mm=0., corrected=False)
        self.attempts.append(attempt)
        if (self.mode != "xarm_xy" or self.latest_lemon is None
                or self.frames - self.latest_lemon[0] > MAX_ESTIMATE_AGE_FRAMES):
            return

        _, center, axis = self.latest_lemon
        orientation = grasp_rotation(rotation, axis[:2], env.grasp_profile.tilt_deg)
        target = center - orientation @ LEMON_OFFSET_TCP_M
        delta = target[:2] - self.anchor[:2]
        delta *= min(1., XY_LIMIT_M / max(np.linalg.norm(delta), 1e-8))
        self.anchor[:2] += delta
        self.anchor[2] = max(target[2], max(pad_tcp_floors(env, orientation)) + .0005)
        self.anchor_rotation = orientation
        attempt.update(applied_xy_mm=float(1000*np.linalg.norm(delta)), corrected=True,
                       pickup_tcp_z_mm=float(self.anchor[2]*1000))
        self.phase = "align"

    def has_aligned(self, env):
        hand = env.hand_pose(self.data)
        position_error = np.linalg.norm(self.anchor-hand[:3, 3])
        orientation_error = Rotation.from_matrix(self.anchor_rotation @ hand[:3, :3].T).magnitude()
        return position_error <= ALIGN_POS_TOL_M and orientation_error <= ALIGN_ANGLE_TOL_RAD

    def step(self, env, point, rotation, closed, jaw_ctrl=None, observe_substep=None):
        arm = env.controller
        arm.closed_grip_target = jaw_ctrl
        try:
            super().advance(env, point, rotation, closed, observe_substep=observe_substep)
        finally:
            arm.closed_grip_target = None

    def advance(self, env, xyz, rotation, grasp):
        if self.phase == "policy" and grasp and not self.grasp:
            self.start_grasp(env, xyz, rotation)
        if self.phase == "align":
            if not self.has_aligned(env):
                if self.data.time-self.start_align < ALIGN_TIMEOUT_S:
                    self.step(env, self.anchor, self.anchor_rotation, False)
                    return
                self.attempts[-1]["alignment_timed_out"] = True
            self.phase = "pinch"
        if self.phase == "pinch":
            self.advance_pinch(env)
            return
        if self.phase == "aborted":
            self.step(env, xyz, rotation, False)
            if not grasp:
                self.phase = "policy"
            return

        target = env.grasp_profile.jaw_target if self.mode == "xarm_xy" and grasp else None
        self.step(env, xyz, rotation, grasp, target)
        if not grasp:
            self.phase = "policy"

    def advance_pinch(self, env):
        attempt = self.attempts[-1]
        if self.gate is None:
            hand = env.hand_pose(self.data)
            centered = hand[:3, 3] + hand[:3, :3] @ LEMON_OFFSET_TCP_M
            # Simulation pose is used here only to score the executed close.
            attempt.update(close_frame=self.frames, center_xy_error_mm=float(
                1000*np.linalg.norm(centered[:2]-self.fruit.qpos[:2])))
            self.gate = StablePinch(env, self.data.time)

        profile = env.grasp_profile
        jaw = None
        ramp_s = 0.
        if self.mode == "xarm_xy":
            open_ctrl = env.controller.robot.opening[0]
            delta = profile.jaw_target - open_ctrl
            ramp_s = abs(delta)/profile.jaw_ramp_per_s
            elapsed = self.data.time - self.gate.start + 1/FPS
            jaw = open_ctrl + delta * min(1., elapsed/ramp_s)
        self.step(env, self.anchor, self.anchor_rotation, True, jaw, self.gate.measure)
        duration = self.data.time-self.gate.start
        if self.gate.ready and duration >= ramp_s - 1e-8:
            self.phase = "holding"
            attempt["lift_permitted_s"] = duration
        elif duration >= ramp_s + STABLE_PINCH_TIMEOUT_S - 1e-8:
            self.phase = "aborted"
            attempt["grasp_timed_out"] = True
        attempt.update(first_bilateral_force_s=self.gate.first_loaded_s,
                       first_stable_force_s=self.gate.first_stable_s,
                       peak_weaker_pad_force_n=self.gate.peak_weaker_n)

    def report(self, env):
        return {**super().report(env), "grasp_attempts": self.attempts}
