"""Geometry-based waypoint replay with native jaws and force-verified closure."""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from eval_embodiment import TABLE_CLEARANCE_M
from embodiment_scene import LEMON_OFFSET_TCP_M
from eval_rollout import FPS


@dataclass(frozen=True)
class WaypointProfile:
    tilt_deg: float
    grasp_height_offset_mm: float = 0.
    jaw_target: float | None = None
    jaw_ramp_per_s: float | None = None
    route_ik: bool = True

    def __post_init__(self):
        if not 0 <= self.tilt_deg < 90 or not np.isfinite(self.grasp_height_offset_mm):
            raise ValueError("Invalid waypoint geometry")
        if self.jaw_target is None and self.jaw_ramp_per_s is None:
            return
        if (self.jaw_target is None or self.jaw_ramp_per_s is None
                or not np.isfinite(self.jaw_target)
                or not np.isfinite(self.jaw_ramp_per_s) or self.jaw_ramp_per_s <= 0):
            raise ValueError("Both a finite jaw target and a positive ramp rate are required")


NORMAL_FORCE_N = 1.
FORCE_HOLD_S = .12
DEFAULT_SETTLE_S = .85


def grasp_rotation(reference, long_axis_xy, tilt_deg):
    """Close across the lemon short axis at the specified approach tilt."""
    long_axis = np.r_[long_axis_xy, 0.]
    long_axis /= np.linalg.norm(long_axis)
    lateral = np.cross((0., 0., 1.), long_axis)
    if lateral @ reference[:, 0] < 0:
        lateral = -lateral
    if long_axis @ reference[:, 1] < 0:
        long_axis = -long_axis
    angle = np.deg2rad(tilt_deg)
    forward = np.sin(angle) * long_axis - np.array([0., 0., np.cos(angle)])
    return np.column_stack((lateral, forward, np.cross(lateral, forward)))


def pad_tcp_floors(env, orientation):
    """Find the TCP-to-table limits for the open and nominal-width jaws."""
    arm, model = env.controller, env.model
    data = arm.ik_data
    data.qpos[:] = arm.home.qpos
    table_z = model.geom_pos[env.support, 2] + model.geom_size[env.support, 2]
    floors = []
    for jaw in arm.jaw_presets:
        data.qpos[arm.jaw_qpos] = jaw
        mujoco.mj_kinematics(model, data)
        vertical = orientation[2] @ data.site_xmat[arm.tcp].reshape(3, 3).T
        lowest = np.inf
        for geom in env.jaw_map:
            height = vertical @ (data.geom_xpos[geom] - data.site_xpos[arm.tcp])
            direction = vertical @ data.geom_xmat[geom].reshape(3, 3)
            size = model.geom_size[geom]
            geometry = model.geom_type[geom]
            if geometry == mujoco.mjtGeom.mjGEOM_BOX:
                height -= np.abs(direction) @ size
            elif geometry == mujoco.mjtGeom.mjGEOM_SPHERE:
                height -= size[0]
            elif geometry == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                begin, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                height += (model.mesh_vert[begin:begin+count] @ direction).min()
            else:
                raise ValueError(f"Unsupported finger collision geometry {geometry}")
            lowest = min(lowest, height)
        floors.append(float(table_z - lowest + TABLE_CLEARANCE_M))
    return floors


class StablePinch:
    def __init__(self, env, start):
        self.env = env
        self.start = start
        self.sides = {geom: i for i, geom in enumerate(dict.fromkeys(env.jaw_map.values()))}
        self.contact_force = np.zeros(6)
        self.steps = 0
        self.peak_weaker_n = 0.
        self.first_loaded_s = None
        self.first_stable_s = None

    @property
    def ready(self):
        return self.steps * self.env.dt >= FORCE_HOLD_S - 1e-8

    def measure(self, data, contacts):
        env = self.env
        normal = [0., 0.]
        if env.jaws <= contacts:
            for i, contact in enumerate(data.contact):
                if contact.efc_address < 0:
                    continue
                a, b = map(int, contact.geom)
                if env.soft is None:
                    finger = b if a == env.fruit else a if b == env.fruit else -1
                else:
                    finger = b if contact.flex[0] == env.soft.id else a if contact.flex[1] == env.soft.id else -1
                side = self.sides.get(env.jaw_map.get(finger))
                if side is not None:
                    mujoco.mj_contactForce(env.model, data, i, self.contact_force)
                    normal[side] += max(0., float(self.contact_force[0]))
        weak = min(normal)
        self.peak_weaker_n = max(self.peak_weaker_n, weak)
        self.steps = self.steps + 1 if weak >= NORMAL_FORCE_N else 0
        if self.first_loaded_s is None and self.steps:
            self.first_loaded_s = data.time - self.start
        if self.first_stable_s is None and self.ready:
            self.first_stable_s = data.time - self.start


class WaypointMotion:
    def __init__(self, env, trial, start):
        self.env, self.trial = env, trial
        self.position, self.rotation = start[:3, 3].copy(), start[:3, :3].copy()
        self.motor_commands = []

    def advance(self, point, rotation, closed, observe_substep=None):
        self.trial.advance(self.env, point, rotation, closed, observe_substep=observe_substep)
        self.motor_commands.append(float(self.trial.data.ctrl[self.env.controller.gripper]))

    def move(self, goal, rotation, speed, closed, hold_s=0.):
        rotations = Rotation.from_matrix(np.stack([self.rotation, rotation]))
        turn_s = (rotations[0].inv() * rotations[1]).magnitude() / np.deg2rad(85)
        translation_s = np.linalg.norm(goal - self.position) / speed
        duration = max(turn_s, translation_s, hold_s)
        frames = max(1, int(np.ceil(duration * FPS)))
        fractions = np.arange(1, frames + 1) / frames
        path = self.position + fractions[:, None] * (goal - self.position)
        for point, orientation in zip(path, Slerp([0, 1], rotations)(fractions).as_matrix(), strict=True):
            self.advance(point, orientation, closed)
        self.position, self.rotation = goal, rotation


@dataclass(frozen=True)
class GraspWaypoints:
    orientation: np.ndarray
    floors: list[float]
    pick: np.ndarray
    hover: np.ndarray
    place: np.ndarray
    release: np.ndarray

    def raise_from(self, initial):
        return np.r_[initial[:2, 3], self.hover[2]]

    def ik_reference(self, initial):
        """Score each initial IK branch along the same trajectory it will execute."""
        orientation = self.orientation
        legs = [(self.raise_from(initial), initial[:3, :3]), (self.hover, orientation),
                (self.pick, orientation), (self.hover, orientation), (self.place, orientation),
                (self.release, orientation)]
        position, rotation = initial[:3, 3], initial[:3, :3]
        poses = []
        fractions = np.array((.25, .5, .75, 1.))
        for goal, target_rotation in legs:
            curve = Slerp([0, 1], Rotation.from_matrix(np.stack([rotation, target_rotation])))
            points = position + fractions[:, None]*(goal-position)
            for point, frame in zip(points, curve(fractions).as_matrix(), strict=True):
                pose = np.eye(4)
                pose[:3, 3], pose[:3, :3] = point, frame
                poses.append(pose)
            position, rotation = goal, target_rotation
        return poses


def grasp_waypoints(env, xy, orientation, profile):
    offset = orientation @ LEMON_OFFSET_TCP_M
    floors = pad_tcp_floors(env, orientation)
    pick = np.r_[xy, env.scene.meta["lemon"]["radii_m"][2]] - offset
    pick[2] = max(pick[2] + profile.grasp_height_offset_mm / 1000, max(floors) + .0005)
    transfer_z = max(.115, pick[2] + .080)
    hover = np.r_[pick[:2], transfer_z]
    place = np.r_[env.ring - offset[:2], transfer_z]
    release = np.r_[place[:2], pick[2] + .010]
    return GraspWaypoints(orientation, floors, pick, hover, place, release)


def replay_waypoints(env, trial, initial, plan, profile):
    """Replay approach, pinch, lift and place with fixed geometry at reset."""
    arm = env.controller
    orientation = plan.orientation
    pick, hover, place, release = plan.pick, plan.hover, plan.place, plan.release
    motion = WaypointMotion(env, trial, initial)
    motion.move(plan.raise_from(initial), motion.rotation, .12, False)
    motion.move(hover, orientation, .16, False, .55)
    motion.move(pick, orientation, .07, False)
    motion.move(pick, orientation, .07, False, .20)
    gate = StablePinch(env, trial.data.time)
    try:
        close_s = 1.
        if profile.jaw_target is not None:
            open_ctrl = arm.robot.opening[0]
            direction = np.sign(profile.jaw_target - open_ctrl)
            distance = abs(profile.jaw_target - open_ctrl)
            ramp_s = distance / profile.jaw_ramp_per_s
            close_s = ramp_s + 1.
        for step in range(1, int(np.ceil(close_s * FPS)) + 1):
            if profile.jaw_target is not None:
                ramped = min(distance, profile.jaw_ramp_per_s * step / FPS)
                arm.closed_grip_target = open_ctrl + direction * ramped
            motion.advance(pick, orientation, True, gate.measure)
            if gate.ready and (profile.jaw_target is None or ramped >= distance):
                break
        lift_started_s = trial.data.time - gate.start if gate.ready else None
        if gate.ready:
            motion.move(hover, orientation, .13, True)
            motion.move(place, orientation, .18, True)
            motion.move(release, orientation, .08, True)
            motion.move(release, orientation, .06, True, .13)
        else:
            release = pick
            place = hover
        motion.move(release, orientation, .06, False, DEFAULT_SETTLE_S)
        motion.move(place, orientation, .13, False, .5)
        motion.move(place, orientation, .13, False, .8)
    finally:
        arm.closed_grip_target = None
    return dict(pad_tcp_floors_m=plan.floors, pickup_tcp_z_m=float(pick[2]),
                transfer_tcp_z_m=float(hover[2]), released_tcp_z_m=float(release[2]),
                reference_ik_misses=arm.reference_ik_score[0],
                initial_arm_joints=arm.reset_q.tolist(),
                first_bilateral_force_s=gate.first_loaded_s, verified_pinch_s=gate.first_stable_s,
                commanded_lift_after_close_s=lift_started_s, peak_weaker_pinch_force_n=gate.peak_weaker_n,
                lift_allowed=lift_started_s is not None), motion.motor_commands
