"""Plan and verify ARX Red cube grasps with the native arm and contact model."""

from dataclasses import dataclass
from math import pi

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


TCP_TOL_M = .007
TCP_TOL_RAD = np.deg2rad(9.)
MIN_JAW_CLEARANCE_M = .003
LIFT_HEIGHT_M = .075
HOVER_HEIGHT_M = .105


@dataclass
class GraspPlan:
    rotation: np.ndarray
    yaw_rad: float
    pinch_offset: np.ndarray
    prepare: np.ndarray
    hover: np.ndarray
    seat: np.ndarray
    lift: np.ndarray
    carry: np.ndarray | None
    drop: np.ndarray | None
    joints: dict
    metrics: dict

    def receipt(self):
        points = {name: getattr(self, name).tolist() for name in self.joints}
        return dict(yaw_rad=self.yaw_rad, rotation=self.rotation.tolist(), pinch_offset_m=self.pinch_offset.tolist(),
                    points_m=points, metrics=self.metrics)


def _table_top(env):
    return float(env.model.geom_pos[env.support, 2] + env.model.geom_size[env.support, 2])


def _pad_floor(env, controller, rotation):
    model, data = env.model, controller.ik_data
    qpos = data.qpos.copy()
    heights = []
    try:
        for qjaw in controller.jaw_presets:
            data.qpos[controller.jaw_qpos] = qjaw
            mujoco.mj_kinematics(model, data)
            tcp = data.site(controller.tcp)
            world_vertical = rotation[2] @ tcp.xmat.reshape(3, 3).T
            for geom in env.jaw_map:
                height = world_vertical @ (data.geom_xpos[geom] - tcp.xpos)
                direction = world_vertical @ data.geom_xmat[geom].reshape(3, 3)
                geometry = model.geom_type[geom]
                size = model.geom_size[geom]
                if geometry == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[geom]
                    offset, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    height += (model.mesh_vert[offset:offset + count] @ direction).min()
                elif geometry == mujoco.mjtGeom.mjGEOM_BOX:
                    height -= np.abs(direction) @ size
                elif geometry == mujoco.mjtGeom.mjGEOM_SPHERE:
                    height -= size[0]
                else:
                    raise ValueError(f"Unsupported ARX collision geometry for finger {geom}: {geometry}")
                heights.append(height)
    finally:
        data.qpos[:] = qpos
    return _table_top(env) - min(heights) + MIN_JAW_CLEARANCE_M


def _rotation(yaw):
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    down = np.array([0., 0., -1.])
    return np.column_stack((axis, down, np.cross(axis, down)))


def _axis_yaw(rotation):
    axis = np.asarray(rotation)[:2, 0]
    return float(np.arctan2(axis[1], axis[0])) if np.linalg.norm(axis) >= .25 else None


def _yaw_candidates(cube_yaw_rad, preferred_rotation, hand_pose):
    preferred = _axis_yaw(preferred_rotation) if preferred_rotation is not None else None
    if preferred is None:
        preferred = _axis_yaw(hand_pose)
    if preferred is None:
        preferred = 0.
    if cube_yaw_rad is not None:
        yaws = cube_yaw_rad + np.arange(4) * pi / 2
    else:
        # Without a measured cube yaw, search around both square face axes near the proposal.
        yaws = preferred + np.deg2rad([0., 90., 180., -90., -15., 15., 75., 105.])
    return yaws, preferred


def _waypoints(env, controller, hand, cube, bowl, rotation, lift_height):
    pinch_offset = rotation @ env.offset
    floor = _pad_floor(env, controller, rotation)
    seat = cube - pinch_offset
    seat[2] = max(seat[2], floor + .0005)
    hover = seat + [0., 0., HOVER_HEIGHT_M]
    prepare = hand[:3, 3].copy()
    prepare[2] = max(prepare[2], hover[2])
    points = dict(prepare=prepare, hover=hover, seat=seat, lift=seat + [0., 0., lift_height])
    if bowl is not None:
        drop = np.r_[bowl, _table_top(env) + env.height + .038] - pinch_offset
        points.update(carry=drop + [0., 0., .035], drop=drop)
    return points, pinch_offset, float(floor)


def _solve_path(controller, data, hand, rotation, points):
    initial = data.qpos[controller.qpos]
    current = controller.ik_data
    current.qpos[:] = data.qpos
    q = initial
    xyz = hand[:3, 3]
    first_turn = Slerp([0., 1.], Rotation.from_matrix(np.stack((hand[:3, :3], rotation))))
    stage_metrics, joints = {}, {}
    travel = 0.
    for name, point in points.items():
        count = max(1, int(np.ceil(np.linalg.norm(point - xyz) / .065)))
        if name == "prepare":
            count = max(count, 3)
        closed = name in {"lift", "carry", "drop"}
        current.qpos[controller.jaw_qpos] = controller.jaw_presets[closed]
        distances, angles, clearances, margins = [], [], [], []
        for fraction in np.arange(1, count + 1) / count:
            orientation = first_turn(fraction).as_matrix() if name == "prepare" else rotation
            _, target, distance, angle = controller.solve(q, xyz + fraction * (point - xyz), orientation, iterations=32)
            delta = target - q
            travel += float(np.linalg.norm(delta))
            current.qpos[controller.qpos] = q + .5 * delta
            midpoint_clearance = controller.table_clearance.signed_distance()
            current.qpos[controller.qpos] = target
            clearances.append(min(midpoint_clearance, controller.table_clearance.signed_distance()))
            margins.append(float(np.min(np.minimum(target - controller.limits[:, 0], controller.limits[:, 1] - target))))
            distances.append(float(distance))
            angles.append(float(angle))
            q = target
        joints[name] = q.copy()
        stage_metrics[name] = dict(position_error_m=distances[-1], rotation_error_rad=angles[-1],
                                   max_path_position_error_m=max(distances), max_path_rotation_error_rad=max(angles),
                                   table_clearance_m=float(min(clearances)), min_joint_margin_rad=min(margins))
        xyz = point
    return joints, stage_metrics, travel


def plan_grasp(env, data, cube_xyz, *, cube_yaw_rad=None, preferred_rotation=None, bowl_xy=None,
               lift_height_m=LIFT_HEIGHT_M):
    """Choose a gripper attitude and continuous native IK route from estimated scene targets."""
    cube = np.asarray(cube_xyz, dtype=float)
    bowl = np.asarray(bowl_xy, dtype=float) if bowl_xy is not None else None
    if cube.shape != (3,) or not np.isfinite(cube).all():
        raise ValueError("Expected a finite estimated cube center")
    if bowl is not None and (bowl.shape != (2,) or not np.isfinite(bowl).all()):
        raise ValueError("Expected a finite XY bowl center")
    if cube_yaw_rad is not None and not np.isfinite(cube_yaw_rad):
        raise ValueError("Expected a finite cube yaw")
    if not np.isfinite(lift_height_m) or lift_height_m <= 0.:
        raise ValueError("Lift height must be positive")

    hand = env.hand_pose(data)
    controller = type(env.controller)(env.model, env.robot)
    controller.ik_data.qpos[:] = data.qpos
    yaws, preferred = _yaw_candidates(cube_yaw_rad, preferred_rotation, hand)
    candidates = []
    for yaw in yaws:
        yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
        rotation = _rotation(yaw)
        controller.ik_data.qpos[:] = data.qpos
        points, offset, floor = _waypoints(env, controller, hand, cube, bowl, rotation, lift_height_m)
        joints, stages, travel = _solve_path(controller, data, hand, rotation, points)
        pickup = [stages[name] for name in ("hover", "seat", "lift")]
        if any(s["position_error_m"] > TCP_TOL_M or s["rotation_error_rad"] > TCP_TOL_RAD
               for s in pickup):
            continue
        if bowl is not None and any(stages[name]["position_error_m"] > .012
                                    or stages[name]["rotation_error_rad"] > TCP_TOL_RAD
                                    for name in ("carry", "drop")):
            continue
        worse_clearance = min(s["table_clearance_m"] for s in stages.values())
        if worse_clearance < -.001:
            continue
        score = sum(s["max_path_position_error_m"] + .06 * s["max_path_rotation_error_rad"]
                    + 2 * max(0., MIN_JAW_CLEARANCE_M - s["table_clearance_m"])
                    + .06 * max(0., .06 - s["min_joint_margin_rad"]) for s in stages.values())
        angle = np.arctan2(np.sin(yaw - preferred), np.cos(yaw - preferred))
        score += .005 * travel + .002 * abs(angle)
        metrics = dict(score=float(score), pad_tcp_floor_m=floor, yaw_candidates=len(yaws), stages=stages)
        plan = GraspPlan(rotation, yaw, offset, points["prepare"], points["hover"], points["seat"], points["lift"],
                         points.get("carry"), points.get("drop"), joints, metrics)
        candidates.append((score, plan))
    if not candidates:
        return None
    _, chosen = min(candidates, key=lambda item: item[0])
    chosen.metrics["feasible_yaws"] = len(candidates)
    return chosen


def guarded_joint_motion(env, data, joints, position, rotation, closed):
    """Apply an interpolated joint setpoint through the existing guard and gripper interfaces."""
    from eval_embodiment import MAX_JOINT_SPEED
    from replay_block import FPS

    arm = env.controller
    start = arm.commanded_joints[id(data)]
    target = np.clip(joints, *arm.limits.T)
    limit = MAX_JOINT_SPEED / FPS
    arm.ik_data.qpos[:] = data.qpos
    arm.rate_limited += int(np.any(np.abs(target - start) > limit))
    data.ctrl[arm.gripper] = arm.grip_command(data, closed)
    delta = arm.avoid_table(start, target, position, rotation, limit, data.qpos[arm.qpos], arm.jaw_presets[closed])
    arm.commanded_joints[id(data)] = start + delta
    return start, delta


class PinchMonitor:
    """Measure opposing cube contact loads using only jaw contact and TCP feedback."""

    def __init__(self, env, rotation, *, force_n=1., hold_s=.18, loss_s=.10):
        self.env = env
        self.rotation = np.asarray(rotation)
        self.force_n, self.hold_s, self.loss_s = force_n, hold_s, loss_s
        self.contact_force = np.zeros(6)
        self.jaws = {jaw: i for i, jaw in enumerate(dict.fromkeys(env.jaw_map.values()))}
        if len(self.jaws) != 2:
            raise ValueError("Pinch monitoring requires two separately identified jaws")
        self.side_load_n = (0., 0.)
        self.weaker_load_n = self.peak_weaker_load_n = 0.
        self.loaded_s = self.unloaded_s = self.longest_load_s = 0.
        self.start_s = self.first_ready_s = self.first_loss_s = None

    @property
    def loaded(self):
        return self.weaker_load_n >= self.force_n

    @property
    def ready(self):
        return self.loaded_s >= self.hold_s - 1e-8

    @property
    def lost(self):
        return self.first_ready_s is not None and self.unloaded_s >= self.loss_s - 1e-8

    def observe(self, data, contacts):
        env = self.env
        if self.start_s is None:
            self.start_s = float(data.time)
        forces = np.zeros((2, 2))
        if env.jaws <= contacts:
            hand = env.hand_pose(data)
            axis = self.rotation[:, 0]
            pinch = hand[:3, 3] + hand[:3, :3] @ env.offset
            for i, contact in enumerate(data.contact):
                if contact.efc_address < 0:
                    continue
                a, b = map(int, contact.geom)
                if b == env.fruit:
                    finger, inward = a, contact.frame[:3]
                elif a == env.fruit:
                    finger, inward = b, -contact.frame[:3]
                else:
                    continue
                jaw = self.jaws.get(env.jaw_map.get(finger))
                if jaw is None:
                    continue
                lateral = float((contact.pos - pinch) @ axis)
                projection = -np.sign(lateral) * float(inward @ axis)
                if abs(lateral) < .003 or projection < .65:
                    continue
                mujoco.mj_contactForce(env.model, data, i, self.contact_force)
                forces[jaw, int(lateral > 0.)] += max(0., float(self.contact_force[0])) * projection
        pairs = ((forces[0, 0], forces[1, 1]), (forces[1, 0], forces[0, 1]))
        self.side_load_n = tuple(map(float, max(pairs, key=min)))
        self.weaker_load_n = min(self.side_load_n)
        self.peak_weaker_load_n = max(self.peak_weaker_load_n, self.weaker_load_n)
        if self.loaded:
            self.loaded_s += env.dt
            self.longest_load_s = max(self.longest_load_s, self.loaded_s)
            self.unloaded_s = 0.
        else:
            self.loaded_s = 0.
            self.unloaded_s += env.dt
        if self.ready and self.first_ready_s is None:
            self.first_ready_s = float(data.time - self.start_s)
        if self.lost and self.first_loss_s is None:
            self.first_loss_s = float(data.time - self.start_s)

    def summary(self):
        return dict(side_load_n=list(self.side_load_n), current_weaker_load_n=self.weaker_load_n,
                    peak_weaker_load_n=self.peak_weaker_load_n, longest_load_s=self.longest_load_s,
                    first_ready_s=self.first_ready_s, first_loss_s=self.first_loss_s,
                    loaded=self.loaded, lost=self.lost)
