"""Run the lemon policies with a physical arm, native gripper, and optional soft fruit."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from eval_camera_mix import BOARD_SEED, LEMON_SEED, SOLVER_BATCH, FixedBatchVelocity, evaluate_cell
from eval_fixed_dual import ExperimentalRig
from eval_humanego_fix import CameraFrameRig
from eval_rollout import FPS, XY_BOUNDS, Trial, predict
from ict_6d_policy import make_policy
from replay_dataset import SIZE, Scene, write_json
from two_view_policy import TwoHeadMarkerICT
from embodiment_scene import (CONTACT_SOLIMP, CONTACT_SOLREF, GRASP_JAW_KEY, LEMON_FLEX,
                              LEMON_OFFSET_TCP_M, OPEN_JAW_KEY,
                              PREFIX, ROBOTS, SOFT_CELLS, SOFT_DAMPING_S,
                              SOFT_MASS_KG, SOFT_POISSON, SOFT_RADIUS, TABLE_CLEARANCE_M, TCP_SITE,
                              build_model, descendants, jaw_geoms, mount_pose, robot_geoms)
from embodiment_policy_controls import (ALIGN_ANGLE_TOL_RAD, ALIGN_POS_TOL_M, ALIGN_TIMEOUT_S, MAX_ESTIMATE_AGE_FRAMES,
                                        STABLE_PINCH_TIMEOUT_S, XY_LIMIT_M, GuidedGraspTrial)
from embodiment_waypoints import FORCE_HOLD_S, NORMAL_FORCE_N, WaypointProfile
from embodiment_tokens import ARM_NAMES, EMBODIMENT_CONDITIONING, RIGHT_RGBD_POSE, add_arm_token
from model import quat


MAX_JOINT_SPEED = 3.0
IK_TOLERANCE_M = .001
IK_TOLERANCE_RAD = np.deg2rad(1)


class TableClearance:
    def __init__(self, model, data, robot):
        self.model = model
        self.data = data
        self.support = model.geom("support").id
        geoms = robot_geoms(model, model.body(PREFIX + robot.base).id)
        table_type = model.geom_contype[self.support]
        table_affinity = model.geom_conaffinity[self.support]
        collidable = (model.geom_contype[geoms] & table_affinity) | (model.geom_conaffinity[geoms] & table_type)
        movable = model.body_weldid[model.geom_bodyid[geoms]] != 0
        self.geoms = geoms[(collidable != 0) & movable]
        self.radii = model.geom_rbound[self.geoms]
        self.table_center = model.geom_pos[self.support].copy()
        self.table_size = model.geom_size[self.support].copy()

    def signed_distance(self):
        mujoco.mj_kinematics(self.model, self.data)
        centers = self.data.geom_xpos[self.geoms] - self.table_center
        within = np.abs(centers) - self.table_size <= (self.radii + TABLE_CLEARANCE_M)[:, None]
        candidates = self.geoms[np.all(within, axis=1)]
        return min((mujoco.mj_geomDistance(self.model, self.data, self.support, int(geom),
                                          TABLE_CLEARANCE_M, None) for geom in candidates),
                   default=TABLE_CLEARANCE_M)


class ArmController:
    def __init__(self, model, robot):
        self.model = model
        self.robot = robot
        self.actuators = np.array([model.actuator(PREFIX + actuator).id for actuator in robot.arm])
        self.gripper = model.actuator(PREFIX + robot.grip).id
        joints = model.actuator_trnid[self.actuators, 0]
        self.dofs = model.jnt_dofadr[joints]
        self.qpos = model.jnt_qposadr[joints]
        wrist_bodies = descendants(model, model.body(PREFIX + robot.wrist).id)
        self.jaw_qpos = np.array([
            model.jnt_qposadr[i] for i in range(model.njnt)
            if model.jnt_bodyid[i] in wrist_bodies and i not in joints
        ])
        self.jaw_presets = [model.key(PREFIX + key).qpos[self.jaw_qpos]
                            for key in (OPEN_JAW_KEY, GRASP_JAW_KEY)]
        self.limits = model.jnt_range[joints]
        self.arm_ranges = model.actuator_ctrlrange[self.actuators]
        self.position_gains = model.actuator_gainprm[self.actuators, 0]
        self.robot_qpos_start = min(model.jnt_qposadr[i] for i in range(model.njnt)
                                    if model.joint(i).name.startswith(PREFIX))
        self.tcp = model.site(TCP_SITE).id
        self.home = model.key(PREFIX + robot.home)
        self.ik_data = mujoco.MjData(model)
        self.table_clearance = TableClearance(model, self.ik_data, robot)
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)
        self.reset_q = None
        self.reference = ()
        self.commanded_joints = {}
        self.ik_calls = 0
        self.ik_misses = 0
        self.rate_limited = 0
        self.table_lifts = 0
        self.table_shortened = 0
        self.closed_grip_target = None
        self.grip_profile = None
        self.close_started = {}

    def solve(self, seed, position, rotation, iterations=24):
        q = np.clip(seed, *self.limits.T)
        best = (np.inf, q, np.inf, np.inf)
        d = self.ik_data
        for _ in range(iterations):
            d.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, d)
            pos_error = position - d.site_xpos[self.tcp]
            rot_error = Rotation.from_matrix(rotation @ d.site_xmat[self.tcp].reshape(3, 3).T).as_rotvec()
            distance, angle = np.linalg.norm(pos_error), np.linalg.norm(rot_error)
            score = distance + .16 * angle
            if score < best[0]:
                best = (score, q, distance, angle)
            if distance <= IK_TOLERANCE_M and angle <= IK_TOLERANCE_RAD:
                break
            mujoco.mj_comPos(self.model, d)
            mujoco.mj_jacSite(self.model, d, self.jac_pos, self.jac_rot, self.tcp)
            jac = np.vstack((self.jac_pos[:, self.dofs], .16 * self.jac_rot[:, self.dofs]))
            correction = jac.T @ np.linalg.solve(jac @ jac.T + .008**2 * np.eye(6),
                                               np.r_[pos_error, .16 * rot_error])
            blocked = ((q <= self.limits[:, 0] + 1e-8) & (correction < 0) |
                       (q >= self.limits[:, 1] - 1e-8) & (correction > 0))
            if blocked.any():
                jac[:, blocked] = 0
                correction = jac.T @ np.linalg.solve(jac @ jac.T + .008**2 * np.eye(6),
                                                   np.r_[pos_error, .16 * rot_error])
            correction *= min(1., .30 / max(np.max(np.abs(correction)), 1e-12))
            next_q = np.clip(q + correction, *self.limits.T)
            if np.linalg.norm(next_q - q) < 1e-8:
                break
            q = next_q
        return best

    def prepare_reset(self, initial):
        seeds = [self.home.qpos[self.qpos]]
        rng = np.random.default_rng(9152)
        seeds.extend(rng.uniform(*self.limits.T) for _ in range(40))
        candidates = []
        for seed in seeds:
            _, q, distance, angle = self.solve(seed, initial[:3, 3], initial[:3, :3], iterations=80)
            if distance > IK_TOLERANCE_M or angle > IK_TOLERANCE_RAD:
                continue
            scratch = self.ik_data
            scratch.qpos[self.qpos] = q
            mujoco.mj_forward(self.model, scratch)
            if any(item.dist < -.003 for item in scratch.contact):
                continue
            if any(np.linalg.norm(q - candidate) < .05 for _, candidate in candidates):
                continue
            current = q
            misses = 0
            tracking = 0.
            for pose in self.reference:
                _, current, distance, angle = self.solve(current, pose[:3, 3], pose[:3, :3], iterations=40)
                tracking += distance + .16 * angle
                misses += int(distance > .005 or angle > np.deg2rad(5))
            mid = self.limits.mean(axis=1)
            posture_cost = np.linalg.norm((q - mid) / np.ptp(self.limits, axis=1))
            candidates.append(((misses, tracking + .002 * posture_cost), q))
            if len(candidates) >= 12:
                break
        if not candidates:
            raise ValueError(f"Could not reach a collision-free initial pose with {self.robot.xml}")
        self.reference_ik_score, self.reset_q = min(candidates, key=lambda candidate: candidate[0])

    def reset(self, d, initial):
        if self.reset_q is None:
            self.ik_data.qpos[self.robot_qpos_start:] = self.home.qpos[self.robot_qpos_start:]
            self.prepare_reset(initial)
        d.qpos[self.robot_qpos_start:] = self.home.qpos[self.robot_qpos_start:]
        d.qpos[self.qpos] = self.reset_q
        d.ctrl[:] = self.home.ctrl
        d.ctrl[self.actuators] = self.reset_q
        d.ctrl[self.gripper] = self.robot.opening[0]
        self.close_started.pop(id(d), None)
        d.mocap_pos[0] = initial[:3, 3]
        d.mocap_quat[0] = quat(initial[:3, :3])
        self.commanded_joints[id(d)] = self.reset_q
        mujoco.mj_forward(self.model, d)
        self.apply(d, 0., (self.reset_q, np.zeros_like(self.reset_q)))

    def command(self, d, goal, quaternion, closed):
        rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        start = self.commanded_joints[id(d)]
        self.ik_data.qpos[:] = d.qpos
        _, target, distance, angle = self.solve(start, goal, rotation)
        self.ik_calls += 1
        self.ik_misses += int(distance > .005 or angle > np.deg2rad(5))
        limit = MAX_JOINT_SPEED / FPS
        self.rate_limited += int(np.any(np.abs(target - start) > limit))
        d.ctrl[self.gripper] = self.grip_command(d, closed)
        delta = self.avoid_table(start, target, goal, rotation, limit, d.qpos[self.qpos],
                                 self.jaw_presets[closed])
        self.commanded_joints[id(d)] = start + delta
        return start, delta

    def grip_command(self, data, closed):
        if self.grip_profile is None:
            return (self.closed_grip_target if closed and self.closed_grip_target is not None
                    else self.robot.opening[closed])
        if not closed:
            self.close_started.pop(id(data), None)
            return self.robot.opening[0]
        began = self.close_started.setdefault(id(data), data.time)
        elapsed = data.time - began + 1/FPS
        delta = self.grip_profile.jaw_target - self.robot.opening[0]
        ramped = min(1., elapsed*self.grip_profile.jaw_ramp_per_s/abs(delta))
        return self.robot.opening[0] + delta*ramped

    def path_clearance(self, start, delta, actual, jaw_preset):
        # Include the geometry the pads can move into while the arm is tracking.
        end = start + delta
        distances = []
        for q in (end, (start + end) / 2, (actual + end) / 2):
            self.ik_data.qpos[self.qpos] = q
            distances.append(self.table_clearance.signed_distance())
        current_jaws = self.ik_data.qpos[self.jaw_qpos].copy()
        self.ik_data.qpos[self.jaw_qpos] = jaw_preset
        for q in (end, (start + end) / 2):
            self.ik_data.qpos[self.qpos] = q
            distances.append(self.table_clearance.signed_distance())
        self.ik_data.qpos[self.jaw_qpos] = current_jaws
        return min(distances)

    def avoid_table(self, start, target, goal, rotation, limit, actual, jaw_preset):
        delta = np.clip(target - start, -limit, limit)
        clearance = self.path_clearance(start, delta, actual, jaw_preset)
        if clearance >= TABLE_CLEARANCE_M:
            return delta
        self.table_lifts += 1
        raised = goal.copy()
        best, best_clearance = delta, clearance
        for _ in range(2):
            raised[2] += TABLE_CLEARANCE_M - clearance + .001
            _, target, _, _ = self.solve(start, raised, rotation)
            attempt = np.clip(target - start, -limit, limit)
            clearance = self.path_clearance(start, attempt, actual, jaw_preset)
            if clearance >= TABLE_CLEARANCE_M:
                return attempt
            if clearance > best_clearance:
                best, best_clearance = attempt, clearance
        self.table_shortened += 1
        for fraction in (.5, .25, .125):
            attempt = best * fraction
            if self.path_clearance(start, attempt, actual, jaw_preset) >= TABLE_CLEARANCE_M:
                return attempt
        self.ik_data.qpos[self.qpos] = start
        existing = self.table_clearance.signed_distance()
        return best if best_clearance > existing else np.zeros_like(best)

    def apply(self, data, fraction, motion):
        start, delta = motion
        feedforward = data.qfrc_bias[self.dofs] / self.position_gains
        data.ctrl[self.actuators] = np.clip(start + fraction * delta + feedforward, *self.arm_ranges.T)


class SoftLemon:
    def __init__(self, model):
        self.id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, LEMON_FLEX)
        if self.id < 0:
            raise ValueError(f"Missing soft body {LEMON_FLEX}")
        start, count = model.flex_vertadr[self.id], model.flex_vertnum[self.id]
        self.vertices = slice(start, start + count)
        start, count = model.flex_nodeadr[self.id], model.flex_nodenum[self.id]
        self.bodies = model.flex_nodebodyid[start:start + count]
        assert (model.body_jntnum[self.bodies] == 3).all()
        joints = model.body_jntadr[self.bodies, None] + np.arange(3)
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.axes = model.jnt_axis[joints]
        self.spawn_xy = model.body_pos[self.bodies].mean(axis=0)[:2]

    def start(self, data, xy):
        offset = np.r_[np.asarray(xy) - self.spawn_xy, 0.]
        data.qpos[self.qpos] += self.axes @ offset
        return SoftLemonState(self, data)


class SoftLemonState:
    def __init__(self, lemon, data):
        self.lemon = lemon
        self.data = data

    @property
    def points(self):
        return self.data.flexvert_xpos[self.lemon.vertices]

    @property
    def qpos(self):
        return self.points.mean(axis=0)

    @property
    def qvel(self):
        velocity = np.einsum("nki,nk->ni", self.lemon.axes, self.data.qvel[self.lemon.dofs])
        center = velocity.mean(axis=0)
        nodes = self.data.xpos[self.lemon.bodies]
        point = nodes - nodes.mean(axis=0)
        inertia = np.sum(point**2) * np.eye(3) - point.T @ point
        angular = np.linalg.solve(inertia, np.cross(point, velocity - center).sum(axis=0))
        return np.r_[center, angular]


class EmbodiedRig(ExperimentalRig):
    def __init__(self, scene, folder, calibration, robot, method):
        self.robot = robot
        self.humanego = method == "humanego"
        self.grasp_intervention = None
        self.grasp_profile = None
        self.arm_conditioning = False
        super().__init__(scene, folder, calibration)
        views = "fix_right" if method == "dual_axis" else "fix"
        self.options = SimpleNamespace(rgb_views=views, pose_views=views, pose_screen="match", align_axis=True)
        self.ring_consensus = views == "fix_right"

    def configure_hand(self):
        self.controller = ArmController(self.model, self.robot)
        robot_bodies = [i for i in range(self.model.nbody) if self.model.body(i).name.startswith(PREFIX)]
        self.hand_geoms = set(np.flatnonzero(np.isin(self.model.geom_bodyid, robot_bodies)))
        left, right = [jaw_geoms(self.model, self.model.body(PREFIX + name).id) for name in self.robot.jaws]
        self.jaws = {left[0], right[0]}
        self.jaw_map = {geom: side[0] for side in (left, right) for geom in side}

    def configure_fruit(self):
        self.soft = SoftLemon(self.model) if self.model.nflex else None
        if self.soft is None:
            super().configure_fruit()

    def hand_pose(self, data):
        pose = np.eye(4)
        site = data.site(TCP_SITE)
        pose[:3, :3], pose[:3, 3] = site.xmat.reshape(3, 3), site.xpos
        return pose

    def reset_hand(self, data, initial):
        self.controller.reset(data, initial)

    def begin_hand_motion(self, data, goal, quaternion, closed):
        return self.controller.command(data, goal, quaternion, closed)

    def set_hand_target(self, data, position, quaternion, fraction, motion):
        super().set_hand_target(data, position, quaternion, fraction, motion)
        self.controller.apply(data, fraction, motion)

    def reset_fruit(self, data, xy, initial_pose):
        if self.soft is None:
            return super().reset_fruit(data, xy, initial_pose)
        if initial_pose is not None:
            raise ValueError("The soft model uses the scene's common initial lemon orientation")
        return self.soft.start(data, xy)

    def contact(self, data):
        contacts, table_hit = set(), False
        for con in data.contact:
            a, b = int(con.geom[0]), int(con.geom[1])
            table_hit |= (a == self.support and b in self.hand_geoms) or (b == self.support and a in self.hand_geoms)
            if self.soft is None:
                if a == self.fruit:
                    contacts.add(self.jaw_map.get(b, b))
                elif b == self.fruit:
                    contacts.add(self.jaw_map.get(a, a))
            elif con.flex[0] == self.soft.id and b >= 0:
                contacts.add(self.jaw_map.get(b, b))
            elif con.flex[1] == self.soft.id and a >= 0:
                contacts.add(self.jaw_map.get(a, a))
        return contacts, table_hit

    def clearance(self, data):
        if self.soft is None:
            return super().clearance(data)
        xyz = data.flexvert_xpos[self.soft.vertices]
        return float(self.inner - SOFT_RADIUS - np.linalg.norm(xyz[:, :2] - self.ring, axis=1).max())

    def action_to_world(self, trial):
        return self.cameras[0] if self.humanego else super().action_to_world(trial)

    def observe(self, trial, mean, std):
        if self.humanego:
            return CameraFrameRig.observe(self, trial, mean, std)
        observation = super().observe(trial, mean, std)
        if self.grasp_intervention == "xarm_xy" and trial.pick_center is not None:
            axis = trial.lemon_axis
            if np.linalg.norm(axis[:2]) > .25:
                world_center = trial.world_from_board[:3, :3] @ trial.pick_center + trial.world_from_board[:3, 3]
                trial.observe_lemon(world_center, axis)
        return observation

    def tokens(self, board_from_world, hand, grasp, objects, valid, cameras, layout, mean, std):
        state, mask, uv = super().tokens(board_from_world, hand, grasp, objects, valid, cameras, layout, mean, std)
        if self.arm_conditioning:
            state, mask = add_arm_token(state, mask, self.robot_name)
        return state, mask, uv

    @staticmethod
    def predict_group(model, trials, env, cfg, mean, std, device):
        return predict(model, trials, env, cfg, mean, std, device, single_model=env.humanego)


def make_env(scene_folder, calibration, menagerie, robot_name, young, method):
    meta = json.loads((scene_folder / "reconstruction.json").read_text())
    model = build_model(scene_folder, meta, menagerie, robot_name, young)
    scene = Scene(scene_folder, SIZE[0], model=model)
    env = EmbodiedRig(scene, scene_folder, calibration, ROBOTS[robot_name], method)
    env.robot_name = robot_name
    scene.class_by_geom[list(env.hand_geoms)] = 4
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "menagerie", "checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--robot", choices=ROBOTS, required=True)
    parser.add_argument("--method", choices=("humanego", "single_axis", "dual_axis"), required=True)
    parser.add_argument("--young-pa", type=float, help="Enable FEM with this Young's modulus")
    parser.add_argument("--grasp-intervention", choices=("xarm_xy", "aloha_stable"))
    parser.add_argument("--waypoint-profiles", type=Path, help="Use the calibrated xArm approach and jaw profile")
    parser.add_argument("--native-grip-profiles", type=Path,
                        help="Apply the same replay-calibrated actuator slew to each strategy")
    parser.add_argument("--condition", choices=("fixed", "moved", "fixed_screen", "fixed_black"), default="fixed")
    parser.add_argument("--disable-right-depth", action="store_true", help="Ablate depth for an RGB-D checkpoint")
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100, help="Exclusive final trial ID")
    args = parser.parse_args()
    if not 0 <= args.first_trial < args.trials or args.young_pa is not None and args.young_pa <= 0:
        parser.error("Invalid trial IDs or material stiffness")
    allowed_robots = {"xarm_xy": "xarm7", "aloha_stable": "aloha2"}
    if args.grasp_intervention and (args.robot != allowed_robots[args.grasp_intervention]
                                    or args.method == "humanego"):
        parser.error("The intervention needs its native arm and a marker policy")
    if (args.grasp_intervention == "xarm_xy") != (args.waypoint_profiles is not None):
        parser.error("Provide --waypoint-profiles for the xArm XY intervention")
    profile = None
    if args.waypoint_profiles is not None:
        profiles = json.loads(args.waypoint_profiles.read_text(encoding="utf-8"))
        profile = WaypointProfile(**profiles[args.robot])
        open_ctrl, closed_ctrl = sorted(ROBOTS[args.robot].opening)
        if profile.jaw_target is None or not open_ctrl < profile.jaw_target <= closed_ctrl:
            parser.error("The xArm profile needs a native closed-jaw aperture target")
    native_grip_profile = None
    if args.native_grip_profiles is not None:
        if args.grasp_intervention:
            parser.error("Choose one native grip controller")
        native_profiles = json.loads(args.native_grip_profiles.read_text(encoding="utf-8"))
        candidate = WaypointProfile(**native_profiles[args.robot])
        if candidate.jaw_target is not None:
            low, high = sorted(ROBOTS[args.robot].opening)
            if not low < candidate.jaw_target < high:
                parser.error("Native grip target must lie strictly between open and closed")
            native_grip_profile = candidate
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = SimpleNamespace(**saved["cfg"])
    experiment = saved.get("experiment") or {}
    arm_conditioning = experiment.get("embodiment_conditioning")
    if arm_conditioning not in (None, EMBODIMENT_CONDITIONING):
        raise ValueError(f"Unknown embodiment conditioning {arm_conditioning}")
    training_robots = tuple(experiment.get("training_robots", ARM_NAMES))
    held_out_robots = tuple(experiment.get("held_out_robots", ()))
    if held_out_robots:
        expected = tuple(robot for robot in ARM_NAMES if robot not in training_robots)
        if not training_robots or not set(training_robots) <= set(ARM_NAMES) or held_out_robots != expected:
            raise ValueError("Held-out embodiment metadata disagrees with training coverage")
    depth_policy = experiment.get("right_rgbd_pose")
    if depth_policy not in (None, RIGHT_RGBD_POSE):
        raise ValueError(f"Unknown right RGB-D geometry {depth_policy}")
    if args.disable_right_depth and (depth_policy is None or args.method != "dual_axis"):
        parser.error("The depth ablation needs a dual-view RGB-D checkpoint")
    use_right_depth = args.method == "dual_axis" and depth_policy is not None and not args.disable_right_depth
    if args.method == "humanego":
        assert saved["variant"] == "head_obj_ICT" and cfg.frame_mode == "camera_frame"
        model = make_policy(dict(horizon=cfg.pred_horizon, max_ict=cfg.max_ict, image_size=cfg.image_size))
    else:
        model = TwoHeadMarkerICT(cfg)
    model.load_state_dict(saved["model"], strict=True)
    model = FixedBatchVelocity(model.cuda().eval()).eval()
    with h5py.File(args.reset_episode) as source:
        reference = source["T_marker_grasp"][:]
        initial = reference[0]
    xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))[args.first_trial:]
    env = make_env(args.scene, args.calibration, args.menagerie, args.robot, args.young_pa, args.method)
    try:
        if use_right_depth:
            env.enable_right_rgbd()
        env.arm_conditioning = arm_conditioning is not None and args.robot in training_robots
        env.grasp_intervention, env.grasp_profile = args.grasp_intervention, profile
        env.controller.grip_profile = native_grip_profile
        trial_type = GuidedGraspTrial if args.grasp_intervention else Trial
        env.controller.reference = reference[np.arange(8, len(reference), 8)]
        material = None if args.young_pa is None else dict(
            young_pa=args.young_pa, poisson=SOFT_POISSON, damping_s=SOFT_DAMPING_S,
            contact_radius_m=SOFT_RADIUS, mass_kg=SOFT_MASS_KG,
            vertices=int(env.model.nflexvert), tetrahedra=int(env.model.nflexelem),
            interpolation_cells=SOFT_CELLS, nodes=int(env.model.nflexnode),
        )
        mount, yaw = mount_pose(ROBOTS[args.robot])
        protocol = dict(robot=args.robot, method=args.method, condition=args.condition,
                        robot_file=ROBOTS[args.robot].xml, mount_xyz_m=mount.tolist(),
                        mount_yaw_deg=yaw, native_gripper=True,
                        long_axis=args.method != "humanego", xy_correction=args.grasp_intervention == "xarm_xy",
                        material=material, timestep_s=env.dt, mujoco=mujoco.__version__,
                        checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                        inputs={k: sha256(p.read_bytes()).hexdigest() for k, p in
                                (("reset", args.reset_episode), ("calibration", args.calibration),
                                 ("scene", args.scene / "scene.xml"))},
                        first_trial=args.first_trial, stop_trial=args.trials, lemon_seed=LEMON_SEED,
                        board_seed=BOARD_SEED, ik_tol_m=IK_TOLERANCE_M, ik_tol_rad=IK_TOLERANCE_RAD,
                        max_joint_speed_rad_s=MAX_JOINT_SPEED, camera_views=env.options.rgb_views,
                        table_clearance_m=TABLE_CLEARANCE_M, contact_solref=CONTACT_SOLREF,
                        contact_solimp=CONTACT_SOLIMP, impratio=env.model.opt.impratio,
                        grip_actuator_force_range=env.model.actuator_forcerange[env.controller.gripper].tolist(),
                        native_grip_profile=None if native_grip_profile is None else asdict(native_grip_profile),
                        embodiment_conditioning=arm_conditioning,
                        lemon_offset_tcp_m=LEMON_OFFSET_TCP_M,
                        wrist_tcp_pose=dict(pos=env.model.site(TCP_SITE).pos.tolist(),
                                            quat=env.model.site(TCP_SITE).quat.tolist()))
        if arm_conditioning is not None and not env.arm_conditioning:
            protocol["embodiment_conditioning"] = "masked_unseen_robot"
        if held_out_robots:
            protocol.update(held_out_robots=held_out_robots, training_robots=training_robots,
                            holdout_manifest_sha256=experiment["holdout_manifest_sha256"])
        if depth_policy is not None:
            protocol.update(right_rgbd_pose=depth_policy, right_depth_enabled=use_right_depth)
        if args.grasp_intervention:
            protocol.update(grasp_intervention=args.grasp_intervention, stable_force_n=NORMAL_FORCE_N,
                            stable_force_duration_s=FORCE_HOLD_S, pinch_timeout_after_ramp_s=STABLE_PINCH_TIMEOUT_S)
        if profile is not None:
            protocol.update(waypoint_profile=asdict(profile), xy_limit_m=XY_LIMIT_M,
                            alignment_position_tolerance_m=ALIGN_POS_TOL_M,
                            alignment_angle_tolerance_rad=ALIGN_ANGLE_TOL_RAD,
                            max_estimate_age_frames=MAX_ESTIMATE_AGE_FRAMES, alignment_timeout_s=ALIGN_TIMEOUT_S)
        write_json(args.out / "protocol.json", protocol)
        result = evaluate_cell(env, model, cfg, saved["stats"], initial, xy, env.options.rgb_views,
                               args.condition, args.out, SOLVER_BATCH, first_trial=args.first_trial,
                               trial_type=trial_type)
        result.update(protocol, ik_calls=env.controller.ik_calls, ik_misses=env.controller.ik_misses,
                      joint_rate_limits=env.controller.rate_limited,
                      table_target_lifts=env.controller.table_lifts,
                      table_target_shortened=env.controller.table_shortened,
                      reference_ik_misses=env.controller.reference_ik_score[0],
                      initial_arm_joints=env.controller.reset_q.tolist())
        write_json(args.out / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
