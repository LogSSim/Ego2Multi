"""Run paper-style HumanEgo in the shared native-arm lemon benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from camera_rig import SCREEN_PATCHES, moved_board, screen_patch
from eval_camera_mix import BOARD_SEED, LEMON_SEED, SOLVER_BATCH
from eval_embodiment import ROBOTS, WaypointProfile, make_env
from eval_rollout import Trial, XY_BOUNDS
from replay_dataset import SIZE, write_json
from rgb_masks import largest_component, semantic_masks

from humanego_sim.controller import SimController
from humanego_sim.driver import CartesianInterpolator, T_to_p, p_to_T
from humanego_sim.perception import CFG_BASE, _make_lifter, postprocess_kpts_3d
from inference.policy import ICTPolicy
from interfaces import ObjectState
from preprocess.KptsSelector import KeypointsSelectorEngine
from preprocess.VisualKpts import VisualKptsEngine
from utils.utils_math import rot6d_to_R_batch


CONTROL_HZ = 10
TIMEOUT_S = 14
N_INIT_DEPTH = 10
CONTROLLER = dict(control_freq=CONTROL_HZ, step_stride=2, look_ahead_offset=25, max_history_len=1,
                  alpha=0.5, alpha_rot=0.5, duration_smooth_param=12, grasp_threshold=0.6,
                  should_grasp_method="any", grasp_latch=True, max_pos_step=0.08, max_rot_step=0.02)


class NativeArm:
    """Map the released Cartesian controller onto the benchmark's native IK and jaws."""

    def __init__(self, env, trial, camera_from_world):
        self.env = env
        self.trial = trial
        self.camera = camera_from_world
        self.interpolator = CartesianInterpolator(self.camera @ env.hand_pose(trial.data))
        self.closed = False
        self.close_time = None
        self.previous_jaws = None

    def get_p_in_cam(self):
        return T_to_p(self.camera @ self.env.hand_pose(self.trial.data))

    def move_p_in_cam(self, command, duration, blocking, safe_z_min, v_ff_in_cam):
        # The native IK owns table clearance and joint limits for each arm.
        self.interpolator.set_goal(p_to_T(command), duration, self.trial.data.time, v_ff_in_cam)
        return True

    def close_gripper(self, goal_time):
        if not self.closed:
            self.close_time = self.trial.data.time + goal_time
        self.closed = True

    def open_gripper(self, goal_time):
        self.closed = False
        self.close_time = None

    def measured_grasp(self):
        controller = self.env.controller
        open_jaws, nominal = controller.jaw_presets
        direction = nominal - open_jaws
        position = self.trial.data.qpos[controller.jaw_qpos]
        travel = max(float(np.linalg.norm(direction)), 1e-6)
        fraction = (position - open_jaws) @ direction / travel**2
        settled = self.previous_jaws is not None and np.linalg.norm(position - self.previous_jaws) < 0.02 * travel
        self.previous_jaws = position.copy()
        stalled = self.close_time is not None and self.trial.data.time >= self.close_time and settled
        return float(self.closed and (fraction > 0.5 or stalled))

    def step(self):
        trial, env = self.trial, self.env
        steps = round((trial.frames + 1) / (CONTROL_HZ * env.dt)) - round(trial.frames / (CONTROL_HZ * env.dt))
        world = np.linalg.solve(self.camera, self.interpolator.update(trial.data.time + steps * env.dt))
        trial.advance(env, world[:3, 3], world[:3, :3], self.closed, limit_motion=False, steps=steps)


class FrontPerception:
    def __init__(self, env, condition):
        self.env = env
        self.camera = env.cameras[0]
        self.inv_camera = np.linalg.inv(self.camera)
        self.K = env.all_k[0]
        self.selector = KeypointsSelectorEngine(str(Path(CFG_BASE) / "KptsSelector.yaml"))
        self.visual = VisualKptsEngine(str(Path(CFG_BASE) / "VisualKpts.yaml"))
        self.lifter = _make_lifter()
        self.robot_ids = sorted(env.hand_geoms)
        self.robot_groups = env.model.geom_group[self.robot_ids].copy()
        self.clean_options = mujoco.MjvOption()
        self.clean_options.geomgroup[5] = 0
        self.screen = screen_patch(condition, self.camera, self.K, SIZE[::-1]) if condition in SCREEN_PATCHES else None

    def blank_screen(self, image, color):
        if self.screen is not None:
            (u0, v0, u1, v1), _ = self.screen
            image[v0:v1, u0:u1] = color

    def set_trial(self, trial):
        self.env.scene.data = trial.data
        self.env.table.display(trial.texture)

    def initial_state(self, trial):
        self.set_trial(trial)
        scene = self.env.scene
        rgb = scene.rgb("head")
        scene.renderer.enable_depth_rendering()
        try:
            depth = scene.renderer.render().copy()
        finally:
            scene.renderer.disable_depth_rendering()
        self.blank_screen(rgb, self.screen[1] if self.screen else 0)
        self.blank_screen(depth, 0)
        depth_samples = [np.where(depth > 0, depth + trial.rng.normal(0, 0.0015, depth.shape), 0)
                         for _ in range(N_INIT_DEPTH)]
        objects = {}
        for name, mask in zip(("obj1", "obj2"), semantic_masks(rgb)):
            mask = largest_component(mask)
            if np.count_nonzero(mask) < 20:
                continue
            enlarged = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            uv = (np.asarray(self.selector.select_points(enlarged)) + 0.5) / 3 - 0.5
            points = postprocess_kpts_3d([self.lifter.lift3d_for_multi_frames(pixel, depth_samples, mask, self.K)[0]
                                         for pixel in uv])
            if len(points) < 4:
                continue
            center = points.mean(axis=0)
            _, _, basis = np.linalg.svd(points - center, full_matrices=False)
            x, z = basis[0].copy(), basis[2].copy()
            if name == "obj1":
                if x[0] < 0:
                    x *= -1
                if z @ center > 0:
                    z *= -1
            else:
                up = self.inv_camera[:3, 2]
                if z @ up < 0:
                    z *= -1
                x = self.inv_camera[:3, 0] - z * (self.inv_camera[:3, 0] @ z)
                x /= np.linalg.norm(x)
                contour = cv2.findNonZero(mask)
                if contour is not None and len(contour) >= 5:
                    # The ring center uses the calibrated viewing ray and the observed rim plane.
                    pixel = cv2.fitEllipse(contour)[0]
                    ray = np.linalg.solve(self.K, np.r_[pixel, 1.0])
                    if abs(z @ ray) > 0.1:
                        center = ray * ((z @ center) / (z @ ray))
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            pose[:3, 3] = center
            objects[name] = ObjectState(pose, (points - center) @ pose[:3, :3])
        return objects

    def render(self, trial, hand, grasp, objects):
        self.set_trial(trial)
        model = self.env.model
        renderer = self.env.scene.renderer
        model.geom_group[self.robot_ids] = 5
        try:
            renderer.update_scene(trial.data, camera="head", scene_option=self.clean_options)
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        finally:
            model.geom_group[self.robot_ids] = self.robot_groups
        for rank, name in enumerate(("obj1", "obj2")):
            obj = objects.get(name)
            if obj is not None:
                pose = obj.T_in_cam
                points = obj.kpts_local @ pose[:3, :3].T + pose[:3, 3]
                pixels = points[points[:, 2] > 0.05] @ self.K.T
                image = self.visual.process_single_obj(image, pixels[:, :2] / pixels[:, 2:],
                                                       self.visual.cfg.obj_colors[rank])
        image = self.visual.process_single_gripper(image, hand, bool(grasp), self.K)
        self.blank_screen(image, self.screen[1][::-1] if self.screen else 0)
        return image


class Rollout:
    def __init__(self, trial, frontend):
        self.trial = trial
        self.frontend = frontend
        self.objects = frontend.initial_state(trial)
        self.init_objects = {k: value.T_in_cam.tolist() for k, value in self.objects.items()}
        self.arm = NativeArm(frontend.env, trial, frontend.inv_camera)
        self.controller = SimController({"left": self.arm}, CONTROLLER)
        self.relative_object = None
        self.was_grasping = False
        self.ever_grasped = False
        self.release_reason = None
        self.grasp_start_t = None
        self.max_grasp_prob = self.max_done_prob = 0.0

    def inputs(self, policy):
        hand = self.arm.camera @ self.arm.env.hand_pose(self.trial.data)
        grasp = self.arm.measured_grasp()
        if grasp and not self.was_grasping:
            self.ever_grasped = True
            self.grasp_start_t = self.trial.data.time
            lemon = self.objects.get("obj1")
            if lemon is not None and np.linalg.norm(hand[:3, 3] - lemon.T_in_cam[:3, 3]) < 0.20:
                self.relative_object = np.linalg.solve(hand, lemon.T_in_cam)
        if not grasp:
            self.relative_object = None
        if self.relative_object is not None:
            self.objects["obj1"].T_in_cam = hand @ self.relative_object
        self.was_grasping = bool(grasp)
        image = self.frontend.render(self.trial, hand, grasp, self.objects)
        anchor = self.objects.get("obj1")
        ict, mask = policy.build_ict({"left": hand}, {"left": grasp}, self.objects)
        uv = policy.compute_anchor_uv(anchor, self.frontend.K, *SIZE)
        self.trial.obs_log.append({"t": round(self.trial.data.time, 4), "lemon_valid": anchor is not None,
                                   "ring_valid": "obj2" in self.objects, "grasp": grasp})
        return policy.prepare_image(image), ict, mask, uv

    def execute(self, trajectory, grasp, done):
        self.max_grasp_prob = max(self.max_grasp_prob, float(grasp.max()))
        self.max_done_prob = max(self.max_done_prob, float(done))
        target = self.objects.get("obj2")
        near_ring = (target is not None
                     and np.linalg.norm(self.arm.get_p_in_cam()[:3] - target.T_in_cam[:3, 3]) < 0.13)
        if self.ever_grasped and done > 0.99:
            self.release_reason = "policy_done"
        elif self.was_grasping and near_ring and self.trial.data.time - self.grasp_start_t >= 1.5:
            self.release_reason = "idle_over_target"
        if self.release_reason:
            self.hold_open()
        else:
            self.controller.update_target({"left": trajectory}, {"left": grasp})
            self.controller.tick()
            self.arm.step()

    def hold_open(self):
        self.arm.open_gripper(goal_time=0.5)
        current = self.arm.get_p_in_cam()
        self.arm.move_p_in_cam(current, 0.5, False, -0.2, None)
        self.arm.step()


@torch.no_grad()
def batch_predict(policy, rollouts):
    batch = [item.inputs(policy) for item in rollouts]
    batch.extend([batch[-1]] * (SOLVER_BATCH - len(batch)))
    images, tokens, masks, anchors = zip(*batch)
    rgb, ict, mask = [torch.cat(values) for values in (images, tokens, masks)]
    uv = torch.cat(anchors) if anchors[0] is not None else None
    x = policy.noise.expand(SOLVER_BATCH, -1, -1).clone()
    dt = 1 / policy.num_inference_steps
    for step in range(policy.num_inference_steps):
        time = torch.full((SOLVER_BATCH, 1), step * dt, device=policy.device)
        output = policy.model(x_rgb=rgb, x_ict=ict, ict_mask=mask, anchor_uv=uv, x_t=x, t=time)
        x = x + dt * output["v_pred"]
    x = x[:len(rollouts)]
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite predicted action")
    positions = x[..., :3].cpu().numpy() * policy.pos_std + policy.pos_mean
    rotation = rot6d_to_R_batch(x[..., 3:9]).cpu().numpy()
    rotvec = Rotation.from_matrix(rotation).as_rotvec().reshape(*positions.shape)
    return (np.concatenate([positions, rotvec], axis=-1), x[..., 9].sigmoid().cpu().numpy(),
            output["done_logit"][:len(rollouts), 0].sigmoid().cpu().numpy())


def evaluate(args, policy, env, reference):
    frontend = FrontPerception(env, args.condition)
    trials = []
    fixed_texture = env.table.texture_for(np.eye(4))
    positions = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))
    for index in range(args.first_trial, args.trials):
        trial = Trial(env, index, positions[index], reference[0], LEMON_SEED)
        trial.texture = (env.table.texture_for(moved_board(BOARD_SEED, index))
                         if args.condition == "moved" else fixed_texture)
        trials.append(Rollout(trial, frontend))
    print(f"Initialized {len(trials)} trials with visible front-depth lemon poses in "
          f"{sum('obj1' in item.objects for item in trials)}", flush=True)
    for tick in range(TIMEOUT_S * CONTROL_HZ):
        active = [item for item in trials if not (item.trial.success or item.trial.dropped_off_table)]
        if not active:
            break
        for item in active:
            if item.release_reason:
                item.hold_open()
        for has_anchor in (True, False):
            # The authored model disables region attention with anchor_uv=None.
            # Homogeneous batches preserve this behavior when the fruit is occluded.
            matching = [item for item in active if not item.release_reason and ("obj1" in item.objects) == has_anchor]
            for offset in range(0, len(matching), SOLVER_BATCH):
                group = matching[offset:offset + SOLVER_BATCH]
                for item, trajectory, grasp, done in zip(group, *batch_predict(policy, group)):
                    item.execute(trajectory, grasp, done)
        if (tick + 1) % 20 == 0:
            print({"tick": tick + 1, "active": len(active),
                   "successes": sum(item.trial.success for item in trials)}, flush=True)
    rows = []
    for item in trials:
        trial = item.trial
        row = trial.report(env)
        row.update(initial_camera_objects=item.init_objects, release_reason=item.release_reason,
                   max_grasp_probability=item.max_grasp_prob, max_done_probability=item.max_done_prob,
                   observations=trial.obs_log)
        rows.append(row)
        np.savez_compressed(args.out / f"trace_{trial.id:02}.npz", qpos=trial.pose_trace,
                            commands=trial.actions, fps=CONTROL_HZ)
    write_json(args.out / "trials.json", rows)
    result = {key: sum(bool(row[key]) for row in rows) for key in
              ("success", "lifted", "two_finger_contact", "placed_stable", "gripper_table_contact",
               "closed_at_least_once")}
    result.update(trials=len(rows), condition=args.condition, robot=args.robot, young_pa=args.young_pa,
                  first_trial=args.first_trial, stop_trial=args.trials,
                  checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                  initial_lemon_observed=sum("obj1" in row["initial_camera_objects"] for row in rows),
                  initial_ring_observed=sum("obj2" in row["initial_camera_objects"] for row in rows),
                  policy_camera="fixed front optical frame", policy_image="single clean RGB",
                  perception_depth_frames=N_INIT_DEPTH, marker_input=False, long_axis_correction=False,
                  xy_correction=False, controller=CONTROLLER, timeout_s=TIMEOUT_S, mujoco=mujoco.__version__,
                  matmul_precision=torch.get_float32_matmul_precision())
    write_json(args.out / "summary.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "menagerie", "checkpoint", "native-grip-profiles", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--robot", choices=ROBOTS, required=True)
    parser.add_argument("--condition", choices=("fixed", "moved", "fixed_screen", "fixed_black"), required=True)
    parser.add_argument("--young-pa", type=float)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=100, help="Exclusive final trial ID")
    args = parser.parse_args()
    if not 0 <= args.first_trial < args.trials:
        parser.error("Invalid trial IDs")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=False)
    policy = ICTPolicy({"ckpt": str(args.checkpoint), "num_inference_steps": 20}, device="cuda")
    if policy.sides != ["left"] or policy.frame_mode != "camera_frame" or policy.use_done_in_flow:
        raise ValueError("Expected the left-handed, absolute camera-frame HumanEgo checkpoint")
    env = make_env(args.scene, args.calibration, args.menagerie, args.robot, args.young_pa, "humanego")
    try:
        profiles = json.loads(args.native_grip_profiles.read_text())
        profile = WaypointProfile(**profiles[args.robot])
        if profile.jaw_target is not None:
            env.controller.grip_profile = profile
        with h5py.File(args.reset_episode) as source:
            reference = source["T_marker_grasp"][:]
        env.controller.reference = reference[8::8]
        evaluate(args, policy, env, reference)
    finally:
        env.close()


if __name__ == "__main__":
    main()
