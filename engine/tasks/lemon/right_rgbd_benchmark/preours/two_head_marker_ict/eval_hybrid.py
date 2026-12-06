"""Run released ours_rgb/ours_rgbd on paired MuJoCo marker and occlusion conditions."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch

if os.environ.get("HUMANEGO_MUJOCO_SITE"):
    sys.path.append(os.environ["HUMANEGO_MUJOCO_SITE"])
import mujoco

from camera_rig import MARKER_XY_M, MARKER_YAW_DEG, SCREEN_PATCHES, screen_patch
from eval_camera_mix import BOARD_SEED, ClosedLoopRig, LEMON_SEED, REPLAN, evaluate_cell
from eval_rollout import FPS, XY_BOUNDS, rot6d_to_R_batch
from finish_hybrid_views import load_lama, sha
from hybrid_views import compact, image_geometry
from replay_dataset import SIZE, Scene, write_json


def load_policy(release, profile, checkpoint, lama, env):
    # Only the release's array-to-array methods are needed. The live constructor
    # also configures robot base/flange conventions and the observation source.
    sys.path.insert(0, str(release.resolve()))
    from policy import CAMERA_CONDITIONING, RECIPE, HybridMarkerICT, HybridPolicy

    policy = HybridPolicy.__new__(HybridPolicy)
    policy.scene = json.loads((release / "scene_geometry.json").read_text())
    right = policy.scene["right_realsense"]
    calibration = json.loads((release / "calibration.json").read_text())
    if str(calibration["zed_serial"]) != env.serial or env.serial != "19518649":
        raise ValueError("FIX serial differs from the deployed ZED")
    np.testing.assert_allclose(env.reset_native_k, calibration["camera_matrix_original"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(env.cameras[0], np.array(calibration["T_marker_base"]) @ calibration["T_base_zed_left"],
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(env.cameras[1], right["T_marker_camera"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(env.measured_right["native_K"], right["native_K"], atol=1e-6, rtol=0)
    for key in ("ring", "lemon", "tags"):
        if policy.scene[key] != env.scene.meta[key]:
            raise ValueError(f"Release and simulation differ on {key} geometry")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    exp = saved["experiment"]
    policy.cfg = SimpleNamespace(**saved["cfg"])
    policy.use_depth = profile == "ours_rgbd"
    if (exp["profile"] != profile or exp["recipe"] != RECIPE or exp["camera_conditioning"] != CAMERA_CONDITIONING
            or policy.cfg.view_channels != 3 + int(policy.use_depth)
            or exp["right_camera_serial"] != right["serial"]
            or exp["right_camera_sha256"] != env.measured_right["sha256"]["extrinsics_realsense.yaml"]):
        raise ValueError("Checkpoint incompatible with profile, recipe or calibrated cameras")
    policy.mean, policy.std = (np.array(saved["stats"]["pos"][k], "f4") for k in ("mean", "std"))
    policy.device = torch.device("cuda")
    policy.cfg.device = str(policy.device)
    policy.model = HybridMarkerICT(policy.cfg)
    policy.model.load_state_dict(saved["model"], strict=True)
    policy.model.to(policy.device).eval()
    policy.cleaner = load_lama(lama)
    return policy, saved["stats"], exp, saved["epoch"]


class HybridRig(ClosedLoopRig):
    def configure_condition(self, condition):
        self.condition = condition
        self.native_texture = None
        self.patch = (screen_patch(condition, self.cameras[0], self.all_k[0], SIZE[::-1])
                      if condition in SCREEN_PATCHES else None)

    def observe_policy(self, trial, policy):
        self.scene.data = trial.data
        self.table.display(trial.texture)
        if self.right_renderer is None:
            self.right_renderer = mujoco.Renderer(self.model, height=480, width=640)
        if self.native_texture is not trial.texture:
            # Calibration and each native renderer own separate OpenGL textures.
            # A moved-marker sweep switches the atlas when the active trial changes.
            for renderer in (self.reset_renderer, self.right_renderer):
                renderer._gl_context.make_current()
                mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.table.texture)
            self.native_texture = trial.texture
        intrinsics = [self.reset_native_k, np.array(self.measured_right["native_K"])]
        images, depths, bodies = [], [], []
        original_renderer = self.scene.renderer
        try:
            for camera, renderer, k in zip(("head", "side"), (self.reset_renderer, self.right_renderer), intrinsics):
                self.scene.renderer = renderer
                if policy.use_depth:
                    rgb, depth, labels = self.scene.observation(camera)
                else:
                    rgb = self.scene.rgb(camera)
                    labels, _ = self.scene.class_mask()
                    depth = None
                geometry, _ = image_geometry(rgb.shape, k)
                body = compact((labels == 4).astype("u1"), geometry, cv2.INTER_NEAREST)
                if camera == "head" and self.patch is not None:
                    # The FIX sensor is exactly 4x the compact image in both axes.
                    # Align native edges to compact pixels so area resizing and
                    # nearest-neighbor depth preserve the historical screen box.
                    if rgb.shape[:2] != (SIZE[1]*4, SIZE[0]*4):
                        raise ValueError("Unexpected native FIX image dimensions")
                    (x0, y0, x1, y1), color = self.patch
                    area = np.s_[4*y0:4*y1, 4*x0:4*x1]
                    rgb[area] = color
                    if depth is not None:
                        depth[area] = 0
                    if self.condition == "fixed_black":
                        body[y0:y1, x0:x1] = 0
                images.append(rgb)
                depths.append(depth)
                bodies.append(body)
        finally:
            self.scene.renderer = original_renderer
        hand = trial.board_from_world @ self.hand_pose(trial.data)
        cameras = trial.board_from_world @ self.cameras
        item = policy.prepare(images, depths, hand, trial.grasp, cameras, intrinsics, trial.yaw, body_masks=bodies)
        if self.patch is not None:
            (x0, y0, x1, y1), color = self.patch
            if self.condition == "fixed_black":
                # The deployed virtual gripper is derived from proprioception. For
                # this blackout, even those overlay pixels must stay unavailable.
                item["rgb"][0, y0:y1, x0:x1] = color
            if policy.use_depth and item["depth_mm"][0, y0:y1, x0:x1].any():
                raise AssertionError("Depth leakage through the FIX occluder")
        trial.yaw = item["prior"]
        valid = item["valid"]
        if trial.id == 0 and trial.frames == 0:
            raw = [compact(rgb, image_geometry(rgb.shape, k)[0], cv2.INTER_AREA) for rgb, k in zip(images, intrinsics)]
            preview = np.vstack([np.hstack(raw), np.hstack(item["rgb"])])
            if not cv2.imwrite(str(self.output / "trial_00_input.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)):
                raise OSError("Could not save first simulation observation")
            patch_audit = None
            if self.patch is not None:
                region = np.s_[y0:y1, x0:x1]
                patch_audit = dict(box_xyxy=[x0,y0,x1,y1], color=list(color),
                    raw_exact_color_px=int(np.all(raw[0][region] == color, axis=-1).sum()),
                    prepared_exact_color_px=int(np.all(item["rgb"][0][region] == color, axis=-1).sum()),
                    prepared_valid_depth_px=int(np.count_nonzero(item["depth_mm"][0][region])) if policy.use_depth else None)
            write_json(self.output / "trial_00_input.json", dict(
                rows=["raw compact RGB", "policy RGB after LaMa and virtual gripper"], columns=["FIX ZED", "right RealSense"],
                condition=self.condition, fix_screen=patch_audit,
                T_marker_camera=cameras.tolist(), T_marker_grasp=hand.tolist(), grasp=int(trial.grasp),
                T_marker_objects=item["objects"].tolist(), object_valid=valid.tolist(), ring_method=item["ring_method"],
                body_mask_fraction=np.asarray(item["body_masks"]).astype(bool).mean(axis=(1, 2)).tolist(),
                valid_depth_fraction=(item["depth_mm"] > 0).mean(axis=(1, 2)).tolist() if policy.use_depth else None))
        truth = trial.board_from_world @ np.r_[trial.fruit.qpos[:3], 1.]
        trial.obs_log.append(dict(frame=trial.frames, ring_valid=bool(valid[0]), lemon_valid=bool(valid[1]),
                                  ring_method=item["ring_method"], lemon_error_mm=(
                                      float(1000*np.linalg.norm(item["objects"][1, :3, 3]-truth[:3])) if valid[1] else None)))
        return item

    @staticmethod
    def predict_group(policy, trials, env, cfg, mean, std, device):
        items = [env.observe_policy(t, policy) for t in trials]
        def stack(key):
            return np.stack([item[key] for item in items])
        noise = np.stack([t.rng.standard_normal((cfg.pred_horizon, 10), dtype=np.float32) for t in trials])
        rgb = stack("rgb")
        depth = stack("depth_mm") if policy.use_depth else None
        if env.condition == "fixed_black":
            from policy import model_images, trajectory
            def tensor(value):
                return torch.as_tensor(value, device=device)
            image = model_images(tensor(rgb), tensor(depth) if depth is not None else None, cfg.image_size)
            # Bilinear RGB resizing can blend a neighboring visible pixel into
            # the edge of the blackout. Use the depth resizer's nearest-neighbor
            # footprint to enforce the same missing region for all encoder channels.
            h, w = cfg.image_size
            (x0, y0, x1, y1), _ = env.patch
            x0, x1 = ((x*w+SIZE[0]-1)//SIZE[0] for x in (x0, x1))
            y0, y1 = ((y*h+SIZE[1]-1)//SIZE[1] for y in (y0, y1))
            region = image[:, 0, :, y0:y1, x0:x1]
            region.zero_()
            if any(t.id == 0 and t.frames == 0 for t in trials):
                write_json(env.output/"trial_00_encoder.json", dict(box_xyxy=[x0,y0,x1,y1], image_wh=[w,h],
                    channels=int(region.shape[1]),
                    nonzero_values=int(torch.count_nonzero(region).item())))
            output = trajectory(policy.model, image, tensor(stack("ict")), tensor(stack("mask")), tensor(stack("uv")),
                                tensor(noise), cfg.num_inference_steps).cpu().numpy()
        else:
            output = policy.predict_prepared(rgb, depth, stack("ict"), stack("mask"), stack("uv"), noise)
        rot6d = torch.from_numpy(output[..., 3:9].reshape(-1, 6))
        rotations = rot6d_to_R_batch(rot6d).numpy().reshape(*output.shape[:2], 3, 3)
        return output[..., :3] * (std + 1e-8) + mean, rotations, output[..., 9] >= .5


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "checkpoint", "lama", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--profile", required=True, choices=("ours_rgb", "ours_rgbd"))
    p.add_argument("--condition", default="fixed", choices=("fixed", "moved", *SCREEN_PATCHES))
    p.add_argument("--release", type=Path, help="Defaults to the directory containing both released profiles")
    p.add_argument("--first-trial", type=int, default=0)
    p.add_argument("--trials", type=int, default=50, help="Exclusive stop ID in the paired reset sequence")
    args = p.parse_args()
    if not 0 <= args.first_trial < args.trials:
        p.error("Expected 0 <= first-trial < trials")
    if (args.out / "summary.json").exists():
        raise FileExistsError(f"Run already has results: {args.out}")
    release = args.release or args.checkpoint.parent.parent
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with h5py.File(args.reset_episode) as f:
        initial = f["T_marker_grasp"][0]
    xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))[args.first_trial:]
    env = HybridRig(Scene(args.scene, SIZE[0]), args.scene, args.calibration)
    try:
        env.configure_condition(args.condition)
        policy, stats, exp, epoch = load_policy(release, args.profile, args.checkpoint, args.lama, env)
        protocol = dict(profile=args.profile, epoch=epoch, checkpoint_sha256=sha(args.checkpoint), recipe=exp["recipe"],
                        scene_sha256=sha(args.scene/"scene.xml"), fix_calibration_sha256=sha(args.calibration),
                        right_calibration_sha256=exp["right_camera_sha256"], reset_episode=str(args.reset_episode),
                        initial_gripper=initial.tolist(), first_trial=args.first_trial, stop_trial=args.trials,
                        lemon_seed=LEMON_SEED, noise="numpy default_rng(lemon_seed+90000+trial_id), float32",
                        fps=FPS, replan_frames=REPLAN, max_seconds=14, solver_batch=1, marker=args.condition,
                        board_seed=BOARD_SEED, board_translation_per_axis_m=MARKER_XY_M if args.condition == "moved" else 0.,
                        board_yaw_deg=MARKER_YAW_DEG if args.condition == "moved" else 0.,
                        board_calibration="One unoccluded native FIX reset image per trial, before adding either screen",
                        screen=(None if env.patch is None else dict(box_xyxy=env.patch[0], rgb=env.patch[1],
                            camera="FIX", invalid_depth_mm=0, black_after_gripper=args.condition=="fixed_black")),
                        cameras=["FIX ZED 19518649 1280x720", f"right RealSense {exp['right_camera_serial']} 640x480"],
                        body_mask="MuJoCo gripper silhouette in both cameras", object_pose="deployed two-view RGB fit",
                        depth_source="simulated aligned optical Z" if policy.use_depth else None,
                        precision=torch.get_float32_matmul_precision(), mujoco=mujoco.__version__,
                        source_sha256=sha(Path(__file__)), policy_source_sha256=sha(release/"policy.py"))
        args.out.mkdir(parents=True, exist_ok=True)
        env.output = args.out
        write_json(args.out / "protocol.json", protocol)
        result = evaluate_cell(env, policy, policy.cfg, stats, initial, xy, "fix_right", args.condition,
                               args.out, 1, first_trial=args.first_trial)
        result.update(protocol)
        write_json(args.out / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
