"""Paired lemon-grasp rollouts with independently selected RGB and object-pose views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np

from eval_camera_mix import (BOARD_SEED, LEMON_SEED, SOLVER_BATCH, ClosedLoopRig,
                             FixedBatchVelocity, evaluate_cell)
from eval_rollout import FPS, XY_BOUNDS, predict
from camera_rig import LAYOUTS, REPLAN, SCREEN_PATCHES, screen_patch
from replay_dataset import SIZE, Scene, write_json
from two_view_policy import TwoHeadMarkerICT
import torch


def continuous_axis(rotation, reference):
    """Choose between equivalent end-to-end poses of the symmetric lemon."""
    if rotation[:, 0] @ reference >= 0:
        return rotation
    equivalent = rotation.copy()
    equivalent[:, :2] *= -1
    return equivalent


def training_grasp_offset(folder):
    """Median RGB lemon center in the commanded gripper frame at demonstration closure."""
    manifest = json.loads((folder / "manifest.json").read_text())
    layout = list(manifest["layouts"]).index("fix_right")
    offsets = []
    for name in manifest["split"]["train"]:
        with h5py.File(folder / (name + ".h5")) as recording:
            close = int(np.flatnonzero(recording["source_grasp"][:])[0])
            valid = recording["object_valid"][:, 0, layout, 1]
            before = np.flatnonzero(valid & (recording["rows"][:] < close))
            if len(before):
                center = recording["object_poses"][before[-1], 0, layout, 1, :3, 3]
                hand = recording["source_actions"][close]
                offsets.append(hand[:3, :3].T @ (center - hand[:3, 3]))
    if not offsets:
        raise ValueError("No observed pre-grasp lemon in the training split")
    return np.median(offsets, axis=0), len(offsets)


def align_pick_xy(xyz, rotation, grasp, center, offset):
    """Shift the approach in XY so its predicted grasp point follows the measured object."""
    closed = np.flatnonzero(grasp)
    anchor = int(closed[0]) if len(closed) else int(np.argmin(xyz[:, 2]))
    target = center - rotation[anchor] @ offset
    delta = target[:2] - xyz[anchor, :2]
    length = max(float(np.linalg.norm(delta)), 1e-8)
    # Ramp in the residual by at most 8 mm per control tick and cap it at 50 mm.
    ramp = np.minimum(.008 * np.arange(1, REPLAN + 1), .050)
    xyz[:REPLAN, :2] += delta * np.minimum(1., ramp / length)[:, None]


class ExperimentalRig(ClosedLoopRig):
    @staticmethod
    def predict_group(model, trials, env, cfg, mean, std, device):
        xyz, rotation, grasp = predict(model, trials, env, cfg, mean, std, device)
        if env.pick_offset is not None:
            for i, trial in enumerate(trials):
                if trial.pick_center is not None and not trial.commanded_close:
                    align_pick_xy(xyz[i], rotation[i], grasp[i], trial.pick_center, env.pick_offset)
        return xyz, rotation, grasp

    def observe(self, trial, mean, std):
        self.scene.data = trial.data
        hand = self.hand_pose(trial.data)
        cameras = self.camera_poses(hand)
        geometry = self.options.pose_views
        views = LAYOUTS[geometry]
        visual = self.options.rgb_views
        visual_views = LAYOUTS[visual]
        requested = tuple(sorted(set(views) | set(visual_views)))
        raw, clean = self.capture(hand, trial.grasp, requested, trial.texture, screen=self.screen,
                                  pose_screen=self.options.pose_screen)
        slots = {view: i for i, view in enumerate(requested)}
        objects, valid, trial.yaw = self.detect([raw[slots[v]] for v in views], geometry, cameras, trial.yaw, trial.grasp)
        raw_axis = None
        axis_flipped = False
        trial.pick_center = None
        trial.commanded_close = getattr(trial, "commanded_close", False) or any(
            action[-1] for action in trial.actions[-REPLAN:])
        if valid[1]:
            trial.pick_center = (trial.board_from_world @ objects[1])[:3, 3]
            rotation = objects[1, :3, :3]
            raw_axis = (trial.board_from_world[:3, :3] @ rotation[:, 0]).tolist()
            if self.options.align_axis:
                # At reset, use the dominant long-axis convention in the training demonstrations.
                # At later replans, compare to the preceding observed axis in the same world frame.
                reference = getattr(trial, "lemon_axis", trial.world_from_board[:3, 1])
                chosen = continuous_axis(rotation, reference)
                axis_flipped = chosen is not rotation
                trial.lemon_axis = chosen[:, 0].copy()
                objects[1, :3, :3] = chosen
        ict, mask, uv = self.tokens(trial.board_from_world, hand, trial.grasp, objects, valid,
                                    cameras, visual, mean, std)
        # Physics truth is used for the metric log only, after building all policy inputs.
        error = np.linalg.norm(objects[1, :3, 3] - trial.fruit.qpos[:3]) if valid[1] else None
        trial.obs_log.append(dict(frame=trial.frames, ring_valid=bool(valid[0]), lemon_valid=bool(valid[1]),
                                  ring_method=self.front_cache[geometry].ring_method, raw_axis=raw_axis,
                                  axis_flipped=axis_flipped,
                                  lemon_error_mm=None if error is None else float(error * 1000)))
        if self.right_depth_intrinsics is not None:
            trial.obs_log[-1]["right_depth_valid"] = self.right_depth_lemon is not None
        return clean[[slots[v] for v in visual_views]], ict, mask, uv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rgb-views", choices=("fix", "fix_right"), default="fix_right")
    parser.add_argument("--pose-views", choices=("fix", "fix_right"), default="fix_right")
    parser.add_argument("--align-axis", action="store_true")
    parser.add_argument("--grasp-demonstrations", type=Path,
                        help="Enable approach XY alignment using a tool offset fit on this training split")
    parser.add_argument("--condition", choices=("fixed", "fixed_screen", "fixed_black", "moved"), default="fixed")
    parser.add_argument("--pose-screen", choices=("match", "clear", "fixed_black"), default="match",
                        help="FIX occlusion for RGB object fitting and its ICT/UV inputs; match follows --condition")
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=50, help="Exclusive stop ID in the seeded reset sequence")
    args = parser.parse_args()
    if not 0 <= args.first_trial < args.trials:
        parser.error("Expected 0 <= first-trial < trials")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    checkpoint = args.runs / "ego_mixed" / "policy.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["experiment"].get("camera_conditioning") is not None:
        parser.error("This comparison uses the original ego_mixed checkpoint without camera pose tokens")
    cfg = SimpleNamespace(**saved["cfg"])
    model = TwoHeadMarkerICT(cfg).cuda().eval()
    model.load_state_dict(saved["model"], strict=True)
    model = FixedBatchVelocity(model).eval()
    with h5py.File(args.reset_episode) as source:
        initial = source["T_marker_grasp"][0]
    xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))[args.first_trial:]
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "summary.json").exists():
        raise FileExistsError(f"Run already has results: {args.out}")
    env = ExperimentalRig(Scene(args.scene, SIZE[0]), args.scene, args.calibration)
    try:
        if saved["experiment"]["right_camera_sha256"] != env.measured_right["sha256"]["extrinsics_realsense.yaml"]:
            raise ValueError("Evaluation scene and checkpoint right-camera calibration differ")
        env.options = args
        env.ring_consensus = args.pose_views == "fix_right"
        env.pick_offset, offset_count = (None, 0) if args.grasp_demonstrations is None else (
            training_grasp_offset(args.grasp_demonstrations))
        rgb_screen = args.condition if args.condition in SCREEN_PATCHES else "clear"
        pose_screen = rgb_screen if args.pose_screen == "match" else args.pose_screen
        pose_box = (screen_patch(pose_screen, env.cameras[0], env.all_k[0], SIZE[::-1])[0]
                    if pose_screen in SCREEN_PATCHES else None)
        protocol = dict(rgb_views=args.rgb_views, pose_views=args.pose_views, align_axis=args.align_axis,
                        pose_screen=args.pose_screen, effective_pose_screen=pose_screen, effective_rgb_screen=rgb_screen,
                        pose_screen_compact_xyxy_exclusive=pose_box,
                        grasp_offset_m=None if env.pick_offset is None else env.pick_offset.tolist(),
                        grasp_offset_training_records=offset_count,
                        grasp_training_folder=None if args.grasp_demonstrations is None else str(args.grasp_demonstrations),
                        condition=args.condition, first_trial=args.first_trial, stop_trial=args.trials,
                        lemon_seed=LEMON_SEED, board_seed=BOARD_SEED, solver_batch=SOLVER_BATCH,
                        fps=FPS, replan_frames=REPLAN, max_seconds=14, ring_consensus=env.ring_consensus,
                        scene_sha256=hashlib.sha256((args.scene/"scene.xml").read_bytes()).hexdigest(),
                        right_calibration_sha256=saved["experiment"]["right_camera_sha256"],
                        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
        write_json(args.out / "protocol.json", protocol)
        result = evaluate_cell(env, model, cfg, saved["stats"], initial, xy, "fix_right", args.condition,
                               args.out, SOLVER_BATCH, first_trial=args.first_trial)
        result.update(protocol)
        write_json(args.out / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
