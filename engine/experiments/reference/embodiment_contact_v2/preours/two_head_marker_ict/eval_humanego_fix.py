"""Evaluate the in-domain HumanEgo single-camera policy in its trained camera coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch

from eval_camera_mix import BOARD_SEED, LEMON_SEED, SOLVER_BATCH, ClosedLoopRig, FixedBatchVelocity, evaluate_cell
from eval_rollout import XY_BOUNDS, predict
from ict_6d_policy import make_policy
from replay_dataset import SIZE, Scene, write_json
from rgb_geometry import camera_frame_inputs


class CameraFrameRig(ClosedLoopRig):
    def action_to_world(self, trial):
        return self.cameras[0]

    def observe(self, trial, mean, std):
        clean, hand, cameras, objects, valid = self.capture_state(trial)
        return camera_frame_inputs(clean[0], cameras[0], self.all_k[0], hand, trial.grasp,
                             objects, valid, mean, std)

    @staticmethod
    def predict_group(model, trials, env, cfg, mean, std, device):
        return predict(model, trials, env, cfg, mean, std, device, single_model=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--condition", choices=("fixed", "moved", "fixed_screen", "fixed_black"), required=True)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("At least one trial is required")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("variant") != "head_obj_ICT":
        raise ValueError("Expected the HumanEgo camera-frame lemon checkpoint")
    cfg = SimpleNamespace(**saved["cfg"])
    if cfg.frame_mode != "camera_frame" or cfg.single_hand_side != "left" or not cfg.single_hand:
        raise ValueError("Unexpected action reference or hand in the checkpoint")
    model = make_policy(dict(horizon=cfg.pred_horizon, max_ict=cfg.max_ict, image_size=cfg.image_size))
    model.load_state_dict(saved["model"], strict=True)
    model = FixedBatchVelocity(model.cuda().eval()).eval()
    stats = saved["stats"]
    out = args.out / args.condition
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    with h5py.File(args.reset_episode) as f:
        initial = f["T_marker_grasp"][0]
    xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, size=(args.trials, 2))
    env = CameraFrameRig(Scene(args.scene, SIZE[0]), args.scene, args.calibration)
    try:
        result = evaluate_cell(env, model, cfg, stats, initial, xy, "fix", args.condition, out, SOLVER_BATCH)
        result.update(policy="HumanEgo camera-frame lemon reproduction (head_obj_ICT)",
                      checkpoint_sha256=digest, checkpoint_epoch=saved["epoch"],
                      action_reference="FIX optical camera", policy_views=["FIX RGB"],
                      policy_marker_input=False, simulated_multiview_posttraining=False,
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      lemon_seed=LEMON_SEED, board_seed=BOARD_SEED, fixed_solver_batch=SOLVER_BATCH)
        write_json(out / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
