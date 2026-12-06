"""Score both RGB front ends on the same lemon, before the policy moves."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from eval_camera_mix import ClosedLoopRig, LEMON_SEED
from eval_rollout import Trial, XY_BOUNDS
from replay_dataset import Scene, SIZE, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "calibration", "reset-episode", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with h5py.File(args.reset_episode) as f:
        initial = f["T_marker_grasp"][0]
    env = ClosedLoopRig(Scene(args.scene, SIZE[0]), args.scene, args.calibration)
    try:
        texture = env.table.texture_for(np.eye(4))
        xy = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (args.trials, 2))
        rows = []
        for i, position in enumerate(xy):
            trial = Trial(env, i, position, initial, LEMON_SEED)
            env.scene.data = trial.data
            env.calibrate(texture)
            hand = env.hand_pose(trial.data)
            cameras = env.camera_poses(hand)
            truth = trial.fruit.qpos.copy()
            true_axis = Rotation.from_quat(truth[[4, 5, 6, 3]]).as_matrix()[:, 0]
            for screen in (False, True):
                images, _ = env.capture(hand, trial.grasp, (0, 1), texture, screen=screen)
                for layout, frames in (("fix", images[:1]), ("fix_right", images)):
                    env.ring_consensus = layout == "fix_right"
                    estimates, valid, _ = env.detect(frames, layout, cameras, None, trial.grasp)
                    position_error = axis_error = None
                    if valid[1]:
                        rotation = estimates[1, :3, :3]
                        position_error = float(1000 * np.linalg.norm(estimates[1, :3, 3] - truth[:3]))
                        cosine = np.clip(np.abs(rotation[:, 0] @ true_axis), 0, 1)
                        axis_error = float(np.degrees(np.arccos(cosine)))
                    rows.append(dict(trial=i, condition="fixed_screen" if screen else "fixed",
                                     layout=layout, valid=bool(valid[1]), center_error_mm=position_error,
                                     unsigned_long_axis_error_deg=axis_error))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, rows)
    finally:
        env.close()


if __name__ == "__main__":
    main()
