"""Use the same trained Ours checkpoints with a free gripper as a diagnostic."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import mujoco
import torch

from cache49 import attach, reuse_padding
from native_lemon49 import evaluation_reference, positions, solve_ours
from select49 import read, write
from setting49 import (
    CALIBRATION, LEMON_SCENE, OUT, RED_BANK, RED_CODE, RED_NEW, RED_OLD, STACK_BANK, STACK_SOURCE,
    checkpoint, task_data,
)


def enable_cache(module):
    cls = module.TwoHeadMarkerICT

    class Cached(cls):
        def __init__(self, cfg):
            super().__init__(cfg)
            attach(self)

    module.TwoHeadMarkerICT = Cached
    reuse_padding(module.FixedBatchVelocity, module.SOLVER_BATCH)


def stack_bank(destination, manifest):
    from stack_physics import StackScene, StackTrial
    from stack_test_bank import initial_hand, set_spawn
    from select49 import sha

    bank = read(STACK_BANK / "placements.json")
    cases = bank["placements"][:8]
    source = STACK_SOURCE / "replay"
    for row in cases:
        directory = source / row["source_episode"]
        env = StackScene(directory)
        try:
            hand = initial_hand(env, directory)
            set_spawn(env, row["red_spawn_xy_m"], row["green_spawn_xy_m"])
            trial = StackTrial(env, row["index"], hand)
            row["red_settled_xyz_m"] = trial.settled.tolist()
            row["green_settled_xyz_m"] = trial.data.body("green_body").xpos.tolist()
        finally:
            env.close()
    path = destination / "placements.json"
    write(path, dict(source_captures=bank["source_captures"], manifest_sha256=sha(manifest), placements=cases))
    return path


def simulator_args(task, weight, destination):
    common = ("--manifest", task_data(task) / "manifest.json", "--calibration", CALIBRATION,
              "--reference-scene", LEMON_SCENE / "reconstruction.json", "--checkpoint", weight,
              "--out", destination, "--layout", "fix_right", "--condition", "fixed")
    if task == "red":
        sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
        from evaluate_red_flow import main
        import evaluate_red_flow as module

        controls = ("--old", RED_OLD, "--new", RED_NEW, "--placements", RED_BANK, "--trial-start", 0, "--trial-stop", 8)
    else:
        from evaluate_stack_flow import main
        import evaluate_stack_flow as module

        controls = ("--replay", STACK_SOURCE / "replay", "--placements", stack_bank(destination, common[1]))
    enable_cache(module)
    sys.argv[1:] = [str(v) for v in (*common, *controls)]
    main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "red", "lemon"))
    task = parser.parse_args().task
    weight = checkpoint(task, "ours")
    destination = OUT / "free_gripper_diagnostic" / task
    destination.mkdir(parents=True, exist_ok=True)
    if task != "lemon":
        simulator_args(task, weight, destination)
        return
    from eval_fixed_dual import ExperimentalRig
    from replay_dataset import Scene

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    env = ExperimentalRig(Scene(LEMON_SCENE, 320), LEMON_SCENE, CALIBRATION)
    try:
        env.options = SimpleNamespace(rgb_views="fix_right", pose_views="fix_right", pose_screen="match", align_axis=True)
        env.pick_offset = None
        solve_ours(SimpleNamespace(first=0, stop=8, condition="fixed", out=destination),
                   env, evaluation_reference(), positions(), weight)
    finally:
        env.close()


if __name__ == "__main__":
    main()
