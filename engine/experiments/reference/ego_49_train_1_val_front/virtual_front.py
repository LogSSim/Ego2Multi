"""Paired observation ablations of frozen 49/1 free-gripper policies."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from select49 import read, sha, write
from setting2000 import (
    CALIBRATION, CONDITIONS, LEMON_SCENE, PAPER_RUNTIME, RED_CODE, RED_NEW, RED_OLD,
    REPO, STACK_SOURCE, TASKS, budget, fixed_inputs_sha, task_data, verified_checkpoint,
)
from virtual2000 import bank_for, load_ours

MODES = ("front", "trained_front", "pixels_masked", "pose_masked", "lemon_pose_masked", "goal_pose_masked", "repeat")
FRONT_OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_front_20261202")


def load_trained_front(task):
    from cache49 import attach, reuse_padding
    from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH
    from two_view_policy import TwoHeadMarkerICT

    directory = FRONT_OUT / "weights" / "final" / task
    path = directory / "policy.pt"
    receipt = read(directory / "verified.json")
    digest = sha(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    protocol = saved["experiment"]
    epoch, steps = budget(task, "final")
    if (digest, saved["epoch"], saved["steps"], receipt["steps"], receipt["manifest_sha256"]) != (
            receipt["sha256"], epoch, steps, steps, fixed_inputs_sha(task)):
        raise ValueError("The single-view checkpoint or budget differs")
    if (protocol["task"], protocol["method"], protocol["initialization"], protocol["rgb_views"],
        protocol["pose_views"], protocol["right_depth"], protocol["data_manifest_sha256"]) != (
            task, "single_front_scratch", "random", ["fix"], ["fix"], False, fixed_inputs_sha(task)):
        raise ValueError("The single-view checkpoint has a different training protocol")
    cfg = SimpleNamespace(**saved["cfg"])
    model = TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    model.load_state_dict(saved["model"], strict=True)
    attach(model)
    reuse_padding(FixedBatchVelocity, SOLVER_BATCH)
    return saved, FixedBatchVelocity(model).eval(), cfg, digest


def block_rollouts(args, saved, policy, cfg):
    if args.task == "stack":
        import evaluate_stack_flow as flow
    else:
        sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
        import evaluate_red_flow as flow

    if args.mode in ("pixels_masked", "pose_masked"):
        if args.task != "red":
            raise ValueError("The separated mask intervention is defined for the red block rig")
        from red_observations import RedRig, paint_patch

        class SplitMaskRig(RedRig):
            def capture(self, *, right=True, depth=True):
                images = super().capture(right=right, depth=depth)
                self.clear_front = images[0]
                return images

            def objects(self, front, other, depth, hand, grasp, reset_bowl=None):
                geometry_front = self.clear_front
                if args.mode == "pose_masked":
                    geometry_front = paint_patch(geometry_front, *self.patch("fixed_black"))
                return super().objects(geometry_front, other, depth, hand, grasp, reset_bowl)

        flow.RedRig = SplitMaskRig
    args.replay = STACK_SOURCE / "replay"
    args.old, args.new = RED_OLD, RED_NEW
    args.trial_start, args.trial_stop = args.first, args.stop
    args.preflight = False
    args.disable_right_depth = args.layout == "fix"
    manifest = read(args.manifest)
    plan = flow.trial_plan(args, manifest)
    if args.task == "red":
        scene = (flow.camera_setup(args.calibration, args.reference_scene, manifest["preparation"]["retargeted"]),)
    else:
        scene = ()
        plan = plan[args.first:args.stop]
    rows = []
    for offset in range(0, len(plan), flow.SOLVER_BATCH):
        rows.extend(flow.rollouts(args, saved, policy, cfg, *scene, plan[offset:offset + flow.SOLVER_BATCH]))
    if [row["episode"] for row in rows] != [case[1] for case in plan]:
        raise ValueError("Reset ordering changed")
    write(args.out / "trials.json", rows)
    return rows


def lemon_rollouts(args, saved, policy, cfg):
    from camera_rig import fixed_screen
    from eval_camera_mix import SOLVER_BATCH, evaluate_cell
    from eval_fixed_dual import ExperimentalRig
    from native_lemon49 import evaluation_reference, positions
    from replay_dataset import Scene

    locations = positions()
    if not np.array_equal(np.array(read(args.placements)["positions_m"]), locations):
        raise ValueError("Lemon reset bank differs")
    initial = evaluation_reference()[0]
    env = ExperimentalRig(Scene(LEMON_SCENE, 320), LEMON_SCENE, CALIBRATION)
    try:
        if args.layout != "fix":
            env.enable_right_rgbd()
        pose_screen = {"pixels_masked": "clear", "pose_masked": "fixed_black"}.get(args.mode, "match")
        env.options = SimpleNamespace(rgb_views=args.layout, pose_views=args.layout, pose_screen=pose_screen, align_axis=True)
        env.pick_offset = None
        if args.mode in ("lemon_pose_masked", "goal_pose_masked"):
            original_detect = env.detect

            def split_object_observations(raw, layout, cameras, prior, grasp):
                covered = [fixed_screen(raw[0], cameras[0], env.all_k[0], "fixed_black"), raw[1]]
                clear, clear_valid, clear_prior = original_detect(raw, layout, cameras, prior, grasp)
                clear_ring_method = env.front_cache[layout].ring_method
                masked, masked_valid, masked_prior = original_detect(covered, layout, cameras, prior, grasp)
                if args.mode == "lemon_pose_masked":
                    env.front_cache[layout].ring_method = clear_ring_method
                    masked[0], masked_valid[0] = clear[0], clear_valid[0]
                    return masked, masked_valid, masked_prior
                clear[0], clear_valid[0] = masked[0], masked_valid[0]
                return clear, clear_valid, clear_prior

            env.detect = split_object_observations
        tokens = env.tokens

        def free_tokens(*values):
            ict, mask, uv = tokens(*values)
            ict[6, [0, 1, 19]] = [5., 1., -1.]
            mask[6] = True
            return ict, mask, uv

        env.tokens = free_tokens
        evaluate_cell(env, policy, cfg, saved["stats"], initial, locations[args.first:args.stop],
                      args.layout, args.condition, args.out, SOLVER_BATCH, first_trial=args.first)
        return read(args.out / "trials.json")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode in ("pixels_masked", "pose_masked", "lemon_pose_masked", "goal_pose_masked") and args.condition != "fixed_black":
        parser.error("Single-branch interventions use the large front mask")
    if args.mode in ("lemon_pose_masked", "goal_pose_masked") and args.task != "lemon":
        parser.error("Per-object interventions require the Lemon rig")
    if not 0 <= args.first < args.stop <= 100:
        parser.error("Invalid range")
    nominal_condition = args.condition
    if args.mode in ("pose_masked", "lemon_pose_masked", "goal_pose_masked"):
        args.condition = "fixed"
    args.layout = "fix" if args.mode in ("front", "trained_front") else "fix_right"
    sys.path.append(str(PAPER_RUNTIME))
    import preprocess
    extension = str(REPO / "repo/preprocess")
    if extension not in preprocess.__path__:
        preprocess.__path__.append(extension)
    args.manifest = task_data(args.task) / "manifest.json"
    if sha(args.manifest) != fixed_inputs_sha(args.task):
        raise ValueError("Training data manifest changed")
    args.placements = bank_for(args.task)
    args.calibration = CALIBRATION
    args.reference_scene = LEMON_SCENE / "reconstruction.json"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "trained_front":
        saved, policy, cfg, digest = load_trained_front(args.task)
    else:
        weight, digest = verified_checkpoint(args.task, "ours", "final")
        saved, policy, cfg = load_ours(args.task, "final", weight)
    camera_counts = set()

    def record_views(module, inputs):
        camera_counts.add(inputs[0].shape[1])

    handle = policy.model.rgb_embed.register_forward_pre_hook(record_views)
    try:
        rollout = lemon_rollouts if args.task == "lemon" else block_rollouts
        rows = rollout(args, saved, policy, cfg)
    finally:
        handle.remove()
    if camera_counts != {1 if args.layout == "fix" else 2}:
        raise ValueError(f"Unexpected number of policy input cameras {camera_counts}")
    if [row["trial"] for row in rows] != list(range(args.first, args.stop)):
        raise ValueError("Incorrect trial range")
    valid_depth = sum(bool(obs.get("right_depth_valid")) for row in rows for obs in row["observations"])
    if args.layout == "fix" and valid_depth:
        raise ValueError("Right depth was used during a single-view run")
    if args.layout != "fix" and not valid_depth:
        raise ValueError("No right-side depth during a two-view control")
    epoch, steps = budget(args.task, "final")
    write(args.out / "verified.json", dict(mode=args.mode, condition=nominal_condition, task=args.task,
          robot="free_gripper", rgb_views=args.layout, geometry_views=args.layout,
          camera_count=camera_counts.pop(), right_depth_valid_frames=valid_depth,
          training_epoch=epoch, training_steps=steps, checkpoint_sha256=digest,
          placements_sha256=sha(args.placements), first=args.first, stop=args.stop,
          trials=len(rows), successes=sum(row["success"] for row in rows)))


if __name__ == "__main__":
    main()
