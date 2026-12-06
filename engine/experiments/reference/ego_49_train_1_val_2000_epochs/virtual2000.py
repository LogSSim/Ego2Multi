"""Run the matched 49/1 checkpoints in the free-gripper physics scenes."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from cache49 import attach, reuse_padding
from select49 import read, sha, write
from setting2000 import (
    CALIBRATION, CONDITIONS, LEMON_SCENE, METHODS, OUT, PAPER_RUNTIME, PHASES, PREVIOUS, RED_BANK,
    RED_CODE, RED_NEW, RED_OLD, REPO, STACK_BANK, STACK_SOURCE, TASKS, budget, fixed_inputs_sha, task_data,
    verified_checkpoint,
)

FREE_STACK_BANK = OUT / "free_stack_placements.json"


def freeze_stack_bank():
    from stack_physics import StackScene, StackTrial
    from stack_test_bank import initial_hand, set_spawn

    bank = read(STACK_BANK / "placements.json")
    manifest = read(task_data("stack") / "manifest.json")
    placements = bank["placements"]
    if bank["source_captures"] != manifest["held_out"] or [row["index"] for row in placements] != list(range(100)):
        raise ValueError("Stack reset bank differs from the frozen 49/1 source")
    for row in placements:
        source = STACK_SOURCE / "replay" / row["source_episode"]
        env = StackScene(source)
        try:
            hand = initial_hand(env, source)
            set_spawn(env, row["red_spawn_xy_m"], row["green_spawn_xy_m"])
            trial = StackTrial(env, row["index"], hand)
            row["red_settled_xyz_m"] = trial.settled.tolist()
            row["green_settled_xyz_m"] = trial.data.body("green_body").xpos.tolist()
        finally:
            env.close()
    write(FREE_STACK_BANK, dict(source_captures=bank["source_captures"], placements=placements,
                               manifest_sha256=fixed_inputs_sha("stack"),
                               source_bank_sha256=sha(STACK_BANK / "placements.json")))


def bank_for(task):
    return {"stack": FREE_STACK_BANK, "red": RED_BANK, "lemon": PREVIOUS / "lemon_placements.json"}[task]


def load_ours(task, phase, weight):
    from embodiment_tokens import RIGHT_RGBD_POSE
    from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH
    from two_view_policy import TwoHeadMarkerICT

    saved = torch.load(weight, map_location="cpu", weights_only=True)
    config = saved["experiment"]
    epoch, steps = budget(task, phase)
    if (config["embodiment_conditioning"], config["right_rgbd_pose"],
            config["data_manifest_sha256"], config["initialization"], saved["epoch"]) != (
                "free_gripper_one_hot_v1", RIGHT_RGBD_POSE, fixed_inputs_sha(task), "random", epoch):
        raise ValueError(f"Wrong Ours checkpoint for {task}/{phase}")
    if phase != "pilot" and saved["steps"] != steps:
        raise ValueError(f"Wrong number of optimizer updates for {task}/{phase}")
    cfg = SimpleNamespace(**saved["cfg"])
    policy = TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"], strict=True)
    attach(policy)
    reuse_padding(FixedBatchVelocity, SOLVER_BATCH)
    return saved, FixedBatchVelocity(policy).eval(), cfg


def load_humanego(weight):
    from inference.policy import ICTPolicy

    torch.manual_seed(0)
    policy = ICTPolicy({"ckpt": str(weight), "num_inference_steps": 20}, device="cuda")
    if policy.sides != ["left"] or policy.frame_mode != "camera_frame" or policy.use_done_in_flow:
        raise ValueError("Expected the HumanEgo front camera-frame architecture")
    attach(policy.model)
    return policy


def solve_lemon_ours(args, env, reference, locations, weight, phase="final"):
    from eval_camera_mix import SOLVER_BATCH, evaluate_cell

    saved, policy, cfg = load_ours("lemon", phase, weight)
    env.enable_right_rgbd()
    tokens = env.tokens

    def free_tokens(*values):
        ict, mask, uv = tokens(*values)
        ict[6, [0, 1, 19]] = [5., 1., -1.]
        mask[6] = True
        return ict, mask, uv

    env.tokens = free_tokens
    return evaluate_cell(env, policy, cfg, saved["stats"], reference[0], locations[args.first:args.stop],
                         "fix_right", args.condition, args.out, SOLVER_BATCH, first_trial=args.first)


def run_lemon(args):
    from eval_fixed_dual import ExperimentalRig
    from native_lemon49 import evaluation_reference, positions
    from replay_dataset import Scene

    locations = positions()
    if not np.array_equal(np.asarray(read(args.placements)["positions_m"]), locations):
        raise ValueError("Lemon placements changed")
    reference = evaluation_reference()
    env = ExperimentalRig(Scene(LEMON_SCENE, 320), LEMON_SCENE, CALIBRATION)
    try:
        if args.method == "ours":
            env.options = SimpleNamespace(rgb_views="fix_right", pose_views="fix_right",
                                          pose_screen="match", align_axis=True)
            env.pick_offset = None
            return solve_lemon_ours(args, env, reference, locations, args.checkpoint, args.phase)
        import eval_humanego_paper as paper
        from evaluate_stack_humanego import Gripper

        paper.NativeArm = Gripper
        paper_args = SimpleNamespace(**vars(args), robot="free_gripper", young_pa=None,
                                     first_trial=args.first, trials=args.stop)
        paper.evaluate(paper_args, load_humanego(args.checkpoint), env, reference)
        return read(args.out / "summary.json")
    finally:
        env.close()


def run_blocks(args):
    is_red = args.task == "red"
    if is_red:
        sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
        import evaluate_red_flow as flow
    else:
        import evaluate_stack_flow as flow
    manifest = read(args.manifest)
    args.replay = STACK_SOURCE / "replay"
    args.old, args.new = RED_OLD, RED_NEW
    args.trial_start, args.trial_stop = args.first, args.stop
    args.preflight = False
    args.layout, args.disable_right_depth = "fix_right", False
    plan = flow.trial_plan(args, manifest)
    if is_red:
        scene = (flow.camera_setup(args.calibration, args.reference_scene, manifest["preparation"]["retargeted"]),)
    else:
        scene = ()
        plan = plan[args.first:args.stop]
    if len(plan) != args.stop - args.first:
        raise ValueError("Trial IDs no longer match the frozen evaluation bank")
    if args.method == "humanego":
        if is_red:
            import evaluate_red_humanego as paper
        else:
            import evaluate_stack_humanego as paper
        rollout = paper.rollouts
        model_args = (args, load_humanego(args.checkpoint))
        batch = paper.SOLVER_BATCH
    else:
        saved, policy, cfg = load_ours(args.task, args.phase, args.checkpoint)
        rollout = flow.rollouts
        model_args = (args, saved, policy, cfg)
        batch = flow.SOLVER_BATCH
    rows = []
    for offset in range(0, len(plan), batch):
        rows.extend(rollout(*model_args, *scene, plan[offset:offset + batch]))
    if [row["episode"] for row in rows] != [case[1] for case in plan]:
        raise ValueError("Rollout changed evaluation trial order")
    write(args.out / "trials.json", rows)
    return dict(held_out=manifest["held_out"], successes=sum(bool(row["success"]) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-stack", action="store_true")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.freeze_stack:
        freeze_stack_bank()
        return
    if None in (args.task, args.method, args.phase, args.condition, args.out) or not 0 <= args.first < args.stop <= 100:
        parser.error("Specify the task, method, phase, condition, output, and a valid trial range")
    sys.path.append(str(PAPER_RUNTIME))
    import preprocess

    extension = str(REPO / "repo/preprocess")
    if extension not in preprocess.__path__:
        preprocess.__path__.append(extension)
    args.checkpoint, weight_sha = verified_checkpoint(args.task, args.method, args.phase)
    args.manifest = task_data(args.task) / "manifest.json"
    args.placements = bank_for(args.task)
    args.calibration = CALIBRATION
    args.reference_scene = LEMON_SCENE / "reconstruction.json"
    if sha(args.manifest) != fixed_inputs_sha(args.task):
        raise ValueError("Source dataset manifest changed")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest" if args.method == "humanego" else "high")
    args.out.mkdir(parents=True, exist_ok=False)
    result = run_lemon(args) if args.task == "lemon" else run_blocks(args)
    rows = read(args.out / "trials.json")
    count = args.stop - args.first
    if len(rows) != count or (args.task == "lemon" and [r["trial"] for r in rows] != list(range(args.first, args.stop))):
        raise ValueError("Trials differ from the requested range")
    successes = sum(bool(row["success"]) for row in rows)
    if successes != result.get("successes", result.get("success")):
        raise ValueError("Rollout success counts disagree")
    epoch, steps = budget(args.task, args.phase)
    result.update(robot="free_gripper", task=args.task, condition=args.condition, method=args.method,
                  phase=args.phase, epoch=epoch, training_steps=steps, trials=count,
                  successes=successes, success_rate=successes / count, lifted=sum(bool(row["lifted"]) for row in rows),
                  trial_start=args.first, trial_stop=args.stop, right_depth=args.method == "ours",
                  weights_verified=True, checkpoint_sha256=weight_sha, placements_sha256=sha(args.placements))
    write(args.out / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
