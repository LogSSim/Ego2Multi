"""Evaluate a strictly front-only frozen policy using the original native fixtures."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import eval49
from select49 import read, sha, write
from setting2000 import (CALIBRATION, LEMON_SCENE, MENAGERIE, OUT as ORIGINAL, PAPER_RUNTIME, PREVIOUS,
                         REPO, ROBOTS, TASKS, budget, task_data, verified_checkpoint)
from verify49 import core_trial, same_pose, trial_id
from virtual2000 import load_ours
from virtual_front import FRONT_OUT, block_rollouts, load_trained_front

sys.path.append(str(PAPER_RUNTIME))
import preprocess
preprocess.__path__.append(str(REPO / "repo/preprocess"))


def stack(args, opts, bank, saved, policy, cfg, weight):
    import evaluate_native_stack as native
    import evaluate_stack_flow as flow

    options = SimpleNamespace(source=opts["--source"], bank=bank, calibration=CALIBRATION,
              reference_scene=LEMON_SCENE / "reconstruction.json", method="single_fix",
              robot=args.robot, condition=args.condition, out=args.out)
    data = read(bank)
    if sha(options.source / "ours_input/manifest.json") != data["source_manifest_sha256"]:
        raise ValueError("Native fixture changed")
    stats = tuple(np.asarray(saved["stats"]["pos"][k], dtype=np.float32) for k in ("mean", "std"))
    model = SimpleNamespace(checkpoint=weight, epoch=saved["epoch"], policy=policy, module=flow, cfg=cfg,
                            stats=stats, fps=flow.FPS, batch=flow.SOLVER_BATCH)
    native.evaluate(options, data, data["placements"][args.first:args.stop], model)


def lemon(args, opts, bank, saved, policy, cfg, weight):
    from eval_camera_mix import SOLVER_BATCH, evaluate_cell
    from eval_embodiment import make_env
    from native_lemon49 import apply_native_grip, evaluation_reference, positions, register_robot

    register_robot(args.robot)
    loc = positions()
    np.testing.assert_array_equal(read(bank)["positions_m"], loc)
    ref = evaluation_reference(args.robot)
    env = make_env(LEMON_SCENE, CALIBRATION, MENAGERIE, args.robot, None, "single_axis")
    try:
        env.controller.reference = ref[8::8]
        if args.robot == "piper":
            env.controller.reset_q = np.asarray(read(PREVIOUS / "calibration/lemon/control.json")["eval_reset_joints"])
        apply_native_grip(env, args.robot)
        original_tokens = env.tokens

        def free_tokens(*v):
            ict, mask, uv = original_tokens(*v)
            ict[6, [0, 1, 19]], mask[6] = [5., 1., -1.], True
            return ict, mask, uv

        env.tokens = free_tokens
        evaluate_cell(env, policy, cfg, saved["stats"], ref[0], loc[args.first:args.stop],
                      "fix", args.condition, args.out, SOLVER_BATCH, first_trial=args.first)
    finally:
        env.close()


def red(args, opts, bank, saved, policy, cfg, weight):
    from native_red import HOME, NativeRedRig
    from red_observations import RedRig
    from replay_block import BlockTrial
    from camera_rig import moved_board
    from setting2000 import RED_CODE

    sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
    import evaluate_red_flow as flow
    geometry_path = opts["--geometry"]
    geometry = read(geometry_path)
    joints = read(geometry_path.parent / (args.robot + ".json"))["reset_joints"]
    data = read(opts["--models"] / "resets.json")
    if (data["placements_sha256"], data["geometry_sha256"]) != (sha(bank), sha(geometry_path)):
        raise ValueError("Calibration differs from the original native run")

    class SharedGripper(NativeRedRig):
        tokens = RedRig.tokens

    def setup_native(directory, setup, index, condition, placement):
        reset = data["robots"][args.robot][placement["id"]]
        if sha(directory / "scene.xml") != reset["scene_sha256"]:
            raise ValueError("Native red scene changed")
        env = SharedGripper(directory, args.robot, MENAGERIE, geometry["offset_m"], setup,
                            model_path=Path(reset["model"]), reset_q=np.asarray(joints))
        try:
            env.set_scene(placement["red_spawn_xy_m"], placement["bowl_spawn_xy_m"])
            trial = BlockTrial(env, index, HOME)
            trial.rng = np.random.default_rng(flow.POLICY_SEED + 90000 + index)
            env.data = trial.data
            board = moved_board(flow.BOARD_SEED, index) if condition == "moved" else np.eye(4)
            env.set_board(board)
            estimate, ids = env.calibrate()
            trial.board_to_world = estimate
            trial.world_to_board = None if estimate is None else np.linalg.inv(estimate)
            trial.patch = env.patch(condition) if condition in ("fixed_screen", "fixed_black") else None
            actual = [trial.settled.tolist(), trial.data.body("bowl_body").xpos.tolist()]
            np.testing.assert_allclose(actual, [reset["red"], reset["bowl"]], rtol=0, atol=1e-9)
            trial.reset = dict(board_true=board.tolist(), board_est=None if estimate is None else estimate.tolist(),
                               red_initial_xyz_m=actual[0], bowl_initial_xyz_m=actual[1], tag_ids=ids,
                               source_episode=placement["source_episode"])
            return env, trial
        except Exception:
            env.close()
            raise

    flow.setup_trial = setup_native
    args.placements, args.manifest, args.calibration = bank, task_data("red") / "manifest.json", CALIBRATION
    args.reference_scene = LEMON_SCENE / "reconstruction.json"
    args.layout = "fix"
    block_rollouts(args, saved, policy, cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--robot", choices=ROBOTS, required=True)
    p.add_argument("--condition", choices=eval49.CONDITIONS, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--mode", choices=("trained_front", "front"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    _, flags, paths, _, bank = eval49.invocation(args.task, args.robot, "ours", args.condition,
                                                args.first, args.stop, args.out)
    sys.path[:0] = list(map(str, paths))
    if args.task == "stack":
        import native_stack
        if args.robot == "arx_r5":
            from arx_r5 import register
            register(REPO / "arx_r5_assets_20261201")
    if args.robot == "piper" and args.task != "lemon":
        from piper49 import register
        register()
    if args.mode == "trained_front":
        saved, policy, cfg, digest = load_trained_front(args.task)
        weight = FRONT_OUT / "weights" / "final" / args.task / "policy.pt"
    else:
        weight, digest = verified_checkpoint(args.task, "ours", "final")
        saved, policy, cfg = load_ours(args.task, "final", weight)
    counts = set()
    monitor = policy.model.rgb_embed.register_forward_pre_hook(lambda module, inputs: counts.add(inputs[0].shape[1]))
    opts = {k: Path(v) for k, v in zip(flags[::2], flags[1::2], strict=True)}
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        {"stack": stack, "red": red, "lemon": lemon}[args.task](args, opts, bank, saved, policy, cfg, weight)
    finally:
        monitor.remove()
    rows = read(args.out / "trials.json")
    before_path = ORIGINAL / "native" / args.task / args.robot / "ours" / args.condition
    if [trial_id(args.task, row) for row in rows] != list(range(args.first, args.stop)) or counts != {1}:
        raise ValueError("Unexpected trial IDs or number of input views")
    before = {}
    for first in range((args.first // 20)*20, args.stop, 20):
        shard = before_path / f"{first:03d}-{first + 20:03d}"
        if read(shard / "summary.json")["placements_sha256"] != sha(bank):
            raise ValueError("Bank digest differs from paired dual-view benchmark")
        before.update({trial_id(args.task, row): row for row in read(shard / "trials.json")})
    for row in rows:
        i = trial_id(args.task, row)
        if not same_pose(core_trial(args.task, row), core_trial(args.task, before[i])):
            raise ValueError("Initial positions differ from paired dual-view trials")
        if any(obs.get("right_depth_valid", False) for obs in row["observations"]):
            raise ValueError("A native single-view trial received right depth")
    write(args.out / "verified.json", dict(mode=args.mode, robot=args.robot, task=args.task,
          condition=args.condition, rgb_views="fix", geometry_views="fix", camera_count=1, right_depth_valid_frames=0,
          training_epoch=saved["epoch"], training_steps=budget(args.task, "final")[1],
          checkpoint_sha256=digest, placements_sha256=sha(bank), first=args.first, stop=args.stop,
          trials=len(rows), successes=sum(row["success"] for row in rows)))


if __name__ == "__main__":
    main()
