"""Run the same native Red Setting 1 controller with one or two calibrated views."""

import argparse
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired
from eval_red_setting1_retest_v6 import ARX, arx_robot, red_trial_type


ROBOTS = ("xarm7", "panda", "ur5e", ARX)
CAMPAIGN = Path("/opt/ego2multi/workspace/others/humanego/setting1_aligned_20261203/red")
ARX_CACHE = Path("/opt/ego2multi/workspace/others/humanego/free_setting1_red_stack_retest_20261203/red/arx_reset_v1")


@contextmanager
def aligned_observation(flow, replay_block, *, robot, with_side):
    import numpy as np
    from eval_rollout import Trial
    import priority_sensors as sensors
    from red_observations import hand_state, new_poses, paint_patch

    use_arx = robot == ARX
    if use_arx:
        from red_arx_setting1_adapter import adapted_trial_type
    else:
        adapted_trial_type = red_trial_type
    adapted = adapted_trial_type(replay_block.BlockTrial)
    advance_base, predict_base = Trial.advance, flow.predict

    def observe(env, trial, stats, dual, depth):
        if (dual, depth) != (with_side, with_side):
            raise ValueError("Red policy view settings differ from the aligned treatment")
        env.data = trial.data
        hand = env.hand_pose(trial.data)
        state = hand_state(hand, trial.grasp)
        front, z0, mask0 = env.view(env.front, "head", True)
        if trial.patch is not None:
            front = paint_patch(front, *trial.patch)
            z0 = paint_patch(z0, trial.patch[0], np.nan)
        front_view = (front, z0, env.cameras[0], env.k[0])
        views = [front_view]
        front_poses = sensors.red_view(*front_view, env.edge, env.height)
        side_poses = (None, None)
        if with_side:
            side, z1, mask1 = env.view(env.right, "side", True)
            side_view = (side, z1, env.cameras[1], env.native_k[1])
            views.append(side_view)
            side_poses = sensors.red_view(*side_view, env.edge, env.height)
        chosen, visible, ids, seen = sensors.pick(front_poses, side_poses)
        objects, _ = new_poses(*chosen)
        if use_arx:
            trial.observation(env, hand, objects, visible, views)
        elif visible[1]:
            trial.latest_cube = (trial.frames, objects[1, :3, 3].copy())

        front_clean = env.clean(front, mask0, 0, state)
        if trial.patch is not None:
            front_clean = paint_patch(front_clean, *trial.patch)
        images = [front_clean]
        if with_side:
            images.append(env.clean(side, mask1, 1, state))
        ict, mask, uv = env.tokens(hand, trial.grasp, objects, visible, trial.world_to_board, stats,
                                   (0, 1) if with_side else (0,))
        cube_error = float(1000 * np.linalg.norm(objects[1, :3, 3] - trial.fruit.qpos[:3])) if visible[1] else None
        trial.obs_log.append(dict(frame=trial.frames, bowl_visible=bool(visible[0]), cube_visible=bool(visible[1]),
                                  cube_visible_front=bool(seen[0, 1]), right_depth_valid=bool(seen[1, 1]),
                                  cube_center_error_mm=cube_error, source_ids=ids.tolist(), view_valid=seen.tolist(),
                                  view_count=len(views), front_depth=True, front_occluder=trial.patch is not None))
        return np.stack(images), ict, mask, uv

    def predict(policy, cfg, group, stats, dual, depth, condition):
        xyz, rotations, grasp = predict_base(policy, cfg, group, stats, dual, depth, condition)
        for (env, trial), p, r, g in zip(group, xyz, rotations, grasp, strict=True):
            if use_arx:
                trial.policy_forecast(g, r)
            else:
                trial.forecast_from(env, g, p, r)
        return xyz, rotations, grasp

    def advance(trial, env, xyz, rotation, grasp, *, observe_substep=None, **options):
        probe = getattr(trial, "force_probe", None)
        if probe is not None:
            placement = observe_substep

            def observe_substep(data, contacts):
                if placement is not None:
                    placement(data, contacts)
                probe(data, contacts)

        return advance_base(trial, env, xyz, rotation, grasp, observe_substep=observe_substep, **options)

    with (
        patch.object(sensors, "red_observe", observe),
        patch.object(flow, "predict", predict),
        patch.object(Trial, "advance", advance),
        patch.object(replay_block, "BlockTrial", adapted),
    ):
        yield


def run(args):
    import cv2
    import torch

    # The paired entrypoint must resolve its native controller before replay imports add legacy paths.
    import eval_training_region_red as official
    import replay_block
    from setting49 import LEMON_CODE

    sys.path.insert(0, str(official.SR100))
    import evaluate_red_flow as flow
    import red100_placements

    box = official.OUT / "lemon_stack_diagnosis_20261203/training_region/red"
    bank = box / "red100.json"
    bank_sha = paired.sha256(bank)
    rows = paired.read_json(bank)["placements"]
    ready = paired.read_json(box / "ready.json")
    model_index = box / "models/resets.json"
    if ready["placements_sha256"] != bank_sha or ready["models_sha256"] != paired.sha256(model_index):
        raise ValueError("Latest Red placement bank or native reset index has changed")
    if not 0 <= args.first < args.stop <= len(rows) == 100:
        raise ValueError("Invalid frozen Red placement indices")
    if args.first % flow.SOLVER_BATCH or (args.stop != len(rows) and args.stop % flow.SOLVER_BATCH and not args.smoke):
        raise ValueError("Full-bank shards must preserve official solver batch boundaries")
    indices = list(range(args.first, args.stop))
    selected = set(indices)
    rig = official.native_red.NativeRedRig
    geometry = official.RED_OUT / "native_four_20261201/control/geometry.json"
    adapter = {"family": "early_task_calibrated", "source_sha256": paired.sha256(Path(inspect.getsourcefile(red_trial_type)))}
    if args.robot == ARX:
        from red_arx_setting1_adapter import provenance

        rig = arx_robot(official).NativeRedRig
        geometry = official.RED_OUT / "arx_r5_20261201/control/geometry.json"
        model_index = ARX_CACHE / "resets.json"
        certificate = paired.read_json(model_index)
        if certificate["placements_sha256"] != bank_sha or certificate["geometry_sha256"] != paired.sha256(geometry):
            raise ValueError("ARX R5 reset certification differs from the Red benchmark")
        if any(paired.sha256(Path(name)) != sha for name, sha in certificate["model_sha256"].items()):
            raise ValueError("Certified ARX native model changed")
        adapter = {"family": "calibrated_smooth_v2", **provenance()}
    controller_source = Path(inspect.getsourcefile(rig.configure_hand))
    arm_source = Path(inspect.getsourcefile(rig.configure_hand.__globals__["ArmController"]))
    if controller_source != LEMON_CODE / "eval_embodiment.py" or controller_source != arm_source:
        raise ValueError("Unexpected native Red arm controller")

    method = "ours" if args.view == "dual" else "marker_single"
    layout = "fix_right" if args.view == "dual" else "fix"
    checkpoint = official.weight("red", "free", method)
    if checkpoint != official.weight("red", "free", "marker_single") or checkpoint != official.weight("red", "free", "ours"):
        raise ValueError("The two Red view treatments do not share one frozen checkpoint")
    native_manifest = official.base("red", "free") / "marker/manifest.json"
    out = paired.output_root(args.output)
    if not out.is_relative_to(CAMPAIGN):
        raise ValueError("Red aligned retest must use its designated campaign folder")
    out.mkdir(parents=True)
    os.chdir(out)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)

    def plan(*values):
        return [row for row in red100_placements.trial_plan(*values) if row[0] in selected]

    config = SimpleNamespace(
        setting="free", method=method, robot=args.robot, condition=args.condition, placements=bank,
        old=official.RED_OLD, new=official.RED_NEW, geometry=geometry, models=model_index.parent,
        native_manifest=native_manifest, manifest=official.RED_DATA / "replays_scale_matched/manifest.json",
        menagerie=official.MENAGERIE, calibration=official.CAL, reference_scene=official.SCENE / "reconstruction.json",
        layout=layout, disable_right_depth=False, preflight=False, trial_start=args.first, trial_stop=args.stop,
        out=out, checkpoint=checkpoint,
    )
    with (
        patch.object(official.native_red, "NativeRedRig", rig),
        patch.object(flow, "trial_plan", plan),
        aligned_observation(flow, replay_block, robot=args.robot, with_side=args.view == "dual"),
    ):
        official.run(config)

    trials = paired.read_json(out / "trials.json")
    summary = paired.read_json(out / "summary.json")
    if [row["trial"] for row in trials] != indices or [row["episode"] for row in trials] != [rows[i]["id"] for i in indices]:
        raise ValueError("Red retest returned unexpected placement IDs")
    observations = [ob for row in trials for ob in row["observations"]]
    with_side = args.view == "dual"
    if any(ob["view_count"] != 1 + with_side or ob["right_depth_valid"] and not with_side for ob in observations):
        raise ValueError("Red observed a forbidden view")
    if any(ob["front_occluder"] != (args.condition in ("fixed_screen", "fixed_black")) for ob in observations):
        raise ValueError("Red front occluder treatment was misapplied")
    counts = {"successes": sum(r["success"] for r in trials), "lifted": sum(r["lifted"] for r in trials),
              "bilateral": sum(r["two_finger_contact"] for r in trials),
              "table_contact": sum(r["gripper_table_contact"] for r in trials),
              "contacted_bowl": sum(r["contacted_bowl"] for r in trials),
              "placed_stable": sum(r["placed_stable"] for r in trials)}
    if counts["successes"] != summary["successes"]:
        raise ValueError("Red summary and raw trial counts differ")
    receipt = dict(task="red", setting="free", robot=args.robot, view=args.view, condition=args.condition,
                   method=method, policy_layout=layout, pose_rule="front_rgbd_then_side_rgbd_if_permitted",
                   front_mask_policy="screened_in_rgb_depth_before_pose_fit", table_guard="official_native",
                   adapter=adapter, trials=len(trials), trial_indices=indices, episode_limit_s=14,
                   trial_order=[r["episode"] for r in trials], policy_seed=flow.POLICY_SEED + 90000,
                   policy_solver_batch=flow.SOLVER_BATCH, checkpoint=str(checkpoint), checkpoint_sha256=paired.sha256(checkpoint),
                   placements=str(bank), placements_sha256=bank_sha, reset_models_sha256=paired.sha256(model_index),
                   geometry_sha256=paired.sha256(geometry), training_manifest_sha256=paired.sha256(native_manifest),
                   controller_source_sha256=paired.sha256(controller_source), runner_sha256=paired.sha256(Path(__file__)),
                   trials_sha256=paired.sha256(out / "trials.json"), observations=len(observations),
                   cube_observed=sum(ob["cube_visible"] for ob in observations),
                   bowl_observed=sum(ob["bowl_visible"] for ob in observations),
                   right_depth_observed=sum(ob["right_depth_valid"] for ob in observations), **counts)
    paired.write_json(out / "receipt.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=ROBOTS, required=True)
    p.add_argument("--view", choices=("single", "dual"), required=True)
    p.add_argument("--condition", choices=paired.CONDITIONS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
