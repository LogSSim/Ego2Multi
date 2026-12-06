"""Evaluate the R5-trained four-embodiment Lemon cohort on the current simulation."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from lemon_setting2_arx_contract import CONDITIONING, ROBOTS, TOKEN_SLOTS, arm_token
import setting2_lemon_rollout as rollout


ROOT = Path("/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/lemon")
DATA = Path("/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203/lemon/four_arx_r5")
R5 = ROOT.parent.parent / "free_setting1_red_stack_retest_20261203/lemon"
PINCH = ROOT.parent.parent / "lemon_setting1_pinch_20261203/scripts"
CODE = Path("/opt/ego2multi/workspace/code/HumanEgo")
METHOD_VIEWS = {"marker_single": "single", "ours": "dual"}
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
sys.path.extend((str(R5 / "scripts"), str(PINCH)))


def initialize_r5_renderer():
    from inspect import getfile, signature

    source = CODE / "lemon_right_rgbd_benchmark_20261130/preours"
    sys.path[:0] = [str(CODE / "lemon_arx_r5_20261201"),
                    str(source / "two_head_marker_ict"), str(source / "ego_scene_v1")]
    from replay_dataset import Scene

    if "model" not in signature(Scene).parameters or not Path(getfile(Scene)).is_relative_to(source):
        raise RuntimeError("R5 evaluation requires the model-aware native Lemon renderer")


def trained_cohort(path):
    manifest = rollout.read_json(path)
    if (manifest["robots"] != list(ROBOTS)
            or manifest["arm_token_slots"] != TOKEN_SLOTS
            or manifest["arm_conditioning"] != CONDITIONING):
        raise ValueError("Unexpected Setting 2 arm vocabulary")
    replays = manifest["training_and_validation_replays"]
    for role, quota in (("train", 80), ("validation", 16)):
        for robot in ROBOTS:
            selected = [replays[name] for name in manifest["splits"][role] if replays[name]["robot"] == robot]
            if (len(selected) != quota or not all(row["success"] and row["role"] == role for row in selected)):
                raise ValueError(f"Expected {quota} successful {robot}/{role} training-cohort replays")
            if robot == "arx_r5" and not all(
                    row["template_partition"] == "train" and row["episode_h5_sha256"] for row in selected):
                raise ValueError(f"R5 {role} episodes are missing training-only provenance")
    return manifest


def marker(args):
    from lemon_canonical_pinch import representation
    from setting2_lemon_optimized import run

    manifest_path = DATA / "marker_pinch/manifest.json"
    manifest = trained_cohort(manifest_path)
    expected = representation()
    offset = expected["native_tcp_to_pinch_m"]["aloha2"]
    expected["native_tcp_to_pinch_m"] = dict.fromkeys(ROBOTS, offset)
    if manifest["action_representation"] != expected:
        raise ValueError("Checkpoint must share the current canonical pinch geometry")
    checkpoint = ROOT / "marker/policy.pt"
    ready = rollout.read_json(ROOT / "marker_ready.json")
    if (ready["robots"] != list(ROBOTS) or ready["manifest_sha256"] != rollout.sha256(manifest_path)
            or ready["checkpoint_sha256"] != rollout.sha256(checkpoint)):
        raise ValueError("Marker training receipt does not match the approved cohort artifacts")
    authority = SimpleNamespace(manifest=manifest_path, checkpoint=checkpoint,
                                embodiment_conditioning=CONDITIONING, arm_token=arm_token,
                                action_representation=expected)
    run(SimpleNamespace(**vars(args), authority=authority, view=METHOD_VIEWS[args.method]))
    return rollout.read_json(args.out / "receipt.json")


def humanego(args, placements_sha256, scene_sha256, raw_manifest_path):
    import cv2
    import torch
    import settings

    checkpoint = ROOT / "paper/latest.pt"
    manifest = DATA / "paper/dataset.json"
    transfer = rollout.read_json(ROOT / "paper_ready.json")
    verified = {"checkpoint_sha256": rollout.sha256(checkpoint),
                "dataset_manifest_sha256": rollout.sha256(manifest),
                "raw_marker_manifest_sha256": rollout.sha256(raw_manifest_path),
                "robots": list(ROBOTS)}
    for key, value in verified.items():
        if transfer[key] != value:
            raise ValueError(f"Paper checkpoint authority differs for {key}")

    reset = settings.DATA / "lemon/frozen_resets" / f"{args.robot}.json"
    options = {}
    if args.robot == "arx_r5":
        from eval_lemon_arx_setting1 import load_robot

        _, model, _ = load_robot()
        authority = R5 / "arx_reset/reset.json"
        frozen = rollout.read_json(authority)
        model_hash = rollout.sha256(model)
        if (frozen["verified_placements"] != 100 or frozen["latest_placements_sha256"] != placements_sha256
                or frozen["scene_sha256"] != scene_sha256 or frozen["native_robot_sha256"] != model_hash):
            raise ValueError("R5 reset does not match the current scene and certified model")
        old_path = reset
        options.update(read=lambda path: frozen if Path(path) == old_path else settings.read(path),
                       sha=lambda path: settings.sha(authority if Path(path) == old_path else path))
        reset = authority

    import eval_pair
    import preprocess

    preprocess.__path__.append(str(settings.CODE.parent / "repo/preprocess"))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.out)
    request = SimpleNamespace(**vars(args), task="lemon", setting="four_arx_r5", checkpoint=checkpoint)
    with patch.multiple(eval_pair, SCENE=rollout.BENCHMARK / "scene", **options):
        eval_pair.lemon(request)
    verified.update(initial_configuration_sha256=rollout.sha256(reset), camera_layout="fix",
                    execution="official_humanego_front_camera_tcp", physical_contacts_enabled=True,
                    table_guard="native_unchanged")
    if args.robot == "arx_r5":
        verified["native_model_sha256"] = model_hash
    return verified


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, choices=ROBOTS)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--method", required=True, choices=(*METHOD_VIEWS, "humanego"))
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 100:
        parser.error("Expected a valid 100-layout evaluation interval")
    if args.robot == "arx_r5":
        initialize_r5_renderer()
    args.out = rollout.output_root(args.out)
    raw_manifest_path = DATA / "marker/manifest.json"
    trained_cohort(raw_manifest_path)
    reference, placements_sha256, scene_sha256 = rollout.benchmark_inputs()
    receipt = (humanego(args, placements_sha256, scene_sha256, raw_manifest_path)
               if args.method == "humanego" else marker(args))

    rows = rollout.read_json(args.out / "trials.json")
    np.testing.assert_array_equal([r["trial"] for r in rows], range(args.first, args.stop))
    np.testing.assert_array_equal([r["initial_xy_m"] for r in rows], reference["positions_m"][args.first:args.stop])
    counts = {key: sum(bool(r[key]) for r in rows)
              for key in ("success", "lifted", "two_finger_contact", "gripper_table_contact")}
    summary = rollout.read_json(args.out / "summary.json")
    if summary["trials"] != len(rows) or summary["successes"] != counts["success"]:
        raise ValueError("Summary and trial counts disagree")
    receipt.update(task="lemon", setting="four_arx_r5", robot=args.robot, condition=args.condition,
                   method=args.method, first=args.first, stop=args.stop, trials=len(rows),
                   successes=counts["success"], lifted=counts["lifted"], bilateral=counts["two_finger_contact"],
                   table_contact=counts["gripper_table_contact"], trained_robots=list(ROBOTS),
                   placements_sha256=placements_sha256, scene_sha256=scene_sha256,
                   trials_sha256=rollout.sha256(args.out / "trials.json"), runner_sha256=rollout.sha256(Path(__file__)))
    rollout.write_json(args.out / "receipt.json", receipt)
    print(args.robot, args.condition, args.method, counts, flush=True)


if __name__ == "__main__":
    main()
