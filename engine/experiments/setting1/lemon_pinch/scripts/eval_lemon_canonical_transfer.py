"""Evaluate a Setting 1 Lemon pinch-center policy on the frozen paired robots."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired


PINCH_SCHEMA = "pinch_center_marker_v1"
MODEL_MODES = {
    "pinch-direct": (PINCH_SCHEMA, "direct"),
    "pinch-adapted": (PINCH_SCHEMA, "early"),
    "tcp-direct": ("tcp", "direct"),
    "tcp-adapted": ("tcp", "early"),
}


def wait_for_prior_control_workers(root):
    """Let separately launched baseline shards finish before resuming their output paths."""
    workers = root.parent / "tcp_fill_workers.json"
    if not workers.is_file():
        return
    deadline = time.monotonic() + 600
    for worker in paired.read_json(workers):
        destination = root / worker["relative_output"]
        command = Path(f"/proc/{int(worker['pid'])}/cmdline")
        while not (destination / "receipt.json").is_file():
            try:
                running = str(destination).encode() in command.read_bytes().split(b"\0")
            except FileNotFoundError:
                running = False
            if not running:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Baseline worker is still writing {destination}")
            time.sleep(3)


def native_early_trial(profile, wait_release):
    from embodiment_waypoints import StablePinch
    import eval_lemon_xarm_early_adapter as early

    original_late_factory = early.LATE_TRIAL_FACTORY

    def late_for_profile(hold_carry):
        late_trial = original_late_factory(hold_carry)

        class NativeGrasp(late_trial):
            def __init__(self, env, *args):
                super().__init__(env, *args)
                self.profile = profile

            def start_pinch(self, env):
                if profile.jaw_target is not None:
                    super().start_pinch(env)
                else:
                    self.gate = StablePinch(env, self.data.time)
                    self.ramp_s = 0.
                    self.enter("pinch")

        return NativeGrasp

    with patch.object(early, "LATE_TRIAL_FACTORY", late_for_profile):
        return early.early_trial_class(hold_carry=True, wait_release=wait_release)


def run(args):
    import numpy as np
    import torch
    import eval_camera_mix
    from embodiment_scene import LEMON_OFFSET_TCP_M
    from embodiment_waypoints import FORCE_HOLD_S, NORMAL_FORCE_N, WaypointProfile
    from setting49 import LEMON_PARENT

    canonical = args.representation == PINCH_SCHEMA
    if canonical:
        from lemon_canonical_pinch import canonicalize_hand_pose, pinch_targets_to_tcp, representation

    adapted = args.execution == "early"
    profile_file = LEMON_PARENT / "waypoint_profiles.json"
    profile = WaypointProfile(**paired.read_json(profile_file)[args.robot])
    native_offset = np.asarray(LEMON_OFFSET_TCP_M)
    source_hash = paired.sha256(Path(__file__).resolve())
    checkpoint = args.checkpoint.resolve(strict=True)
    manifest_file = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    manifest = paired.read_json(manifest_file)
    representation_metadata = manifest.get("action_representation")
    if canonical:
        if representation_metadata != representation():
            raise ValueError("Manifest does not match the pinch-center input/output contract")
        np.testing.assert_array_equal(representation_metadata["native_tcp_to_pinch_m"][args.robot], native_offset)
    elif representation_metadata is not None:
        raise ValueError("A pinch-center checkpoint requires the native TCP decode")
    official_evaluate = eval_camera_mix.evaluate_cell

    def execute(env, model, config, stats, initial, xy, layout, condition, out, batch, *, first_trial=0):
        official_observe = env.observe
        official_tokens = env.tokens
        official_predict = env.predict_group

        def tokens(observing_trial, board_from_world, hand, grasp, objects, valid, cameras, view, mean, std):
            if adapted and valid[1]:
                observing_trial.observe_estimate(objects[1])
            if canonical:
                hand = canonicalize_hand_pose(hand, native_offset)
            return official_tokens(board_from_world, hand, grasp, objects, valid, cameras, view, mean, std)

        def observe(trial, mean, std):
            if adapted:
                trial.observe_estimate(None)

            def observe_tokens(*values):
                return tokens(trial, *values)

            with patch.object(env, "tokens", observe_tokens):
                return official_observe(trial, mean, std)

        def predict(model, trials, rig, config, mean, std, device):
            centers, rotations, grasps = official_predict(model, trials, rig, config, mean, std, device)
            tcp = pinch_targets_to_tcp(centers, rotations, native_offset) if canonical else centers
            if adapted:
                for trial, grasp, point, rotation in zip(trials, grasps, tcp, rotations, strict=True):
                    trial.record_forecast(grasp, point, rotation, trial.world_from_board)
            return tcp, rotations, grasps

        options = {"first_trial": first_trial}
        if adapted:
            options["trial_type"] = native_early_trial(profile, not args.no_release_wait)
        with patch.object(env, "observe", observe), patch.object(env, "predict_group", predict):
            summary = official_evaluate(env, model, config, stats, initial, xy, layout, condition, out, batch,
                                        **options)
        rows = paired.read_json(out / "trials.json")
        attempts = [row["adapter_attempt"] for row in rows if row.get("adapter_attempt") is not None]
        paired.write_json(out / "canonical_transfer.json", {
            "source_sha256": source_hash, "checkpoint_path": str(checkpoint), "manifest_path": str(manifest_file),
            "declared_representation": args.representation, "training_representation": representation_metadata,
            "native_tcp_to_pinch_m": native_offset.tolist(), "execution": args.execution,
            "native_profile": asdict(profile), "native_profile_sha256": paired.sha256(profile_file),
            "camera_layout": layout, "condition": condition, "physics_contacts_enabled": True,
            "episode_limit_s": 14, "first": first_trial, "stop": first_trial + len(rows),
            "early_triggers": sum(a.get("forecast_lead_frames", 0) > 0 for a in attempts),
            "grasp_attempts": len(attempts),
            "verified_pinch": sum("force_verified_frame" in a for a in attempts),
            "release_pose_wait": bool(adapted and not args.no_release_wait),
            "force_threshold_n": NORMAL_FORCE_N if adapted else None,
            "force_hold_s": FORCE_HOLD_S if adapted else None,
        })
        return summary

    original_load = torch.load

    def checked_load(file, *options, **kwargs):
        saved = original_load(file, *options, **kwargs)
        if isinstance(file, (Path, str)) and Path(file).resolve() == checkpoint:
            if saved["experiment"].get("action_representation") != representation_metadata:
                raise ValueError("Checkpoint action representation differs from its manifest")
        return saved

    with patch.object(eval_camera_mix, "evaluate_cell", execute), patch.object(torch, "load", checked_load):
        paired.evaluate(args)
    receipt_path = output / "receipt.json"
    receipt = paired.read_json(receipt_path)
    receipt.update(
        representation=args.representation, execution=args.execution,
        canonical_transfer_sha256=paired.sha256(output / "canonical_transfer.json"),
    )
    paired.write_json(receipt_path, receipt)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("campaign", "aggregate", "compare"):
        original_run_jobs = paired.run_jobs
        runner = Path(__file__).resolve()

        def run_jobs(args, root, _script, plan, jobs):
            if plan["models"].keys() - MODEL_MODES.keys():
                raise ValueError(f"Model labels must select a mode: {', '.join(MODEL_MODES)}")
            if "tcp-direct" in plan["models"]:
                wait_for_prior_control_workers(root)
            return original_run_jobs(args, root, runner, plan, jobs)

        with patch.object(paired, "run_jobs", run_jobs):
            paired.main()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--robot", choices=paired.ROBOTS, required=True)
    parser.add_argument("--method", choices=paired.METHODS, default="ours")
    parser.add_argument("--condition", choices=paired.CONDITIONS, default="fixed")
    parser.add_argument("--controller", choices=paired.CONTROLLERS, default="guard-off")
    parser.add_argument("--execution", choices=("direct", "early"))
    parser.add_argument("--representation", choices=(PINCH_SCHEMA, "tcp"))
    parser.add_argument("--model", default="pinch-direct")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--no-release-wait", action="store_true")
    argv = sys.argv[1:]
    args = parser.parse_args(argv[1:] if argv[:1] == ["cell"] else argv)
    representation, execution = MODEL_MODES.get(args.model, MODEL_MODES["pinch-direct"])
    args.representation = args.representation or representation
    args.execution = args.execution or execution
    run(args)


if __name__ == "__main__":
    main()
