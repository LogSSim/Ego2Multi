"""Load a Setting 2 model on the frozen native Lemon rollout bank."""

import hashlib
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace


H20_OUTPUT = Path("/opt/ego2multi/workspace/others")
BENCHMARK = H20_OUTPUT / "humanego/paired_settings_20261202/lemon_stack_diagnosis_20261203/training_region/lemon"
METRICS = ("success", "lifted", "two_finger_contact", "gripper_table_contact", "calibrated")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark_inputs():
    bank = BENCHMARK / "lemon100.json"
    receipt = read_json(BENCHMARK / "reference.json")
    reference = read_json(bank)
    bank_hash = sha256(bank)
    scene_hash = sha256(BENCHMARK / "scene/scene.xml")
    positions = reference["positions_m"]
    if (
        not receipt["passed"]
        or bank_hash != receipt["placements_sha256"]
        or scene_hash != reference["scene_xml_sha256"]
        or len(positions) != 100
    ):
        raise ValueError("The scene or placement bank differs from the final H20 Lemon benchmark")
    return reference, bank_hash, scene_hash


def output_root(path):
    root = path.resolve()
    if not root.is_relative_to(H20_OUTPUT) or root == H20_OUTPUT:
        raise ValueError("Campaign outputs must be below /opt/ego2multi/workspace/others")
    return root


def evaluate(args):
    import cv2
    import mujoco
    import numpy as np
    import torch

    from eval_camera_mix import SOLVER_BATCH, FixedBatchVelocity, evaluate_cell
    from eval_embodiment import make_env
    from eval_graph import attach
    from eval_pair import lemon_observe
    from native_lemon49 import apply_native_grip
    from setting49 import MENAGERIE
    from settings import BANK_LEMON, CAL, DATA
    from two_view_policy import TwoHeadMarkerICT

    reference, bank_hash, scene_hash = benchmark_inputs()
    original = read_json(BANK_LEMON)
    positions = np.asarray(reference["positions_m"])
    np.testing.assert_array_equal(positions, original["positions_m"])
    if not 0 <= args.first < args.stop <= len(positions):
        raise ValueError("The requested shard is outside the 100 held-out placements")

    manifest = args.manifest.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    manifest_hash = sha256(manifest)
    checkpoint_hash = sha256(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    experiment = saved["experiment"]
    if (
        experiment["data_manifest_sha256"] != manifest_hash
        or experiment["embodiment_conditioning"] != args.embodiment_conditioning
        or experiment["action_representation"] != args.action_representation
    ):
        raise ValueError("Checkpoint is not paired with the specified Setting 2 manifest")

    reset_file = DATA / "lemon/frozen_resets" / f"{args.robot}.json"
    reset = read_json(reset_file)
    if reset["placements_sha256"] != sha256(BANK_LEMON):
        raise ValueError(f"Unexpected frozen reset for {args.robot}")
    out = output_root(args.output)
    out.mkdir(parents=True)
    os.chdir(out)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    config = SimpleNamespace(**saved["cfg"])
    network = TwoHeadMarkerICT(config).to(config.device).eval()
    network.load_state_dict(saved["model"], strict=True)
    wrapper = FixedBatchVelocity(network).eval()
    attach(wrapper)

    dual = args.method == "ours"
    mode = "dual_axis" if dual else "single_axis"
    env = make_env(BENCHMARK / "scene", CAL, MENAGERIE, args.robot, None, mode)
    try:
        controller = env.controller
        controller.reference = ()
        controller.reset_q = np.asarray(reset["arm_joints"])
        apply_native_grip(env, args.robot)
        if env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError("Physical contacts must be enabled")
        if args.controller == "guard-off":
            def unguarded(start, target, goal, rotation, limit, actual, jaw_preset):
                return np.clip(target - start, -limit, limit)

            controller.avoid_table = unguarded

        env.arm_conditioning = False
        original_tokens = env.tokens

        def tokens(*values):
            state, mask, uv = original_tokens(*values)
            args.arm_token(state, mask, args.robot)
            return state, mask, uv

        env.tokens = tokens
        if dual:
            env.observe = MethodType(lemon_observe, env)
        summary = evaluate_cell(
            env, wrapper, config, saved["stats"], np.asarray(reset["initial_tcp"]),
            positions[args.first:args.stop], "fix_right" if dual else "fix",
            args.condition, out, SOLVER_BATCH, first_trial=args.first,
        )
        controller_counts = {
            "ik_calls": controller.ik_calls,
            "ik_misses": controller.ik_misses,
            "joint_rate_limits": controller.rate_limited,
            "table_lifts": controller.table_lifts,
            "table_shortened": controller.table_shortened,
        }
    finally:
        env.close()

    trials = read_json(out / "trials.json")
    if list(range(args.first, args.stop)) != [row["trial"] for row in trials]:
        raise ValueError("Unexpected trial IDs in evaluator output")
    np.testing.assert_array_equal([row["initial_xy_m"] for row in trials], positions[args.first:args.stop])
    counts = {metric: sum(bool(row[metric]) for row in trials) for metric in METRICS}
    if counts["success"] != summary["successes"]:
        raise ValueError("Trial and evaluator success totals disagree")
    receipt = {
        "model": args.model, "controller": args.controller, "robot": args.robot,
        "method": args.method, "condition": args.condition, "first": args.first, "stop": args.stop,
        "checkpoint_sha256": checkpoint_hash, "manifest_sha256": manifest_hash,
        "embodiment_conditioning": args.embodiment_conditioning, "action_representation": args.action_representation,
        "placements_sha256": bank_hash, "scene_sha256": scene_hash,
        "initial_configuration_sha256": sha256(reset_file),
        "physics_contacts_enabled": True, "mujoco": mujoco.__version__, "epoch": saved["epoch"],
        "trials_sha256": sha256(out / "trials.json"), "counts": counts,
        "controller_counts": controller_counts,
    }
    write_json(out / "receipt.json", receipt)
    print(receipt, flush=True)
