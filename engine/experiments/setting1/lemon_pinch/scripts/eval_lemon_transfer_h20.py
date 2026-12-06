"""Run and verify a matched Setting 1 Lemon transfer campaign on H20."""

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace


PAIRED_CODE = Path("/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202")
H20_OUTPUT = Path("/opt/ego2multi/workspace/others")
PAIRED_OUTPUT = H20_OUTPUT / "humanego/paired_settings_20261202"
BENCHMARK = PAIRED_OUTPUT / "lemon_stack_diagnosis_20261203/training_region/lemon"
ROBOTS = ("xarm7", "aloha2", "panda", "ur5e")
METHODS = ("ours", "marker_single")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
CONTROLLERS = ("guard-off", "official")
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
    from settings import BANK_LEMON, CAL, DATA, arm_token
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
        or experiment["embodiment_conditioning"] != "free_gripper_one_hot_v1"
    ):
        raise ValueError("Checkpoint is not paired with the specified Setting 1 manifest")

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
            arm_token(state, mask, "free_gripper")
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
        "placements_sha256": bank_hash, "scene_sha256": scene_hash,
        "initial_configuration_sha256": sha256(reset_file),
        "physics_contacts_enabled": True, "mujoco": mujoco.__version__, "epoch": saved["epoch"],
        "trials_sha256": sha256(out / "trials.json"), "counts": counts,
        "controller_counts": controller_counts,
    }
    write_json(out / "receipt.json", receipt)
    print(receipt, flush=True)


def jobs_for(plan, root):
    for label, controller, robot, method, condition in itertools.product(
        plan["models"], plan["controllers"], plan["robots"], plan["methods"], plan["conditions"],
    ):
        for first in range(0, plan["stop"], plan["shard_size"]):
            stop = min(first + plan["shard_size"], plan["stop"])
            key = (label, controller, robot, method, condition)
            path = root.joinpath(*key, f"{first:03}-{stop:03}")
            yield key, first, stop, path


def read_job(plan, job):
    key, first, stop, path = job
    label, controller, robot, method, condition = key
    receipt = read_json(path / "receipt.json")
    model = plan["models"][label]
    expected = {
        "model": label, "controller": controller, "robot": robot, "method": method,
        "condition": condition, "first": first, "stop": stop,
        "checkpoint_sha256": model["checkpoint_sha256"], "manifest_sha256": model["manifest_sha256"],
        "placements_sha256": plan["placements_sha256"], "scene_sha256": plan["scene_sha256"],
        "physics_contacts_enabled": True,
    }
    if any(receipt[field] != value for field, value in expected.items()):
        raise ValueError(f"Job receipt does not match the campaign plan in {path}")
    trial_file = path / "trials.json"
    if receipt["trials_sha256"] != sha256(trial_file):
        raise ValueError(f"Trial file changed after verification in {path}")
    trials = read_json(trial_file)
    if [trial["trial"] for trial in trials] != list(range(first, stop)):
        raise ValueError(f"Unexpected trial IDs in {path}")
    return trials


def campaign_cells(plan, root):
    cells = {}
    for job in jobs_for(plan, root):
        key, _, _, _ = job
        cells.setdefault(key, []).extend(read_job(plan, job))
    return cells


def write_results(root, plan, cells):
    rows = []
    baseline_label = plan.get("baseline_model", next(iter(plan["models"])))
    for key, trials in cells.items():
        model, controller, robot, method, condition = key
        baseline = cells[(baseline_label, controller, robot, method, condition)]
        counts = {metric: sum(bool(trial[metric]) for trial in trials) for metric in METRICS}
        paired = {"won_vs_first_model": 0, "lost_vs_first_model": 0}
        for prior, trial in zip(baseline, trials, strict=True):
            if prior["initial_xy_m"] != trial["initial_xy_m"]:
                raise ValueError(f"Paired placements differ in {key}")
            paired["won_vs_first_model"] += trial["success"] and not prior["success"]
            paired["lost_vs_first_model"] += prior["success"] and not trial["success"]
        rows.append(dict(
            model=model, controller=controller, robot=robot, method=method, condition=condition,
            trials=len(trials), **counts, **paired,
        ))

    pooled = {}
    fields_to_sum = ("trials", *METRICS, "won_vs_first_model", "lost_vs_first_model")
    for row in rows:
        dimensions = {name: row[name] for name in ("model", "controller", "method", "condition")}
        key = tuple(dimensions.values())
        entry = pooled.setdefault(key, dict(dimensions, **dict.fromkeys(fields_to_sum, 0)))
        for name in fields_to_sum:
            entry[name] += row[name]
    write_json(root / "results.json", dict(plan=plan, cells=rows, pooled=list(pooled.values())))
    for name, table in (("per_body.csv", rows), ("pooled.csv", list(pooled.values()))):
        temp = root / f".{name}.{os.getpid()}.partial"
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
        temp.replace(root / name)


def aggregate(root):
    plan = read_json(root / "plan.json")
    write_results(root, plan, campaign_cells(plan, root))


def compare(args):
    baseline = args.baseline.resolve(strict=True)
    updated = args.updated.resolve(strict=True)
    old_plan = read_json(baseline / "plan.json")
    new_plan = read_json(updated / "plan.json")
    matched = (
        "robots", "methods", "conditions", "controllers", "shard_size", "stop",
        "placements_sha256", "scene_sha256",
    )
    if any(old_plan[key] != new_plan[key] for key in matched):
        raise ValueError("Independent campaigns used different placement, evaluation, or shard settings")
    if len(old_plan["models"]) != 1 or len(new_plan["models"]) != 1:
        raise ValueError("Cross-campaign comparison requires one checkpoint in each campaign")
    if old_plan["models"].keys() & new_plan["models"].keys():
        raise ValueError("Give the baseline and updated checkpoints different model labels")
    cells = campaign_cells(old_plan, baseline) | campaign_cells(new_plan, updated)
    root = output_root(args.output)
    if root in (baseline, updated):
        raise ValueError("The comparison requires its own output folder")
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(old_plan, models=old_plan["models"] | new_plan["models"],
                comparison_sources=[str(baseline), str(updated)])
    write_results(root, plan, cells)


def campaign(args):
    _, bank_hash, scene_hash = benchmark_inputs()
    if not 0 < args.stop <= 100 or not 0 < args.shard_size <= 100 or args.slots_per_gpu <= 0:
        raise ValueError("Invalid campaign placement range or worker count")
    if len(set(args.gpus)) != len(args.gpus):
        raise ValueError("GPU IDs may only be listed once")
    script = Path(__file__).resolve()
    root = output_root(args.output)
    root.mkdir(parents=True, exist_ok=True)
    models = {}
    for label, checkpoint_name, manifest_name in args.model:
        if not label.isascii() or not label.replace("-", "").replace("_", "").isalnum() or label in models:
            raise ValueError(f"Invalid or duplicate model label {label!r}")
        checkpoint = Path(checkpoint_name).resolve(strict=True)
        manifest = Path(manifest_name).resolve(strict=True)
        models[label] = {
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "manifest": str(manifest), "manifest_sha256": sha256(manifest),
        }
    plan = {
        "models": models, "baseline_model": next(iter(models)),
        "robots": args.robots, "methods": args.methods, "conditions": args.conditions,
        "controllers": args.controllers, "shard_size": args.shard_size, "stop": args.stop,
        "placements_sha256": bank_hash, "scene_sha256": scene_hash,
    }
    jobs = list(jobs_for(plan, root))
    if len({job[3] for job in jobs}) != len(jobs):
        raise ValueError("Campaign job selectors include duplicate values")
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "plan.json"
        if plan_path.is_file():
            existing = read_json(plan_path)
            existing.setdefault("baseline_model", next(iter(existing["models"])))
            if existing != plan:
                raise ValueError("The output directory already contains a different campaign")
        write_json(plan_path, plan)
        run_jobs(args, root, script, plan, jobs)
        aggregate(root)


def run_jobs(args, root, script, plan, jobs):
    pending = []
    done = 0
    for job in jobs:
        path = job[3]
        if (path / "receipt.json").is_file():
            read_job(plan, job)
            done += 1
        else:
            pending.append(job)

    workers = {gpu: [] for gpu in args.gpus}
    failed = {}
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    while pending or any(workers.values()):
        for gpu, live in workers.items():
            for process, job, name in live[:]:
                status = process.poll()
                if status is None:
                    continue
                live.remove((process, job, name))
                if status:
                    failed[name] = status
                else:
                    read_job(plan, job)
                    done += 1

        while pending:
            gpu = min(workers, key=lambda candidate: len(workers[candidate]))
            if len(workers[gpu]) >= args.slots_per_gpu:
                break
            job = pending.pop(0)
            key, first, stop, path = job
            label, controller, robot, method, condition = key
            name = ".".join((*key, f"{first:03}-{stop:03}"))
            if path.exists():
                path.rename(path.with_name(f"{path.name}.incomplete-{time.time_ns()}"))
            model = plan["models"][label]
            command = [
                sys.executable, str(PAIRED_CODE / "env_run.py"), "lemon", str(gpu),
                str(script), "cell", "--output", str(path), "--model", label,
                "--checkpoint", model["checkpoint"], "--manifest", model["manifest"],
                "--controller", controller, "--robot", robot, "--method", method,
                "--condition", condition, "--first", str(first), "--stop", str(stop),
            ]
            with (logs / f"{name}.log").open("a") as stream:
                process = subprocess.Popen(
                    command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                )
            workers[gpu].append((process, job, name))
        progress = {
            "complete": done, "total": len(jobs), "pending": len(pending),
            "running": {gpu: len(live) for gpu, live in workers.items()}, "failed": failed,
        }
        write_json(root / "progress.json", progress)
        if pending or any(workers.values()):
            time.sleep(3)
    if failed:
        raise RuntimeError(f"{len(failed)} evaluation workers failed. See {logs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    one = actions.add_parser("cell")
    one.set_defaults(action=evaluate)
    one.add_argument("--model", required=True)
    for field in ("output", "checkpoint", "manifest"):
        one.add_argument(f"--{field}", type=Path, required=True)
    one.add_argument("--robot", choices=ROBOTS, required=True)
    one.add_argument("--method", choices=METHODS, required=True)
    one.add_argument("--condition", choices=CONDITIONS, required=True)
    one.add_argument("--controller", choices=CONTROLLERS, default="guard-off")
    one.add_argument("--first", type=int, default=0)
    one.add_argument("--stop", type=int, default=100)

    all_cells = actions.add_parser("campaign")
    all_cells.set_defaults(action=campaign)
    all_cells.add_argument("--model", nargs=3, action="append", required=True,
                           metavar=("LABEL", "CHECKPOINT", "MANIFEST"))
    all_cells.add_argument("--output", type=Path, required=True)
    all_cells.add_argument("--gpus", nargs="+", type=int, required=True)
    all_cells.add_argument("--slots-per-gpu", type=int, default=2)
    all_cells.add_argument("--robots", nargs="+", choices=ROBOTS, default=list(ROBOTS))
    all_cells.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    all_cells.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    all_cells.add_argument("--controllers", nargs="+", choices=CONTROLLERS, default=["guard-off"])
    all_cells.add_argument("--shard-size", type=int, default=100)
    all_cells.add_argument("--stop", type=int, default=100)

    collect = actions.add_parser("aggregate")
    collect.add_argument("--output", type=Path, required=True)
    collect.set_defaults(action=lambda args: aggregate(output_root(args.output)))

    pair = actions.add_parser("compare")
    for field in ("baseline", "updated", "output"):
        pair.add_argument(f"--{field}", type=Path, required=True)
    pair.set_defaults(action=compare)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
