"""Freeze 100 matched, mechanically feasible stack layouts before policy rollouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from native_stack import (
    NativeStackRig, ROBOTS, TABLE_MOUNT, TCP_SITE, initial_pose, known_pose_trial, load, native_model,
    training_reference,
)
from transport import digest, json_write


SEED = 5261202
PER_CAPTURE = (34, 33, 33)
MIN_DISTANCE = .004


def pair(record):
    return np.r_[record["red_spawn_xy_m"], record["green_spawn_xy_m"]]


def candidate_bank(source, capture_names, spare):
    old = load(source / "evaluation" / "placements.json")["placements"]
    candidates = [dict(row, prior_layout=row["id"], key="prior_" + row["id"]) for row in old]
    receipts = load(source / "ours_input" / "receipts.json")
    fitted = np.array([np.r_[row["initial_red_xyz_m"][:2], row["initial_green_xyz_m"][:2]]
                       for row in receipts.values()])
    used = [pair(row) for row in candidates]
    rng = np.random.default_rng(SEED)
    for ep, quota in zip(capture_names, PER_CAPTURE, strict=True):
        folder = source / "replay" / ep
        meta = load(folder / "reconstruction.json")
        red, green = (np.array(meta[key + "_xyz_m"][:2]) for key in ("red", "green"))
        before = sum(row["source_episode"] == ep for row in old)
        remaining = quota + spare - before
        scene_sha = digest(folder / "scene.xml")
        for _ in range(5000):
            if remaining <= 0:
                break
            rp = red + rng.uniform(-.028, .028, 2)
            gp = green + rng.uniform(-.018, .018, 2)
            trial_pair = np.r_[rp, gp]
            min_distance = float(np.linalg.norm(fitted - trial_pair, axis=1).min())
            if min_distance < MIN_DISTANCE or np.linalg.norm(np.asarray(used) - trial_pair, axis=1).min() < MIN_DISTANCE:
                continue
            index = len(candidates)
            candidates.append(dict(index=index, key=f"candidate_{index:03}", source_episode=ep,
                                   source_scene_sha256=scene_sha, red_spawn_xy_m=rp.tolist(),
                                   green_spawn_xy_m=gp.tolist(), nearest_training_pair_mm=1000 * min_distance))
            used.append(trial_pair)
            remaining -= 1
        if remaining > 0:
            raise RuntimeError(f"Could not sample enough independent perturbations for {ep}")
    return candidates


def check_robot_source(job):
    args, name, ep, tcp, candidates = job
    source = args.source / "replay" / ep
    initial = initial_pose(source)
    ref_name, poses = training_reference(args.source, initial)
    mount = TABLE_MOUNT.copy()
    if name == "panda":
        mount += np.asarray(args.panda_mount_shift_mm) / 1000
    model = native_model(source, name, args.menagerie, tcp, mount)
    rig = NativeStackRig(source, name, model)
    ctrl = rig.controller
    ctrl.reference = poses
    target = args.out / "models" / name / ep
    target.mkdir(parents=True, exist_ok=True)
    binary = target / "scene.mjb"
    mujoco.mj_saveModel(model, str(binary), None)
    checks = {}
    try:
        for layout in candidates:
            try:
                trial = known_pose_trial(rig, layout, initial, tcp)
            except (RuntimeError, ValueError) as err:
                checks[layout["key"]] = dict(success=False, error=str(err))
                continue
            row = trial.report(rig)
            warnings = int(trial.data.warning.number.sum())
            checks[layout["key"]] = dict(
                success=bool(row["success"] and warnings == 0),
                red_settled_xyz_m=trial.settled.tolist(),
                green_settled_xyz_m=trial.pose_trace[0][
                    model.joint("green_free").qposadr[0]:model.joint("green_free").qposadr[0] + 3].tolist(),
                lift_mm=row["max_lift_mm"], released_s=row["stable_release_s"],
                tracking_mm=row["max_gripper_tracking_error_mm"], table_contact=row["gripper_table_contact"],
                warnings=warnings)
            ctrl.commanded_joints.pop(id(trial.data), None)
        if ctrl.reset_q is None:
            raise RuntimeError(f"No valid initial pose for {name}/{ep}")
        setup = dict(robot=name, source_episode=ep, source_scene_sha256=digest(source / "scene.xml"),
                     native_model=str(binary.relative_to(args.out)), native_model_sha256=digest(binary),
                     native_nq=model.nq, source_offset_tcp_m=tcp.tolist(), mount_xyz_m=mount.tolist(),
                     initial=initial.tolist(), reset_q=ctrl.reset_q.tolist(), training_reference=ref_name,
                     reference_ik_score=list(ctrl.reference_ik_score), model_tcp_pos_m=model.site(TCP_SITE).pos.tolist(),
                     model_tcp_quat=model.site(TCP_SITE).quat.tolist(), impratio=model.opt.impratio,
                     jaw_torque_range=model.actuator_forcerange[ctrl.gripper].tolist())
        json_write(target / "preflight.json", dict(setup=setup, checks=checks))
        return setup, checks
    finally:
        rig.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "out", "menagerie"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--spare", type=int, default=14)
    parser.add_argument("--panda-mount-shift-mm", type=float, nargs=3, default=(0., 0., 0.))
    args = parser.parse_args()
    receipt = load(args.source / "data_selection.json")
    names = receipt["split"]["test"]
    tcp = np.asarray(load(args.out / "training_tcp_offset.json")["offset_tcp_m"])
    candidates = candidate_bank(args.source, names, args.spare)
    manifest = load(args.source / "ours_input" / "manifest.json")
    assert manifest["held_out"] == names
    tasks = [(args, robot, name, tcp, [row for row in candidates if row["source_episode"] == name])
             for robot in ROBOTS for name in names]
    models, controls = {}, {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for future in as_completed([pool.submit(check_robot_source, task) for task in tasks]):
            setup, checks = future.result()
            robot, ep = setup["robot"], setup["source_episode"]
            models.setdefault(robot, {})[ep] = setup
            controls.setdefault(robot, {}).update(checks)
            print(robot, ep, f"{sum(row['success'] for row in checks.values())}/{len(checks)} controls",
                  "reference IK", setup["reference_ik_score"], flush=True)
    selected = []
    taken = Counter()
    rejected = Counter()
    quotas = dict(zip(names, PER_CAPTURE, strict=True))
    for row in candidates:
        ep, key = row["source_episode"], row["key"]
        if taken[ep] >= quotas[ep]:
            continue
        by_robot = {robot: checks[key] for robot, checks in controls.items()}
        failures = [robot for robot, rec in by_robot.items() if not rec["success"]]
        if failures:
            rejected.update(failures)
            continue
        current = len(selected)
        item = {k: v for k, v in row.items() if k not in ("id", "key", "red_settled_xyz_m", "green_settled_xyz_m")}
        item.update(id=f"stack100_{current:03d}", index=current, control_key=key,
                    initial_by_robot={robot: {field: rec[field] for field in
                        ("red_settled_xyz_m", "green_settled_xyz_m")} for robot, rec in by_robot.items()})
        selected.append(item)
        taken[ep] += 1
    if taken != Counter(quotas):
        raise RuntimeError(f"Insufficient layouts following native feasibility checks: {dict(taken)}")
    document = dict(
        seed=SEED, source_captures=names, per_capture=dict(taken), minimum_pair_distance_m=MIN_DISTANCE,
        source_manifest_sha256=digest(args.source / "ours_input" / "manifest.json"),
        tcp_offset_training_sha256=digest(args.out / "training_tcp_offset.json"),
        prior_layouts_retained=sum("prior_layout" in row for row in selected),
        rejected_controls_by_robot=dict(rejected), placements=selected, native_models=models)
    json_write(args.out / "placements.json", document)
    print(f"Frozen {len(selected)} placements; prior={document['prior_layouts_retained']} rejected={dict(rejected)}", flush=True)


if __name__ == "__main__":
    main()
