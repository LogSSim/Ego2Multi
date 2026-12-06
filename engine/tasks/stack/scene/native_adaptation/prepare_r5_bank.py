"""Qualify the official R5-based model on the frozen Stack Blocks test placements."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from arx_r5 import register
from native_stack import NativeStackRig, TABLE_MOUNT, initial_pose, known_pose_trial, load, native_model, training_reference
from transport import digest, json_write


def check_episode(job):
    args, episode, cases, root, delta = job
    register(args.assets)
    folder = args.source / "replay" / episode
    initial = initial_pose(folder)
    ref_name, reference = training_reference(args.source, initial)
    offset = np.asarray(load(args.tcp)["offset_tcp_m"])
    mount = TABLE_MOUNT + delta
    model = native_model(folder, "arx_r5", args.assets, offset, mount)
    rig = NativeStackRig(folder, "arx_r5", model)
    rig.controller.reference = reference
    outcomes = {}
    for case in cases:
        try:
            trial = known_pose_trial(rig, case, initial, offset)
        except (ValueError, RuntimeError) as error:
            outcomes[case["id"]] = dict(success=False, error=str(error))
            continue
        report = trial.report(rig)
        green = model.joint("green_free").qposadr.item()
        pose = np.asarray(trial.pose_trace[0])
        outcomes[case["id"]] = dict(
            success=bool(report["success"] and not trial.data.warning.number.any()),
            lifted=report["lifted"], max_lift_mm=report["max_lift_mm"],
            stable_release_s=report["stable_release_s"],
            tracking_mm=report["max_gripper_tracking_error_mm"],
            table_contact=report["gripper_table_contact"],
            red_settled_xyz_m=trial.settled.tolist(), green_settled_xyz_m=pose[green:green + 3].tolist(),
        )
        rig.controller.commanded_joints.pop(id(trial.data), None)
    rig.close()
    print(episode, delta.tolist(), sum(r["success"] for r in outcomes.values()), "/", len(outcomes),
          next((r for r in outcomes.values() if not r["success"]), ""), flush=True)
    if root is None:
        return episode, None, outcomes
    if rig.controller.reset_q is None:
        raise ValueError(f"No reachable R5 reset: {episode}")
    destination = root / "models" / "arx_r5" / episode
    destination.mkdir(parents=True, exist_ok=True)
    binary = destination / "scene.mjb"
    mujoco.mj_saveModel(model, str(binary), None)
    desc = dict(
        robot="arx_r5", source_episode=episode, source_scene_sha256=digest(folder / "scene.xml"),
        native_model=str(binary.relative_to(root)), native_model_sha256=digest(binary), native_nq=model.nq,
        initial=initial.tolist(), reset_q=rig.controller.reset_q.tolist(),
        reference_ik_score=list(rig.controller.reference_ik_score), training_reference=ref_name,
        mount_xyz_m=mount.tolist(), source_offset_tcp_m=offset.tolist(),
    )
    json_write(destination / "preflight.json", dict(model=desc, outcomes=outcomes))
    return episode, desc, outcomes


def run_pool(jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        yield from (future.result() for future in as_completed(pool.submit(check_episode, job) for job in jobs))


def probe(args):
    selection = load(args.source / "data_selection.json")["split"]["train"]
    episodes = (selection[0], selection[3], selection[5], selection[-1])
    shifts = np.array([[-50, 70, 140], [-40, 80, 170], [80, 60, 140], [0, 80, 130],
                       [-120, 0, 170], [0, 50, 160], [55, 65, 180], [-65, 80, 200],
                       [-90, 35, 150], [-100, 130, 190]], dtype=float) / 1000
    results = []
    for shift in shifts:
        jobs = []
        for episode in episodes:
            report = load(args.source / "replay" / episode / "reconstruction.json")
            red, green = (np.asarray(report[key + "_xyz_m"][:2]) for key in ("red", "green"))
            cases = [dict(id=f"{episode}_{i}", index=i, red_spawn_xy_m=red + delta[:2],
                          green_spawn_xy_m=green + delta[2:])
                     for i, delta in enumerate(np.array([[0, 0, 0, 0], [19, -15, 10, -12],
                                                       [-19, 15, -10, 12]], dtype=float) / 1000)]
            jobs.append((args, episode, cases, None, shift))
        cases = {case: row for _, _, results_by_episode in run_pool(jobs, len(episodes))
                 for case, row in results_by_episode.items()}
        outcomes = dict(delta_m=shift.tolist(), successes=sum(r["success"] for r in cases.values()),
                        trials=len(cases), results=cases)
        results.append(outcomes)
        if outcomes["successes"] == outcomes["trials"]:
            break
    chosen = max(results, key=lambda r: r["successes"])
    json_write(args.out / "mount_probe.json", dict(chosen_delta_m=chosen["delta_m"], probes=results,
                                                   fit_source_captures=episodes))
    if not chosen["successes"]:
        raise RuntimeError("The R5 could not complete a known-pose stack in the mounting probes")


def bank(args):
    probe_record = load(args.out / "mount_probe.json")
    delta = np.asarray(probe_record["chosen_delta_m"])
    assert set(probe_record["fit_source_captures"]).isdisjoint(load(args.prior)["source_captures"])
    original = load(args.prior)
    cases = original["placements"]
    jobs = [(args, ep, [case for case in cases if case["source_episode"] == ep], args.out, delta)
            for ep in original["source_captures"]]
    models, checked = {}, {}
    for ep, model, outcomes in run_pool(jobs, len(jobs)):
        models[ep] = model
        checked.update(outcomes)
    success = sum(row["success"] for row in checked.values())
    assert len(checked) == len(cases) == 100
    json_write(args.out / "model_verification.json",
               dict(known_pose_successes=success, layouts=100, mount_probe=probe_record,
                    asset_provenance=load(args.assets / "model_provenance.json")))
    if any("red_settled_xyz_m" not in row for row in checked.values()):
        raise RuntimeError("The R5 could not initialize one or more held-out placements")
    for case in cases:
        row = checked[case["id"]]
        case["initial_by_robot"]["arx_r5"] = {k: row[k] for k in ("red_settled_xyz_m", "green_settled_xyz_m")}
    json_write(args.out / "placements.json", dict(original, native_models={"arx_r5": models},
                                                 parent_placements_sha256=digest(args.prior)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "bank"))
    for key in ("source", "prior", "assets", "tcp", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    {"probe": probe, "bank": bank}[args.stage](args)
