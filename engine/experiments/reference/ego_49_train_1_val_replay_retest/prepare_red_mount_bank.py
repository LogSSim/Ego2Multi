"""Prepare the calibrated R5 geometry with the original Red object layouts."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from prepare_red_reset import target_pose
from replay_native import OUT, options_for, red_case, replay_actions, result
from scan_r5_mount import known_pose_at_start, recorded_start, set_aligned_start, source_folder
from select49 import read, sha, write
from setting2000 import MENAGERIE, OUT as ORIGINAL

SETUP = OUT / "red_mount_setup"


def build():
    options, bank = options_for("red", "arx_r5")
    import native_red as module

    calibration = read(OUT / "r5_mount_calibration.json")
    if calibration["placement_bank_sha256"] != sha(bank):
        raise ValueError("Calibration used a different Red placement bank")
    selected = calibration["selected"]
    module.TABLE_MOUNT = np.asarray(selected["mount_xyz_m"])
    module.MOUNT_YAW_DEG = selected["mount_yaw_deg"]
    offset = read(options["--geometry"])["offset_m"]
    cases = read(bank)["placements"]
    sources = {}
    for case in cases:
        sources.setdefault(case["source_episode"], case)
    seed = np.asarray(next(row["reset_q"] for row in selected["training_controls"] if row["success"]))
    anchors = read(OUT / "red_reset" / "arx_r5.json")["sources"]
    setups = {}
    SETUP.mkdir(parents=True, exist_ok=True)
    for name, case in sources.items():
        folder = source_folder(name)
        reference = red_case("arx_r5", case["index"], options, bank)
        try:
            original = reference.reset()
            body_centers = np.r_[original.settled, original.data.body("bowl_body").xpos]
        finally:
            reference.rig.close()
        rig = module.NativeRedRig(folder, "arx_r5", MENAGERIE, offset)
        rig.set_scene(case["red_spawn_xy_m"], case["bowl_spawn_xy_m"])
        desired = recorded_start(folder)
        anchor = np.asarray(anchors[name]["initial"])
        try:
            for fraction in (1., .9, .8, .7, .6, .5, 0.):
                target = target_pose(anchor, desired[:3, 3], desired[:3, :3], fraction, fraction)
                try:
                    set_aligned_start(rig, target, seed)
                    trial = module.BlockTrial(rig, case["index"], target)
                except ValueError:
                    continue
                actual = rig.hand_pose(trial.data)
                pos_error = np.linalg.norm(actual[:3, 3] - target[:3, 3])
                if pos_error > .015 or trial.data.warning.number.any():
                    continue
                np.testing.assert_allclose(np.r_[trial.settled, trial.data.body("bowl_body").xpos],
                                           body_centers, atol=1e-9, rtol=0)
                binary = SETUP / (name + ".mjb")
                mujoco.mj_saveModel(rig.model, str(binary), None)
                setups[name] = dict(model=str(binary), model_sha256=sha(binary), initial=target.tolist(),
                                    matched_fraction=fraction, reset_q=rig.controller.reset_q.tolist(),
                                    initial_source_scene_sha256=sha(folder / "scene.xml"),
                                    actual_error_to_free_mm=float(1000 * np.linalg.norm(actual[:3, 3] - desired[:3, 3])),
                                    actual_error_to_free_deg=float(np.degrees(Rotation.from_matrix(
                                        desired[:3, :3].T @ actual[:3, :3]).magnitude())))
                print(name, setups[name]["actual_error_to_free_mm"], setups[name]["actual_error_to_free_deg"], flush=True)
                break
            else:
                raise RuntimeError(f"Could not prepare a collision-free R5 start for {name} after moving the base")
        finally:
            rig.close()
    write(SETUP / "arx_r5.json", dict(placements_sha256=sha(bank), sources=setups, mount=selected,
                                      calibration_sha256=sha(OUT / "r5_mount_calibration.json")))


def replay(first, stop):
    options, bank = options_for("red", "arx_r5")
    import native_red as module

    current = read(SETUP / "arx_r5.json")
    offset = read(options["--geometry"])["offset_m"]
    placements = read(bank)["placements"]
    virtual = ORIGINAL / "virtual/final/red/ours/fixed"
    truths = {row["trial"]: row for file in virtual.glob("*/trials.json") for row in read(file)}
    rows = []
    for index in range(first, stop):
        case = placements[index]
        name = case["source_episode"]
        config = current["sources"][name]
        rig = module.NativeRedRig(source_folder(name), "arx_r5", MENAGERIE, offset,
                                  model_path=Path(config["model"]), reset_q=np.asarray(config["reset_q"]))
        try:
            rig.set_scene(case["red_spawn_xy_m"], case["bowl_spawn_xy_m"])
            start = np.asarray(config["initial"])
            truth = truths[index]
            trial = module.BlockTrial(rig, index, start)
            np.testing.assert_allclose(trial.settled, truth["reset"]["red_initial_xyz_m"], atol=1e-9, rtol=0)
            played = None
            if truth["success"]:
                base = (index // 20) * 20
                trace = virtual / f"{base:03d}-{base+20:03d}" / (case["id"] + ".npz")
                with np.load(trace, allow_pickle=False) as data:
                    played = replay_actions(rig, trial, data["commands"])
            reference = known_pose_at_start(module, rig, start)
            rows.append(dict(trial=index, reference=result(reference, rig),
                             playback=None if played is None else result(played, rig)))
        finally:
            rig.close()
    destination = OUT / "red_mount_replay"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / f"{first:03d}.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range", nargs=2, type=int)
    options = parser.parse_args()
    if options.range:
        replay(*options.range)
    else:
        build()
