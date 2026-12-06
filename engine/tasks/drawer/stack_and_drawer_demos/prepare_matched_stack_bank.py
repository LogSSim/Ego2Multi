"""Compile native assets for the wider support on the original Stack Blocks layout bank."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from prepare_new_capture_batch import read, sha, write


def check_source(previous, current, setup):
    if sha(previous / "scene.xml") != setup["source_scene_sha256"]:
        raise ValueError(f"Prior model source differs for {previous.name}")
    original = read(previous / "reconstruction.json")
    resized = read(current / "reconstruction.json")
    for field in ("red_xyz_m", "green_xyz_m", "yaw_rad", "gripper_profile", "fixture_scene_sha256"):
        if original[field] != resized[field]:
            raise ValueError(f"The original reset field {field} changed for {current.name}")
    return resized["dimensions"]


def native_asset(job):
    from native_stack import NativeStackRig, TCP_SITE, create_trial, native_model

    args, robot, name, baseline, cases = job
    scene = args.source / "replay" / name
    old_scene = args.previous_source / "replay" / name
    dimensions = check_source(old_scene, scene, baseline)
    base = dimensions["edge_m"]
    target_size = [dimensions["green_edge_xy_m"], dimensions["green_edge_xy_m"], base]
    offset = np.asarray(baseline["source_offset_tcp_m"])
    mount = np.asarray(baseline["mount_xyz_m"])
    model = native_model(scene, robot, args.menagerie, offset, mount)
    if model.nq != baseline["native_nq"]:
        raise ValueError(f"Native joint layout changed for {robot}/{name}")
    np.testing.assert_allclose(model.site(TCP_SITE).pos, baseline["model_tcp_pos_m"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(model.site(TCP_SITE).quat, baseline["model_tcp_quat"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(model.geom("red_cube").size * 2, [base] * 3, atol=1e-9, rtol=0)
    np.testing.assert_allclose(model.geom("green_cube").size * 2, target_size, atol=1e-9, rtol=0)

    relative = Path(baseline["native_model"])
    binary = args.out / relative
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.parent.resolve().is_relative_to(args.out.resolve()):
        raise ValueError(f"Native model must be stored inside {args.out}")
    partial = binary.with_suffix(".partial.mjb")
    mujoco.mj_saveModel(model, str(partial), None)
    partial.replace(binary)
    setup = dict(baseline, source_scene_sha256=sha(scene / "scene.xml"), native_model_sha256=sha(binary))
    rig = NativeStackRig(scene, robot, model)
    rig.controller.reset_q = np.asarray(baseline["reset_q"])
    rig.controller.reference_ik_score = baseline["reference_ik_score"]
    initial = np.asarray(baseline["initial"])
    poses = {}
    try:
        for case in cases:
            trial = create_trial(rig, case, initial)
            if trial.data.warning.number.any():
                raise RuntimeError(f"MuJoCo warning during reset for {robot}/{case['id']}")
            poses[case["id"]] = dict(red_settled_xyz_m=trial.settled.tolist(),
                                     green_settled_xyz_m=trial.data.body("green_body").xpos.tolist())
            rig.controller.commanded_joints.pop(id(trial.data), None)
    finally:
        rig.close()
    return robot, name, setup, poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous-source", "previous-bank", "out", "menagerie"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    bank_file = args.previous_bank / "placements.json"
    bank = read(bank_file)
    cases = {row["id"]: row for row in bank["placements"]}
    sources = bank["source_captures"]
    manifest_path = args.source / "ours_input" / "manifest.json"
    split = read(args.source / "data_selection.json")["split"]
    if len(cases) != 100 or sources != split["test"] or sources != read(manifest_path)["held_out"]:
        raise ValueError("The original 100 Stack Blocks placements must use the same held-out captures")
    if set(sources) & set(split["train"]):
        raise ValueError("The original layout bank overlaps the training capture split")
    jobs = [(args, robot, name, setup, [row for row in cases.values() if row["source_episode"] == name])
            for robot, models in bank["native_models"].items() for name, setup in models.items()]
    largest_change = 0.
    native_reset_count = 0
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as worker:
        for robot, name, setup, poses in worker.map(native_asset, jobs):
            bank["native_models"][robot][name] = setup
            for case_id, settled in poses.items():
                case = cases[case_id]
                baseline = case["initial_by_robot"][robot]
                delta = max(float(np.max(np.abs(np.subtract(position, baseline[field]))))
                            for field, position in settled.items())
                largest_change = max(largest_change, delta)
                case["source_scene_sha256"] = setup["source_scene_sha256"]
                case["initial_by_robot"][robot] = settled
                native_reset_count += 1
            print(dict(robot=robot, source=name, original_resets=len(poses)), flush=True)
    if native_reset_count != 400:
        raise ValueError(f"Expected all 400 native resets, received {native_reset_count}")
    dimensions = read(args.source / "dimensions.json")
    bank.update(source_manifest_sha256=sha(manifest_path), original_bank_sha256=sha(bank_file),
                prior_layouts_retained=len(cases),
                green_block_size_m=[dimensions["green_edge_xy_m"]] * 2 + [dimensions["edge_m"]],
                validated_native_resets=native_reset_count, max_settled_coordinate_change_m=largest_change)
    write(args.out / "placements.json", bank)
    print(dict(placements=len(cases), validated_native_resets=native_reset_count,
               green_block_size_m=bank["green_block_size_m"], max_settled_coordinate_change_m=largest_change), flush=True)


if __name__ == "__main__":
    main()
