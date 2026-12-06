"""Prepare Lemon Flow Matching inputs from qualified stack-block replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from embodiment_tokens import RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS
from expand_physical_red_replays import marker_for, placement, planar_draw, retarget
from prepare_red_replays import randomized_patch, record_windows, replay_windows
from red_observations import EMBODIMENT, FREE_GRIPPER
from stack_physics import replay
from stack_policy_env import StackRig, scene_cameras, spawn
from transport import digest, json_write

SPLIT_SIZES = {"train": 320, "validation": 64}
SEEDS = {"train": 418295, "validation": 874115}


def load(path):
    return json.loads(path.read_text())


def dataset_item(rig, dataset, trace, name, ep, role, index, stats, source_sha, scene_sha, identity, measured):
    qpos, commands = trace
    if qpos.ndim != 2 or commands.shape != (len(qpos) - 1, 8):
        raise ValueError(f"Wrong physics trace frame count for {name}")
    if not np.isfinite(qpos).all() or not np.isfinite(commands).all():
        raise ValueError(f"Invalid physics trace for {name}")
    board, estimate, tags = marker_for(rig, qpos, SEEDS[role] + 1, index)
    if estimate is None:
        raise ValueError(f"No tabletop calibration from rendered observations for {name}")
    inverse = np.linalg.inv(estimate)
    rows, future, done = replay_windows(commands, inverse, stats)
    patch = randomized_patch(rig, np.random.default_rng([SEEDS[role] + 1, index]))
    observed, depth_errors = record_windows(rig, qpos, commands, rows, inverse, stats, patch)
    path = dataset / (name + ".h5")
    temporary = path.with_suffix(".partial")
    with h5py.File(temporary, "w") as h:
        for key, array in {**observed, "y_action": future, "y_done": done, "frames": rows,
                           "commands": commands, "qpos": qpos, "board_true": board, "board_est": estimate}.items():
            h.create_dataset(key, data=array, compression="lzf" if key == "rgb" else None)
        h.attrs.update(episode=name, source_episode=ep, role=role, robot=EMBODIMENT,
                       right_rgbd_pose=RIGHT_RGBD_POSE, source_actions_sha256=source_sha)
    temporary.replace(path)
    receipt = dict(name=name, source_episode=ep, role=role, windows=len(rows),
                   h5_sha256=digest(path), source_actions_sha256=source_sha, scene_xml_sha256=scene_sha,
                   preparation_sha256=identity, tag_ids=tags, measured=measured,
                   initial_red_xyz_m=rig.meta["red_xyz_m"], initial_green_xyz_m=rig.meta["green_xyz_m"],
                   right_depth_windows=len(depth_errors),
                   median_right_depth_error_mm=float(np.median(depth_errors)) if depth_errors else None)
    json_write(dataset / "receipts" / (name + ".json"), receipt)
    return receipt


def prepare_source(job):
    args, ep, row, role, index, count, stats, recipe, avoid = job
    cv2.setNumThreads(1)
    base = args.out / "replay" / ep
    dataset = args.out / "ours_input"
    scene_sha = digest(base / "scene.xml")
    trace_file = base / "trace.npz"
    source = args.out / "actions" / ep / "actions_marker_ours.npz"
    if (scene_sha != row["scene_xml_sha256"] or digest(trace_file) != row["trace_sha256"]
            or digest(source) != row["source_actions_sha256"]):
        raise ValueError(f"Qualified scene or replay has changed: {ep}")
    with np.load(source, allow_pickle=False) as data:
        labels = {k: data[k] for k in ("T_marker_grasp", "grasp_state", "action_valid",
                                      "head_image_timestamp_ns", "frame_index")}
    rig = StackRig(base, scene_cameras(base, args.calibration, args.reference_scene))
    origin = {color: np.array(rig.meta[color + "_xyz_m"]) for color in ("red", "green")}
    accepted = []
    receipts = []
    try:
        for variant in range(count):
            name = ep if variant == 0 else f"{ep}__physical_{variant:02}"
            hdf5 = dataset / (name + ".h5")
            receipt_path = dataset / "receipts" / (name + ".json")
            if hdf5.is_file() and receipt_path.is_file():
                prior = load(receipt_path)
                if prior["preparation_sha256"] != recipe or prior["h5_sha256"] != digest(hdf5):
                    raise ValueError(f"Prior data differs for {name}")
                receipts.append(prior)
                accepted.append(np.asarray(prior["initial_red_xyz_m"][:2]))
                continue

            key = index * 100 + variant
            if variant == 0:
                with np.load(trace_file, allow_pickle=False) as saved:
                    trace = saved["qpos"], saved["commands"]
                result = dataset_item(rig, dataset, trace, name, ep, role, key, stats,
                                      row["source_actions_sha256"], scene_sha, recipe, True)
                receipts.append(result)
                accepted.append(origin["red"][:2])
                continue

            rng = np.random.default_rng([SEEDS[role], index, variant])
            for _ in range(75):
                yaw = float(np.deg2rad(rng.uniform(-9., 9.)))
                angle = Rotation.from_euler("z", yaw).as_matrix()
                common, pick, goal = planar_draw(rng, .035), planar_draw(rng, .012), planar_draw(rng, .012)
                red = placement(origin["red"], angle, common + pick)
                green = placement(origin["green"], angle, common + goal)
                if any(np.linalg.norm(red[:2] - old) < .004 for old in (*avoid, *accepted)):
                    continue
                spawn(rig, red[:2], green[:2], (yaw, yaw))
                actions = retarget(labels, angle, common, pick, goal)
                try:
                    trial, report = replay(rig, key, actions, measure_table_force=False)
                except ValueError as err:
                    if not str(err).startswith("Unstable spawn"):
                        raise
                    continue
                if not report["success"] or trial.data.warning.number.any():
                    continue
                try:
                    trace = np.asarray(trial.pose_trace), np.asarray(trial.actions)
                    result = dataset_item(rig, dataset, trace, name, ep, role, key, stats,
                                          row["source_actions_sha256"], scene_sha, recipe, False)
                except ValueError as err:
                    if not str(err).startswith("No tabletop calibration"):
                        raise
                    continue
                accepted.append(red[:2])
                receipts.append(result)
                break
            else:
                raise RuntimeError(f"Could not obtain a qualified physical training replay for {name}")
    finally:
        rig.close()
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "metadata", "calibration", "reference-scene"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    out = args.out
    qualification = load(out / "replay" / "summary.json")
    if not qualification["training_qualified"] or qualification["successes"] * 100 < qualification["total"] * 95:
        raise ValueError("Recorded replay is below the 95% training requirement")

    split = load(out / "split.json")
    rows = {r["episode"]: r for r in qualification["results"] if r["success"]}
    metadata = load(args.metadata)
    pos = metadata["dataset_stats"]["pos"]
    stats = np.array(pos["mean"], dtype=np.float32), np.array(pos["std"], dtype=np.float32)
    dataset = out / "ours_input"
    (dataset / "receipts").mkdir(parents=True, exist_ok=True)
    preparation = dict(retargeted=False, calibration_sha256=digest(args.calibration),
                       reference_scene_sha256=digest(args.reference_scene), split_sha256=digest(out / "split.json"),
                       qualification_sha256=digest(out / "replay" / "summary.json"),
                       code_sha256=digest(Path(__file__)),
                       observation_sha256=digest(Path(__file__).with_name("stack_policy_env.py")))
    import hashlib
    recipe = hashlib.sha256(json.dumps(preparation, sort_keys=True).encode()).hexdigest()
    avoid = [np.asarray(load(out / "replay" / ep / "reconstruction.json")["red_xyz_m"][:2])
             for ep in split["test"] if (out / "replay" / ep / "reconstruction.json").is_file()]
    jobs = []
    for role, count in SPLIT_SIZES.items():
        pool = [name for name in split[role] if name in rows]
        if not pool:
            raise ValueError(f"No replay-qualified data for {role}")
        quotient, remainder = divmod(count, len(pool))
        for i, name in enumerate(pool):
            jobs.append((args, name, rows[name], role, i, quotient + int(i < remainder), stats, recipe, avoid))
    receipts = {}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for completed in as_completed([pool.submit(prepare_source, job) for job in jobs]):
            batch = completed.result()
            receipts.update({row["name"]: row for row in batch})
            print(json.dumps(dict(prepared=len(receipts), from_episode=batch[0]["source_episode"])), flush=True)

    arm_splits = {role: sorted(key for key, row in receipts.items() if row["role"] == role) for role in SPLIT_SIZES}
    if {role: len(keys) for role, keys in arm_splits.items()} != SPLIT_SIZES:
        raise ValueError("Missing physics replays in the Lemon data split")
    json_write(dataset / "receipts.json", receipts)
    json_write(dataset / "manifest.json", dict(
        splits=arm_splits, counts={name: row["windows"] for name, row in receipts.items()},
        held_out=split["test"], source_recordings=qualification["total"],
        physical_replay_successes=qualification["successes"], layouts=RGBD_VIEW_LAYOUTS,
        robots=[EMBODIMENT], arm_conditioning=FREE_GRIPPER, init_sha256=metadata["reference_sha256"],
        profiles_sha256=digest(out / "dimensions.json"), right_rgbd_pose=RIGHT_RGBD_POSE,
        preparation=preparation, preparation_sha256=recipe,
        front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:], RGBD_DUAL_VIEW_PROBABILITIES)),
                                mask="random frontal black patch", dropout="frontal stream excluded"),
    ))


if __name__ == "__main__":
    main()
