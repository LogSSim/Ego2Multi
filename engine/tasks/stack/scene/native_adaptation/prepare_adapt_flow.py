"""Render qualified native replays with the original Lemon observation and label conventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from adapt_replay import install_robot, retarget, row_from_trial, write_trace
from embodiment_tokens import RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS
from expand_physical_red_replays import marker_for
from native_stack import NativeStackRig, load
from prepare_red_replays import randomized_patch, record_windows, replay_windows
from red_observations import EMBODIMENT, FREE_GRIPPER
from stack_policy_env import scene_cameras
from transport import digest, json_write


def render_variant(rig, trace_path, file, receipt, offset, index, stats):
    with np.load(trace_path, allow_pickle=False) as trace:
        qpos, commands = trace["qpos"], trace["commands"]
    preferred, estimate, tags = marker_for(rig, qpos, 6120128, index)
    if estimate is None:
        return None
    inverse = np.linalg.inv(estimate)
    rows, actions, done = replay_windows(commands, inverse, stats)
    patch = randomized_patch(rig, np.random.default_rng([6120148, index]))
    observed, errors = record_windows(rig, qpos, commands, rows, inverse, stats, patch)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial")
    with h5py.File(tmp, "w") as output:
        for key, value in dict(
            **observed, y_action=actions, y_done=done, frames=rows, commands=commands,
            qpos=qpos, board_true=preferred, board_est=estimate,
        ).items():
            output.create_dataset(key, data=value, compression="lzf" if key == "rgb" else None)
        output.attrs.update(
            episode=receipt["name"], source_episode=receipt["source_episode"], role=receipt["role"],
            robot=EMBODIMENT, native_robot=receipt["native_robot"], right_rgbd_pose=RIGHT_RGBD_POSE,
        )
    tmp.replace(file)
    return dict(receipt, h5_sha256=digest(file), trace_sha256=digest(trace_path), windows=len(rows),
                median_right_depth_error_mm=float(np.median(errors)) if errors else None, tag_ids=tags)


def prepare_source(job):
    args, spec, index, stats, avoid = job
    cv2.setNumThreads(1)
    name, role, robot = spec["episode"], spec["role"], spec["robot"]
    install_robot(robot, args.assets)
    source = args.optimized / "replay" / name
    binary = args.out / spec["model"]
    assert digest(binary) == spec["model_sha256"]
    model = mujoco.MjModel.from_binary_path(str(binary))
    rig = NativeStackRig(source, robot, model, scene_cameras(source, args.calibration, args.reference_scene))
    rig.controller.reset_q = np.asarray(spec["reset_q"])
    rig.controller.reference_ik_score = spec["reference_ik_score"]
    initial = np.asarray(spec["initial"])
    offset = np.asarray(load(args.tcp)["offset_tcp_m"])
    course = (np.asarray(spec["source_transport_deviation_xy_m"]),
              spec["source_lift_height_m"], spec["source_release_transition"])
    case = spec["nominal_layout"]
    real_pair = np.r_[case["red_spawn_xy_m"], case["green_spawn_xy_m"]]
    count = args.train_per_source if role == "train" else args.validation_per_source
    dataset = args.out / "ours_input"
    traces = args.out / "augmentation" / name
    traces.mkdir(parents=True, exist_ok=True)
    previous = []
    failures = dict(physics=0, marker=0, nearby=0)
    try:
        for variant in range(count):
            label = f"{name}__native_{variant:02}"
            hdf5 = dataset / (label + ".h5")
            metadata = traces / (label + ".json")
            final_trace = traces / (label + ".npz")
            if metadata.is_file():
                existing = load(metadata)
                if digest(hdf5) != existing["h5_sha256"] or digest(final_trace) != existing["trace_sha256"]:
                    raise ValueError(f"Stored augmentation differs for {label}")
                previous.append(existing)
                continue
            rng = np.random.default_rng([6120452, index, variant])
            for attempt in range(61):
                if variant == 0 and attempt == 0:
                    model_path = binary.with_name("retargeted.npz")
                    assert digest(model_path) == spec["retargeted_trace_sha256"]
                    if final_trace.exists():
                        final_trace.unlink()
                    final_trace.hardlink_to(model_path)
                    pair = real_pair
                    report = spec["retargeted"]
                else:
                    common = rng.uniform(-.027, .027, 2)
                    pair = real_pair + np.tile(common, 2) + rng.uniform(-.013, .013, 4)
                    peer = np.asarray([r["spawn_xy_pair_m"] for r in previous]).reshape(-1, 4)
                    if np.linalg.norm(avoid - pair, axis=1).min() < .004 or (
                        len(peer) and np.linalg.norm(peer - pair, axis=1).min() < .004
                    ):
                        failures["nearby"] += 1
                        continue
                    layout = dict(index=variant, red_spawn_xy_m=pair[:2], green_spawn_xy_m=pair[2:])
                    try:
                        trial = retarget(rig, layout, initial, offset, course,
                                         yaw_delta=float(rng.uniform(-.10, .10)), dwell=int(rng.integers(7, 12)))
                        report = row_from_trial(rig, trial)
                    except (ValueError, RuntimeError):
                        failures["physics"] += 1
                        continue
                    if not report["success"]:
                        failures["physics"] += 1
                        continue
                    if final_trace.is_file():
                        final_trace.unlink()
                    write_trace(final_trace, trial)
                record = dict(name=label, source_episode=name, role=role, native_robot=robot,
                              variant=variant, attempt=attempt, spawn_xy_pair_m=pair.tolist(),
                              scene_model_sha256=spec["model_sha256"], trace=str(final_trace.relative_to(args.out)),
                              max_lift_mm=report["max_lift_mm"], stable_release_s=report["stable_release_s"])
                completed = render_variant(rig, final_trace, hdf5, record, offset,
                                           100 * index + variant + 10000 * attempt, stats)
                if completed is not None:
                    json_write(metadata, completed)
                    previous.append(completed)
                    break
                failures["marker"] += 1
            else:
                raise RuntimeError(f"Could not make a physics-qualified replay for {label} after 61 attempts")
        print(name, role, "qualified", count, "rejected", failures, flush=True)
    finally:
        rig.close()
    return previous, failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "optimized", "assets", "tcp", "calibration", "reference-scene", "init", "test-bank"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--train-per-source", type=int, default=16)
    ap.add_argument("--validation-per-source", type=int, default=16)
    args = ap.parse_args()
    gate = load(args.out / "replay_gate.json")
    assert gate["training_qualified"] and all(r["retargeted"]["success"] for r in gate["results"])
    test = load(args.test_bank)
    avoid = np.asarray([r["red_spawn_xy_m"] + r["green_spawn_xy_m"] for r in test["placements"]])
    assert {r["source_episode"] for r in test["placements"]} == set(gate["split"]["test"])
    assert not {r["episode"] for r in gate["results"]} & set(gate["split"]["test"])
    import torch

    saved = torch.load(args.init, map_location="cpu", weights_only=True)
    pos = saved["stats"]["pos"]
    stats = np.array(pos["mean"], dtype=np.float32), np.array(pos["std"], dtype=np.float32)
    del saved
    dataset = args.out / "ours_input"
    dataset.mkdir(exist_ok=True)
    outcomes, rejections = {}, {}
    jobs = [(args, row, index, stats, avoid) for index, row in enumerate(gate["results"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed(pool.submit(prepare_source, j) for j in jobs):
            rows, failure = future.result()
            rejections[rows[0]["source_episode"]] = failure
            outcomes.update((r["name"], r) for r in rows)
            json_write(args.out / "dataset_progress.json", dict(ready=len(outcomes), by_capture=rejections))
    splits = {role: sorted(name for name, r in outcomes.items() if r["role"] == role)
              for role in ("train", "validation")}
    assert len(splits["train"]) == args.train_per_source * len(gate["split"]["train"])
    assert len(splits["validation"]) == args.validation_per_source * len(gate["split"]["validation"])
    json_write(dataset / "receipts.json", outcomes)
    json_write(dataset / "manifest.json", dict(
        splits=splits, counts={name: r["windows"] for name, r in outcomes.items()},
        held_out=gate["split"]["test"], source_recordings=gate["recordings"],
        physical_replay_successes=gate["retargeted_successes"], native_robot=gate["robot"],
        replay_gate_sha256=digest(args.out / "replay_gate.json"), test_bank_sha256=digest(args.test_bank),
        layouts=RGBD_VIEW_LAYOUTS, robots=[EMBODIMENT], arm_conditioning=FREE_GRIPPER,
        init_sha256=digest(args.init), profiles_sha256=digest(args.out / "replay_gate.json"),
        right_rgbd_pose=RIGHT_RGBD_POSE,
        front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:], RGBD_DUAL_VIEW_PROBABILITIES)),
                                mask="random frontal black patch", dropout="frontal stream excluded"),
    ))


if __name__ == "__main__":
    main()
