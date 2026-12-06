"""Build RGB-D observations on the 49/1 physically replayed Lemon trajectories."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np
import preprocess
from scipy.spatial.transform import Rotation

preprocess.__path__.append("/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess")

from camera_rig import LAYOUTS, moved_board
from embodiment_tokens import RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS, RIGHT_RGBD_POSE
from eval_fixed_dual import continuous_axis, ExperimentalRig
from eval_rollout import Trial
from prepare_embodiment_camera import sampled_frames, target_windows
from prepare_right_rgbd_embodiment import randomized_patch
from replay_dataset import SIZE, Scene
from rgb_masks import largest_component, semantic_masks
from select49 import sha, write
from setting49 import CALIBRATION, LEMON_PARTITION, LEMON_REPLAY, LEMON_SCENE, REFERENCE_META, task_data


def verified_trace(env, receipt):
    track = LEMON_REPLAY / f"trace_{receipt['trial']:02d}.npz"
    with np.load(track, allow_pickle=False) as original:
        commands = original["commands_xyz_quat_xyzw_grasp"]
        trajectory = original["qpos"]
        initial = original["source_T_marker_grasp"][0]
    if receipt["success"]:
        return trajectory, commands, "archived", receipt["max_lift_mm"]
    frame = np.arange(len(commands))
    start, end = np.flatnonzero(commands[:, -1])[[0, -1]]
    # Raise the transport apex while preserving the measured approach and drop.
    below = start + round(.2 * (end - start))
    above = end - round(.2 * (end - start))
    profile = np.clip(np.minimum((frame - below) / 9, (above - frame) / 9), 0., 1.)
    initial_fruit = np.eye(4)
    initial_fruit[:3, 3] = trajectory[0, :3]
    initial_fruit[:3, :3] = Rotation.from_quat(trajectory[0, 3:7][[1, 2, 3, 0]]).as_matrix()
    for lift in (.014, .022, .030):
        targets = commands.copy()
        targets[:, 2] += profile * lift
        trial = Trial(env, receipt["trial"], initial_fruit[:2, 3], initial, 611202, initial_lemon_pose=initial_fruit)
        for cmd, rotation in zip(targets, Rotation.from_quat(targets[:, 3:7]).as_matrix(), strict=True):
            trial.advance(env, cmd[:3], rotation, bool(cmd[-1]), limit_motion=False)
        row = trial.report(env)
        if row["success"]:
            return np.asarray(trial.pose_trace), np.asarray(trial.actions), f"lift_apex_{round(1000 * lift)}mm", row["max_lift_mm"]
    raise ValueError("The one low-lift Lemon demonstration could not be requalified")


def make_sample(env, qpos, commands, rows, estimate, texture, patch, mean_std):
    records = {key: [] for key in ("rgb", "ict", "mask", "uv", "visibility", "object_valid")}
    modes = ("fix", "fix_right", "fix_right", "right")
    priors = [None] * 4
    axes = [estimate[:3, 1].copy() for _ in modes]
    reset_ring = None
    board_inverse = np.linalg.inv(estimate)
    x0, y0, x1, y1 = patch
    data = env.scene.data
    for row in rows:
        data.qpos[:] = qpos[row]
        mujoco.mj_forward(env.model, data)
        hand = env.hand_pose(data)
        grasp = int(commands[row - 1, -1]) if row else 0
        cameras = env.camera_poses(hand)
        (front, right), rgb = env.capture(hand, grasp, (0, 1), texture)
        masked = front.copy()
        masked[y0:y1, x0:x1] = 0
        masks, states, anchors, observed, visible = [], [], [], [], []
        for i, (mode, images) in enumerate(zip(modes, ([front], [front, right], [masked, right], [right]))):
            objects, valid, priors[i] = env.detect(images, mode, cameras, priors[i], grasp)
            if i == 1 and reset_ring is None and valid[0] and row == rows[0]:
                reset_ring = objects[0].copy()
            if i == 3 and not valid[0] and reset_ring is not None:
                objects[0], valid[0] = reset_ring, True
            if valid[1]:
                alignment = continuous_axis(objects[1, :3, :3], axes[i])
                objects[1, :3, :3], axes[i] = alignment, alignment[:, 0].copy()
            state, mask, uv = env.tokens(board_inverse, hand, grasp, objects, valid, cameras,
                                         "fix" if i == 0 else "fix_right", *mean_std)
            state[6, [0, 1, 19]] = [5., 1., -1.]
            mask[6] = True
            anchor = np.full((2, 2), np.nan, dtype=np.float32)
            anchor[:len(uv)] = uv
            if i == 3:
                anchor[0] = np.nan
            front_view = i < 3 and np.count_nonzero(largest_component(semantic_masks(images[0])[0])) >= 22
            right_view = i > 0 and env.right_depth_lemon is not None
            states.append(state)
            masks.append(mask)
            anchors.append(anchor)
            observed.append(valid)
            visible.append((front_view, right_view))
        for key, value in zip(records, (rgb, states, masks, anchors, visible, observed)):
            records[key].append(value)
    return {key: np.asarray(value) for key, value in records.items()}


def render(job):
    name, role, receipt, metadata = job
    cv2.setNumThreads(1)
    output = task_data("lemon") / (name + ".h5")
    if output.exists():
        with h5py.File(output, "r") as result:
            return name, {"windows": len(result["frames"]), "split": role, "source_episode": name,
                          "physical_replay": str(result.attrs["physical_replay"]),
                          "max_lift_mm": float(result.attrs["max_lift_mm"]), "sha256": sha(output)}
    scene = Scene(LEMON_SCENE, SIZE[0])
    env = ExperimentalRig(scene, LEMON_SCENE, CALIBRATION)
    try:
        env.enable_right_rgbd()
        trajectory, commands, kind, lift = verified_trace(env, receipt)
        if len(trajectory) != len(commands) + 1 or trajectory.shape[1] != env.model.nq:
            raise ValueError("Incompatible free-gripper trace")
        env.scene.data.qpos[:] = trajectory[0]
        mujoco.mj_forward(env.model, env.scene.data)
        board = moved_board(611203, receipt["trial"]) if receipt["trial"] % 2 else np.eye(4)
        texture = env.table.texture_for(board)
        estimate, tags = env.calibrate(texture)
        if estimate is None:
            raise ValueError(f"Marker reset failed for {name}")
        mean_std = tuple(np.asarray(metadata["dataset_stats"]["pos"][key], dtype=np.float32) for key in ("mean", "std"))
        rows = sampled_frames(commands, stride=4)
        patch = randomized_patch(env, np.random.default_rng([611203, receipt["trial"]]))
        visible = make_sample(env, trajectory, commands, rows, estimate, texture, patch, mean_std)
        action, finished = target_windows(commands, rows, np.linalg.inv(estimate), mean_std, 50)
        file = output.with_suffix(".part")
        with h5py.File(file, "w") as handle:
            handle.attrs.update(episode=name, source_episode=name, role=role, robot="free_gripper",
                                right_rgbd_pose=RIGHT_RGBD_POSE, physical_replay=kind, max_lift_mm=lift,
                                tags=np.asarray(tags, dtype=int))
            arrays = dict(**visible, frames=rows, board_est=estimate, board_true=board,
                          qpos=trajectory, commands=commands,
                          front_patch=np.broadcast_to(patch, (len(rows), 4)).astype("i4"),
                          y_action=action, y_done=finished,
                          front_camera=env.cameras[0], front_intrinsics=env.all_k[0])
            for key, value in arrays.items():
                handle.create_dataset(key, data=value, compression="lzf" if key == "rgb" else None)
        file.replace(output)
        return name, dict(windows=len(rows), split=role, source_episode=name, physical_replay=kind,
                          max_lift_mm=lift, sha256=sha(output))
    finally:
        env.close()


def main():
    partition = json.loads(LEMON_PARTITION.read_text())["split"]
    receipts = {row["episode"]: row for row in json.loads((LEMON_REPLAY / "summary.json").read_text())["per_episode"]}
    assert (len(partition["train"]), len(partition["validation"])) == (49, 1)
    assert set(receipts) == set(sum(partition.values(), []))
    destination = task_data("lemon")
    destination.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(REFERENCE_META.read_text())
    workers = int(os.environ.get("LEMON_PREP_WORKERS", "12"))
    results = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = [pool.submit(render, (name, role, receipts[name], metadata))
                   for role, names in partition.items() for name in names]
        for future in as_completed(pending):
            name, row = future.result()
            results[name] = row
            print(f"Lemon {len(results)}/50 {name}: {row['windows']} windows ({row['physical_replay']})", flush=True)
    manifest = dict(splits=partition, counts={name: value["windows"] for name, value in results.items()},
                    held_out=[], source_episode_split=partition, source_recordings=50,
                    training_and_validation_replays=results, physical_replay_successes=50,
                    layouts=list(RGBD_VIEW_LAYOUTS), robots=["free_gripper"], arm_conditioning="free_gripper_one_hot_v1",
                    init_sha256=metadata["reference_sha256"], profiles_sha256=sha(REFERENCE_META),
                    right_rgbd_pose=RIGHT_RGBD_POSE,
                    preparation=dict(retargeted=False, calibration_sha256=sha(CALIBRATION),
                                     source_manifest_sha256=sha(LEMON_PARTITION),
                                     replay_summary_sha256=sha(LEMON_REPLAY / "summary.json")),
                    front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:], RGBD_DUAL_VIEW_PROBABILITIES)),
                                            mask="random black patch", dropout="right RGB-D only with reset ring fallback"))
    write(destination / "manifest.json", manifest)


if __name__ == "__main__":
    main()
