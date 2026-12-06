"""Add physically verified Lemon replays from training captures only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from prepare100 import commit, copy_old
from prepare_lemon49 import make_sample
from select49 import read, sha
from setting100 import CALIBRATION, LEMON_SCENE, PREVIOUS, REFERENCE_META, task_data

ADDITIONAL = 51
MIN_TEST_DISTANCE_M = .010


def retarget(env, source, index, test_xy, baseline_states, baseline_commands):
    from eval_rollout import Trial, XY_BOUNDS

    current = env.scene.data
    current.qpos[:] = baseline_states[0]
    mujoco.mj_forward(env.model, current)
    hand = env.hand_pose(current)
    fruit = current.joint("lemon_free").qpos.copy()
    initial = np.eye(4)
    initial[:3, 3] = fruit[:3]
    initial[:3, :3] = Rotation.from_quat(fruit[3:][[1, 2, 3, 0]]).as_matrix()
    closed = np.flatnonzero(baseline_commands[:, -1])
    if len(closed) < 12:
        raise ValueError(f"No sustained closed span in {source}")
    frames = np.arange(len(baseline_commands))
    start, end = closed[[0, -1]]
    span = end - start
    begin = start + max(4, round(.30 * span))
    finish = start + round(.86 * span)
    smooth = np.clip((frames - begin) / max(1, finish - begin), 0., 1.)
    mix = 1 - smooth ** 2 * (3 - 2 * smooth)
    rotations = Rotation.from_quat(baseline_commands[:, 3:7]).as_matrix()
    rng = np.random.default_rng([61202, index])
    lo, hi = np.asarray(XY_BOUNDS)
    for attempt in range(40):
        theta = rng.uniform(0., 2 * np.pi)
        radius = rng.uniform(.007, .031)
        displacement = radius * np.array([np.cos(theta), np.sin(theta)])
        xy = fruit[:2] + displacement
        if np.any(xy < lo) or np.any(xy > hi) or np.linalg.norm(test_xy - xy, axis=1).min() < MIN_TEST_DISTANCE_M:
            continue
        shifted_hand, shifted_fruit = hand.copy(), initial.copy()
        shifted_hand[:2, 3] += displacement
        shifted_fruit[:2, 3] = xy
        commands = baseline_commands.copy()
        commands[:, :2] += mix[:, None] * displacement
        try:
            trial = Trial(env, index, xy, shifted_hand, 61202, initial_lemon_pose=shifted_fruit)
        except ValueError:
            continue
        for action, rotation in zip(commands, rotations, strict=True):
            trial.advance(env, action[:3], rotation, bool(action[-1]), limit_motion=False)
            if trial.dropped_off_table:
                break
        if trial.success and not trial.data.warning.number.any() and len(trial.actions) == len(commands):
            return (
                np.asarray(trial.pose_trace), np.asarray(trial.actions), trial.report(env),
                displacement.tolist(), float(np.linalg.norm(test_xy - xy, axis=1).min()), attempt + 1,
            )
    return None


def render(job):
    source, index, metadata, test_xy = job
    from camera_rig import moved_board
    from embodiment_tokens import RIGHT_RGBD_POSE
    from eval_fixed_dual import ExperimentalRig
    from prepare_embodiment_camera import sampled_frames, target_windows
    from prepare_right_rgbd_embodiment import randomized_patch
    from replay_dataset import SIZE, Scene

    cv2.setNumThreads(1)
    output = task_data("lemon")
    name = f"{source}__retarget100_{index:03d}"
    file = output / (name + ".h5")
    if file.is_file():
        with h5py.File(file, "r") as data:
            return name, dict(source_episode=source, sha256=sha(file), split="train", windows=len(data["frames"]),
                              physical_replay="retargeted verified", max_lift_mm=float(data.attrs["max_lift_mm"]),
                              xy_shift_m=data.attrs["xy_shift_m"].tolist(),
                              minimum_test_xy_distance_m=float(data.attrs["minimum_test_xy_distance_m"]))
    with h5py.File(output / (source + ".h5"), "r") as captured:
        baseline_states = captured["qpos"][:]
        baseline_commands = captured["commands"][:]
    scene = Scene(LEMON_SCENE, SIZE[0])
    env = ExperimentalRig(scene, LEMON_SCENE, CALIBRATION)
    try:
        env.enable_right_rgbd()
        record = retarget(env, source, index, test_xy, baseline_states, baseline_commands)
        if record is None:
            return None
        states, commands, physical, shift, clearance, attempts = record
        env.scene.data.qpos[:] = states[0]
        mujoco.mj_forward(env.model, env.scene.data)
        board = moved_board(611203, 1000 + index) if index % 2 else np.eye(4)
        texture = env.table.texture_for(board)
        estimate, tags = env.calibrate(texture)
        if estimate is None:
            return None
        normalization = tuple(np.asarray(metadata["dataset_stats"]["pos"][key], dtype=np.float32)
                              for key in ("mean", "std"))
        rows = sampled_frames(commands, stride=4)
        patch = randomized_patch(env, np.random.default_rng([611203, index + 1000]))
        inputs = make_sample(env, states, commands, rows, estimate, texture, patch, normalization)
        targets, finished = target_windows(commands, rows, np.linalg.inv(estimate), normalization, 50)
        values = dict(**inputs, frames=rows, board_est=estimate, board_true=board, qpos=states, commands=commands,
                      front_patch=np.broadcast_to(patch, (len(rows), 4)).astype("i4"),
                      y_action=targets, y_done=finished, front_camera=env.cameras[0], front_intrinsics=env.all_k[0])
        partial = file.with_suffix(".part")
        with h5py.File(partial, "w") as handle:
            handle.attrs.update(episode=name, source_episode=source, role="train", robot="free_gripper",
                                right_rgbd_pose=RIGHT_RGBD_POSE, physical_replay="retargeted verified",
                                xy_shift_m=shift, minimum_test_xy_distance_m=clearance,
                                max_lift_mm=physical["max_lift_mm"], stable_release_s=physical["stable_release_s"],
                                probe_attempts=attempts, tags=np.asarray(tags, dtype=int))
            for key, value in values.items():
                handle.create_dataset(key, data=value, compression="lzf" if key == "rgb" else None)
        partial.replace(file)
        return name, dict(source_episode=source, sha256=sha(file), split="train", windows=len(rows),
                          physical_replay="retargeted verified", max_lift_mm=physical["max_lift_mm"],
                          stable_release_s=physical["stable_release_s"],
                          xy_shift_m=shift, minimum_test_xy_distance_m=clearance)
    finally:
        env.close()


def main():
    old, entries = copy_old("lemon")
    captures = old["splits"]["train"]
    metadata = read(REFERENCE_META)
    tests = np.asarray(read(PREVIOUS / "lemon_placements.json")["positions_m"])
    selected = []
    first = 0
    with ProcessPoolExecutor(20, mp_context=multiprocessing.get_context("fork")) as pool:
        while len(selected) < ADDITIONAL and first < ADDITIONAL * 4:
            end = first + ADDITIONAL - len(selected)
            jobs = [(captures[index % len(captures)], index, metadata, tests) for index in range(first, end)]
            for job, value in zip(jobs, pool.map(render, jobs), strict=True):
                if value is None:
                    print(f"No qualified retarget for {job[0]} try {job[1]}", flush=True)
                    continue
                name, entry = value
                entries[name] = entry
                selected.append(name)
                print(f"Lemon physical replay {len(selected)}/{ADDITIONAL} {name}", flush=True)
            first = end
    commit("lemon", old, entries, selected,
           dict(source="small horizontal retargets of the old successful training replays",
                simulation_validated=True, minimum_test_xy_distance_m=MIN_TEST_DISTANCE_M,
                training_resize_no_native_geometry=True))


if __name__ == "__main__":
    main()
