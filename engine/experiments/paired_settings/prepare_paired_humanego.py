"""Render HumanEgo inputs at the same observation windows as the Marker policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np

from matched_humanego_replay import digest, encode_window_targets, read, write


class StackCamera:
    def __init__(self, config, episode):
        from evaluate_stack_humanego import Front
        from stack_policy_env import StackRig, scene_cameras

        scene = Path(config["run"]) / "replay" / episode
        self.env = StackRig(scene, scene_cameras(scene, config["calibration"], config["reference_scene"]))
        self.model = self.env.model
        self.data = self.env.data
        self.trial = SimpleNamespace(data=self.data, patch=None, rng=None)
        self.front = Front(self.env, self.trial)
        self.camera = self.front.camera_from_world
        self.intrinsic = self.front.K
        self.near = .20

    def reset(self, board):
        self.env.texture = self.env.tabletop.texture_for(board)
        self.env.tabletop.display(self.env.texture)

    def initial_objects(self, patch, seed):
        self.trial.patch = (tuple(patch), (0, 0, 0)) if patch is not None else None
        self.trial.rng = np.random.default_rng(seed)
        return self.front.initial_state()

    def hand(self):
        return self.camera @ self.env.hand_pose(self.data)

    def movable(self):
        obj = self.data.body("red_body")
        pose = np.eye(4)
        pose[:3, :3] = obj.xmat.reshape(3, 3)
        pose[:3, 3] = obj.xpos
        return self.camera @ pose

    def render(self, hand, grasp, objects):
        return self.front.image(hand, grasp, objects)

    def close(self):
        self.env.close()


class DrawerCamera:
    def __init__(self, config, name, scene, item):
        from observations import Sensors
        from prepare_training import object_local_points
        from preprocess.VisualKpts import VisualKptsEngine

        self.model = mujoco.MjModel.from_xml_path(str(Path(config["data"]) / "physics" / name / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.cabinet = np.asarray(item["cabinet"])
        self.sensor = Sensors(scene, self.model, np.asarray(config["dimensions"]))
        self.visual = VisualKptsEngine(str(Path(config["upstream"]) / "cfg/preprocess/base/VisualKpts.yaml"))
        self.local = object_local_points(config["dimensions"])
        self.front = self.sensor.cameras[0]
        self.camera = np.linalg.inv(self.front)
        self.intrinsic = self.sensor.k[0]
        self.near = .16

    def initial_objects(self, patch, seed):
        from interfaces import ObjectState
        from observations import paint

        self.patch = patch
        rgb, depth = self.sensor.capture(self.data, 0, depth=True)
        if patch is not None:
            rgb, depth = paint(rgb, patch), paint(depth, patch)
        cabinet, drawer = self.sensor.objects(rgb, depth, 0)
        return {name: ObjectState(self.camera @ pose, self.local[name])
                for name, pose in (("obj1", drawer), ("obj2", cabinet)) if pose is not None}

    def hand(self):
        from observations import grip_pose

        return self.camera @ grip_pose(self.data)

    def movable(self):
        pose = self.cabinet.copy()
        pose[:3, 3] = self.data.geom("drawer_knob").xpos
        return self.camera @ pose

    def render(self, hand, grasp, objects):
        from observations import paint
        from prepare_training import overlay

        rgb, _ = self.sensor.capture(self.data, 0)
        world = {key: self.front @ obj.T_in_cam for key, obj in objects.items()}
        image, _ = overlay(self.visual, rgb, self.intrinsic, self.front, self.front @ hand, grasp, world, self.local)
        return paint(image, self.patch) if self.patch is not None else image

    def close(self):
        self.sensor.close()


def reference_position(config, marker, name):
    if "paired_task" in config:
        from paired_cameras import camera_from_world
        return camera_from_world(config, name)
    if config["task"] == "stack_blocks":
        with h5py.File(marker / (name + ".h5"), "r") as source:
            scene = Path(config["run"]) / "replay" / source.attrs["source_episode"] / "reconstruction.json"
        camera = read(scene)["cameras"]["fix"]["T_marker_camera"]
    else:
        item = config["items"][name]
        scene = Path(config["run"]) / "measurements" / (item["source"] + ".json")
        camera = read(scene)["T_marker_fix"]
    return np.linalg.inv(camera)


def fit_stats(config, marker, training):
    values = []
    for name in training:
        camera = reference_position(config, marker, name)
        with h5py.File(marker / (name + ".h5"), "r") as source:
            values.append(source["commands"][:, :3] @ camera[:3, :3].T + camera[:3, 3])
    samples = np.concatenate(values)
    return dict(pos=dict(mean=samples.mean(axis=0).tolist(), std=np.maximum(samples.std(axis=0), 1e-4).tolist()))


def reset_state(camera, state):
    camera.data.qpos[:] = state
    mujoco.mj_forward(camera.model, camera.data)


def observation_windows(camera, states, hands, grasp, frames, patch, codec, seed):
    reset_state(camera, states[0])
    objects = camera.initial_objects(patch, seed)
    moving = objects.get("obj1")
    relative = None
    since_close = False
    indices = set(frames)
    futures = set(np.minimum(frames + 25, len(states) - 1))
    images, current, masks, anchors, future = [], [], [], [], {}
    for i, (hand, closed) in enumerate(zip(hands, grasp, strict=True)):
        if not closed:
            relative = None
        elif not since_close and moving is not None and np.linalg.norm(hand[:3, 3] - moving.T_in_cam[:3, 3]) < camera.near:
            relative = np.linalg.solve(hand, moving.T_in_cam)
        if relative is not None:
            moving.T_in_cam = hand @ relative
        since_close = bool(closed)
        if i not in indices and i not in futures:
            continue
        tokens, mask = codec.build_ict({"left": hand}, {"left": float(closed)}, objects)
        tokens, mask = tokens[0].numpy(), mask[0].numpy()
        if i in futures:
            future[i] = tokens, mask
        if i in indices:
            reset_state(camera, states[i])
            bgr = camera.render(hand, closed, objects)
            images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            uv = codec.compute_anchor_uv(moving, camera.intrinsic, *bgr.shape[1::-1])
            anchors.append(np.full(2, .5, "f4") if uv is None else uv[0].numpy())
            current.append(tokens)
            masks.append(mask)
    next_rows = np.minimum(frames + 25, len(states) - 1)
    future_tokens, future_masks = zip(*(future[i] for i in next_rows), strict=True)
    return tuple(map(np.asarray, (images, current, masks, anchors, future_tokens, future_masks)))


def hands_only(tokens, mask):
    present = np.zeros_like(mask)
    present[:, 0] = True
    dropped = np.zeros_like(tokens)
    dropped[:, 0] = tokens[:, 0]
    return dropped, present


def pack(job):
    import torch
    from inference.policy import ICTPolicy

    config, name, stats, marker, output, manifest_sha, expected = job
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dest = output / (name + ".h5")
    if dest.is_file():
        with h5py.File(dest) as cached:
            if cached.attrs["source_manifest_sha256"] == manifest_sha and len(cached["frames"]) == expected:
                return name, expected
        raise ValueError(f"Cached sample provenance does not match {name}")
    with h5py.File(marker / (name + ".h5"), "r") as source:
        commands = source["commands"][:]
        patch = source["front_patch"][0]
        if "paired_task" in config:
            from paired_cameras import open_camera
            states, frames = source["qpos"][:], source["frames"][:]
            camera = open_camera(config, name, source)
        elif config["task"] == "stack_blocks":
            states, frames, board = [source[k][:] for k in ("qpos", "frames", "board_true")]
            camera = StackCamera(config, source.attrs["source_episode"])
            camera.reset(board)
        else:
            item = config["items"][name]
            scene = read(Path(config["run"]) / "measurements" / (item["source"] + ".json"))
            trace = Path(config["data"]) / "physics" / name / "trace.npz"
            with np.load(trace, allow_pickle=False) as replay:
                states = replay["qpos"]
                np.testing.assert_array_equal(commands, replay["commands"])
            frames = np.arange(0, len(commands), 3, dtype=int)
            camera = DrawerCamera(config, name, scene, item)
    try:
        if commands.shape != (len(states) - 1, 8) or len(frames) != expected or np.any(np.diff(frames) <= 0):
            raise ValueError(f"Inconsistent Marker sampling or trajectory frames in {name}")
        codec = object.__new__(ICTPolicy)
        codec.device, codec.sides, codec.num_hands = "cpu", ["left"], 1
        codec.frame_mode, codec.ict_dim, codec.max_ict = "camera_frame", 20, 8
        codec.use_object_tokens = codec.use_region_attn = True
        codec.pos_mean, codec.pos_std = (np.asarray(stats["pos"][k], "f4") for k in ("mean", "std"))
        hands, movable = [], []
        for state in states:
            reset_state(camera, state)
            hands.append(camera.hand())
            movable.append(camera.movable())
        grasp = np.r_[0, commands[:, -1]]
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        rgb, tokens, mask, uv, future, future_mask = zip(*[
            observation_windows(camera, states, hands, grasp, frames, region, codec, seed)
            for region in (None, patch)], strict=True)
        empty, empty_mask = hands_only(tokens[0], mask[0])
        empty_future, empty_future_mask = hands_only(future[0], future_mask[0])
        targets = encode_window_targets(commands, frames, camera.camera, hands[0], np.asarray(movable), codec,
                                        camera.intrinsic, rgb[0].shape[1:])
        content = dict(rgb=np.stack(rgb, axis=1), frames=frames,
                       x_ict=np.stack((*tokens, empty), axis=1), ict_mask=np.stack((*mask, empty_mask), axis=1),
                       anchor_uv=np.stack((*uv, np.full_like(uv[0], .5)), axis=1),
                       x_ict_future=np.stack((*future, empty_future), axis=1),
                       ict_mask_future=np.stack((*future_mask, empty_future_mask), axis=1),
                       front_patch=np.repeat(patch[None], len(frames), axis=0), **targets)
        partial = dest.with_suffix(".partial")
        with h5py.File(partial, "w") as result:
            result.attrs["source_manifest_sha256"] = manifest_sha
            for key, value in content.items():
                if not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite HumanEgo input {name}/{key}")
                result.create_dataset(key, data=value, compression="lzf" if key == "rgb" else None)
        partial.replace(dest)
        return name, expected
    finally:
        camera.close()


def prepare(config, workers, preview=False):
    marker = Path(config["source"])
    manifest = read(marker / "manifest.json")
    manifest_sha = digest(marker / "manifest.json")
    split, counts = manifest["splits"], manifest["counts"]
    if set(split["train"]) & set(split["validation"]):
        raise ValueError("Overlapping train and validation replays")
    if config["task"] == "drawer":
        bank = read(Path(config["data"]) / "placements.json")
        config = dict(config, items={r["name"]: r for r in bank["train_and_val"]}, dimensions=bank["dimensions"])
    stats = fit_stats(config, marker, split["train"])
    output = Path(config["packed_data"])
    output.mkdir(parents=True, exist_ok=True)
    names = split["train"] + split["validation"]
    if preview:
        names = names[:1]
    jobs = [(config, name, stats, marker, output, manifest_sha, counts[name]) for name in names]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for name, windows in pool.map(pack, jobs):
            print(name, windows, flush=True)
    if not preview:
        write(output / "dataset.json", dict(splits=split, counts=counts, source_manifest_sha256=manifest_sha,
              normalization=stats, total_windows={key: sum(counts[name] for name in names) for key, names in split.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    prepare(read(args.config), args.workers, args.preview)


if __name__ == "__main__":
    main()
