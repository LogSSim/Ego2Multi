"""Train the paper HumanEgo model on the Lemon Marker policy's physical replay split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from hashlib import file_digest, sha256
import json
import multiprocessing
from pathlib import Path
import random
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read(path):
    return json.loads(Path(path).read_text())


def write(path, contents):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def front_module(config):
    import preprocess

    path = config["robot_preprocess"]
    if path not in preprocess.__path__:
        preprocess.__path__.append(path)
    import eval_humanego_paper
    return eval_humanego_paper


def fit_stats(config, split):
    front = front_module(config)
    env = front.make_env(Path(config["scene"]), Path(config["calibration"]),
                         Path(config["menagerie"]), "panda", None, "humanego")
    try:
        camera_from_world = np.linalg.inv(env.cameras[0])
    finally:
        env.close()
    source = Path(config["source"])
    positions = []
    for name in split:
        with h5py.File(source / (name + ".h5"), "r") as replay:
            positions.append(replay["commands"][:, :3])
    positions = np.concatenate(positions) @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    return dict(pos=dict(mean=positions.mean(axis=0).tolist(), std=positions.std(axis=0).tolist()))


def fine_pose(positions):
    time = np.arange(len(positions))
    half_steps = np.arange(0, 2 * len(time) - 1) / 2
    result = np.repeat(np.eye(4)[None], len(half_steps), axis=0)
    result[:, :3, :3] = Slerp(time, Rotation.from_matrix(positions[:, :3, :3]))(half_steps).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(half_steps, time, axis) for axis in positions[:, :3, 3].T])
    return result


def encode_poses(poses, codec):
    from utils.utils_math import normalize_o6d, normalize_pos

    position = normalize_pos(poses[:, :3, 3].astype("f4"), codec.pos_mean, codec.pos_std)
    rotation = normalize_o6d(poses[:, :3, :2].reshape(-1, 6).astype("f4"))
    return np.concatenate((position, rotation), axis=1)


def encode_window_targets(commands, frames, camera, initial_hand, object_poses, codec, intrinsic, image_shape):
    grasp = np.r_[0, commands[:, -1]].astype("f4")
    command_poses = np.repeat(np.eye(4)[None], len(grasp), axis=0)
    command_poses[1:, :3, 3] = commands[:, :3]
    command_poses[1:, :3, :3] = Rotation.from_quat(commands[:, 3:7]).as_matrix()
    command_poses = camera @ command_poses
    command_poses[0] = initial_hand
    command_fine, object_fine = fine_pose(command_poses), fine_pose(object_poses)
    future_steps = 2 * frames[:, None] + np.arange(1, 51)
    indices = np.minimum(future_steps, len(command_fine) - 1)
    cmd = encode_poses(command_fine, codec)
    actions = np.column_stack((cmd, grasp[(np.arange(len(cmd)) + 1) // 2]))
    h, w = image_shape[:2]
    xy = np.stack((command_fine[:, :3, 3], object_fine[:, :3, 3]), axis=1) @ intrinsic.T
    projected = xy[..., :2] / np.maximum(xy[..., 2:3], .05) / [w, h]
    return dict(y_action=actions[indices].astype("f4"), y_obj_action=encode_poses(object_fine, codec)[indices],
                y_2d_trace=np.clip(projected[indices], 0, 1).astype("f4"),
                y_done=(future_steps >= len(command_fine) - 1)[..., None].astype("f4"))


def replay_state(env, trial, states, camera):
    import mujoco

    hands, fruit = [], []
    first_surface = None
    for state in states:
        trial.data.qpos[:] = state
        mujoco.mj_forward(env.model, trial.data)
        hands.append(camera @ env.hand_pose(trial.data))
        transform = np.eye(4)
        if env.soft is None:
            body = trial.data.body("lemon_body")
            transform[:3, :3] = body.xmat.reshape(3, 3)
            transform[:3, 3] = body.xpos
        else:
            surface = trial.data.flexvert_xpos[env.soft.vertices]
            transform[:3, 3] = surface.mean(axis=0)
            centered = surface - transform[:3, 3]
            if first_surface is None:
                first_surface = centered
            u, _, vt = np.linalg.svd(centered.T @ first_surface)
            correction = np.diag([1, 1, np.linalg.det(u @ vt)])
            transform[:3, :3] = u @ correction @ vt
        fruit.append(camera @ transform)
    return np.asarray(hands), np.asarray(fruit)


def observations(front, trial, codec, states, hands, grasp, frames):
    import mujoco

    trial.data.qpos[:] = states[0]
    mujoco.mj_forward(front.env.model, trial.data)
    objects = front.initial_state(trial)
    relative = None
    previously_closed = False
    selected = set(frames)
    images, tokens, masks, anchors = [], [], [], []
    for index, (hand, closed) in enumerate(zip(hands, grasp, strict=True)):
        lemon = objects.get("obj1")
        if not closed:
            relative = None
        if closed and not previously_closed and lemon is not None:
            if np.linalg.norm(hand[:3, 3] - lemon.T_in_cam[:3, 3]) < .20:
                relative = np.linalg.solve(hand, lemon.T_in_cam)
        if relative is not None:
            lemon.T_in_cam = hand @ relative
        previously_closed = bool(closed)
        token, mask = codec.build_ict({"left": hand}, {"left": closed}, objects)
        tokens.append(token[0].numpy())
        masks.append(mask[0].numpy())
        if index in selected:
            trial.data.qpos[:] = states[index]
            mujoco.mj_forward(front.env.model, trial.data)
            overlay = front.render(trial, hand, closed, objects)
            images.append(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            uv = codec.compute_anchor_uv(lemon, front.K, overlay.shape[1], overlay.shape[0])
            anchors.append(np.array([.5, .5], "f4") if uv is None else uv[0].numpy())
    return dict(rgb=np.asarray(images), tokens=np.asarray(tokens),
                mask=np.asarray(masks), anchor=np.asarray(anchors))


def render_group(job):
    config, stats, robot, material, episodes = job
    import torch
    import mujoco
    from inference.policy import ICTPolicy

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    module = front_module(config)
    front = module.FrontPerception
    env = module.make_env(Path(config["scene"]), Path(config["calibration"]),
                          Path(config["menagerie"]), robot, material, "humanego")
    codec = object.__new__(ICTPolicy)
    codec.device, codec.sides, codec.num_hands = "cpu", ["left"], 1
    codec.frame_mode, codec.ict_dim, codec.max_ict = "camera_frame", 20, 8
    codec.use_object_tokens = codec.use_region_attn = True
    codec.pos_mean, codec.pos_std = (np.asarray(stats["pos"][key], "f4") for key in ("mean", "std"))
    perception = front(env, "fixed")
    camera = perception.inv_camera
    trial = SimpleNamespace(data=mujoco.MjData(env.model), rng=None, texture=None)
    env.scene.data = trial.data
    output = Path(config["packed_data"])
    try:
        for name in episodes:
            dest = output / (name + ".h5")
            if dest.exists():
                with h5py.File(dest, "r") as packed:
                    if packed.attrs["source_manifest_sha256"] != config["source_manifest_sha256"]:
                        raise ValueError(f"Cached sample provenance differs for {name}")
                continue
            src = Path(config["source"]) / (name + ".h5")
            with h5py.File(src, "r") as replay:
                states, commands, frames = (replay[key][:] for key in ("qpos", "commands", "frames"))
                board, patch = replay["board_true"][:], replay["front_patch"][0]
            if len(states) != len(commands) + 1 or np.any(np.diff(frames) <= 0):
                raise ValueError(f"Invalid replay timeline for {name}")
            trial.texture = env.table.texture_for(board)
            hands, fruit = replay_state(env, trial, states, camera)
            grasp = np.r_[0, commands[:, -1]].astype("f4")
            images = []
            tokens = []
            masks = []
            anchors = []
            futures = []
            future_masks = []
            next_rows = np.minimum(frames + 25, len(states) - 1)
            for variant in range(2):
                trial.rng = np.random.default_rng(int.from_bytes(sha256(name.encode()).digest()[:4], "little"))
                perception.screen = None if variant == 0 else (tuple(patch), (0, 0, 0))
                log = observations(perception, trial, codec, states, hands, grasp, frames)
                images.append(log["rgb"])
                tokens.append(log["tokens"][frames])
                masks.append(log["mask"][frames])
                anchors.append(log["anchor"])
                futures.append(log["tokens"][next_rows])
                future_masks.append(log["mask"][next_rows])
            # Front-camera dropout retains the measured hand while dropping all visual entities.
            missing = np.zeros_like(tokens[0])
            missing[:, 0] = tokens[0][:, 0]
            missing_mask = np.zeros_like(masks[0])
            missing_mask[:, 0] = True
            missing_future = np.zeros_like(futures[0])
            missing_future[:, 0] = futures[0][:, 0]
            tokens.append(missing)
            masks.append(missing_mask)
            anchors.append(np.full_like(anchors[0], .5))
            futures.append(missing_future)
            future_masks.append(missing_mask)

            targets = encode_window_targets(commands, frames, camera, hands[0], fruit, codec,
                                            perception.K, images[0].shape[1:])
            packed = dict(rgb=np.stack(images, axis=1), x_ict=np.stack(tokens, axis=1),
                          ict_mask=np.stack(masks, axis=1), anchor_uv=np.stack(anchors, axis=1),
                          x_ict_future=np.stack(futures, axis=1), ict_mask_future=np.stack(future_masks, axis=1),
                          frames=frames, front_patch=np.repeat(patch[None], len(frames), axis=0), **targets)
            if not all(np.isfinite(value).all() for value in packed.values()):
                raise ValueError(f"Nonfinite baseline data for {name}")
            partial = dest.with_suffix(".partial")
            with h5py.File(partial, "w") as output_file:
                output_file.attrs["source_manifest_sha256"] = config["source_manifest_sha256"]
                for key, value in packed.items():
                    output_file.create_dataset(key, data=value, compression="lzf" if key == "rgb" else None)
            partial.replace(dest)
            print(name, len(frames), flush=True)
    finally:
        env.close()


def prepare(config, workers, preview):
    source = Path(config["source"]) / "manifest.json"
    manifest = read(source)
    if any(manifest[key] != digest(file) for key, file in
           (("scene_sha256", Path(config["scene"]) / "scene.xml"),
            ("calibration_sha256", config["calibration"]))):
        raise ValueError("The renderer scene or calibration differs from the Marker replay")
    config["source_manifest_sha256"] = digest(source)
    split = manifest["splits"]
    if len(split["train"]) != 320 or len(split["validation"]) != 64 or set(split["train"]) & set(split["validation"]):
        raise ValueError("Expected the original disjoint 320/64 replay split")
    stats = fit_stats(config, split["train"])
    dest = Path(config["packed_data"])
    dest.mkdir(parents=True, exist_ok=True)
    groups = []
    for robot in manifest["robots"]:
        for label, material in manifest["materials"].items():
            ids = [name for name in split["train"] + split["validation"] if name.startswith(f"{robot}_{label}_")]
            lanes = max(1, workers // (len(manifest["robots"]) * len(manifest["materials"])))
            if preview:
                ids = ids[:1]
            for lane in range(lanes):
                if ids[lane::lanes]:
                    groups.append((config, stats, robot, material, ids[lane::lanes]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(render_group, groups))
    if preview:
        return
    for name, windows in manifest["counts"].items():
        with h5py.File(dest / (name + ".h5"), "r") as data, h5py.File(Path(config["source"]) / (name + ".h5"), "r") as orig:
            if len(data["frames"]) != windows or not np.array_equal(data["frames"][:], orig["frames"][:]):
                raise ValueError(f"Window mismatch for {name}")
    write(dest / "dataset.json", dict(splits=split, counts=manifest["counts"], normalization=stats,
                                     source_manifest_sha256=config["source_manifest_sha256"],
                                     camera="fixed front optical; HumanEgo overlay",
                                     controls="original replay commands; 30 Hz interpolation",
                                     total_windows={key: sum(manifest["counts"][n] for n in ids)
                                                    for key, ids in split.items()}))


class ReplayBatches:
    """Keep the shared observation-window sampling and front image augmentation on the GPU."""

    def __init__(self, root, manifest, split, cfg):
        import torch

        self.cfg = cfg
        self.training = split == "train"
        self.pos_std = np.asarray(manifest["normalization"]["pos"]["std"], "f4")
        self.dataset = self
        self.epoch = 0
        self.count = manifest["total_windows"][split]
        arrays = {}
        start = 0
        for name in manifest["splits"][split]:
            count = manifest["counts"][name]
            with h5py.File(root / (name + ".h5"), "r") as source:
                for key, field in source.items():
                    if key == "frames":
                        continue
                    if key not in arrays:
                        arrays[key] = np.empty((self.count, *field.shape[1:]), field.dtype)
                    field.read_direct(arrays[key], dest_sel=np.s_[start:start + count])
            start += count
        if start != self.count:
            raise ValueError(f"Window count differs for {split}")
        self.values = {key: torch.from_numpy(value) for key, value in arrays.items()}

    def __len__(self):
        return (self.count + self.cfg.batch_size - 1) // self.cfg.batch_size

    def __iter__(self):
        import torch
        from torch.nn import functional as F

        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, self.epoch])
        order = rng.permutation(self.count) if self.training else np.arange(self.count)
        layouts = np.zeros(len(self), dtype=int)
        if self.training:
            dual = np.arange(len(self)) % 2 == 1
            rng.shuffle(dual)
            layouts[dual] = rng.choice((0, 1, 2), size=dual.sum(), p=(.60, .25, .15))
        for index, layout in enumerate(layouts):
            start = index * cfg.batch_size
            ids = torch.from_numpy(order[start:start + cfg.batch_size])
            image = self.values["rgb"][ids, min(layout, 1)].permute(0, 3, 1, 2).to(cfg.device)
            source_h, source_w = image.shape[-2:]
            image = F.interpolate(image.float().mul_(1. / 255), size=tuple(cfg.image_size),
                                  mode="bilinear", align_corners=False)
            if self.training:
                gain = torch.empty((len(image), 1, 1, 1), device=image.device).uniform_(.90, 1.10)
                offset = torch.empty_like(gain).uniform_(-.035, .035)
                image = (image * gain + offset).clamp_(0, 1)
            if layout == 1:
                height, width = cfg.image_size
                box = self.values["front_patch"][ids].to(cfg.device)
                source = box.new_tensor([source_w, source_h, source_w, source_h])
                target = box.new_tensor([width, height, width, height])
                x0, y0, x1, y1 = ((box * target + source - 1) // source).unbind(1)
                x = torch.arange(width, device=image.device)[None]
                y = torch.arange(height, device=image.device)[None]
                columns = (x >= x0[:, None]) & (x < x1[:, None])
                rows = (y >= y0[:, None]) & (y < y1[:, None])
                image.masked_fill_((rows[:, :, None] & columns[:, None, :])[:, None], 0)
            elif layout == 2:
                image.zero_()
            result = {"x_rgb": image}
            for key in ("x_ict", "ict_mask", "anchor_uv", "x_ict_future", "ict_mask_future"):
                result[key] = self.values[key][ids, layout].to(cfg.device)
            for key in ("y_action", "y_done", "y_obj_action", "y_2d_trace"):
                result[key] = self.values[key][ids].to(cfg.device)
            yield result


def train(config, epochs, out):
    import torch
    from training import FlowMatchingTrainer as recipe

    root = Path(config["packed_data"])
    manifest = read(root / "dataset.json")
    source_cfg = read(config["humanego_config"])
    options = {field.name: source_cfg[field.name] for field in fields(recipe.TrainConfig) if field.name in source_cfg}
    options.update(out_dir=str(out), MPS_PATHS_TRAIN=manifest["splits"]["train"],
                   MPS_PATHS_EVAL=manifest["splits"]["validation"], epochs=epochs,
                   batch_size=config.get("batch_size", 64),
                   lr=2e-4, warmup_steps=100, use_state_noise=False, make_video=False,
                   enable_aug_rrc=False, enable_aug_target_jittering=False,
                   enable_aug_interpolation=False, enable_aug_temporal_stride=False)
    cfg = recipe.TrainConfig(**options)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "config.json", asdict(cfg))
    write(out / "dataset_stats.json", manifest["normalization"])
    write(out / "training_protocol.json",
          dict(initialization="random", front_image_batches={"clear": .80, "masked": .125, "dropout": .075},
               source_manifest_sha256=manifest["source_manifest_sha256"], packed_manifest_sha256=digest(root / "dataset.json"),
               observation_windows=manifest["total_windows"], action_label_rate_hz=30,
               camera="fixed front optical", selection="final EMA", per_episode_last_action_padding=True))
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    training = ReplayBatches(root, manifest, "train", cfg)
    validation = ReplayBatches(root, manifest, "validation", cfg)
    names = ("single_hand", "pred_horizon", "max_ict", "patch_size", "vision_embed_dim",
             "num_decoder_layers", "num_heads", "mlp_ratio", "dropout", "use_pcd_features",
             "use_aux_obj_dynamics", "use_aux_visual_foresight", "use_aux_temporal_contrastive",
             "use_region_attn", "use_pre_norm", "use_ctx_norm", "use_done_in_flow")
    network = recipe.FlowMatchingModel(**{name: getattr(cfg, name) for name in names},
                                      img_size=tuple(cfg.image_size), horizon_weighting=cfg.model_horizon_weighting,
                                      horizon_beta=cfg.model_horizon_beta).to(cfg.device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    ema = recipe.EMAModel(network, decay=cfg.ema_decay)
    identity = dict(config=asdict(cfg), packed_manifest_sha256=digest(root / "dataset.json"))
    notes = out / "epochs.jsonl"
    resume = out / "resume.pt"
    first, steps = 1, 0
    if resume.is_file():
        saved = torch.load(resume, map_location=cfg.device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Resume data or training settings differ")
        network.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        ema.shadow = saved["ema"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["gpu_rng"].cpu())
        first, steps = saved["epoch"] + 1, saved["steps"]
        del saved
    print(dict(train_windows=training.count, validation_windows=validation.count,
               updates_per_epoch=len(training), epochs=epochs, first_epoch=first), flush=True)
    for epoch in range(first, epochs + 1):
        training.epoch = epoch
        losses, steps = recipe.train_one_epoch(network, training, optimizer, scaler, cfg, epoch,
                                               steps, len(training) * epochs, ema)
        row = dict(epoch=epoch, steps=steps, loss=losses["loss"])
        write(out / "status.json", row)
        with notes.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(row, flush=True)
        if epoch % 4 == 0 or epoch == epochs:
            temporary = resume.with_suffix(".partial")
            torch.save(dict(identity=identity, epoch=epoch, steps=steps, model=network.state_dict(),
                            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), ema=ema.shadow,
                            cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), temporary)
            temporary.replace(resume)
    ema.apply_shadow()
    target = out / "latest.pt"
    temporary = target.with_suffix(".partial")
    torch.save(dict(epoch=epochs, global_step=steps, model=network.state_dict(), cfg=asdict(cfg)), temporary)
    temporary.replace(target)
    metrics = recipe.eval_ode_inference(network, validation, cfg=cfg, max_batches=None)
    write(out / "validation.json", metrics)
    write(out / "status.json", dict(state="complete", epoch=epochs, steps=steps, sha256=digest(target),
                                   train_windows=training.count, validation_windows=validation.count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--workers", type=int, default=16)
    prep.add_argument("--preview", action="store_true")
    fit = stages.add_parser("train")
    fit.add_argument("--epochs", type=int, default=48)
    fit.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = read(args.config)
    if args.stage == "prepare":
        prepare(config, args.workers, args.preview)
    else:
        train(config, args.epochs, args.out)


if __name__ == "__main__":
    main()
