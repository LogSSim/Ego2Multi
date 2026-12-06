"""Run the upstream HumanEgo model and objectives on paired camera-frame replay windows."""
import argparse
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

import training.FlowMatchingDataloader as data
import training.FlowMatchingTrainer as trainer
from utils.utils_math import normalize_o6d

from select49 import read, sha, write
from setting49 import OUT, UPSTREAM, task_data


def project(poses, k):
    center = poses[..., :3, 3]
    pixels = center @ k.T
    return np.clip(pixels[..., :2] / pixels[..., 2:] / [320, 180], 0., 1.).astype("f4")


def encode(poses, mean, std):
    pos = (poses[..., :3, 3] - mean) / (std + 1e-8)
    rot = normalize_o6d(poses[..., :3, :2].reshape(-1, 6)).reshape(*poses.shape[:-2], 6)
    return np.concatenate((pos, rot), axis=-1)


def augment_image(rgb, idx, training, image_size):
    if training:
        rng = np.random.RandomState(7 + idx * 7)
        if rng.rand() < data.AUG_RRC_PROB:
            y, x, height, width = data.get_rrc_params(rgb.shape[0], rgb.shape[1],
                                                      data.AUG_RRC_SCALE, data.AUG_RRC_RATIO, rng)
            rgb = rgb[y:y + height, x:x + width]
    rgb = cv2.resize(rgb, (image_size[1], image_size[0]), interpolation=cv2.INTER_LINEAR)
    if training:
        rgb = rgb.astype("f4") / 255.
        rng = np.random.RandomState(7 + idx * 888)
        if rng.rand() < data.AUG_CUTOUT_PROB:
            rgb = data.apply_random_erasing(rgb, rng, data.AUG_CUTOUT_PROB, data.AUG_CUTOUT_N_HOLES, data.AUG_CUTOUT_SIZE)
        rng = np.random.RandomState(7 + idx * 9973)
        rgb = data.apply_photometric_aug(rgb, rng, data.AUG_IMG_PROB, data.AUG_BRIGHTNESS_DELTA,
                                         data.AUG_CONTRAST_DELTA, data.AUG_GAMMA_DELTA,
                                         data.AUG_NOISE_STD, data.AUG_BLUR_PROB, data.AUG_BLUR_KSIZE,
                                         data.AUG_GRAY_PROB, data.AUG_HUE_DELTA, data.AUG_SAT_RANGE)
        rgb = np.rint(np.clip(rgb, 0., 1.) * 255).astype("u1")
    return rgb.transpose(2, 0, 1)


class ReplayWindows(Dataset):
    def __init__(self, sessions, image_size, stats, enable_augmentation=False, **_):
        mean = np.asarray(stats["pos"]["mean"], dtype="f4")
        std = np.asarray(stats["pos"]["std"], dtype="f4")
        self.pos_std = std
        groups = []
        rows_seen = 0
        transform = data.FlowMatchingDataloader.__new__(data.FlowMatchingDataloader)
        for key, value in dict(hand_entity_key="hands", single_hand=True, single_hand_side="left",
                               use_object_tokens=True, max_ict=8, ict_dim=20, pos_mean=mean, pos_std=std).items():
            setattr(transform, key, value)
        for spec in sessions:
            with np.load(spec.mps_path, allow_pickle=False) as z:
                arrays = {key: z[key] for key in z.files}
            rows, w2c, k = (arrays[key] for key in ("frames", "w2c", "k"))
            count = len(rows)
            n_steps = len(arrays["cmd30"])
            future = np.minimum(rows[:, None] * 2 + np.arange(1, 51), n_steps - 1)
            hand = w2c @ arrays["cmd30"][future]
            objects = w2c @ arrays["anchor30"][future]
            grip = arrays["grasp30"]
            labels = encode(hand, mean, std)
            if enable_augmentation:
                for idx in range(count):
                    rng = np.random.RandomState(7 + 123 * (rows_seen + idx))
                    labels[idx, :, :3] += rng.randn(50, 3) * data.AUG_TARGET_POS_STD / std
                    labels[idx, :, 3:] += rng.randn(50, 6) * (data.AUG_TARGET_ROT_STD / 180.)
            y_action = np.concatenate((labels, grip[future][..., None]), axis=-1)
            ict, masks, ict_future, masks_future = [], [], [], []
            for row, h, observed, later in zip(rows, arrays["hand"], arrays["observed"], future[:, -1], strict=True):
                def record(hand_pose, grasp, objects):
                    return {"metadata": {"anchor_key": "obj1"},
                            "entities": {"hands": {"left": {"T_hand_to_world": hand_pose, "grasp": grasp}},
                                         "objects": {f"obj{i + 1}": {"T_obj_to_world": value}
                                                     for i, value in enumerate(objects)}}}
                packed = (record(h, grip[row * 2], observed),
                          record(arrays["hand30"][later], grip[later],
                                 (arrays["observed_anchor30"][later], observed[1])))
                (state, _, mask), (next_state, _, next_mask) = [transform._build_ict(item, w2c) for item in packed]
                ict.append(state)
                masks.append(mask)
                ict_future.append(next_state)
                masks_future.append(next_mask)
            rgb = [augment_image(image, rows_seen + i, enable_augmentation, image_size) for i, image in enumerate(arrays["rgb"])]
            groups.append(dict(
                x_rgb=np.asarray(rgb), x_ict=np.asarray(ict), ict_mask=np.asarray(masks),
                y_action=y_action.astype("f4"), y_obj_action=encode(objects, mean, std).astype("f4"),
                y_2d_trace=np.stack((project(hand, k), project(objects, k)), axis=2),
                y_done=(future >= n_steps - 1).astype("f4")[..., None],
                anchor_uv=project(w2c @ arrays["observed"][:, 0], k),
                x_ict_future=np.asarray(ict_future), ict_mask_future=np.asarray(masks_future),
            ))
            rows_seen += count
        self.values = {key: torch.from_numpy(np.concatenate([group[key] for group in groups])) for key in groups[0]}
        self.length = rows_seen

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        row = {key: values[index] for key, values in self.values.items()}
        row["x_rgb"] = row["x_rgb"].float().mul_(1. / 255.)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack", "red", "lemon"))
    args = parser.parse_args()
    source = task_data(args.task) / "manifest.json"
    dataset = OUT / "data" / f"{args.task}_humanego"
    info = read(dataset / "dataset.json")
    manifest = read(source)
    if info["source_manifest_sha256"] != sha(source) or info["splits"] != manifest["splits"]:
        raise ValueError("HumanEgo and Ours should use exactly the same replay split")
    if info["counts"] != manifest["counts"]:
        raise ValueError("HumanEgo and Ours have different observation start counts")
    out = OUT / "fit" / args.task / "humanego"
    out.mkdir(parents=True, exist_ok=True)
    points = []
    for name in info["splits"]["train"]:
        with np.load(dataset / (name + ".npz"), allow_pickle=False) as saved:
            if str(saved["source_sha"]) != manifest["training_and_validation_replays"][name]["sha256"]:
                raise ValueError(f"Unmatched replay bytes for {name}")
            points.append((saved["w2c"] @ saved["cmd30"])[:, :3, 3])
    positions = np.concatenate(points)
    stats = {"pos": {"mean": positions.mean(axis=0).tolist(), "std": np.maximum(positions.std(axis=0), 1e-5).tolist()}}
    write(out / "dataset_stats.json", stats)
    write(out / "data_identity.json", dict(replay_manifest_sha256=sha(source), observation_windows=info["counts"],
                                            replay_count={key: len(value) for key, value in info["splits"].items()},
                                            epochs=48, batch_size=64, selection="final EMA"));
    raw = yaml.safe_load((UPSTREAM / "cfg/training/serve_bread/HumanEgo.yaml").read_text())
    allowed = {field.name for field in fields(trainer.TrainConfig)}
    options = {key: value for key, value in raw.items() if key in allowed}
    options.update(
        model_horizon_weighting=raw["model_h_weighting"], model_horizon_beta=raw["model_h_beta"],
        task=None, data_sources=None, out_dir=str(out), single_hand_side="left",
        use_aux_obj_dynamics=True, use_aux_visual_foresight=True, use_aux_temporal_contrastive=True,
        use_state_noise=True, state_grasp_noise_std=.02, make_video=False,
        enable_aug_interpolation=False, num_workers=0, batch_size=64, epochs=48, eval_every=48,
        MPS_PATHS_TRAIN=[str(dataset / (name + ".npz")) for name in info["splits"]["train"]],
        MPS_PATHS_EVAL=[str(dataset / (name + ".npz")) for name in info["splits"]["validation"]],
    )
    trainer.FlowMatchingDataloader = ReplayWindows
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    trainer.main(trainer.TrainConfig(**options))
    weight = out / "latest.pt"
    if not weight.is_file():
        raise RuntimeError("Upstream training finished without its final checkpoint")
    write(out / "status.json", dict(state="complete", epoch=48, sha256=sha(weight),
                                     manifest_sha256=sha(source), total_windows=info["counts"]))


if __name__ == "__main__":
    main()
