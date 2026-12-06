"""Train the front-only baseline on the original 49/1 windows and matched front masks."""
import argparse
import fcntl
import json
from pathlib import Path
import random
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

import train_embodiment_camera as marker
from embodiment_tokens import RGBD_DUAL_VIEW_PROBABILITIES
import training.FlowMatchingTrainer as trainer
from select49 import read, sha, write
from setting2000 import BATCH_SIZE, EPOCHS, REFERENCE_META, TASKS, budget, fixed_inputs_sha, task_data
from train2000 import atomic_torch

OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_front_20261202")
DATA = Path("/opt/ego2multi/workspace/data/humanego/ego_49_1_front_20261202")


def load_front_data(task, role, manifest, stats, original_stats):
    values = {}
    for name in manifest["splits"][role]:
        path = task_data(task) / (name + ".h5")
        expected = manifest["training_and_validation_replays"][name]["sha256"]
        if sha(path) != expected:
            raise ValueError(f"Frozen replay changed: {name}")
        with h5py.File(path) as replay:
            sample = dict(rgb=replay["rgb"][:, :1], ict=replay["ict"][:, :1], mask=replay["mask"][:, :1],
                          uv=replay["uv"][:, :1, :1], visibility=replay["visibility"][:, :1],
                          front_patch=replay["front_patch"][:], y_action=replay["y_action"][:],
                          y_done=replay["y_done"][:])
        if role == "train":
            with np.load(DATA / task / (name + ".npz")) as extra:
                if str(extra["record_sha256"]) != expected:
                    raise ValueError(f"Mismatched geometry for {name}")
                for k in ("ict", "mask", "uv", "visibility"):
                    sample[k] = np.concatenate([sample[k], extra[k]], axis=1)
        if len(sample["rgb"]) != manifest["counts"][name] or sample["visibility"][..., 1].any():
            raise ValueError(f"Unexpected windows or right-view visibility for {name}")
        for k, v in sample.items():
            values.setdefault(k, []).append(v)
    result = {k: np.concatenate(v) for k, v in values.items()}
    marker.convert_normalization(result, original_stats, stats)
    return result


class FrontBatches:
    def __init__(self, values, cfg, train):
        self.cfg = cfg
        self.train = train
        self.epoch = 0
        self.values = {k: torch.from_numpy(v).to(cfg.device) for k, v in values.items()}
        self.count = len(values["rgb"])

    def __len__(self):
        return (self.count + self.cfg.batch_size - 1) // self.cfg.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.cfg.seed, self.epoch])
        order = rng.permutation(self.count) if self.train else np.arange(self.count)
        layouts = np.zeros(len(self), dtype=int)
        if self.train:
            layouts = np.arange(len(self)) % 2
            rng.shuffle(layouts)
            dual_slots = layouts == 1
            layouts[dual_slots] = rng.choice((1, 2, 3), dual_slots.sum(), p=RGBD_DUAL_VIEW_PROBABILITIES)
        for batch, view in enumerate(layouts):
            ids = torch.as_tensor(order[batch * self.cfg.batch_size:(batch + 1) * self.cfg.batch_size],
                                  device=self.cfg.device)
            pixels = self.values["rgb"][ids, 0]
            n, height, width, _ = pixels.shape
            image = pixels.permute(0, 3, 1, 2).float().mul_(1/255)
            image = F.interpolate(image, size=tuple(self.cfg.image_size), mode="bilinear", align_corners=False)
            if self.train:
                gain = torch.empty((n, 1, 1, 1), device=image.device).uniform_(.90, 1.10)
                offset = torch.empty_like(gain).uniform_(-.035, .035)
                image = (image * gain + offset).clamp_(0, 1)
            if view == 2:
                encoder_h, encoder_w = self.cfg.image_size
                patch = self.values["front_patch"][ids]
                source = patch.new_tensor([width, height, width, height])
                encoder = patch.new_tensor([encoder_w, encoder_h, encoder_w, encoder_h])
                x0, y0, x1, y1 = ((patch * encoder + source - 1) // source).unbind(dim=1)
                x = torch.arange(encoder_w, device=image.device)[None, :]
                y = torch.arange(encoder_h, device=image.device)[None, :]
                region = ((x >= x0[:, None]) & (x < x1[:, None]))[:, None, :]
                region = region & ((y >= y0[:, None]) & (y < y1[:, None]))[:, :, None]
                image.masked_fill_(region[:, None], 0)
            elif view == 3:
                image.zero_()
            mode = max(0, int(view) - 1)
            yield dict(x_rgb=image.unsqueeze(1), x_ict=self.values["ict"][ids, mode],
                       ict_mask=self.values["mask"][ids, mode], anchor_uv=self.values["uv"][ids, mode],
                       y_action=self.values["y_action"][ids], y_done=self.values["y_done"][ids],
                       visibility=self.values["visibility"][ids, mode].float())


def save_weights(task, model, ema, cfg, stats, protocol, epoch, steps, phase):
    path = OUT / "weights" / phase / task / "policy.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = dict(model.state_dict())
    weights.update(ema.shadow)
    atomic_torch(path, dict(model=weights, cfg=vars(cfg), stats=stats, experiment=protocol,
                            epoch=epoch, steps=steps, variant="two_head_marker_ICT"))
    write(path.parent / "verified.json", dict(phase=phase, epoch=epoch, steps=steps,
          manifest_sha256=protocol["data_manifest_sha256"], sha256=sha(path)))


def fit(task, directory):
    meta = read(REFERENCE_META)
    manifest_path = task_data(task) / "manifest.json"
    manifest = read(manifest_path)
    if sha(manifest_path) != fixed_inputs_sha(task) or [len(manifest["splits"][r]) for r in ("train", "validation")] != [49, 1]:
        raise ValueError("Frozen 49/1 split differs")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    cfg = SimpleNamespace(**meta["cfg"])
    cfg.epochs, cfg.batch_size, cfg.out_dir = EPOCHS, BATCH_SIZE, str(directory)
    cfg.device, cfg.use_state_noise, cfg.num_workers = "cuda", False, 0
    cfg.lr, cfg.warmup_steps = 2e-4, 100
    trainer.set_seed(cfg.seed)
    stats = marker.training_stats(task_data(task), manifest["splits"]["train"])
    train, validation = (FrontBatches(load_front_data(task, role, manifest, stats, meta["dataset_stats"]),
                                      cfg, role == "train") for role in ("train", "validation"))
    model = marker.TwoHeadMarkerICT(cfg).to(cfg.device)
    steps_per_epoch = len(train)
    total = budget(task, "final")[1]
    if steps_per_epoch * EPOCHS != total:
        raise ValueError("Different update count from the paired Ours training run")
    protocol = dict(task=task, method="single_front_scratch", initialization="random",
                    data_manifest_sha256=sha(manifest_path), seed=cfg.seed, epochs=EPOCHS, batch=BATCH_SIZE,
                    train_replays=49, validation_replays=1, windows=train.count, validation_windows=validation.count,
                    steps_per_epoch=steps_per_epoch, total_steps=total, rgb_views=["fix"], pose_views=["fix"],
                    right_depth=False, embodiment_conditioning="free_gripper_one_hot_v1", lr=cfg.lr,
                    warmup=cfg.warmup_steps, augmentation="same per-epoch front-mask assignment as the mixed-view model",
                    architecture_metadata_sha256=sha(REFERENCE_META))
    write(directory / "protocol.json", protocol)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    ema = trainer.EMAModel(model, decay=cfg.ema_decay)
    resume = directory / "resume.pt"
    epoch0, steps = 1, 0
    if resume.is_file():
        record = torch.load(resume, map_location="cpu", weights_only=False)
        if record["protocol"] != protocol:
            raise ValueError("Resume state belongs to a different setting")
        model.load_state_dict(record["model"])
        optimizer.load_state_dict(record["optimizer"])
        scaler.load_state_dict(record["scaler"])
        ema.shadow = {k: v.to(cfg.device) for k, v in record["ema"].items()}
        torch.set_rng_state(record["cpu_rng"])
        torch.cuda.set_rng_state(record["gpu_rng"])
        random.setstate(record["python_rng"])
        np.random.set_state(record["numpy_rng"])
        epoch0, steps = record["epoch"] + 1, record["steps"]
        del record
    print(protocol, "start epoch", epoch0, flush=True)
    for epoch in range(epoch0, EPOCHS + 1):
        train.epoch = epoch
        loss, steps = trainer.train_one_epoch(model, train, optimizer, scaler, cfg, epoch, steps, total, ema)
        if steps != epoch * steps_per_epoch:
            raise ValueError("Training update count changed")
        if epoch == epoch0 or epoch % 5 == 0:
            row = dict(state="training", epoch=epoch, steps=steps, total_steps=total, loss=loss["loss"], lr=loss["lr"])
            write(directory / "status.json", row)
            with (directory / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(row, flush=True)
        if epoch % 40 == 0:
            atomic_torch(resume, dict(protocol=protocol, epoch=epoch, steps=steps, model=model.state_dict(),
                         ema=ema.shadow, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         gpu_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state(),
                         python_rng=random.getstate(), numpy_rng=np.random.get_state()))
    save_weights(task, model, ema, cfg, stats, protocol, EPOCHS, steps, "final")
    ema.apply_shadow()
    metrics, _ = marker.evaluate(model, validation, cfg, stats)
    write(directory / "validation.json", metrics)
    write(directory / "status.json", dict(state="complete", epoch=EPOCHS, steps=steps, total_steps=total,
                                          sha256=sha(OUT / "weights" / "final" / task / "policy.pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    out = OUT / "fit" / args.task
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.task, out)
