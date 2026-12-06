"""Identical-budget RGB / RGB-D fine-tunes on paired real HEAD and simulated right."""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"preprocess"), str(ROOT/"preours/ego_scene_v1")]
from camera_pose_tokens import CAMERA_CONDITIONING
from hybrid_model import HybridMarkerICT, trajectory
from hybrid_views import RECIPE, model_images
from train import (EMAModel, HORIZON, INIT, configuration, normalize_o6d, normalize_pos, save_torch,
                   set_seed, sha, train_one_epoch, write)
from train_humanego_head_1118 import evaluate


class Batches:
    def __init__(self, folder, names, manifest, cfg, stats, training):
        self.cfg, self.training, self.epoch = cfg, training, 0
        self.depth = cfg.view_channels == 4
        self.count = sum(manifest["counts"][name]["windows"] for name in names)
        self.arrays, self.paths = {}, []
        start = 0
        mean, std = (np.array(stats["pos"][key], "f4") for key in ("mean", "std"))
        for name in names:
            shard = folder/(name+".h5")
            if "shard_sha256" in manifest and sha(shard) != manifest["shard_sha256"][name]:
                raise ValueError(f"Changed training pixels or labels: {shard}")
            with h5py.File(shard) as f:
                rows = f["rows"][:]
                n = len(rows)
                for key in ["rgb", "ict", "mask", "uv"] + (["depth_mm"] if self.depth else []):
                    field = f[key]
                    if key not in self.arrays:
                        self.arrays[key] = np.empty((self.count, *field.shape[1:]), field.dtype)
                    field.read_direct(self.arrays[key], dest_sel=np.s_[start:start+n])
                hands = f["T_marker_grasp"][:]
                future = rows[:,None] + np.arange(1, HORIZON+1)
                action = np.column_stack([normalize_pos(hands[:, :3, 3], mean, std),
                    normalize_o6d(hands[:, :3, :2].reshape(-1, 6)), f["grasp_state"][:]]).astype("f4")
                np.testing.assert_allclose(f["ict"][:, 0, 1:10], action[rows, :9], atol=3e-5)
                for key, array in [("y_action", action[future]), ("y_done", (future == len(hands)-1)[...,None].astype("f4"))]:
                    if key not in self.arrays:
                        self.arrays[key] = np.empty((self.count, *array.shape[1:]), array.dtype)
                    self.arrays[key][start:start+n] = array
                self.paths.extend(f"{name}/{row}" for row in rows)
                start += n
        if start != self.count:
            raise ValueError("Different number of complete windows in the manifest")
        self.arrays = {k: torch.from_numpy(v.view(np.int16) if k == "depth_mm" else v) for k,v in self.arrays.items()}

    def __len__(self):
        return (self.count+self.cfg.batch_size-1)//self.cfg.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.cfg.seed, self.epoch])
        order = rng.permutation(self.count) if self.training else np.arange(self.count)
        for idx in torch.from_numpy(order).split(self.cfg.batch_size):
            def get(key):
                return self.arrays[key].index_select(0, idx)
            pixels = model_images(get("rgb").to(self.cfg.device),
                                  get("depth_mm").to(self.cfg.device) if self.depth else None,
                                  self.cfg.image_size, self.training)
            yield dict(x_rgb=pixels, x_ict=get("ict"), ict_mask=get("mask"), anchor_uv=get("uv"),
                       y_action=get("y_action"), y_done=get("y_done"), json_path=[self.paths[i] for i in idx.tolist()])


def reference(model, cfg, val, out):
    index = np.array([0, val.count//2, val.count-1])
    arrays = val.arrays
    device = cfg.device
    rgbs = arrays["rgb"][index].to(device)
    depth = arrays["depth_mm"][index].to(device) if val.depth else None
    noise = np.random.default_rng(713).standard_normal((len(index), HORIZON, 10), dtype="f4")
    def predict(colors, depths):
        image = model_images(colors, depths, cfg.image_size)
        return trajectory(model, image, *(arrays[k][index].to(device) for k in ("ict","mask","uv")),
                          torch.from_numpy(noise).to(device), cfg.num_inference_steps).cpu().numpy()
    pred = predict(rgbs, depth)
    color_deltas, depth_deltas = [], []
    for view in range(2):
        colors = rgbs.clone()
        colors[:, view] = 0
        color_deltas.append(float(np.abs(pred-predict(colors, depth)).max()))
    if min(color_deltas) <= 1e-5:
        raise ValueError(f"Missing RGB sensitivity for one view: {color_deltas}")
    if depth is not None:
        for view in range(2):
            other = depth.clone()
            other[:, view] = 0
            depth_deltas.append(float(np.abs(pred-predict(rgbs, other)).max()))
        if min(depth_deltas) <= 1e-5:
            raise ValueError(f"Missing depth sensitivity for one view: {depth_deltas}")
    np.savez_compressed(out/"reference.npz", rgb=rgbs.cpu().numpy(), noise=noise, prediction=pred,
                        ict=arrays["ict"][index].numpy(), mask=arrays["mask"][index].numpy(),
                        uv=arrays["uv"][index].numpy(), rows=np.asarray(val.paths)[index],
                        **({"depth_mm": depth.cpu().numpy().astype("u2")} if val.depth else {}))
    return dict(head_right_rgb_ablation_max_normalized_delta=color_deltas,
                head_right_depth_ablation_max_normalized_delta=depth_deltas)


def main(args):
    manifest = json.loads((args.data/"manifest.json").read_text())
    split = manifest["split"]
    if (manifest["recipe"] != RECIPE or len(split["train"]) != 49 or len(split["validation"]) != 1
            or set(split["train"]) & set(split["validation"])):
        raise ValueError("Incompatible observation recipe or split")
    saved = torch.load(INIT, map_location="cpu", weights_only=False)
    stats = saved["stats"]
    cfg = configuration(dict(epochs=args.epochs, horizon=50, seed=7), "head_marker_ICT", args.out)
    cfg.batch_size, cfg.lr, cfg.warmup_steps, cfg.num_workers = args.batch, 5e-5, 100, 0
    cfg.enable_aug_rrc = cfg.enable_aug_cutout = cfg.enable_aug_interpolation = cfg.enable_aug_target_jittering = False
    cfg.view_channels = 4 if args.profile == "ours_rgbd" else 3
    cfg_values = dict(asdict(cfg), view_channels=cfg.view_channels)
    set_seed(cfg.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    model = HybridMarkerICT(cfg).to(cfg.device)
    model.warm_start(saved["model"])
    del saved
    identity = dict(profile=args.profile, recipe=RECIPE, channels=cfg.view_channels, source=str(INIT),
        source_sha256=sha(INIT), data_manifest_sha256=sha(args.data/"manifest.json"), seed=cfg.seed,
        epochs=cfg.epochs, batch=cfg.batch_size, views=manifest["view_order"], camera_conditioning=CAMERA_CONDITIONING,
        right_camera_serial=manifest["right_camera_serial"], right_camera_sha256=manifest["right_camera_sha256"],
        selection="fixed final EMA epoch")
    write(args.out/"config.json", identity)
    train = Batches(args.data, split["train"], manifest, cfg, stats, True)
    val = Batches(args.data, split["validation"], manifest, cfg, stats, False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    ema = EMAModel(model, decay=cfg.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    resume = args.out/"resume.pt"
    start, step = 1, 0
    if resume.exists():
        saved = torch.load(resume, map_location=cfg.device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Resume checkpoint configuration mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        ema.shadow = saved["ema"]
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        start, step = saved["epoch"]+1, saved["step"]
        del saved
    print(f"{args.profile}: {train.count} training windows, {val.count} validation windows", flush=True)
    for epoch in range(start, cfg.epochs+1):
        train.epoch = epoch
        losses, step = train_one_epoch(model, train, opt, scaler, cfg, epoch, step, len(train)*cfg.epochs, ema)
        row = dict(epoch=epoch, steps=step, loss=float(losses["loss"]))
        write(args.out/"status.json", row)
        print(json.dumps(row), flush=True)
        if epoch % 4 == 0 or epoch == cfg.epochs:
            save_torch(resume, dict(identity=identity, epoch=epoch, step=step, model=model.state_dict(), ema=ema.shadow,
                                   opt=opt.state_dict(), scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state()))
    ema.apply_shadow()
    ckpt = args.out/"best.pt"
    save_torch(ckpt, dict(model=model.state_dict(), cfg=cfg_values, stats=stats, epoch=cfg.epochs,
                          experiment=identity, steps=step))
    metrics, hold, _ = evaluate(model, val, cfg, stats)
    ablations = reference(model, cfg, val, args.out)
    write(args.out/"validation.json", dict(model=metrics, hold_current_pose=hold,
          validation_episode=split["validation"][0], **ablations))
    write(args.out/"status.json", dict(state="complete", epoch=cfg.epochs, steps=step, sha256=sha(ckpt),
                                      training_windows=train.count, validation_windows=val.count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=("ours_rgb","ours_rgbd"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)
