"""Equal-budget HumanEgo fine-tunes for camera and marker-reset ablations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from camera_pose_tokens import CAMERA_CONDITIONING, add_camera_tokens
from train import (EMAModel, HORIZON, INIT, TwoHeadMarkerICT, configuration, evaluate,
                   normalize_o6d, normalize_pos, save_torch, set_seed, sha, train_one_epoch, write)


def load_split(root, manifest, names, stats, camera_tokens=False):
    size = sum(manifest["counts"][name][0] for name in names)
    arrays = {}
    start = 0
    mean, std = (np.array(stats["pos"][k], dtype="f4") for k in ("mean", "std"))
    for name in names:
        with h5py.File(root / (name+".h5")) as f:
            rows = f["rows"][:]
            n = len(rows)
            future = rows[:,None] + np.arange(1,HORIZON+1)
            targets = []
            source = f["source_actions"][:]
            grasp = f["source_grasp"][:]
            for twb in f["board_est"][:]:
                b_from_w = np.linalg.inv(twb)
                rel = b_from_w @ source
                np.testing.assert_allclose((twb @ rel)[future], source[future], atol=2e-6)
                xyz = normalize_pos(rel[:,:3,3], mean, std)
                o6d = normalize_o6d(rel[:,:3,:2].reshape(-1,6))
                targets.append(np.column_stack((xyz,o6d,grasp))[future].astype("f4"))
            values = dict(y_action=np.stack(targets, axis=1), y_done=(future == len(source)-1).astype("f4")[...,None],
                          visibility=f["object_valid"][:,:,0:2,1])
            for key in ("rgb", "ict", "mask", "uv"):
                field = f[key]
                if key not in arrays:
                    arrays[key] = np.empty((size,*field.shape[1:]), field.dtype)
                field.read_direct(arrays[key], dest_sel=np.s_[start:start+n])
            for key, value in values.items():
                if key not in arrays:
                    arrays[key] = np.empty((size,*value.shape[1:]), value.dtype)
                arrays[key][start:start+n] = value
            if camera_tokens:
                board_from_world = np.linalg.inv(f["board_est"][:])
                # Each board has its own RGB reset estimate; HEAD/wrist may move per frame.
                cameras = board_from_world[None,:,None] @ f["cameras"][:][:,None]
                for k, views in enumerate(manifest["layouts"].values()):
                    index = np.s_[start:start+n,:,k]
                    arrays["ict"][index], arrays["mask"][index] = add_camera_tokens(
                        arrays["ict"][index], arrays["mask"][index], cameras[:,:,views])
            start += n
    if start != size:
        raise ValueError("Wrong window count")
    return {key:torch.from_numpy(arr) for key, arr in arrays.items()}


class Batches:
    def __init__(self, values, cfg, layouts, selected, boards, training=False):
        self.values, self.cfg, self.layouts = values, cfg, layouts
        self.selected, self.boards, self.training = selected, boards, training
        self.count = len(values["rgb"])
        self.epoch = 0

    def __len__(self):
        return (self.count+self.cfg.batch_size-1)//self.cfg.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.cfg.seed, self.epoch])
        order = rng.permutation(self.count) if self.training else np.arange(self.count)
        cycle = np.resize(np.array(self.selected), len(self))
        if self.training:
            rng.shuffle(cycle)
        # Each update sees one hardware configuration; board placement varies among recordings.
        for n, layout in enumerate(cycle):
            idx = torch.from_numpy(order[n*self.cfg.batch_size:(n+1)*self.cfg.batch_size])
            choices = rng.integers(0, 2, len(idx)) if self.training and len(self.boards) == 2 else np.zeros(len(idx), int)
            boards = torch.from_numpy(np.asarray(self.boards)[choices])
            k = list(self.layouts).index(layout)
            views = torch.tensor(self.layouts[layout])
            pixels = self.values["rgb"][idx[:,None],boards[:,None],views[None,:]].to(self.cfg.device)
            b,v,h,w,c = pixels.shape
            rgb = pixels.flatten(0,1).permute(0,3,1,2).float().mul_(1/255)
            rgb = F.interpolate(rgb, size=tuple(self.cfg.image_size), mode="bilinear", align_corners=False)
            if self.training:
                gain = torch.empty((b*v,1,1,1),device=self.cfg.device).uniform_(.90,1.10)
                offset = torch.empty_like(gain).uniform_(-.035,.035)
                rgb = (rgb*gain+offset).clamp_(0.,1.)
            def read(key, *indices):
                return self.values[key][indices].to(self.cfg.device)
            yield dict(x_rgb=rgb.reshape(b,v,c,*self.cfg.image_size), x_ict=read("ict",idx,boards,k),
                       ict_mask=read("mask",idx,boards,k), anchor_uv=read("uv",idx,boards,k)[:,:v],
                       y_action=read("y_action",idx,boards), y_done=read("y_done",idx),
                       visibility=read("visibility",idx,boards))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arm", choices=("mixed", "static", "right", "wrist", "ego_mixed", "ego_static"), required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--camera-pose-tokens", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = torch.load(INIT, map_location="cpu", weights_only=False)
    manifest = json.loads((args.data/"manifest.json").read_text())
    split, layouts = manifest["split"], manifest["layouts"]
    assert len(split["train"])==49 and len(split["validation"])==1 and not set(split["train"]) & set(split["validation"])
    selected = [args.arm] if args.arm in ("right","wrist") else list(layouts)
    boards = [0] if args.arm in ("static","ego_static") else [0,1]
    primary = manifest.get("train_primary","calibrated fixed front")
    if args.arm.startswith("ego_") != (primary == "recorded moving ego"):
        raise ValueError("Training branch and recorded primary camera differ")
    cfg = configuration(dict(epochs=args.epochs, horizon=HORIZON, seed=7), "head_marker_ICT", args.out)
    cfg.batch_size, cfg.lr, cfg.warmup_steps, cfg.num_workers = args.batch, 5e-5, 100, 0
    cfg.enable_aug_rrc = cfg.enable_aug_cutout = cfg.enable_aug_interpolation = cfg.enable_aug_target_jittering = False
    set_seed(cfg.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    stats = baseline["stats"]
    model = TwoHeadMarkerICT(cfg).to(cfg.device)
    missing, unexpected = model.load_state_dict(baseline["model"], strict=False)
    if missing != ["rgb_embed.side_bias"] or unexpected:
        raise ValueError("Incompatible original head_marker_ICT weights")
    del baseline
    identity = dict(arm=args.arm, layouts=selected, board_conditions=boards, source=str(INIT),
                    source_sha256=sha(INIT), seed=cfg.seed, data_manifest_sha256=sha(args.data/"manifest.json"),
                    selection="fixed final EMA epoch", epochs=args.epochs, batch=args.batch)
    if args.arm.startswith("ego_"):
        identity["train_primary"] = primary
    if args.camera_pose_tokens:
        identity["camera_conditioning"] = CAMERA_CONDITIONING
    if "scene" in manifest:
        geometry = json.loads((Path(manifest["scene"])/"reconstruction.json").read_text())
        if "right_realsense" in geometry:
            right = geometry["right_realsense"]
            identity.update(right_camera_serial=right["serial"],
                            right_camera_sha256=right["sha256"]["extrinsics_realsense.yaml"])
    write(args.out/"config.json", identity)
    train = load_split(args.data, manifest, split["train"], stats, args.camera_pose_tokens)
    val = load_split(args.data, manifest, split["validation"], stats, args.camera_pose_tokens)
    batches = Batches(train,cfg,layouts,selected,boards,training=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    ema = EMAModel(model, decay=cfg.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    start, step = 1, 0
    resume = args.out/"resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location=cfg.device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Existing checkpoint uses different training settings")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        ema.shadow = saved["ema"]
        scaler.load_state_dict(saved["scaler"])
        start, step = saved["epoch"]+1, saved["step"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["gpu_rng"].cpu())
        del saved
    print(f"{args.arm} train={batches.count} val={len(val['rgb'])} updates/epoch={len(batches)}",flush=True)
    for epoch in range(start, cfg.epochs+1):
        batches.epoch = epoch
        losses, step = train_one_epoch(model,batches,opt,scaler,cfg,epoch,step,len(batches)*cfg.epochs,ema)
        row = dict(epoch=epoch, steps=step, loss=float(losses["loss"]))
        write(args.out/"status.json", row)
        with (args.out/"epochs.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        print(row,flush=True)
        if epoch % 4 == 0 or epoch == cfg.epochs:
            save_torch(resume,dict(identity=identity,epoch=epoch,step=step,model=model.state_dict(),ema=ema.shadow,
                                   opt=opt.state_dict(),scaler=scaler.state_dict(),
                                   cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()))
    ema.apply_shadow()
    checkpoint = args.out/"policy.pt"
    save_torch(checkpoint, dict(model=model.state_dict(), cfg=asdict(cfg), stats=stats, epoch=cfg.epochs,
                                variant="two_head_marker_ICT", experiment=identity, steps=step))
    metrics = {}
    for layout in selected:
        for board in (0,1):
            loader = Batches(val,cfg,layouts,[layout],[board])
            metric, _ = evaluate(model,loader,cfg,stats)
            metrics[f"{layout}_{board}"] = {k:v for k,v in metric.items() if not isinstance(v,dict)}
    write(args.out/"validation.json",metrics)
    write(args.out/"status.json",dict(state="complete", steps=step, epoch=cfg.epochs, sha256=sha(checkpoint),
                                     train_windows=batches.count, val_windows=len(val["rgb"])))
    print(f"Complete {args.arm}", flush=True)


if __name__ == "__main__":
    main()
