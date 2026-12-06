"""Train one native-arm policy with matched single- and dual-view batches."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from embodiment_tokens import (ARM_NAMES, EMBODIMENT_CONDITIONING, NATIVE_VIEW_LAYOUTS, RIGHT_RGBD_POSE,
                              RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS)
from train import EMAModel, TwoHeadMarkerICT, evaluate, save_torch, set_seed, sha, train_one_epoch, write


FIELDS = ("rgb","ict","mask","uv","visibility","y_action","y_done")


def hold_out_embodiments(manifest, targets):
    robots = [robot for robot in manifest["robots"] if robot not in targets]
    splits = {}
    for name, episodes in manifest["splits"].items():
        retained = []
        for episode in episodes:
            robot = episode.split("_", 1)[0]
            if robot not in manifest["robots"]:
                raise ValueError(f"Unknown embodiment in episode {episode}")
            if robot not in targets:
                retained.append(episode)
        if {episode.split("_", 1)[0] for episode in retained} != set(robots):
            raise ValueError(f"{name} is missing a retained embodiment")
        splits[name] = retained
    counts = {episode: manifest["counts"][episode]
              for episodes in splits.values() for episode in episodes}
    return dict(manifest, robots=robots, splits=splits, counts=counts, held_out_robots=list(targets))


def training_stats(path, episodes):
    positions = []
    for episode in episodes:
        with h5py.File(path/(episode+".h5"),"r") as file:
            board = file["board_est"][:]
            points = file["commands"][:, :3]
            positions.append((points-board[:3,3])@board[:3,:3])
    all_positions = np.concatenate(positions)
    return dict(pos=dict(mean=all_positions.mean(axis=0).tolist(),
                         std=all_positions.std(axis=0).tolist()))


def convert_normalization(arrays, before, after):
    old_mean, old_std = (np.asarray(before["pos"][key],"f4") for key in ("mean","std"))
    mean, std = (np.asarray(after["pos"][key],"f4") for key in ("mean","std"))
    scale = (old_std+1e-8)/(std+1e-8)
    shift = (old_mean-mean)/(std+1e-8)
    arrays["y_action"][...,:3] = arrays["y_action"][...,:3]*scale+shift
    states = arrays["ict"]
    geometry = arrays["mask"] & np.isin(states[...,0],(1.,3.,4.))
    for begin in (1,10):
        position = states[...,begin:begin+3]
        position[geometry] = position[geometry]*scale+shift


def load_split(path, manifest, name, normalization=None):
    episodes = manifest["splits"][name]
    total = sum(manifest["counts"][episode] for episode in episodes)
    arrays = {}
    fields = (*FIELDS, "front_patch") if "right_rgbd_pose" in manifest else FIELDS
    start = 0
    for episode in episodes:
        count = manifest["counts"][episode]
        with h5py.File(path/(episode+".h5"),"r") as file:
            for key in fields:
                field = file[key]
                if key not in arrays:
                    arrays[key] = np.empty((total,*field.shape[1:]),field.dtype)
                if len(field)!=count:
                    raise ValueError(f"Inconsistent native window count in {episode}")
                field.read_direct(arrays[key],dest_sel=np.s_[start:start+count])
        start += count
    if start!=total or not total:
        raise ValueError(f"Missing windows in {name}")
    if normalization is not None:
        convert_normalization(arrays,*normalization)
    return {k:torch.from_numpy(v) for k,v in arrays.items()}


class Batches:
    def __init__(self, values, cfg, *, train=False, layout=0):
        self.values, self.cfg = values, cfg
        self.train, self.layout = train, layout
        self.count = len(values["rgb"])
        self.epoch = 0

    def __len__(self):
        return (self.count+self.cfg.batch_size-1)//self.cfg.batch_size

    def __iter__(self):
        rng = np.random.default_rng([self.cfg.seed,self.epoch])
        order = rng.permutation(self.count) if self.train else np.arange(self.count)
        layouts = np.arange(len(self))%2 if self.train else np.full(len(self),self.layout)
        if self.train:
            rng.shuffle(layouts)
            if "front_patch" in self.values:
                dual = layouts == 1
                layouts[dual] = rng.choice((1, 2, 3), dual.sum(), p=RGBD_DUAL_VIEW_PROBABILITIES)
        for batch, layout in enumerate(layouts):
            start = batch*self.cfg.batch_size
            ids = torch.from_numpy(order[start:start+self.cfg.batch_size])
            views = 1 if layout == 0 else 2
            image = self.values["rgb"][ids,:views].to(self.cfg.device,non_blocking=True)
            batch_size, _, height, width, channels = image.shape
            image = image.flatten(0,1).permute(0,3,1,2).float().mul_(1/255)
            image = F.interpolate(image,size=tuple(self.cfg.image_size),mode="bilinear",align_corners=False)
            if self.train:
                gain = torch.empty((len(image),1,1,1),device=self.cfg.device).uniform_(.90,1.10)
                offset = torch.empty_like(gain).uniform_(-.035,.035)
                image = (image*gain+offset).clamp_(0.,1.)
            image = image.reshape(batch_size,views,channels,*self.cfg.image_size)
            if layout == 2:
                encoder_h, encoder_w = self.cfg.image_size
                patch = self.values["front_patch"][ids].to(self.cfg.device)
                source = patch.new_tensor([width,height,width,height])
                encoder = patch.new_tensor([encoder_w,encoder_h,encoder_w,encoder_h])
                x0, y0, x1, y1 = ((patch*encoder+source-1)//source).unbind(dim=1)
                x = torch.arange(encoder_w,device=image.device)[None,:]
                y = torch.arange(encoder_h,device=image.device)[None,:]
                inside_x = (x>=x0[:,None]) & (x<x1[:,None])
                inside_y = (y>=y0[:,None]) & (y<y1[:,None])
                image[:,0].masked_fill_((inside_y[:,:,None] & inside_x[:,None,:])[:,None],0.)
            elif layout == 3:
                image[:,0].zero_()
            visibility = self.values["visibility"]
            visibility = visibility[ids,layout] if visibility.ndim == 3 else visibility[ids]
            yield dict(
                x_rgb=image,
                x_ict=self.values["ict"][ids,layout].to(self.cfg.device),
                ict_mask=self.values["mask"][ids,layout].to(self.cfg.device),
                anchor_uv=self.values["uv"][ids,layout,:views].to(self.cfg.device),
                y_action=self.values["y_action"][ids].to(self.cfg.device),
                y_done=self.values["y_done"][ids].to(self.cfg.device),
                visibility=visibility.float().to(self.cfg.device),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument("--init",type=Path,help="Load weights from a two-view checkpoint")
    initialization.add_argument("--scratch-metadata",type=Path,
                                help="Use only architecture and dataset-unit metadata with random parameters")
    parser.add_argument("--hold-out-robots", nargs="+", choices=ARM_NAMES,
                        help="Omit these embodiments from training, validation and normalization")
    parser.add_argument("--epochs",type=int,default=16)
    parser.add_argument("--batch",type=int,default=64)
    args = parser.parse_args()
    if min(args.epochs,args.batch)<1:
        parser.error("Expected positive epochs and batch size")
    targets = tuple(robot for robot in ARM_NAMES if robot in (args.hold_out_robots or ()))
    if args.hold_out_robots:
        if args.scratch_metadata is None:
            parser.error("A held-out embodiment requires random initialization")
        if len(targets) != len(args.hold_out_robots) or len(targets) == len(ARM_NAMES):
            parser.error("Hold out distinct embodiments and keep at least one training embodiment")
    args.out.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((args.data/"manifest.json").read_text())
    layouts = tuple(manifest["layouts"])
    right_rgbd = manifest.get("right_rgbd_pose")
    if ((right_rgbd, layouts) not in ((None, NATIVE_VIEW_LAYOUTS), (RIGHT_RGBD_POSE, RGBD_VIEW_LAYOUTS))
            or tuple(manifest["robots"]) != ARM_NAMES):
        raise ValueError("Unexpected camera layouts or native-arm settings")
    assert manifest["arm_conditioning"]==EMBODIMENT_CONDITIONING
    assert not set(manifest["splits"]["train"])&set(manifest["splits"]["validation"])
    fold = None
    if targets:
        manifest = hold_out_embodiments(manifest, targets)
        fold = args.out/"holdout_manifest.json"
    if args.scratch_metadata is not None:
        metadata = json.loads(args.scratch_metadata.read_text())
        assert manifest["init_sha256"]==metadata["reference_sha256"]
        cfg = SimpleNamespace(**metadata["cfg"])
        stats = training_stats(args.data,manifest["splits"]["train"])
        normalization = metadata["dataset_stats"],stats
        source = dict(initialization="random",architecture_metadata_sha256=sha(args.scratch_metadata),
                      stats_source="native training trajectory positions only")
    else:
        assert manifest["init_sha256"]==sha(args.init)
        saved = torch.load(args.init,map_location="cpu",weights_only=True)
        cfg = SimpleNamespace(**saved["cfg"])
        stats = saved["stats"]
        normalization = None
        source = dict(initialization="warm_start",source=str(args.init),source_sha256=sha(args.init))
    cfg.epochs, cfg.batch_size, cfg.out_dir = args.epochs,args.batch,str(args.out)
    cfg.lr, cfg.warmup_steps, cfg.num_workers = (2e-4 if args.scratch_metadata is not None else 5e-5),100,0
    cfg.use_state_noise = False
    set_seed(cfg.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    model = TwoHeadMarkerICT(cfg).to(cfg.device)
    if args.init is not None:
        model.load_state_dict(saved["model"],strict=True)
        del saved
    identity = dict(**source,embodiment_conditioning=EMBODIMENT_CONDITIONING,
                    data_manifest_sha256=sha(args.data/"manifest.json"),profiles_sha256=manifest["profiles_sha256"],
                    seed=cfg.seed,epochs=args.epochs,batch=args.batch,lr=cfg.lr,layouts=manifest["layouts"],
                    selection="fixed final EMA epoch")
    if right_rgbd is not None:
        identity.update(right_rgbd_pose=right_rgbd, front_augmentation=manifest["front_augmentation"])
    if fold is not None:
        identity.update(training_robots=manifest["robots"], held_out_robots=manifest["held_out_robots"])
        if fold.is_file() and json.loads(fold.read_text()) != manifest:
            raise ValueError("Existing fold uses a different set of episodes")
        write(fold, manifest)
        identity["holdout_manifest_sha256"] = sha(fold)
    write(args.out/"config.json",identity)
    write(args.out/"stats.json",stats)
    training = Batches(load_split(args.data,manifest,"train",normalization),cfg,train=True)
    validation = load_split(args.data,manifest,"validation",normalization)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay,fused=True)
    ema = EMAModel(model,decay=cfg.ema_decay)
    scaler = torch.amp.GradScaler("cuda",enabled=cfg.use_amp)
    epoch, steps = 1,0
    resume = args.out/"resume.pt"
    if resume.is_file():
        checkpoint = torch.load(resume,map_location=cfg.device,weights_only=True)
        if checkpoint["identity"]!=identity:
            raise ValueError("Existing optimizer state uses a different dataset or settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.shadow = checkpoint["ema"]
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["cpu_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint["gpu_rng"].cpu())
        epoch, steps = checkpoint["epoch"]+1,checkpoint["steps"]
        del checkpoint
    print(dict(train_windows=training.count,validation_windows=len(validation["rgb"]),
               updates_per_epoch=len(training),epochs=cfg.epochs),flush=True)
    for epoch in range(epoch,cfg.epochs+1):
        training.epoch = epoch
        losses, steps = train_one_epoch(model,training,optimizer,scaler,cfg,epoch,steps,len(training)*cfg.epochs,ema)
        row = dict(epoch=epoch,steps=steps,loss=losses["loss"],pos=losses["l_pos"],
                   rotation=losses["l_rot"],grasp=losses["l_g"])
        write(args.out/"status.json",row)
        with (args.out/"epochs.jsonl").open("a") as log:
            log.write(json.dumps(row)+"\n")
        print(row,flush=True)
        if epoch%4==0 or epoch==cfg.epochs:
            save_torch(resume,dict(identity=identity,epoch=epoch,steps=steps,model=model.state_dict(),
                                   optimizer=optimizer.state_dict(),ema=ema.shadow,scaler=scaler.state_dict(),
                                   cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()))
    ema.apply_shadow()
    target = args.out/"policy.pt"
    save_torch(target,dict(model=model.state_dict(),cfg=vars(cfg),stats=stats,epoch=cfg.epochs,
                           variant="two_head_marker_ICT",experiment=identity,steps=steps))
    results = {}
    for view, name in enumerate(manifest["layouts"]):
        metrics,_ = evaluate(model,Batches(validation,cfg,layout=view),cfg,stats)
        results[name] = metrics
    write(args.out/"validation.json",results)
    write(args.out/"status.json",dict(state="complete",steps=steps,epoch=cfg.epochs,sha256=sha(target),
                                      train_windows=training.count,validation_windows=len(validation["rgb"])))


if __name__ == "__main__":
    main()
