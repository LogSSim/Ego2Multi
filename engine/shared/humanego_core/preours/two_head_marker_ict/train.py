"""Warm-start the two-view marker policy using HumanEgo's original training step."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT))
from humanego_head_1118_data import official,strict_starts
from ict_6d_policy import make_policy
from train_humanego_head_1118 import configuration, now, save_torch
from training.FlowMatchingTrainer import EMAModel, train_one_epoch
from utils.utils_math import geodesic_deg_from_R, normalize_o6d, normalize_pos, rot6d_to_R_batch, set_seed

from two_view_policy import TwoHeadMarkerICT


NAME = "two_head_marker_ICT"
SOURCE = Path("/opt/ego2multi/workspace/others/humanego/1112_50_head_ICT_49train1val_20261119")
INIT = SOURCE/"runs/head_marker_ICT/best.pt"
HORIZON = 50


def write(path,data):
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def project_anchor(obj, cameras, k, size):
    uv = np.full((len(cameras),2),np.nan,np.float32)
    if "obj1" not in obj:
        return uv
    point = np.asarray(obj["obj1"]["T_obj_to_world"])[:3,3]
    for j, cam in enumerate(cameras):
        pc = cam[:3,:3].T@(point-cam[:3,3])
        if pc[2]>.05:
            pixel = k@pc
            xy = (pixel[:2]/pixel[2]+.5)/size
            if np.all((xy>=0.) & (xy<=1.)):
                uv[j] = xy
    return uv


def prepare_arrays(root, names, stats, counts):
    coder = official.FlowMatchingDataloader(sessions=[],frame_mode="anchor_frame",
        centric_mode="object_centric",action_mode="absolute",single_hand=True,single_hand_side="left",
        max_ict=8,use_pcd_features=False,use_aux_obj_dynamics=False,use_aux_visual_foresight=False,
        use_aux_temporal_contrastive=False,hand_tracking_method="aria_mps",stats=stats,enable_augmentation=False)
    mean, std = [np.asarray(stats["pos"][key],dtype=np.float32) for key in ("mean","std")]
    accum = {}
    examples = []
    for ep in names:
        with h5py.File(root/(ep+".h5"),"r") as f:
            rows = np.flatnonzero(strict_starts(f["action_valid"][:],f["frame_index"][:],
                                                f["head_image_timestamp_ns"][:],HORIZON))
            if len(rows)!=counts[ep]:
                raise ValueError(f"Replayed window count differs from HEAD baseline in {ep}: {len(rows)}")
            hands = f["T_marker_grasp"][:].astype(np.float32)
            binary = f["grasp_state"][:]
            action = np.column_stack([normalize_pos(hands[:,:3,3],mean,std),
                                      normalize_o6d(hands[:,:3,:2].reshape(-1,6)),binary]).astype("f4")
            future = rows[:,None]+np.arange(1,HORIZON+1)
            rgb = f["rgb"][rows]
            arrays = dict(rgb=rgb,y_action=action[future],y_done=(future==len(hands)-1).astype("f4")[...,None],
                          visibility=f["lemon_visibility"][rows])
            cameras,side,k = f["T_marker_head"][:],f["T_marker_side"][:],f["K"][:]
            objects,flags = f["object_poses"][:],f["object_valid"][:]
            n = len(rows)
            for kind, source in (("head",0),("fused",2)):
                ict,masks,anch = np.zeros((n,8,20),np.float32),np.zeros((n,8),bool),np.zeros((n,2,2),np.float32)
                for j,row in enumerate(rows):
                    available = {f"obj{i+1}":dict(T_obj_to_world=objects[row,source,i])
                                 for i in range(2) if flags[row,source,i]}
                    document = dict(entities=dict(hands=dict(left=dict(T_hand_to_world=hands[row],grasp=int(binary[row]))),
                                                   objects=available),metadata=dict(anchor_key="obj1"))
                    ict[j],_,masks[j] = coder._build_ict(document,np.eye(4,dtype=np.float32))
                    anch[j] = project_anchor(available,[cameras[row],side],k,[rgb.shape[3],rgb.shape[2]])
                arrays[kind+"_ict"],arrays[kind+"_mask"],arrays[kind+"_uv"] = ict,masks,anch
            np.testing.assert_allclose(arrays["fused_ict"][:,0,1:10],action[rows,:9],atol=1e-6)
            np.testing.assert_array_equal(arrays["fused_ict"][:,0,-1],action[rows,9])
        for key,value in arrays.items():
            accum.setdefault(key,[]).append(value)
        examples.extend((ep,int(row)) for row in rows)
    return {key:torch.from_numpy(np.concatenate(values)) for key,values in accum.items()},examples


class Batches:
    def __init__(self, arrays, cfg, mode="two", train=False, head_dropout=.12):
        self.device = cfg.device
        self.size = tuple(cfg.image_size)
        self.batch = cfg.batch_size
        self.mode = mode
        self.train = train
        self.head_dropout = head_dropout
        self.values = arrays
        self.count = len(arrays["rgb"])

    def __len__(self):
        return (self.count+self.batch-1)//self.batch

    def __iter__(self):
        origin = self.values["rgb"].device
        order = torch.randperm(self.count,device=origin) if self.train else torch.arange(self.count,device=origin)
        for ids in order.split(self.batch):
            drop = self.train and random.random()<self.head_dropout
            views = 1 if drop or self.mode in ("head","head_fused") else 2
            geom = "head" if drop or self.mode in ("head","two_head_ict") else "fused"
            def read(name):
                return self.values[name].index_select(0,ids).to(self.device)
            pixels = self.values["rgb"][:,:views].index_select(0,ids).to(self.device)
            b,v,h,w,c = pixels.shape
            rgb = pixels.reshape(b*v,h,w,c).permute(0,3,1,2).float().mul_(1/255)
            rgb = F.interpolate(rgb,size=self.size,mode="bilinear",align_corners=False)
            if self.train:
                gain = torch.empty((b*v,1,1,1),device=self.device).uniform_(.90,1.10)
                offset = torch.empty((b*v,1,1,1),device=self.device).uniform_(-.035,.035)
                rgb = (rgb*gain+offset).clamp_(0.,1.)
            yield dict(x_rgb=rgb.reshape(b,v,c,*self.size),x_ict=read(geom+"_ict"),
                ict_mask=read(geom+"_mask"),anchor_uv=read(geom+"_uv")[:,:views],
                y_action=read("y_action"),y_done=read("y_done"),visibility=read("visibility"))


@torch.inference_mode()
def evaluate(model, loader, cfg, stats, original=False):
    model.eval()
    rng = torch.Generator(device=cfg.device).manual_seed(17032)
    preds,targs,vis,holds = [],[],[],[]
    for x in loader:
        rgb = x["x_rgb"][:,0] if original else x["x_rgb"]
        uv = x["anchor_uv"][:,0] if original else x["anchor_uv"]
        actions = torch.randn((len(rgb),HORIZON,10),device=cfg.device,generator=rng)
        for step in range(cfg.num_inference_steps):
            t = torch.full((len(rgb),1),step/cfg.num_inference_steps,device=cfg.device)
            v = model(x_rgb=rgb,x_ict=x["x_ict"],ict_mask=x["ict_mask"],x_t=actions,t=t,anchor_uv=uv)["v_pred"]
            actions += v/cfg.num_inference_steps
        current = torch.cat([x["x_ict"][:,0,1:10],x["x_ict"][:,0,-1:]],dim=-1)
        holds.append(current[:,None].expand(-1,HORIZON,-1))
        preds.append(actions);targs.append(x["y_action"]);vis.append(x["visibility"])
    pred,target,visibility,hold = map(torch.cat,(preds,targs,vis,holds))
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite ODE prediction")
    std = torch.tensor(stats["pos"]["std"],device=cfg.device)
    def scores(estimate, truth):
        pos = torch.linalg.vector_norm((estimate[...,:3]-truth[...,:3])*std,dim=-1)
        rot = geodesic_deg_from_R(rot6d_to_R_batch(estimate[...,3:9].reshape(-1,6)),
                                 rot6d_to_R_batch(truth[...,3:9].reshape(-1,6))).reshape(pos.shape)
        g,y = estimate[...,9]>=.5,truth[...,9]>=.5
        return dict(windows=len(estimate),pos_mm=float(pos.mean()*1000),rot_deg=float(rot.mean()),
                    grasp_f1=float(2*(g&y).sum()/(g.sum()+y.sum()).clamp_min(1)),
                    grasp_accuracy=float((g==y).float().mean()),pos_k1_mm=float(pos[:,0].mean()*1000),
                    pos_k50_mm=float(pos[:,-1].mean()*1000))
    result = scores(pred,target)
    rescued = (visibility[:,0]<.5)&(visibility[:,1]>.65)
    partial = (visibility[:,0]<.8)&(visibility[:,1]>visibility[:,0]+.15)
    result["head_occluded_side_visible"] = scores(pred[rescued],target[rescued]) if rescued.any() else {"windows":0}
    result["head_partially_occluded_side_clearer"] = scores(pred[partial],target[partial]) if partial.any() else {"windows":0}
    return result,dict(pred=pred.cpu().numpy(),target=target.cpu().numpy(),
                       hold=hold.cpu().numpy(),visibility=visibility.cpu().numpy())


def validate_init(model, baseline, arrays, cfg):
    original = make_policy(dict(horizon=HORIZON,max_ict=8,image_size=cfg.image_size)).to(cfg.device)
    original.load_state_dict(baseline["model"])
    model.eval()
    original.eval()
    loader = Batches({k:v[:2] for k,v in arrays.items()},cfg,mode="head")
    with torch.inference_mode():
        x = next(iter(loader))
        noise=torch.randn(2,HORIZON,10,device=cfg.device)
        kwargs = dict(x_ict=x["x_ict"],ict_mask=x["ict_mask"],x_t=noise,t=torch.full((2,1),.6,device=cfg.device))
        a=original(x_rgb=x["x_rgb"][:,0],anchor_uv=x["anchor_uv"][:,0],**kwargs)["v_pred"]
        b=model(x_rgb=x["x_rgb"],anchor_uv=x["anchor_uv"],**kwargs)["v_pred"]
        # Float32 accumulation order differs between the two attention kernels.
        torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-5)
        maxdiff=float((a-b).abs().max())
    return original,maxdiff


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--cpu-cache",action="store_true")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    with (out/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            write(out/"status.json",dict(state="failed",error=repr(error),updated_utc=now()))
            raise


def run(args):
    out = args.out
    status = out/"status.json"
    write(status,dict(state="loading",updated_utc=now()))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    set_seed(7)
    manifest = json.loads((args.data/"manifest.json").read_text())
    split = json.loads((SOURCE/"dataset/split.json").read_text())
    if manifest["recordings"]!=50 or manifest["frames"]!=7740 or manifest["split"]!=split:
        raise ValueError("Incomplete replay dataset or different split")
    if set(split["train"]) & set(split["validation"]):
        raise ValueError("Overlapping recording split")
    baseline = torch.load(INIT,map_location="cpu",weights_only=False)
    stats = baseline["stats"]
    cfg = configuration(dict(epochs=args.epochs,horizon=50,seed=7),"head_marker_ICT",out)
    cfg.batch_size,cfg.lr,cfg.warmup_steps = args.batch,5e-5,100
    cfg.enable_aug_rrc=cfg.enable_aug_cutout=cfg.enable_aug_interpolation=cfg.enable_aug_target_jittering=False
    cfg.num_workers=0
    counts = json.loads((INIT.parent/"dataset.json").read_text())["train_windows_per_recording"]
    counts[split["validation"][0]] = 117
    train,train_index = prepare_arrays(args.data,split["train"],stats,counts)
    validation,val_index = prepare_arrays(args.data,split["validation"],stats,counts)
    parity_source = SOURCE/"dataset/sessions"/split["validation"][0]
    for index in (0,len(val_index)//2,len(val_index)-1):
        for j in (0,24,49):
            row = val_index[index][1]+j+1
            data=json.loads((parity_source/"preprocess/all_data"/f"{row:05d}"/"training_data.json").read_text())
            hand=data["entities"]["hands"]["left"]
            t=np.asarray(hand["T_hand_to_world"],dtype=np.float32)
            mean,std=[np.asarray(stats["pos"][key],np.float32) for key in ("mean","std")]
            normalized=np.r_[normalize_pos(t[:3,3],mean,std),normalize_o6d(t[:3,:2].ravel()),hand["grasp"]]
            np.testing.assert_allclose(validation["y_action"][index,j],normalized,atol=1e-6)
    config = dict(asdict(cfg),variant=NAME,dataset=str(args.data),views=["moving_head","fixed_right_side"],
        token_grid={"head":[15,20],"fixed_right_side":[8,10]},resolution=[240,320],train_rgb_brightness_gain=[.90,1.10],
        train_rgb_brightness_offset=[-.035,.035],head_only_training_batch_probability=.12,
        object_geometry="multi-view optical depth and simulator segmentation masks; shared-shape fit in marker frame",
        coordinate_reference="desk_marker",source_labels="1118 HEAD marker action matrices and binary grasp",
        vision_input="RGB",warm_start=str(INIT),warm_start_epoch=baseline["epoch"],stats=stats)
    sources = [Path(__file__),Path(__file__).with_name("two_view_policy.py"),
               ROOT/"scripts/ict_6d_policy.py", ROOT/"scripts/train_humanego_head_1118.py",
               ROOT/"training/FlowMatchingModel.py",ROOT/"training/FlowMatchingTrainer.py"]
    identity=dict(config=config,dataset_manifest_sha256=sha(args.data/"manifest.json"),initial_checkpoint_sha256=sha(INIT),
                  source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources})
    old=out/"identity.json"
    if old.exists() and json.loads(old.read_text())!=identity:
        raise ValueError("Result directory contains a different experiment")
    write(old,identity)
    write(out/"config.json",config)
    write(out/"split.json",split)
    model = TwoHeadMarkerICT(cfg).to(cfg.device)
    missing,unexpected=model.load_state_dict(baseline["model"],strict=False)
    if missing!=["rgb_embed.side_bias"] or unexpected:
        raise ValueError(f"Incompatible original HumanEgo weights: {missing}, {unexpected}")
    resident = not args.cpu_cache
    if resident:
        train={k:v.to(cfg.device) for k,v in train.items()}
    validation={k:v.to(cfg.device) for k,v in validation.items()}
    print(f"Loaded {len(train_index)} train and {len(val_index)} validation windows",flush=True)
    baseline_model,diff = validate_init(model,baseline,validation,cfg)
    write(out/"preflight.json",dict(status="passed",train_windows=len(train_index),validation_windows=len(val_index),
        warm_start_max_head_only_velocity_difference=diff,source_marker_labels_checked=True,gpu_cache=resident,
        trainable_parameters=sum(p.numel() for p in model.parameters())))
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    trust = out/"original_head_on_sim.json"
    if not trust.exists():
        metrics,_=evaluate(baseline_model,Batches(validation,cfg,mode="head"),cfg,stats,original=True)
        write(trust,metrics)
    del baseline_model,baseline
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay,fused=True)
    ema=EMAModel(model,decay=cfg.ema_decay)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg.use_amp)
    train_batches=Batches(train,cfg,train=True)
    eval_batches=Batches(validation,cfg)
    start,step,best_score,best_epoch=1,0,float("inf"),0
    path=out/"latest.pt"
    if path.is_file():
        checkpoint=torch.load(path,map_location=cfg.device,weights_only=False)
        if checkpoint["identity"]!=identity:
            raise ValueError("Cannot resume a checkpoint from another experiment")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        ema.shadow=checkpoint["ema"]
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
        random.setstate(checkpoint["random_rng"])
        start,step,best_score,best_epoch=checkpoint["epoch"]+1,checkpoint["step"],checkpoint["score"],checkpoint["best_epoch"]
        del checkpoint
    logs=out/"epochs.jsonl"
    if logs.exists():
        previous=[line for line in logs.read_text().splitlines() if json.loads(line)["epoch"]<start]
        logs.write_text("".join(line+"\n" for line in previous))
    started=time.monotonic()
    for epoch in range(start,cfg.epochs+1):
        tick=time.monotonic()
        write(status,dict(state="training",epoch=epoch-1,active_epoch=epoch,target_epochs=cfg.epochs,
                          optimizer_steps=step,best_epoch=best_epoch,updated_utc=now()))
        losses,step=train_one_epoch(model,train_batches,opt,scaler,cfg,epoch,step,len(train_batches)*cfg.epochs,ema)
        performance=None
        if epoch==1 or epoch%2==0 or epoch==cfg.epochs:
            ema.apply_shadow()
            performance,_=evaluate(model,eval_batches,cfg,stats)
            score=performance["pos_mm"]/1000+performance["rot_deg"]/100.-performance["grasp_f1"]*.1
            if score<best_score:
                best_score,best_epoch=score,epoch
                save_torch(out/"best.pt",dict(model=model.state_dict(),cfg=config,stats=stats,variant=NAME,
                    epoch=epoch,identity=identity,validation=performance))
            ema.restore()
        row=dict(epoch=epoch,loss=float(losses["loss"]),lr=losses["lr"],
                 validation=performance,best_epoch=best_epoch,elapsed_s=time.monotonic()-tick)
        with logs.open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if epoch==1 or epoch%4==0 or epoch==cfg.epochs:
            save_torch(path,dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),ema=ema.shadow,
                scaler=scaler.state_dict(),score=best_score,best_epoch=best_epoch,step=step,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),random_rng=random.getstate(),
                identity=identity))
        print(json.dumps(row,allow_nan=False),flush=True)
    write(status,dict(state="final_validation",epoch=cfg.epochs,best_epoch=best_epoch,updated_utc=now()))
    final=torch.load(out/"best.pt",map_location=cfg.device,weights_only=False)
    model.load_state_dict(final["model"])
    scores={}
    for mode in ("two","head","head_fused","two_head_ict"):
        result,arrays=evaluate(model,Batches(validation,cfg,mode=mode),cfg,stats)
        scores[mode]=result
        np.savez_compressed(out/f"validation_{mode}.npz",**arrays,recordings=[v[0] for v in val_index],
                            rows=[v[1] for v in val_index])
    write(out/"metrics.json",dict(variant=NAME,initial_epoch=config["warm_start_epoch"],
        optimizer_steps=step,epochs=cfg.epochs,best_epoch=best_epoch,validation_on_one_simulated_recording=scores,
        original_head_on_same_sim=json.loads(trust.read_text()),real_closed_loop_evaluated=False,
        wall_seconds=time.monotonic()-started,checkpoint_sha256=sha(out/"best.pt")))
    write(status,dict(state="complete",epochs=cfg.epochs,best_epoch=best_epoch,optimizer_steps=step,
                      validation=scores["two"],updated_utc=now()))
    print(f"Complete: {out/'best.pt'}",flush=True)


if __name__=="__main__":
    main()
