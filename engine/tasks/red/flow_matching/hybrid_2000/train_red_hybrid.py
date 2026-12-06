"""Train one Lemon-style RGB-D Flow Matching model and select the best validation EMA."""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from camera_pose_tokens import CAMERA_CONDITIONING
from hybrid_model import HybridMarkerICT, trajectory
from hybrid_views import RECIPE, model_images
from train_hybrid import Batches, EMAModel, configuration, evaluate, save_torch, set_seed, sha, train_one_epoch, write


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def fixture(model, cfg, batches, output):
    idx = np.array([0,batches.count//2,batches.count-1])
    sample = {k:batches.arrays[k][idx] for k in ("rgb","depth_mm","ict","mask","uv")}
    noise = np.random.default_rng(713).standard_normal((len(idx),cfg.pred_horizon,10),dtype=np.float32)
    sample_gpu = {k:v.to(cfg.device) for k,v in sample.items()}
    def predict(colors, depth):
        x = model_images(colors,depth,cfg.image_size)
        return trajectory(model,x,*(sample_gpu[k] for k in ("ict","mask","uv")),
                          torch.from_numpy(noise).to(cfg.device),cfg.num_inference_steps).cpu().numpy()
    colors,depth = sample_gpu["rgb"],sample_gpu["depth_mm"]
    result = predict(colors,depth)
    sensitivity = {}
    for name,field in (("rgb",colors),("depth",depth)):
        differences = []
        for view in range(2):
            erased = field.clone()
            erased[:,view] = 0
            other = predict(erased,depth) if name=="rgb" else predict(colors,erased)
            differences.append(float(np.abs(other-result).max()))
        sensitivity[name] = differences
    numpy_sample = {k:v.numpy() for k,v in sample.items()}
    numpy_sample["depth_mm"] = numpy_sample["depth_mm"].view(np.uint16)
    partial = output/"reference.partial"
    with partial.open("wb") as stream:
        np.savez_compressed(stream,**numpy_sample,noise=noise,prediction=result,rows=np.asarray(batches.paths)[idx])
    partial.replace(output/"reference.npz")
    return sensitivity


def train(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    manifest = read(args.data/"manifest.json")
    split = manifest["split"]
    recordings = split["train"]+split["validation"]+split["test"]
    if (manifest["recipe"]!=RECIPE or len(set(recordings))!=50
            or [len(split[k]) for k in ("train","validation","test")]!=[40,5,5]):
        raise ValueError("Unexpected hybrid red training, validation, or test split")
    checked = torch.load(args.initial,map_location="cpu",weights_only=False)
    stats = checked["stats"]
    norm = read(args.normalization)["pos"]
    if manifest["normalization_sha256"]!=sha(args.normalization):
        raise ValueError("Hybrid dataset state normalization changed")
    for key in ("mean","std"):
        np.testing.assert_allclose(stats["pos"][key],norm[key],atol=1e-8,rtol=0)
    cfg = configuration(dict(epochs=args.epochs,horizon=50,seed=7),"head_marker_ICT",args.out)
    cfg.batch_size,cfg.lr,cfg.warmup_steps,cfg.num_workers = args.batch,5e-5,100,0
    cfg.enable_aug_rrc = cfg.enable_aug_cutout = cfg.enable_aug_interpolation = cfg.enable_aug_target_jittering = False
    cfg.view_channels = 4
    set_seed(cfg.seed)
    model = HybridMarkerICT(cfg).to(cfg.device)
    model.warm_start(checked["model"])
    del checked
    identity = dict(profile="ours_rgbd",task=manifest["task"],recipe=RECIPE,channels=4,source=str(args.initial),
                    source_sha256=sha(args.initial),data_manifest_sha256=sha(args.data/"manifest.json"),
                    seed=cfg.seed,epochs=cfg.epochs,batch=cfg.batch_size,views=manifest["view_order"],
                    camera_conditioning=CAMERA_CONDITIONING,
                    right_camera_serial=manifest["right_camera_serial"],right_camera_sha256=manifest["right_camera_sha256"],
                    selection="EMA on five held-out validation captures, deterministic Euler rollout each epoch",
                    validation_score="pos_err_w_m + rot_err_w_deg / 100 - grasp_f1_w * 0.1")
    cfg_values = dict(asdict(cfg),view_channels=cfg.view_channels)
    write(args.out/"config.json",identity)
    batches = Batches(args.data,split["train"],manifest,cfg,stats,True)
    val = Batches(args.data,split["validation"],manifest,cfg,stats,False)
    print(f"Hybrid RGB-D training windows {batches.count}, validation windows {val.count}",flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay,fused=True)
    ema = EMAModel(model,decay=cfg.ema_decay)
    scaler = torch.amp.GradScaler("cuda",enabled=cfg.use_amp)
    latest,best = args.out/"resume.pt",args.out/"best.pt"
    start,step,best_epoch,best_score = 1,0,0,float("inf")
    if latest.exists():
        prior = torch.load(latest,map_location=cfg.device,weights_only=False)
        if prior["identity"]!=identity:
            raise ValueError("Resume identity differs from this training dataset or configuration")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["opt"])
        scaler.load_state_dict(prior["scaler"])
        ema.shadow = prior["ema"]
        torch.set_rng_state(prior["rng"].cpu())
        torch.cuda.set_rng_state(prior["cuda_rng"].cpu())
        start,step = prior["epoch"]+1,prior["step"]
        del prior
    if best.exists():
        prior = torch.load(best,map_location="cpu",weights_only=False)
        if prior["experiment"]!=identity:
            raise ValueError("Existing best checkpoint uses another configuration")
        best_epoch,best_score = prior["epoch"],prior["validation_score"]
        del prior
    history = args.out/"epochs.jsonl"
    if history.exists():
        prior = [json.loads(line) for line in history.read_text().splitlines()]
        history.write_text("".join(json.dumps(r)+"\n" for r in prior if r["epoch"]<start))
    status = args.out/"status.json"
    begin = time.monotonic()
    for epoch in range(start,cfg.epochs+1):
        batches.epoch = epoch
        metrics,step = train_one_epoch(model,batches,opt,scaler,cfg,epoch,step,len(batches)*cfg.epochs,ema)
        ema.apply_shadow()
        try:
            score_values, hold, _ = evaluate(model,val,cfg,stats)
            score = score_values["pos_err_w_m"]+score_values["rot_err_w_deg"]/100-score_values["grasp_f1_w"]*.1
            if not np.isfinite(score):
                raise FloatingPointError(f"Validation score is nonfinite at epoch {epoch}")
            if score<best_score:
                best_epoch,best_score = epoch,score
                save_torch(best,dict(model=model.state_dict(),cfg=cfg_values,stats=stats,epoch=epoch,
                                     experiment=identity,steps=step,validation=score_values,validation_score=score))
                write(args.out/"best_validation.json",dict(epoch=epoch,metrics=score_values,score=score,hold_current_pose=hold))
        finally:
            ema.restore()
        row = dict(epoch=epoch,steps=step,loss=float(metrics["loss"]),validation=score_values,
                   validation_score=score,best_epoch=best_epoch,best_score=best_score)
        with history.open("a") as log:
            log.write(json.dumps(row,allow_nan=False)+"\n")
        write(status,dict(state="training",target_epochs=cfg.epochs,elapsed_s=time.monotonic()-begin,
                          training_windows=batches.count,validation_windows=val.count,**row))
        if epoch<=3 or epoch%10==0 or epoch==cfg.epochs:
            print(f"epoch {epoch}/{cfg.epochs} updates {step} validation {score:.5f} best {best_epoch}",flush=True)
        if epoch==1 or epoch%10==0 or epoch==cfg.epochs:
            save_torch(latest,dict(identity=identity,epoch=epoch,step=step,model=model.state_dict(),ema=ema.shadow,
                                   opt=opt.state_dict(),scaler=scaler.state_dict(),rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state()))
    selected = torch.load(best,map_location="cpu",weights_only=False)
    model.load_state_dict(selected["model"],strict=True)
    model.eval()
    test = Batches(args.data,split["test"],manifest,cfg,stats,False)
    test_metrics,test_hold,_ = evaluate(model,test,cfg,stats)
    deltas = fixture(model,cfg,test,args.out)
    write(args.out/"test.json",dict(best_epoch=selected["epoch"],model=test_metrics,
                                    hold_current_pose=test_hold,ablation_deltas=deltas,captures=split["test"]))
    write(status,dict(state="complete",epoch=cfg.epochs,best_epoch=selected["epoch"],best_score=selected["validation_score"],
                      sha256=sha(best),steps=step,training_windows=batches.count,validation_windows=val.count,
                      test_windows=test.count))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","out","initial","normalization"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=2000)
    p.add_argument("--batch",type=int,default=64)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(a)
