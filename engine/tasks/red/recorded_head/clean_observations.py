"""Build clean HEAD RGB and matching measured depth at the ACT observation size."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time
import traceback

import cv2
import h5py
import numpy as np

from new_skill_1118_remote_runtime import sha, write
from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig

SIZE=(320,180)
CONFIG=CleanRGBConfig(protected_object_prompt=
    "red cube . red block . turquoise bowl . light blue bowl . green cube . yellow lemon . grapes . AprilTag .")


def image_engine(cache, lama_cpu):
    if not lama_cpu:
        return CleanImageEngine.from_default(config=CONFIG,cache_dir=cache,threads=2)
    engine=CleanImageEngine.from_default(device="cpu",config=CONFIG,cache_dir=cache,threads=8)
    engine.detector.to("cuda")
    engine.predictor.model.to("cuda")
    engine.device="cuda"
    engine.contract["runtime"]["segmentation_device"]="cuda"
    return engine


def receipt_for(output, previous, ep):
    for base in (output,previous):
        receipt=base/"transfer"/f"{ep}.verified.json"
        if receipt.is_file():
            return receipt
    return None


def transform(engine, rgb, depth):
    rgb=cv2.resize(rgb,SIZE,interpolation=cv2.INTER_AREA)
    body,detector=engine.segment(rgb,"human")
    protection,_=engine.segment(rgb,"human",protect_objects=True,
                                reuse_image_embedding=detector["box_count"]>0)
    clean,mask=engine.inpaint(rgb,body,protection)
    if np.any(mask[protection>0]) or not np.array_equal(clean[mask==0],rgb[mask==0]):
        raise ValueError("Protected or unmasked RGB pixels changed")
    measured=cv2.resize(depth,SIZE,interpolation=cv2.INTER_NEAREST)
    valid=np.isfinite(measured)&(measured>.05)&(measured<5.)&(mask==0)
    return clean,np.where(valid,measured,0).astype(np.float32),mask,rgb,protection


def clean_episode(engine,args,ep,entry,receipt):
    name=args.out/"visual"/f"{ep}.h5"
    report=args.out/"visual"/f"{ep}.json"
    location=args.data/ep/"episode.hdf5"
    source=json.loads(receipt.read_text())["files"]["episode.hdf5"]
    assert location.stat().st_size==source["bytes"]==entry["files"]["episode.hdf5"]["bytes"]
    old_report=json.loads(report.read_text()) if report.is_file() else {}
    if name.is_file() and old_report.get("sha256")==sha(name):
        assert old_report["source_hdf5_sha256"]==source["sha256"]
        return old_report
    n=entry["frames"]
    partial=name.with_suffix(".partial.h5")
    start=time.monotonic()
    rows_without_mask=0
    histogram=[]
    with h5py.File(location,"r") as capture,h5py.File(partial,"w") as output:
        records=[json.loads(row) for row in capture["frames"]]
        assert len(records)==n
        rgb=capture["data/head_left_rgb"]
        depth=capture["data/head_depth_m"]
        dims=(n,SIZE[1],SIZE[0])
        def dataset(key,shape,dtype):
            return output.create_dataset(key,shape,dtype,compression="lzf",chunks=(1,*shape[1:]))
        colors=dataset("rgb",(*dims,3),np.uint8)
        distances=dataset("depth",dims,np.float32)
        masks=dataset("arm_removal_mask",dims,np.uint8)
        for row in range(n):
            clean,metric,mask,original,protected=transform(engine,rgb[row],depth[row])
            colors[row],distances[row],masks[row]=clean,metric,mask>0
            rows_without_mask+=not np.any(mask)
            histogram.append(float(np.mean(mask>0)))
            if row in (0,n//3,2*n//3,n-1) and args.preview:
                view=np.concatenate([original,clean,np.stack([mask,mask,protected],axis=-1)],axis=1)
                cv2.imwrite(str(args.out/"visual"/f"{ep}.{row:03}.jpg"),view[:,:,::-1])
        output["frame_index"]=[row["index"] for row in records]
        output["head_image_timestamp_ns"]=[row["head"]["image_timestamp_ns"] for row in records]
        output.attrs.update(source_hdf5_sha256=source["sha256"],episode=ep)
    partial.replace(name)
    value=dict(episode=ep,frames=n,source_hdf5_sha256=source["sha256"],sha256=sha(name),
               frames_with_mask=n-rows_without_mask,empty_mask_frames=rows_without_mask,
               mean_mask_fraction=float(np.mean(histogram)),max_mask_fraction=float(np.max(histogram)),
               elapsed_s=round(time.monotonic()-start,2),depth="captured left optical Z in metres, zero masked and invalid",
               synchronized_rgb_depth=True,raw_rgb_outside_mask_unchanged=True,
               lama_providers=engine.inpainter.get_providers())
    write(report,value)
    print(json.dumps(value,ensure_ascii=False),flush=True)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("data","out","previous","cache"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--episode")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--lama-cpu",action="store_true")
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    cv2.setNumThreads(1)
    inventory=json.loads((a.out/"transfer/inventory51.json").read_text())["episodes"]
    (a.out/"visual").mkdir(exist_ok=True)
    if not 0<=a.shard<a.shards or (a.episode and a.shards!=1):
        p.error("Invalid visual worker assignment")
    pids=a.out/f"visual-{a.shard:02d}-of-{a.shards:02d}.lock"
    with pids.open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        engine=image_engine(a.cache,a.lama_cpu)
        write(a.out/"visual/contract.json",engine.runtime_contract())
        if a.pilot:
            ep=a.episode or next(iter(inventory))
            with h5py.File(a.data/ep/"episode.hdf5","r") as f:
                rgb,depth=(f["data"][key] for key in ("head_left_rgb","head_depth_m"))
                start=time.monotonic()
                for row in [15,45,47,62,75,102,115,135]:
                    clean,d,mask,raw,protected=transform(engine,rgb[row],depth[row])
                    cv2.imwrite(str(a.out/"visual"/f"pilot_{row:03d}.jpg"),
                                np.hstack([raw,clean,np.stack([mask,mask,protected],axis=-1)])[:,:,::-1])
                    print(row,int((mask>0).sum()),int((protected>0).sum()),int((d>0).sum()),flush=True)
            print("pilot elapsed",round(time.monotonic()-start,2),flush=True)
            return
        failures={}
        reports={}
        deadline=time.monotonic()+40000
        names=list(inventory)[a.shard::a.shards] if a.episode is None else [a.episode]
        status_path=a.out/f"visual_status_{a.shard:02d}.json"
        while time.monotonic()<deadline:
            ready=[ep for ep in names if ep not in reports and ep not in failures
                   and receipt_for(a.out,a.previous,ep) is not None]
            for ep in ready:
                try:
                    reports[ep]=clean_episode(engine,a,ep,inventory[ep],receipt_for(a.out,a.previous,ep))
                except Exception as err:
                    traceback.print_exc()
                    failures[ep]=repr(err)
                write(status_path,dict(shard=a.shard,ready=len(reports),total=len(names),failures=failures,
                    timestamp=datetime.now(timezone.utc).isoformat()))
            if len(reports)+len(failures)==len(names):
                if failures:
                    raise RuntimeError(f"Unfinished visual preparation: {failures}")
                return
            time.sleep(10)
        raise TimeoutError("Some originals never passed verification")


if __name__=="__main__":
    main()
