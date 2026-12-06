"""Apply the original Lemon LaMa weights to right-view pixels and validate paired shards."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import onnxruntime as ort

from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig, render_virtual_gripper
from red_hybrid_geometry import protected


LAMA_SHA = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def cleaner(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads,options.inter_op_num_threads = 3,1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    engine = CleanImageEngine.__new__(CleanImageEngine)
    engine.config = CleanRGBConfig(mask_dilation_px=1)
    engine.inpainter = ort.InferenceSession(str(model),sess_options=options,providers=["CPUExecutionProvider"])
    return engine


def finish_many(args, names):
    cv2.setNumThreads(1)
    engine = cleaner(args.model)
    outputs = {}
    for name in names:
        source,dest = args.source/(name+".h5"),args.out/(name+".h5")
        digest = sha(source)
        if dest.is_file():
            with h5py.File(dest) as existing:
                if existing.attrs.get("render_sha256")!=digest or existing.attrs.get("lama_sha256")!=LAMA_SHA:
                    raise ValueError(f"Changed LaMa or render inputs for {name}")
            outputs[name] = sha(dest)
            continue
        partial = dest.with_suffix(".partial")
        with h5py.File(source) as rendered,h5py.File(partial,"w") as output:
            output.attrs.update(rendered.attrs)
            output.attrs.update(render_sha256=digest,lama_sha256=LAMA_SHA)
            images = rendered["rgb"][:]
            masks = rendered["side_body"][:]
            rows = rendered["rows"][:]
            poses = rendered["T_marker_grasp"][:][rows]
            grip = rendered["grasp_state"][:][rows]
            cameras,K = rendered["T_marker_cameras"][:,1],rendered["K"][1]
            for i,rgb in enumerate(images[:,1]):
                protect = protected(rgb)
                clean,mask = engine.inpaint(rgb,(masks[i]!=0).astype("u1")*255,protect)
                if np.any(rendered["depth_mm"][i,1][mask!=0]):
                    raise ValueError(f"Right depth and LaMa mask differ for {name} row {i}")
                hand = poses[i]
                state = np.r_[hand[:3,3],hand[:3,:2].ravel(),grip[i]]
                images[i,1],_ = render_virtual_gripper(clean,state,K,cameras[i],np.eye(4))
            for key in rendered:
                if key not in ("rgb","side_body"):
                    rendered.copy(key,output)
            output.create_dataset("rgb",data=images,compression="lzf",chunks=(1,2,180,320,3))
        partial.replace(dest)
        outputs[name] = sha(dest)
        print(f"LaMa done {name} {len(rows)} windows",flush=True)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","out","model"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--episode")
    args = p.parse_args()
    if sha(args.model)!=LAMA_SHA:
        raise ValueError("The LaMa checkpoint differs from the Lemon recipe")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.episode:
        finish_many(args,[args.episode])
        return
    manifest = json.loads((args.source/"manifest.json").read_text())
    names = [ep for phase in ("validation","train","test") for ep in manifest["split"][phase]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        calls=[pool.submit(finish_many,args,names[i::args.workers])
               for i in range(args.workers) if i<len(names)]
        receipts={}
        for call in as_completed(calls):
            receipts.update(call.result())
    if set(receipts)!=set(names):
        raise ValueError("Missing finalized training shards")
    manifest.update(shard_sha256=receipts,lama_sha256=LAMA_SHA)
    temp = args.out/"manifest.partial"
    temp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    temp.replace(args.out/"manifest.json")


if __name__=="__main__":
    main()
