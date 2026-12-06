import ctypes
import os
import sys
import time
from pathlib import Path
import cv2,h5py,numpy as np
from clean_observations import image_engine

warmup=sys.argv[3]=="warm"
if warmup:
    import torch
    libs=[ctypes.CDLL(f"/usr/local/cuda-12.8/targets/x86_64-linux/lib/{name}",
                      mode=os.RTLD_NOW|os.RTLD_GLOBAL|os.RTLD_NODELETE)
          for name in ("libcublasLt.so.12","libcublas.so.12")]
    (torch.ones((32,32),device="cuda")@torch.ones((32,32),device="cuda")).sum().item()
engine=image_engine(Path(sys.argv[1]),False)
cv2.setNumThreads(1)
with h5py.File(sys.argv[2],"r") as f:
 for row in [0,1,2,17,40,60,80,100,130,150]:
    t=time.monotonic()
    rgb=cv2.resize(f["data/head_left_rgb"][row],(320,180),interpolation=cv2.INTER_AREA)
    print(row,"before human",flush=True)
    human,diag=engine.segment(rgb,"human")
    print(row,"before objects",diag["box_count"],flush=True)
    objects,_=engine.segment(rgb,"human",protect_objects=True,reuse_image_embedding=diag["box_count"]>0)
    print(row,"before LaMa",flush=True)
    clean,mask=engine.inpaint(rgb,human,objects)
    print(row,"passed",int((mask>0).sum()),round(time.monotonic()-t,3),flush=True)
