import cv2,h5py,sys,time
from pathlib import Path
from clean_observations import CONFIG, image_engine, transform
from lama_process import LaMaProcess
cache=Path(sys.argv[1])
engine=image_engine(cache,True)
process=LaMaProcess(cache)
try:
    engine.inpaint=process.inpaint
    cv2.setNumThreads(1)
    with h5py.File(sys.argv[2],"r") as f:
        for row in (0,1,2,17,40,60,80,100,130,150):
            t=time.monotonic()
            _,depth,mask,_,_=transform(engine,f["data/head_left_rgb"][row],f["data/head_depth_m"][row])
            print(row,mask.sum(),(depth>0).sum(),round(time.monotonic()-t,2),flush=True)
finally:
    process.close()
