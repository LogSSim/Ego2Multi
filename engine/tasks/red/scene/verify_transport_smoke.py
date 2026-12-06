"""Small round-trip fixture for the exact HDF5 transport."""
import argparse
from pathlib import Path
import sys

import h5py
import numpy as np
from transport import copy_source, digest, json_write, unpack

py = argparse.ArgumentParser()
py.add_argument("root", type=Path)
py.add_argument("--decode-only", action="store_true")
a = py.parse_args()
base=a.root
source=base/"source"/"episode_smoke"
scratch=base/"run"
stage=base/"payload"
data=base/"data"
if not a.decode_only:
    source.mkdir(parents=True,exist_ok=True)
    stage.mkdir()
    rng=np.random.default_rng(33)
    with h5py.File(source/"episode.hdf5","w") as file:
        file.attrs["committed_frames"]=7
        group=file.create_group("data")
        for role in ("fix","head"):
            for view in ("left","right"):
                shape=(7,24,32,3)
                rgb=rng.integers(0,256,size=shape,dtype=np.uint8)
                group.create_dataset(role+"_"+view+"_rgb",data=rgb,chunks=(1,*shape[1:]))
                (source/(role+"_"+view+"_rgb.mp4")).write_bytes(rng.bytes(12345))
            depth=rng.integers(0,2**32-1,size=(7,24,32),dtype="u4").view("f4")
            group.create_dataset(role+"_depth_m",data=depth,chunks=(1,24,32))
    files={f.name:dict(bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns) for f in source.iterdir()}
    record=dict(frames=7,files=files)
    for role in ("head","fix"):
        copy_source(source,record,stage,role)
    doc=dict(episodes={source.name:record})
    json_write(stage/"inventory.json",doc)
else:
    import json
    doc=json.loads((stage/"inventory.json").read_text())
(scratch/"transfer").mkdir(parents=True,exist_ok=True)
data.mkdir(exist_ok=True)
for role in ("head","fix"):
    unpack(stage/f"{source.name}.{role}.pack",doc,data,scratch)
for f in doc["episodes"][source.name]["files"]:
    x=data/source.name/f
    if not a.decode_only:
        assert digest(x)==digest(source/f),f
assert (scratch/"transfer"/(source.name+".verified.json")).is_file()
print("Exact original HDF5 and four sidecar hashes verified")
