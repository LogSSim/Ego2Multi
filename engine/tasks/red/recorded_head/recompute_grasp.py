"""Recover unfiltered observation grasp states from verified HEAD captures."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import h5py
import numpy as np

from convert_wilor_to_robot_actions import build_episode
from estimate_hand_pose_wilor_official import load_model, process_episode
from new_skill_1118_remote_runtime import read, write

GRASP_FIELDS=("frame_index","zed_image_timestamp_ns","pinch_ratio","pinch_distance_m","palm_length_m","grasp_valid")


def recover(runtime, file, partial):
    with h5py.File(file,"r") as capture:
        meta=json.loads(capture.attrs["metadata_json"])
        meta["settings"]["camera"]="zed"
        meta["cameras"]["zed"]=meta["cameras"]["head"]
        write(partial/"metadata.json",meta)
        (partial/"frames").mkdir()
        rows=[json.loads(row) for row in capture["frames"]]
        rgb,depth=(capture["data"][key] for key in ("head_left_rgb","head_depth_m"))
        for i,row in enumerate(rows):
            path=f"frames/{i:06d}.npz"
            row.update(file=path,zed=row["head"],zed_source_camera="head")
            np.savez(partial/path,zed_left_rgb=rgb[i],zed_depth_m=depth[i])
        (partial/"frames.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    process_episode(partial,runtime,.3,None,"left",(0.,0.,1.,1.),write_overlay=False)
    data,_=build_episode(partial,None)
    return {name:data[name] for name in GRASP_FIELDS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","out","previous"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    cv2.setNumThreads(1)
    final=a.out/"recomputed_grasp"
    final.mkdir(exist_ok=True)
    trials=json.loads((a.previous/"replay/summary.json").read_text())["results"]
    pending=[]
    for row in trials:
        ep=row["episode"]
        old_input=a.out/"old_inputs"/f"{ep}.npz"
        old_fused=a.previous/"nn_v5_stage"/ep/"work_v6/episodes"/ep/"sapiens2_depth_fused_actions.npz"
        needed=(not read(old_input)["grasp_measurement_ready"]) if old_input.is_file() else not old_fused.is_file()
        if needed and not (final/f"{ep}.npz").is_file():
            pending.append(ep)
    print("Missing old grasp states",len(pending),flush=True)
    if not pending:
        return
    runtime=load_model()
    for ep in pending:
        raw=a.data/ep/"episode.hdf5"
        receipt=json.loads((a.previous/"transfer"/f"{ep}.verified.json").read_text())
        assert receipt["files"]["episode.hdf5"]["bytes"]==raw.stat().st_size
        with tempfile.TemporaryDirectory(prefix=f"{ep}-",dir=final) as stage:
            values=recover(runtime,raw,Path(stage))
            assert len(values["grasp_valid"])==receipt["frames"]
            assert bool(values["grasp_valid"].any()), ep
            temp=final/f"{ep}.partial.npz"
            np.savez_compressed(temp,**values)
            temp.replace(final/f"{ep}.npz")
        print(ep,"valid grasp measurements",int(values["grasp_valid"].sum()),flush=True)

if __name__=="__main__":
    main()
