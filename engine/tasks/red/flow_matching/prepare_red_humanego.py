"""Adapt the qualified measured HEAD demos to Lemon's paper-style HumanEgo loader."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import reproduce_humanego_lemon as paper


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def trajectory(args, ep, expected):
    for root in (args.recorded,args.old,args.old/"local_results"):
        file = root/"actions"/ep/"actions_marker_ours.npz"
        if file.is_file() and sha(file)==expected:
            with np.load(file,allow_pickle=False) as data:
                return {key:data[key] for key in ("frame_index","head_image_timestamp_ns","T_marker_grasp",
                                                  "grasp_state","action_valid")}
    raise FileNotFoundError(f"Could not verify the original HEAD trajectory for {ep}")


def measured_objects(args, ep, receipt):
    scene = load(Path(receipt["source_scene"])/"reconstruction.json")
    red, bowl = np.eye(4), np.eye(4)
    measurement = next((folder/"reset_geometry"/(ep+".json") for folder in (args.recorded,args.old)
                        if (folder/"reset_geometry"/(ep+".json")).is_file()),None)
    if measurement is None:
        red[:3,3] = scene["red_xyz_m"]
        bowl[:3,3] = scene["bowl_xyz_m"]
        yaw = scene["red_yaw_rad"]
    else:
        measured = load(measurement)
        x,y,_,_,yaw = measured["red"]["fit"]["parameters"]
        red[:3,3] = [x,y,scene["red_xyz_m"][2]]
        bowl[:3,3] = measured["bowl"]["fit"]["parameters"][:3]
    red[:3,:3] = Rotation.from_euler("z",yaw).as_matrix()
    # The original Lemon overlay adapter expects the destination before the manipulated object.
    return {"obj1":dict(name="bowl",T_obj_to_world=bowl.tolist()),
            "obj2":dict(name="red_block",T_obj_to_world=red.tolist())}


def contour_mask(image, center, intrinsic, entity):
    height,width = image.shape[:2]
    u,v = paper.project(center[None],intrinsic)[0]
    radius = (.055 if entity=="obj1" else .10)*intrinsic[0,0]/center[2]
    left,top = np.maximum(np.floor([u-radius,v-radius]).astype(int),0)
    right,bottom = np.minimum(np.ceil([u+radius,v+radius]).astype(int),[width,height])
    mask = np.zeros((height,width),np.uint8)
    if right>left and bottom>top:
        sample = cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2HSV)
        if entity=="obj1":
            color = (cv2.inRange(sample,(0,103,48),(13,255,255))
                     | cv2.inRange(sample,(163,103,48),(179,255,255)))
        else:
            color = cv2.inRange(sample,(64,45,35),(108,255,255))
        mask[top:bottom,left:right] = color
    return mask


def export_session(job):
    args, ep, receipt = job
    cv2.setNumThreads(1)
    labels = trajectory(args,ep,receipt["source_actions_sha256"])
    with np.load(args.recorded/"dataset"/"episodes"/(ep+".npz"),allow_pickle=False) as frames:
        rgb,cameras,k,indices,seconds,times,valid = [frames[key] for key in (
            "rgb","T_marker_head","K_head","frame_index","time_s","head_image_timestamp_ns","valid")]
    np.testing.assert_array_equal(labels["frame_index"],indices)
    np.testing.assert_array_equal(labels["head_image_timestamp_ns"],times)
    objects = measured_objects(args,ep,receipt)
    directory = args.output/"source"/"sessions"/ep/"preprocess"/"all_data"
    cleaned = args.output/"clean"/ep
    cleaned.mkdir(parents=True,exist_ok=True)
    np.savez(cleaned/"cleaned_rgb.npz",rgb=rgb[:,None],frame_index=indices)
    first = next(cameras[i] for i in np.flatnonzero(valid) if np.isfinite(cameras[i]).all()).tolist()
    # The source stores the native 1280x720 K beside its 320x180 clean raster.
    sx,sy = rgb.shape[2]/1280, rgb.shape[1]/720
    intrinsic = (np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])@k).tolist()
    for i,(frame,time,stamp) in enumerate(zip(indices,seconds,times)):
        capture = cameras[i].tolist() if np.isfinite(cameras[i]).all() else None
        hands = {}
        if valid[i] and labels["action_valid"][i]:
            hands["left"] = dict(T_hand_to_world=labels["T_marker_grasp"][i].tolist(),grasp=int(labels["grasp_state"][i]))
        metadata = dict(idx=i,original_frame_index=int(frame),image_timestamp_ns=int(stamp),time_s=float(time),
                        w=rgb.shape[2],h=rgb.shape[1],k=intrinsic,c2w=capture,anchor_key="obj1",
                        world_transforms=dict(cam0=first,virtual_static_anchor=np.eye(4).tolist()),
                        is_finished=int(i==len(indices)-1),complete_valid_future_steps=0,world_frame="desk_marker",
                        camera_role="head",image_eye="left",recipe_id="ours_hawor_pinch_v1")
        folder = directory/f"{i:05d}"
        folder.mkdir(parents=True,exist_ok=True)
        paper.write_json(folder/"training_data.json",dict(metadata=metadata,entities=dict(hands=hands,objects=objects),obs={}))
    paper.contour_mask = contour_mask
    ep, counts = paper.prepare_session((args.output/"source",args.output/"clean",args.output/"overlay",
                                          args.upstream/"cfg"/"preprocess"/"base",ep))
    return ep, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output","recorded","old","source-replays","upstream"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    source = load(args.source_replays/"manifest.json")
    receipts = load(args.source_replays/"receipts.json")
    split = source["splits"]
    measured = split["train"]+split["validation"]
    if len(measured)!=45 or len(set(measured))!=45 or set(measured)&set(source["held_out"]):
        raise ValueError("Baseline and Ours must share a disjoint capture split")
    args.output.mkdir(parents=True,exist_ok=True)
    rendered = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for ep,counts in pool.map(export_session,[(args,ep,receipts[ep]) for ep in measured]):
            rendered[ep] = counts
            print(ep,counts,flush=True)
    paper.write_json(args.output/"overlay"/"split.json",split)
    paper.write_json(args.output/"overlay"/"dataset.json",dict(source=str(args.source_replays),
                     hand_source="verified 1118 and measured HEAD-left with LaMa",sessions=rendered))
    paper.retime(SimpleNamespace(previous=args.output/"overlay",dataset=args.output/"cam0",
                                camera_reference="first",workers=args.workers))
    paper.write_json(args.output/"cam0"/"comparison_split.json",dict(
        **split,test=source["held_out"],measured_actions={ep:receipts[ep]["source_actions_sha256"] for ep in measured}))


if __name__=="__main__":
    main()
