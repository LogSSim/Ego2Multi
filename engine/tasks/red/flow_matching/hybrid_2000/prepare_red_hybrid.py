"""Pair measured red-block HEAD RGB-D with timestamp-matched MuJoCo right RGB-D."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from camera_pose_tokens import add_camera_tokens
from hybrid_views import RECIPE, compact, depth_millimetres, expanded_body_mask, image_geometry
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from red_hybrid_geometry import aligned_depth_center, colors_rgb, new_poses, protected
from red_observations import RedRig, camera_setup, hand_state
from rgb_geometry import build_ict


HORIZON = 50


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, value):
    pending = path.with_suffix(path.suffix+".partial")
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    pending.replace(path)


def source_sequence(args, episode, expected_hash):
    candidates = [folder/"actions"/episode/"actions_marker_ours.npz"
                  for folder in (args.recorded,args.old_actions,args.old_actions/"local_results")]
    for path in candidates:
        if path.is_file() and sha(path)==expected_hash:
            with np.load(path,allow_pickle=False) as saved:
                return {key:saved[key] for key in ("T_marker_grasp","grasp_state","action_valid",
                                                   "frame_index","head_image_timestamp_ns")}
    raise ValueError(f"Cannot find the exact actions used for the verified replay of {episode}")


def scene_for(args, episode):
    scenes = [root/episode for root in (args.old,args.new) if (root/episode/"trace.npz").is_file()]
    if len(scenes)!=1:
        raise ValueError(f"Expected one source physical replay for {episode}")
    return scenes[0]


def select_windows(head, actions, start, stop):
    ids,times = actions["frame_index"],actions["head_image_timestamp_ns"]
    for key in ("frame_index","head_image_timestamp_ns"):
        np.testing.assert_array_equal(head[key],actions[key])
    valid = head["valid"] & actions["action_valid"]
    valid[:start],valid[stop:] = False,False
    camera = head["T_marker_head"]
    valid &= np.isfinite(camera).all(axis=(1,2))
    gaps = np.diff(times)
    pair = valid[:-1] & valid[1:] & (np.diff(ids)==1) & (gaps>0) & (gaps<=120_000_000)
    return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(pair,HORIZON).all(axis=-1))


def make_episode(entry):
    args,episode,identity,stats = entry
    cv2.setNumThreads(1)
    scene = scene_for(args,episode)
    info = read(scene/"result.json")
    result = info.get("success",False)
    if not result:
        raise ValueError(f"No qualified physical side render for {episode}")
    path = args.out/(episode+".h5")
    if path.exists():
        with h5py.File(path) as existing:
            if existing.attrs.get("identity")!=identity:
                raise ValueError(f"Changed source for {path}")
            return json.loads(existing.attrs["receipt"])
    source = source_sequence(args,episode,info["source_actions_sha256"])
    first,last = info["first_source_row"],info["exclusive_stop_row"]
    with np.load(scene/"trace.npz",allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace["source_action_timestamps_ns"],source["head_image_timestamp_ns"])
        np.testing.assert_array_equal(trace["source_action_frames"],source["frame_index"])
        states = trace["qpos"][:last-first]
    folder = args.recorded/"dataset"/"episodes"
    with np.load(folder/(episode+".npz"),allow_pickle=False) as saved:
        head = {k:saved[k] for k in ("rgb","depth","arm_removal_mask","valid","T_marker_head","K_head",
                                    "frame_index","head_image_timestamp_ns")}
    rows = select_windows(head,source,first,last)
    if not len(rows) or len(states)!=last-first:
        raise ValueError(f"No continuous 50-step windows or mismatched replay frames for {episode}")
    rig = RedRig(scene,camera_setup(args.calibration,args.reference_scene))
    try:
        rig.set_board(np.eye(4))
        camera = rig.cameras[1]
        right_geometry, right_k = image_geometry((480,640),rig.native_k[1])
        _,head_k = image_geometry((720,1280),head["K_head"])
        keys_k = np.stack([head_k,right_k])
        cams = np.stack([head["T_marker_head"][rows],np.broadcast_to(camera,(len(rows),4,4))],axis=1)
        hands,grasps = source["T_marker_grasp"],source["grasp_state"].astype(np.uint8)
        shape = (len(rows),2,180,320)
        prepared = np.empty(shape+(3,),dtype=np.uint8)
        depth = np.empty(shape,dtype=np.uint16)
        bodies = np.empty((len(rows),180,320),dtype=np.uint8)
        tokens,masks,anchors,objects = [],[],[],[]
        for i,row in enumerate(rows):
            hand,grasp = hands[row],grasps[row]
            actual_head = head["rgb"][row]
            prepared[i,0],_ = render_virtual_gripper(actual_head,hand_state(hand,grasp),head_k,cams[i,0],np.eye(4))
            depth[i,0] = depth_millimetres(head["depth"][row],head["arm_removal_mask"][row])
            rig.set_qpos(states[row-first])
            rgb,z,body = rig.view(rig.right,"side",depth=True)
            small = compact(rgb,right_geometry,cv2.INTER_AREA)
            raw_body = compact(body,right_geometry,cv2.INTER_NEAREST)
            depth[i,1] = depth_millimetres(compact(z,right_geometry,cv2.INTER_NEAREST),
                                          expanded_body_mask(raw_body,protected(small)))
            prepared[i,1],bodies[i] = small,raw_body
            head_b,head_r = colors_rgb(actual_head,cams[i,0],head_k,hand,grasp,rig.edge,rig.height)
            side_b,side_r = colors_rgb(rgb,camera,rig.native_k[1],hand,grasp,rig.edge,rig.height)
            observed_red = aligned_depth_center(rgb,z,camera,rig.native_k[1],rig.edge)
            observed_red = next((p for p in (observed_red,head_r,side_r) if p is not None),None)
            observed_bowl = head_b if head_b is not None else side_b
            poses,valid = new_poses(observed_bowl,observed_red)
            token,mask,uv = build_ict(hand,grasp,poses,valid,cams[i],keys_k,*stats)
            token,mask = add_camera_tokens(token,mask,cams[i])
            tokens.append(token); masks.append(mask); anchors.append(uv); objects.append(valid)
        receipt = dict(episode=episode,windows=len(rows),frames=len(hands),
                       actions_sha256=info["source_actions_sha256"],scene_sha256=sha(scene/"scene.xml"),
                       valid_depth_fraction=(depth>0).mean(axis=(0,2,3)).tolist(),
                       valid_objects=np.asarray(objects).sum(axis=0).tolist(),
                       head_sha256=sha(folder/(episode+".npz")))
        if min(receipt["valid_depth_fraction"])==0 or min(receipt["valid_objects"])==0:
            raise ValueError(f"No usable paired depth or visible targets for {episode}")
        partial = path.with_suffix(".partial")
        with h5py.File(partial,"w") as out:
            out.attrs.update(episode=episode,recipe=RECIPE,identity=identity,receipt=json.dumps(receipt))
            data = dict(rgb=prepared,depth_mm=depth,side_body=bodies,rows=rows,ict=np.asarray(tokens),
                        mask=np.asarray(masks),uv=np.asarray(anchors),T_marker_grasp=hands,grasp_state=grasps,
                        T_marker_cameras=cams,K=keys_k,frame_index=source["frame_index"],
                        head_image_timestamp_ns=source["head_image_timestamp_ns"])
            for key,value in data.items():
                out.create_dataset(key,data=value,compression="lzf" if key in ("rgb","depth_mm","side_body") else None)
        partial.replace(path)
        return receipt
    finally:
        rig.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","old-actions","recorded","manifest","calibration","reference-scene","normalization","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--episode")
    args = p.parse_args()
    previous = read(args.manifest)
    split = dict(previous["splits"],test=previous["held_out"])
    episodes = split["train"]+split["validation"]+split["test"]
    if tuple(map(len,split.values()))!=(40,5,5) or len(set(episodes))!=50:
        raise ValueError("Unexpected real recording split")
    stats = read(args.normalization)["pos"]
    stats = tuple(np.asarray(stats[k],dtype=np.float32) for k in ("mean","std"))
    basis = [sha(x) for x in (Path(__file__),args.manifest,args.calibration,args.reference_scene,args.normalization,
                              args.recorded/"dataset"/"preparation_report.json",
                              Path(__file__).with_name("red_hybrid_geometry.py"))]
    identity = hashlib.sha256("".join(basis).encode()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.episode:
        if args.episode not in episodes:
            p.error("Unknown real recording")
        print(make_episode((args,args.episode,identity,stats)),flush=True)
        return
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        calls = [workers.submit(make_episode,(args,episode,identity,stats)) for episode in episodes]
        for job in as_completed(calls):
            row = job.result()
            results[row["episode"]] = row
            print(f"paired {len(results)}/50 {row['episode']} {row['windows']} windows",flush=True)
    right = read(args.reference_scene)["right_realsense"]
    write(args.out/"manifest.json",dict(recipe=RECIPE,task="put red block in bowl",frame="desk_marker",horizon=HORIZON,
          split=split,counts=results,view_order=["recorded_head_left","rendered_fixed_right"],
          left="1118 timestamp aligned, real rectified HEAD left and measured optical Z",
          right="MuJoCo fixed D405 rectified RGB and aligned optical Z at the same capture time",
          right_camera_serial=right["serial"],right_camera_sha256=right["sha256"]["extrinsics_realsense.yaml"],
          source_manifest_sha256=basis[1],normalization_sha256=basis[4],recipe_identity=identity))


if __name__=="__main__":
    main()
