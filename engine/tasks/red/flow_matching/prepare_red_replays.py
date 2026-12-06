"""Convert qualified physics traces into the Lemon replay trainer's HDF5 layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from camera_rig import moved_board
from embodiment_tokens import RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS
from red_observations import EMBODIMENT, FREE_GRIPPER, RedRig, SIZE, camera_setup, hand_state, paint_patch
from utils.utils_math import normalize_o6d, normalize_pos


# With the same indexing as Lemon: observe qpos[i], then command i through i+49.
def replay_windows(commands, world_to_board, stats):
    edges = np.flatnonzero(np.diff(np.r_[0., commands[:, -1]]) != 0)
    edges = np.ravel(edges[:, None] + np.array([-2, 0, 2]))
    rows = np.unique(np.clip(np.r_[np.arange(0,len(commands),4),edges],0,len(commands)-1))
    rotation = world_to_board[:3, :3] @ Rotation.from_quat(commands[:, 3:7]).as_matrix()
    position = commands[:, :3] @ world_to_board[:3, :3].T + world_to_board[:3, 3]
    targets = np.c_[normalize_pos(position, *stats), normalize_o6d(rotation[:, :,:2].reshape(-1,6)),
                    commands[:,-1]].astype("f4")
    horizon = rows[:, None] + np.arange(50)
    last = len(commands)-1
    return rows, targets[np.minimum(horizon,last)], (horizon >= last)[...,None].astype("f4")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    partial = path.with_name(path.name+".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    partial.replace(path)


def traces(args):
    original, new = [load(path/"summary.json")["results"] for path in (args.old, args.new)]
    if [len(original), len(new)] != [21, 30]:
        raise ValueError("The 51-recording replay inventory is incomplete")
    sources = {}
    for parent, records in ((args.old, original), (args.new, new)):
        for record in records:
            episode = record["episode"]
            if episode in sources:
                raise ValueError(f"Duplicate physical trace for {episode}")
            sources[episode] = (parent/episode, record)
    return sources


def randomized_patch(env, rng):
    (x0, y0, x1, y1), _ = env.patch("fixed_black")
    x = (x0+x1)//2 + int(rng.integers(-26,27))
    y = (y0+y1)//2 + int(rng.integers(-18,19))
    w, h = int(rng.integers(46,102)), int(rng.integers(30,72))
    return tuple(map(int, (max(0,x-w//2), max(0,y-h//2), min(SIZE[0],x+(w+1)//2), min(SIZE[1],y+(h+1)//2))))


def record_windows(env, qpos, commands, rows, world_to_board, stats, patch):
    n = len(rows)
    rgb = np.empty((n,2,SIZE[1],SIZE[0],3),np.uint8)
    tokens = np.zeros((n,4,8,20),np.float32)
    masks = np.zeros((n,4,8),bool)
    uv = np.full((n,4,2,2),np.nan,np.float32)
    visibility = np.zeros((n,4,2),bool)
    detected = np.zeros((n,4,2),bool)
    depth_errors = []
    reset_bowl = None
    for index, row in enumerate(rows):
        env.set_qpos(qpos[row])
        grasp = int(commands[row-1,-1]) if row else 0
        hand = env.hand_pose(env.data)
        state = hand_state(hand,grasp)
        front, front_hand, right, depth, right_hand = env.capture()
        rgb[index] = (env.clean(front,front_hand,0,state),env.clean(right,right_hand,1,state))
        pairs = ((front,None,None), (front,right,depth),
                 (paint_patch(front,patch,(0,0,0)),right,depth), (None,right,depth))
        for layout, pair in enumerate(pairs):
            objects, valid, seen = env.objects(*pair,hand,grasp,reset_bowl if layout==3 else None)
            if layout == 1 and index == 0 and valid[0]:
                reset_bowl = objects[0,:3,3].copy()
            if layout == 1 and seen[1]:
                xyz = env.data.body("red_body").xpos
                depth_errors.append(float(1000*np.linalg.norm(objects[1,:3,3]-xyz)))
            views = (0,) if layout == 0 else (0,1)
            token, mask, anchor = env.tokens(hand,grasp,objects,valid,world_to_board,stats,views)
            if layout == 3:
                anchor[0] = np.nan
            tokens[index,layout] = token
            masks[index,layout] = mask
            uv[index,layout,:len(views)] = anchor
            visibility[index,layout] = seen
            detected[index,layout] = valid
    return dict(rgb=rgb,ict=tokens,mask=masks,uv=uv,visibility=visibility,object_valid=detected,
                front_patch=np.tile(np.array(patch,dtype=np.int32),(n,1))), depth_errors


def prepare(task):
    source, replay, episode, index, setup, stats, output, preparation_sha, reuse_verified = task
    cv2.setNumThreads(1)
    trace = source/"trace.npz"
    actual_trace_sha = sha(trace)
    file = output/(episode+".h5")
    receipt = output/"receipts"/(episode+".json")
    if file.is_file() and receipt.is_file():
        existing = load(receipt)
        if (existing["trace_sha256"] == actual_trace_sha and existing["preparation_sha256"] in (preparation_sha,reuse_verified)
                and existing["scene_xml_sha256"] == sha(source/"scene.xml")
                and existing["h5_sha256"] == sha(file)):
            return existing
        raise ValueError(f"Prior dataset has a different identity: {episode}")
    if sha(source/"scene.xml") != replay["scene_xml_sha256"]:
        raise ValueError(f"Replay scene hash mismatch: {episode}")
    with np.load(trace, allow_pickle=False) as data:
        qpos, commands = data["qpos"], data["commands"]
    if commands.shape != (len(qpos)-1,8) or not np.isfinite(qpos).all() or not np.isfinite(commands).all():
        raise ValueError(f"Invalid replay trace for {episode}")
    env = RedRig(source, setup)
    try:
        actual_board = moved_board(58432,index) if index%2 else np.eye(4)
        env.set_qpos(qpos[0])
        env.set_board(actual_board)
        board, tags = env.calibrate()
        attempted = 1
        # A different calibrated marker placement can recover the same physical rollout.
        for alternate in (np.eye(4),moved_board(58433,index),moved_board(58434,index)):
            if board is not None:
                break
            actual_board = alternate
            env.set_board(actual_board)
            board, tags = env.calibrate()
            attempted += 1
        if board is None:
            raise ValueError(f"Could not detect a calibration marker for {episode}")
        displacement_mm = float(np.linalg.norm(board[:3,3]-actual_board[:3,3])*1000)
        board_from_world = np.linalg.inv(board)
        rows, targets, done = replay_windows(commands, board_from_world, stats)
        patch = randomized_patch(env,np.random.default_rng([58431,index]))
        observed, errors = record_windows(env,qpos,commands,rows,board_from_world,stats,patch)
        temporary = file.with_suffix(".partial")
        with h5py.File(temporary,"w") as writer:
            for name, array in dict(observed, y_action=targets, y_done=done, frames=rows, commands=commands,
                                    qpos=qpos, board_true=actual_board, board_est=board).items():
                writer.create_dataset(name,data=array,compression="lzf" if name=="rgb" else None)
            writer.attrs["episode"], writer.attrs["robot"] = episode, EMBODIMENT
            writer.attrs["right_rgbd_pose"] = RIGHT_RGBD_POSE
            writer.attrs["trace_sha256"] = actual_trace_sha
        temporary.replace(file)
        receipt_row = dict(episode=episode, source_actions_sha256=replay["source_actions_sha256"],
                           trace_sha256=actual_trace_sha, h5_sha256=sha(file), source_scene=str(source),
                           scene_xml_sha256=replay["scene_xml_sha256"], preparation_sha256=preparation_sha,
                           windows=len(rows), tag_ids=tags, marker_translation_error_mm=displacement_mm,
                           marker_placement_attempts=attempted,
                           depth_windows=len(errors), median_depth_error_mm=float(np.median(errors)) if errors else None,
                           object_valid_by_layout=observed["object_valid"].sum(0).tolist())
        write(receipt, receipt_row)
        return receipt_row
    finally:
        env.close()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "metadata", "split", "out", "calibration", "reference-scene", "dimensions"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--retarget", action="store_true")
    parser.add_argument("--reuse-verified-preparation")
    return parser.parse_args()


def main():
    args = arguments()
    metadata = load(args.metadata)
    setup = camera_setup(args.calibration,args.reference_scene,args.retarget)
    stats = tuple(np.asarray(metadata["dataset_stats"]["pos"][name],"f4") for name in ("mean","std"))
    source_split = load(args.split)
    source = traces(args)
    episodes = [episode for values in source_split.values() for episode in values]
    if len(episodes) != 51 or len(set(episodes)) != 51 or set(episodes) != set(source):
        raise ValueError("Dataset split does not match the 51 source recordings")
    split = {name:[episode for episode in values if source[episode][1]["success"]]
             for name,values in source_split.items() if name in ("train","validation")}
    out = args.out
    (out/"receipts").mkdir(exist_ok=True,parents=True)
    preparation = dict(code_sha256=sha(Path(__file__)), observations_sha256=sha(Path(__file__).with_name("red_observations.py")),
                       reference_calibration_sha256=sha(args.calibration), reference_scene_sha256=sha(args.reference_scene),
                       source_split_sha256=sha(args.split), metadata_sha256=sha(args.metadata), retargeted=args.retarget)
    identity = hashlib.sha256(json.dumps(preparation,sort_keys=True).encode()).hexdigest()
    tasks = []
    for name, values in split.items():
        for episode in values:
            scene, replay = source[episode]
            tasks.append((scene,replay,episode,source_split[name].index(episode),setup,stats,out,identity,
                          args.reuse_verified_preparation))
    done = {}
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as workers:
        for result in as_completed([workers.submit(prepare,task) for task in tasks]):
            row = result.result()
            done[row["episode"]] = row
            print(json.dumps({"prepared":len(done),"total":len(tasks),**row}),flush=True)
    manifest = dict(splits=split,counts={p:done[p]["windows"] for p in sorted(done)},held_out=source_split["test"],
                    replay_failures=[p for p in episodes if not source[p][1]["success"]],
                    source_recordings=len(episodes), physical_replay_successes=sum(r["success"] for _,r in source.values()),
                    layouts=RGBD_VIEW_LAYOUTS, robots=[EMBODIMENT], arm_conditioning=FREE_GRIPPER,
                    init_sha256=metadata["reference_sha256"], profiles_sha256=sha(args.dimensions),
                    right_rgbd_pose=RIGHT_RGBD_POSE, preparation=preparation,
                    reused_preparation_sha256=args.reuse_verified_preparation,
                    front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:],RGBD_DUAL_VIEW_PROBABILITIES)),
                                            mask="random black rectangle held for the replay",
                                            dropout="front RGB zeroed, front excluded from geometry, bowl can use the clear reset"))
    write(out/"receipts.json",done)
    write(out/"manifest.json",manifest)


if __name__=="__main__":
    main()
