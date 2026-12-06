"""Generate camera-conditioned training windows from qualified native-arm replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from eval_embodiment import make_env
from embodiment_tokens import ARM_NAMES, EMBODIMENT_CONDITIONING
from embodiment_waypoints import WaypointProfile, grasp_rotation, grasp_waypoints, replay_waypoints
from eval_camera_mix import LEMON_SEED
from eval_fixed_dual import continuous_axis
from eval_rollout import FPS, XY_BOUNDS, Trial
from camera_rig import LAYOUTS, moved_board
from replay_dataset import write_json
from utils.utils_math import normalize_o6d, normalize_pos


MATERIALS = {"rigid": None, "soft": 350000}
VIEWS = ("fix", "fix_right")
MINIMUM_SPLIT_DISTANCE_M = .004


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def split_positions(train, validation, seed):
    test = np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS, (100, 2))
    rng = np.random.default_rng(seed)
    chosen = []
    for point in rng.uniform(*XY_BOUNDS, (10000, 2)):
        if np.min(np.linalg.norm(test-point, axis=1)) < MINIMUM_SPLIT_DISTANCE_M:
            continue
        if chosen and np.min(np.linalg.norm(np.asarray(chosen)-point, axis=1)) < MINIMUM_SPLIT_DISTANCE_M:
            continue
        chosen.append(point)
        if len(chosen) == train+validation:
            break
    if len(chosen) < train+validation:
        raise ValueError("Unable to construct disjoint native replay splits")
    return chosen


def sampled_frames(actions, stride):
    changes = np.flatnonzero(np.diff(np.r_[0.,actions[:, -1]]) != 0)
    edges = np.ravel(changes[:, None] + np.array([-2, 0, 2]))
    return np.unique(np.clip(np.r_[np.arange(0, len(actions), stride), edges],
                             0, len(actions)-1))


def target_windows(actions, rows, board_from_world, stats, horizon):
    poses = np.repeat(np.eye(4)[None],len(actions),axis=0)
    poses[:,:3,3] = actions[:, :3]
    poses[:,:3,:3] = Rotation.from_quat(actions[:,3:7]).as_matrix()
    relative = board_from_world @ poses
    mean, std = stats
    position = normalize_pos(relative[:,:3,3],mean,std)
    orientation = normalize_o6d(relative[:,:3,:2].reshape(-1,6))
    trajectory = np.column_stack((position,orientation,actions[:,-1])).astype("f4")
    indices = rows[:,None] + np.arange(horizon)
    terminal = indices >= len(actions)-1
    return trajectory[np.minimum(indices,len(actions)-1)],terminal[...,None].astype("f4")


def record_observations(env, trial, poses, actions, rows, board, stats):
    env.scene.data = trial.data
    trial.data.qpos[:] = poses[0]
    mujoco.mj_forward(env.model,trial.data)
    texture = env.table.texture_for(board)
    estimate, tags = env.calibrate(texture)
    if estimate is None:
        return None
    inverse = np.linalg.inv(estimate)
    yaws = {view:None for view in VIEWS}
    axes = {view:estimate[:3,1] for view in VIEWS}
    rgb, ict, mask, uv, visibility = [], [], [], [], []
    for row in rows:
        trial.data.qpos[:] = poses[row]
        mujoco.mj_forward(env.model,trial.data)
        hand = env.hand_pose(trial.data)
        grasp = int(actions[row-1,-1]) if row else 0
        cameras = env.camera_poses(hand)
        raw, clean = env.capture(hand,grasp,LAYOUTS["fix_right"],texture)
        rgb.append(clean)
        per_layout = []
        for name in VIEWS:
            views = LAYOUTS[name]
            env.ring_consensus = len(views)==2
            objects, valid, yaws[name] = env.detect([raw[i] for i in views], name, cameras,
                                                   yaws[name], grasp)
            aligned = objects.copy()
            if valid[1]:
                orientation = continuous_axis(aligned[1,:3,:3],axes[name])
                axes[name] = orientation[:,0].copy()
                aligned[1,:3,:3] = orientation
            state, visible, anchors = env.tokens(inverse, hand, grasp, aligned, valid,
                                                  cameras, name, *stats)
            padded_uv = np.full((2,2),np.nan,np.float32)
            padded_uv[:len(views)] = anchors
            per_layout.append((state,visible,padded_uv,valid[1]))
        states, masks, anchors, visible = zip(*per_layout,strict=True)
        ict.append(states)
        mask.append(masks)
        uv.append(anchors)
        visibility.append(visible)
    return dict(rgb=np.asarray(rgb,dtype="u1"),ict=np.asarray(ict,dtype="f4"),
                mask=np.asarray(mask,dtype=bool),uv=np.asarray(uv,dtype="f4"),
                visibility=np.asarray(visibility,dtype=bool)),inverse,tags


def prepare_shard(args, robot, material, points):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with h5py.File(args.demonstration) as source:
        reference = source["T_marker_grasp"][:]
        grasp = source["grasp_state"][:]
        fruit_axis = source["T_marker_lemon_replay"][0,:2,0]
    profile = WaypointProfile(**json.loads(args.profiles.read_text())[robot])
    init = torch.load(args.init,map_location="cpu",weights_only=True)
    horizon = init["cfg"]["pred_horizon"]
    stats = tuple(np.asarray(init["stats"]["pos"][key],"f4") for key in ("mean","std"))
    del init
    rotation = grasp_rotation(reference[np.flatnonzero(grasp)[0],:3,:3],fruit_axis,profile.tilt_deg)
    env = make_env(args.scene,args.calibration,args.menagerie,robot,MATERIALS[material],"dual_axis")
    env.arm_conditioning = True
    env.controller.reference = reference[8::8]
    records = []
    try:
        for i, point in points:
            name = f"{robot}_{material}_{i:02}"
            state = "train" if i < args.train else "validation"
            path = args.out/(name+".h5")
            record_path = args.out/"records"/(name+".json")
            if record_path.is_file():
                metrics = json.loads(record_path.read_text())
                if "windows" not in metrics or path.is_file():
                    records.append(metrics)
                    continue
            plan = grasp_waypoints(env,point,rotation,profile)
            if profile.route_ik:
                env.controller.reference = plan.ik_reference(reference[0])
                env.controller.reset_q = None
            try:
                trial = Trial(env,i,point,reference[0],args.seed)
            except ValueError as error:
                if not str(error).startswith("Unstable spawn for trial"):
                    raise
                metrics = dict(robot=robot,material=material,id=i,split=state,episode=name,
                               initial_xy_m=point.tolist(),success=False,error=str(error))
                write_json(record_path,metrics)
                records.append(metrics)
                continue
            grip, commands = replay_waypoints(env,trial,reference[0],plan,profile)
            if trial.data.warning.number.any():
                raise RuntimeError(f"Numerical warning in replay {name}")
            relocated = bool(i%2)
            metrics = dict(robot=robot,material=material,id=i,split=state,episode=name,
                           board="moved" if relocated else "fixed",
                           **trial.report(env),**grip)
            if trial.success:
                actions = np.asarray(trial.actions)
                poses = np.asarray(trial.pose_trace)
                frames = sampled_frames(actions,args.stride)
                board = moved_board(args.seed+1,i) if relocated else np.eye(4)
                observed = record_observations(env,trial,poses,actions,frames,board,stats)
                if observed is None:
                    metrics["error"] = "No detectable marker in the replay reset"
                    write_json(record_path,metrics)
                    records.append(metrics)
                    continue
                obs, board_from_world, tags = observed
                future, done = target_windows(actions,frames,board_from_world,stats,horizon)
                partial = path.with_suffix(".partial")
                with h5py.File(partial,"w") as file:
                    file.create_dataset("rgb",data=obs.pop("rgb"),compression="lzf")
                    for key,value in dict(obs,y_action=future,y_done=done,frames=frames,commands=actions,
                                          gripper_ctrl=commands,qpos=poses,board_true=board,
                                          board_est=np.linalg.inv(board_from_world)).items():
                        file.create_dataset(key,data=value)
                    file.attrs["robot"], file.attrs["material"] = robot,material
                partial.replace(path)
                metrics.update(windows=len(frames),tag_ids=tags)
            write_json(record_path,metrics)
            records.append(metrics)
        return records
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scene","calibration","menagerie","demonstration","profiles","init","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261201)
    parser.add_argument("--train",type=int,default=40)
    parser.add_argument("--validation",type=int,default=8)
    parser.add_argument("--stride",type=int,default=4)
    parser.add_argument("--workers",type=int,default=24)
    args=parser.parse_args()
    if min(args.train,args.validation,args.stride,args.workers)<1 or args.seed==LEMON_SEED:
        parser.error("Expected positive split sizes, a positive stride, and a separate seed")
    positions = list(enumerate(split_positions(args.train,args.validation,args.seed)))
    identity = dict(seed=args.seed,layouts=list(VIEWS),test_seed=LEMON_SEED,
                    minimum_split_distance_m=MINIMUM_SPLIT_DISTANCE_M,robots=list(ARM_NAMES),materials=MATERIALS,
                    profiles_sha256=sha(args.profiles),init_sha256=sha(args.init),
                    demonstration_sha256=sha(args.demonstration),scene_sha256=sha(args.scene/"scene.xml"),
                    calibration_sha256=sha(args.calibration),arm_conditioning=EMBODIMENT_CONDITIONING,
                    camera_augmentation="fixed or moved marker, unobstructed calibrated RGB",
                    window_stride=args.stride,control_hz=FPS,train_starts=args.train,
                    validation_starts=args.validation,positions=[p.tolist() for _,p in positions])
    args.out.mkdir(parents=True,exist_ok=True)
    plan_path = args.out/"plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text())!=identity:
        raise ValueError("Native replay output belongs to a different split or scene")
    write_json(plan_path,identity)
    (args.out/"records").mkdir(exist_ok=True)
    tasks = [(robot,mat,positions[i::3]) for robot,mat,i in product(ARM_NAMES,MATERIALS,range(3)) if positions[i::3]]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(prepare_shard,args,*task) for task in tasks]
        for future in as_completed(pending):
            records = future.result()
            results.extend(records)
            print(dict(replays=len(results),successful=sum(r["success"] for r in results),
                       windows=sum(r.get("windows",0) for r in results),planned=len(positions)*8),flush=True)
    results.sort(key=lambda r:(r["robot"],r["material"],r["id"]))
    splits = {s:[r["episode"] for r in results if r["split"]==s and "windows" in r]
              for s in ("train","validation")}
    if not all(splits.values()):
        raise ValueError("Native replay left an empty split")
    write_json(args.out/"replays.json",results)
    counts = {r["episode"]:r["windows"] for r in results if "windows" in r}
    write_json(args.out/"manifest.json",dict(identity,splits=splits,counts=counts))
    print(dict(complete=True,train=len(splits["train"]),validation=len(splits["validation"])),flush=True)


if __name__=="__main__":
    main()
