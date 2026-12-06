"""Replay the source demonstrations at new block and bowl placements in MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

# Spawn inherits paths mutated by the older scene helpers. Resolve both replay
# and Lemon modules in the project runner's original order inside each worker.
sys.path[:0] = [entry for entry in os.environ.get("PYTHONPATH","").split(os.pathsep) if entry]

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from camera_rig import moved_board
from model import quat
from prepare_red_replays import load, randomized_patch, record_windows, replay_windows, sha, write
from red_observations import RedRig, WORKSPACE_CENTER, camera_setup
from replay_block import replay


SEEDS = {"train": 418295, "validation": 874115}
PER_CAPTURE = {"train": 8, "validation": (13,13,13,13,12)}
JOINTS = ("red_free","green_free","bowl_free")


def recorded_actions(roots, episode, digest):
    for root in roots:
        candidate = root/"actions"/episode/"actions_marker_ours.npz"
        if candidate.is_file() and sha(candidate)==digest:
            with np.load(candidate,allow_pickle=False) as data:
                return {k:data[k] for k in ("T_marker_grasp","grasp_state","head_image_timestamp_ns",
                                             "frame_index","action_valid")}
    raise ValueError(f"No verified source actions for {episode}")


def placement(pose, z_rotation, shift):
    return (pose-WORKSPACE_CENTER) @ z_rotation.T + WORKSPACE_CENTER + shift


def scene_joint_positions(env):
    return {name:env.model.qpos0[env.model.jnt_qposadr[env.model.joint(name).id]:][:7].copy() for name in JOINTS}


def set_placement(env, original, yaw, global_offset, pick_offset, bowl_offset):
    rotation = Rotation.from_euler("z",yaw).as_matrix()
    for name, xyzw in original.items():
        offset = np.array(global_offset)
        if name=="bowl_free":
            offset += bowl_offset
        elif name=="red_free" or env.meta["stacked"]:
            offset += pick_offset
        address = env.model.jnt_qposadr[env.model.joint(name).id]
        q = env.model.qpos0[address:address+7]
        q[:3] = placement(xyzw[:3],rotation,offset)
        q[3:] = quat(rotation @ Rotation.from_quat(xyzw[[4,5,6,3]]).as_matrix())
    updated = scene_joint_positions(env)
    env.meta["red_xyz_m"] = updated["red_free"][:3].tolist()
    env.meta["bowl_xyz_m"] = updated["bowl_free"][:3].tolist()
    env.ring = updated["bowl_free"][:2].copy()
    return rotation


def retarget(actions, rotation, global_offset, pick_offset, bowl_offset):
    matrix = actions["T_marker_grasp"].copy()
    grasp = actions["grasp_state"]
    closed = np.flatnonzero(grasp.astype(bool) & actions["action_valid"].astype(bool))
    if not len(closed):
        raise ValueError("Source replay has no valid close interval")
    # Move the pick and place separately. Blend while the block is in transit.
    start, end = np.quantile([closed[0],closed[-1]],[.27,.76])
    phase = np.clip((np.arange(len(matrix))-start)/max(1,end-start),0,1)
    phase = (phase*phase*(3-2*phase))[:,None]
    offsets = global_offset+pick_offset*(1-phase)+bowl_offset*phase
    matrix[:,:3,3] = placement(matrix[:,:3,3],rotation,offsets)
    matrix[:,:3,:3] = rotation@matrix[:,:3,:3]
    return dict(actions,T_marker_grasp=matrix)


def planar_draw(rng, extent):
    return np.r_[rng.uniform(-extent,extent,2),0.]


def marker_for(env, qpos, seed, index):
    env.set_qpos(qpos[0])
    preferred = moved_board(seed,index) if index%2 else np.eye(4)
    for board in (preferred,np.eye(4),moved_board(seed+1,index),moved_board(seed+2,index)):
        env.set_board(board)
        estimated,tags = env.calibrate()
        if estimated is not None:
            return board,estimated,tags
    return None,None,[]


def verified_copy(source, dest, expected_sha):
    if not dest.exists():
        os.link(source,dest)
    if sha(dest)!=expected_sha:
        raise ValueError(f"Source export digest mismatch: {dest.name}")


def prepare_capture(task):
    ep, role, index, target_count, source, source_data, destination, setup, stats, roots, avoid, recipe = task
    cv2.setNumThreads(1)
    original = load(source_data/"receipts"/(ep+".json"))
    if sha(source/"scene.xml")!=original["scene_xml_sha256"]:
        raise ValueError(f"Scene digest differs for {ep}")
    verified_copy(source_data/(ep+".h5"),destination/(ep+".h5"),original["h5_sha256"])
    receipts = destination/"receipts"
    first = dict(name=ep,episode=ep,role=role,kind="recorded",windows=original["windows"],
                 h5_sha256=original["h5_sha256"],source_actions_sha256=original["source_actions_sha256"],
                 right_depth_windows=original["depth_windows"])
    write(receipts/(ep+".json"),first)
    actions = recorded_actions(roots,ep,original["source_actions_sha256"])
    output = [first]
    env = RedRig(source,setup)
    initial = scene_joint_positions(env)
    used = [initial["red_free"][:2]]
    try:
        for variant in range(1,target_count):
            name = f"{ep}__physical_{variant:02}"
            file = destination/(name+".h5")
            receipt_path = receipts/(name+".json")
            if receipt_path.is_file() and file.is_file():
                receipt = load(receipt_path)
                if receipt["recipe"]!=recipe or sha(file)!=receipt["h5_sha256"]:
                    raise ValueError(f"Prior physical replay uses a different identity: {name}")
                used.append(receipt["initial_red_xyz_m"][:2])
                output.append(receipt)
                continue
            rng = np.random.default_rng([SEEDS[role],index,variant])
            for attempt in range(1,51):
                yaw = float(np.deg2rad(rng.uniform(-9,9)))
                shift = planar_draw(rng,.035)
                pick, goal = planar_draw(rng,.017),planar_draw(rng,.017)
                rotation = set_placement(env,initial,yaw,shift,pick,goal)
                red_xy = np.asarray(env.meta["red_xyz_m"][:2])
                if any(np.linalg.norm(red_xy-location)<.004 for location in (*avoid,*used)):
                    continue
                try:
                    trace,result = replay(env,index*20+variant,retarget(actions,rotation,shift,pick,goal))
                except ValueError as error:
                    if not str(error).startswith("Unstable spawn"):
                        raise
                    continue
                if not result["success"] or trace.data.warning.number.any():
                    continue
                qpos, commands = np.asarray(trace.pose_trace),np.asarray(trace.actions)
                placement_index = index*20+variant
                board, estimate, tags = marker_for(env,qpos,SEEDS[role]+1,placement_index)
                if estimate is None:
                    continue
                inv = np.linalg.inv(estimate)
                rows, future, done = replay_windows(commands,inv,stats)
                patch = randomized_patch(env,np.random.default_rng([SEEDS[role]+1,placement_index]))
                observed, errors = record_windows(env,qpos,commands,rows,inv,stats,patch)
                temporary = file.with_suffix(".partial")
                with h5py.File(temporary,"w") as target:
                    for key,array in dict(observed,y_action=future,y_done=done,frames=rows,commands=commands,
                                          qpos=qpos,board_true=board,board_est=estimate).items():
                        target.create_dataset(key,data=array,compression="lzf" if key=="rgb" else None)
                    target.attrs.update(source_episode=ep,role=role,source_actions_sha256=original["source_actions_sha256"])
                temporary.replace(file)
                receipt = dict(name=name,episode=ep,role=role,kind="physical_replay_retarget",
                               recipe=recipe,windows=len(rows),accepted_after=attempt,h5_sha256=sha(file),
                               source_actions_sha256=original["source_actions_sha256"],tag_ids=tags,
                               initial_red_xyz_m=env.meta["red_xyz_m"],initial_bowl_xyz_m=env.meta["bowl_xyz_m"],
                               right_depth_windows=len(errors),median_right_depth_error_mm=float(np.median(errors)) if errors else None,
                               shift_xyz_m=shift.tolist(),pick_extra_xyz_m=pick.tolist(),goal_extra_xyz_m=goal.tolist(),
                               yaw_deg=float(np.rad2deg(yaw)),success=result["success"],lift_s=result["lift_with_two_fingers_s"],
                               placed_s=result["stable_release_s"],max_lift_mm=result["max_lift_mm"])
                write(receipt_path,receipt)
                used.append(red_xy)
                output.append(receipt)
                break
            else:
                raise RuntimeError(f"Could not qualify a physical replay for {name}")
    finally:
        env.close()
    return output


def unique_source(roots,episode):
    values = [root/episode for root in roots if (root/episode/"reconstruction.json").is_file()]
    if len(values)!=1:
        raise ValueError(f"Expected exactly one scene for {episode}")
    return values[0]


def setup(args):
    source_manifest = args.base/"manifest.json"
    source_data = load(source_manifest)
    placement_code = sha(Path(__file__))
    sensor_code = sha(Path(__file__).with_name("red_observations.py"))
    shared_code = sha(Path(__file__).with_name("prepare_red_replays.py"))
    digest = hashlib.sha256((sha(source_manifest)+placement_code+sensor_code+shared_code).encode()).hexdigest()
    sources = args.old/"replay",args.new
    scene = {episode:unique_source(sources,episode)
             for episodes in (*source_data["splits"].values(),source_data["held_out"]) for episode in episodes}
    avoid = [np.asarray(load(scene[episode]/"reconstruction.json")["red_xyz_m"][:2])
             for episode in source_data["held_out"]]
    roots = (args.old,args.old/"local_results",args.recorded)
    cameras = camera_setup(args.calibration,args.reference_scene,source_data["preparation"]["retargeted"])
    old_stats = load(args.metadata)["dataset_stats"]["pos"]
    stats = tuple(np.asarray(old_stats[k],dtype=np.float32) for k in ("mean","std"))
    jobs = []
    for role, episodes in source_data["splits"].items():
        for i, ep in enumerate(episodes):
            count = PER_CAPTURE[role] if role=="train" else PER_CAPTURE[role][i]
            jobs.append((ep,role,i,count,scene[ep],args.base,args.out,cameras,stats,roots,avoid,digest))
    return source_data, digest, jobs


def expected_names(job):
    episode,_,_,count,*_ = job
    return [episode]+[f"{episode}__physical_{i:02}" for i in range(1,count)]


def collect(args, manifest, digest, jobs):
    rows = {}
    for job in jobs:
        episode,role,*_ = job
        for name in expected_names(job):
            receipt = load(args.out/"receipts"/(name+".json"))
            if (receipt["role"],receipt["episode"],receipt["name"])!=(role,episode,name):
                raise ValueError(f"Replay receipt parent or role differs: {name}")
            if name!=episode and (receipt["recipe"]!=digest or not receipt["success"]):
                raise ValueError(f"Failed provenance for {name}")
            if sha(args.out/(name+".h5"))!=receipt["h5_sha256"]:
                raise ValueError(f"HDF5 digest differs for {name}")
            rows[name] = receipt
    splits = {role:[name for name,r in rows.items() if r["role"]==role] for role in PER_CAPTURE}
    if {role:len(names) for role,names in splits.items()}!={"train":320,"validation":64}:
        raise ValueError("A complete matched replay benchmark has 320/64 trajectories")
    trace_sets = {role:sorted({rows[name]["episode"] for name in names}) for role,names in splits.items()}
    if any(set(trace_sets[role])!=set(manifest["splits"][role]) for role in splits):
        raise ValueError("A physical replay migrated to a different capture split")
    final = dict(manifest,splits=splits,counts={name:r["windows"] for name,r in rows.items()},
                 matched_replay=dict(recipe=digest,source_manifest_sha256=sha(args.base/"manifest.json"),
                                     split_source_recordings=trace_sets,original_count=45,derived_count=339,
                                     sizes={role:len(names) for role,names in splits.items()},
                                     perturbation=dict(shared_xy_range_m=.035,pick_and_place_xy_range_m=.017,
                                                       yaw_range_deg=9.,minimum_distance_from_holdout_m=.004,
                                                       release_and_lift_gate="same as recorded replay")))
    write(args.out/"receipts.json",rows)
    write(args.out/"manifest.json",final)
    print(dict(counts={k:len(v) for k,v in splits.items()},
               windows={k:sum(final["counts"][p] for p in v) for k,v in splits.items()}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","old","new","recorded","out","calibration","reference-scene","metadata"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--collect",action="store_true")
    args = parser.parse_args()
    manifest,digest,jobs = setup(args)
    (args.out/"receipts").mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args,manifest,digest,jobs)
        return
    positions = jobs[args.shard::args.shards]
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in as_completed([pool.submit(prepare_capture,job) for job in positions]):
            rows = result.result()
            print(rows[0]["episode"],rows[0]["role"],len(rows),sum(r["windows"] for r in rows),flush=True)


if __name__=="__main__":
    main()
