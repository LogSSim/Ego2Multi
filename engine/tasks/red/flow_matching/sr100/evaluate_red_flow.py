"""Evaluate the Lemon Flow Matching policy in held-out red-block physics scenes."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from camera_rig import REPLAN, moved_board
from embodiment_tokens import RIGHT_RGBD_POSE
from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH
from hybrid_model import trajectory
from red_observations import FREE_GRIPPER, RedRig, camera_setup, hand_state, paint_patch
from red100_placements import add_placement_args, initial_hand, set_spawn, trial_plan
from replay_block import BlockTrial, FPS
from two_view_policy import TwoHeadMarkerICT
from utils.utils_math import rot6d_to_R_batch


CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
BOARD_SEED = 5261126
POLICY_SEED = 251125


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def setup_trial(directory, setup, index, condition, placement=None):
    env = RedRig(directory, setup)
    hand = initial_hand(env,directory)
    if placement is not None:
        if sha(directory/"scene.xml") != placement["source_scene_sha256"]:
            raise ValueError(f"Source scene changed for {placement['id']}")
        set_spawn(env,placement["red_spawn_xy_m"],placement["bowl_spawn_xy_m"])
    trial = BlockTrial(env,index,hand)
    trial.rng = np.random.default_rng(POLICY_SEED+90000+index)
    env.data = trial.data
    actual = moved_board(BOARD_SEED,index) if condition=="moved" else np.eye(4)
    env.set_board(actual)
    estimate, ids = env.calibrate()
    trial.board_to_world = estimate
    trial.world_to_board = None if estimate is None else np.linalg.inv(estimate)
    trial.patch = env.patch(condition) if condition in ("fixed_screen", "fixed_black") else None
    trial.reset = dict(board_true=actual.tolist(),board_est=None if estimate is None else estimate.tolist(),
                       tag_ids=ids, red_initial_xyz_m=trial.settled.tolist(),
                       bowl_initial_xyz_m=trial.data.body("bowl_body").xpos.tolist(),
                       occluder=None if trial.patch is None else dict(box=trial.patch[0],rgb=trial.patch[1]))
    if placement is not None:
        trial.reset["source_episode"] = placement["source_episode"]
        np.testing.assert_allclose(trial.settled,placement["red_settled_xyz_m"],rtol=0,atol=1e-9)
        np.testing.assert_allclose(trial.reset["bowl_initial_xyz_m"],placement["bowl_settled_xyz_m"],rtol=0,atol=1e-9)
    return env, trial


def observe(env, trial, stats, dual, depth):
    env.data = trial.data
    hand = env.hand_pose(trial.data)
    state = hand_state(hand,trial.grasp)
    front, front_hand, right, z, right_hand = env.capture(right=dual,depth=depth)
    if trial.patch is not None:
        front = paint_patch(front,*trial.patch)
    poses, visible, depth_seen = env.objects(front,right,z,hand,trial.grasp)
    error = float(1000*np.linalg.norm(poses[1,:3,3]-trial.fruit.qpos[:3])) if visible[1] else None
    trial.obs_log.append(dict(frame=trial.frames,bowl_visible=bool(visible[0]),cube_visible=bool(visible[1]),
                              cube_visible_front=bool(depth_seen[0]),right_depth_valid=bool(depth_seen[1]),
                              cube_center_error_mm=error))
    front_clean = env.clean(front,front_hand,0,state)
    if trial.patch is not None:
        front_clean = paint_patch(front_clean,*trial.patch)
    image = np.stack([front_clean,env.clean(right,right_hand,1,state)] if dual else [front_clean])
    token, mask, uv = env.tokens(hand,trial.grasp,poses,visible,trial.world_to_board,stats,(0,1) if dual else (0,))
    return image, token, mask, uv


@torch.inference_mode()
def predict(policy, cfg, group, stats, dual, depth, condition):
    image, ict, mask, uv = map(np.stack,zip(*(observe(env,t,stats,dual,depth) for env,t in group)))
    batch, views, h, w, _ = image.shape
    device = torch.device(cfg.device)
    image = torch.from_numpy(image).to(device).flatten(0,1).permute(0,3,1,2).float().mul_(1/255)
    image = F.interpolate(image,size=tuple(cfg.image_size),mode="bilinear",align_corners=False)
    image = image.reshape(batch,views,3,*cfg.image_size)
    if condition=="fixed_black":
        for k, (_, t) in enumerate(group):
            x0,y0,x1,y1 = (int((p*a+b-1)//b) for p,a,b in
                           zip(t.patch[0],tuple(cfg.image_size)[::-1]*2,(w,h,w,h)))
            image[k,0,:,y0:y1,x0:x1].zero_()
    arrays = [torch.from_numpy(a).to(device) for a in (ict,mask,uv)]
    noise = np.stack([t.rng.standard_normal((cfg.pred_horizon,10),dtype=np.float32) for _,t in group])
    prediction = trajectory(policy,image,*arrays,torch.from_numpy(noise).to(device),cfg.num_inference_steps)
    r = rot6d_to_R_batch(prediction[...,3:9].reshape(-1,6)).reshape(batch,cfg.pred_horizon,3,3).cpu().numpy()
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=2e-4,rtol=0)
    values = prediction.cpu().numpy()
    return values[...,:3]*(stats[1]+1e-8)+stats[0],r,values[...,9]>=.5


def rollouts(args, saved, policy, cfg, setup, plan):
    trials = []
    dual = args.layout=="fix_right"
    depth = dual and not args.disable_right_depth
    try:
        for i, episode, directory, placement in plan:
            env, trial = setup_trial(directory,setup,i,args.condition,placement)
            trial.directory, trial.episode = directory, episode
            trials.append((env,trial))
        stats = tuple(np.asarray(saved["stats"]["pos"][k],dtype=np.float32) for k in ("mean","std"))
        steps = 14*FPS
        for start in range(0,steps,REPLAN):
            batch = [(env,t) for env,t in trials if t.board_to_world is not None and not(t.success or t.dropped_off_table)]
            if not batch:
                break
            xyz, rotation, grasp = predict(policy,cfg,batch,stats,dual,depth,args.condition)
            for i,(env,t) in enumerate(batch):
                transform = t.board_to_world
                world_xyz = xyz[i] @ transform[:3,:3].T + transform[:3,3]
                world_rot = transform[:3,:3] @ rotation[i]
                for j in range(min(REPLAN,steps-start)):
                    t.advance(env,world_xyz[j],world_rot[j],grasp[i,j])
                    if t.success or t.dropped_off_table:
                        break
                if t.data.warning.number.any():
                    raise RuntimeError(f"MuJoCo issued a numerical warning for {t.episode}")
            if start%(4*REPLAN)==0:
                print(dict(frame=start,active=len(batch),successes=sum(t.success for _,t in trials)),flush=True)
        results = []
        for env, trial in trials:
            report = trial.report(env)
            closest_preclose = report["closest_preclose_xy_mm"]
            if closest_preclose is not None and not np.isfinite(closest_preclose):
                report["closest_preclose_xy_mm"] = None
            report.update(episode=trial.episode, scene_dir=str(trial.directory), calibrated=trial.board_to_world is not None,
                          reset=trial.reset,observations=trial.obs_log)
            commands = np.asarray(trial.actions).reshape(-1,8)
            np.savez_compressed(args.out/f"{trial.episode}.npz",qpos=trial.pose_trace,commands=commands,fps=FPS)
            results.append(report)
        return results
    finally:
        for env,_ in trials:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old","new","manifest","calibration","reference-scene","checkpoint","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--layout",choices=("fix","fix_right"),required=True)
    parser.add_argument("--condition",choices=CONDITIONS,required=True)
    parser.add_argument("--disable-right-depth",action="store_true")
    add_placement_args(parser)
    args = parser.parse_args()
    if args.disable_right_depth and args.layout!="fix_right":
        parser.error("Depth ablation requires the two-view policy")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True,exist_ok=True)
    saved = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    cfg = SimpleNamespace(**saved["cfg"])
    experiment = saved["experiment"]
    if (experiment.get("embodiment_conditioning"),experiment.get("right_rgbd_pose"),
        experiment.get("initialization"),saved.get("epoch")) != (FREE_GRIPPER,RIGHT_RGBD_POSE,"random",48):
        raise ValueError("Expected the final 48-epoch replay Flow Matching EMA checkpoint")
    if experiment["data_manifest_sha256"] != sha(args.manifest):
        raise ValueError("Checkpoint references a different replay manifest")
    manifest = json.loads(args.manifest.read_text())
    setup = camera_setup(args.calibration,args.reference_scene,manifest["preparation"]["retargeted"])
    policy = TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"],strict=True)
    policy = FixedBatchVelocity(policy).eval()
    plan = trial_plan(args,manifest)
    results = []
    for start in range(0,len(plan),SOLVER_BATCH):
        results.extend(rollouts(args,saved,policy,cfg,setup,plan[start:start+SOLVER_BATCH]))
        write(args.out/"progress.json",dict(completed=len(results),total=len(plan),
                                          successes=sum(t["success"] for t in results)))
    observations = [row for t in results for row in t["observations"]]
    successes = sum(t["success"] for t in results)
    summary = dict(condition=args.condition,layout=args.layout,right_depth=args.layout=="fix_right" and not args.disable_right_depth,
                   checkpoint_sha256=sha(args.checkpoint),held_out=manifest["held_out"],trials=len(results),successes=successes,
                   success_rate=successes/len(results),lifted=sum(t["lifted"] for t in results),
                   stable_placement=sum(t["placed_stable"] for t in results),
                   calibrated=sum(t["calibrated"] for t in results),num_observations=len(observations),
                   right_depth_observations=sum(t["right_depth_valid"] for t in observations),
                   policy_hz=FPS,replan_frames=REPLAN,maximum_seconds=14,solver_steps=cfg.num_inference_steps)
    if args.placements:
        summary.update(placements_sha256=sha(args.placements),trial_start=plan[0][0],trial_stop=plan[-1][0]+1)
    write(args.out/"trials.json",results)
    write(args.out/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()
