"""Paired closed-loop camera and marker-reset sweep with the calibrated RGB front end."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np
os.environ.setdefault("DISABLE_ADDMM_CUDA_LT","1")
import torch

from camera_rig import LAYOUTS, MARKER_XY_M, MARKER_YAW_DEG, REPLAN, SCREEN_PATCHES, SCREEN_SIZE_PX, Rig, moved_board, screen_patch
from eval_rollout import FPS, XY_BOUNDS, Trial, predict
from replay_dataset import SIZE, Scene, write_json
from two_view_policy import TwoHeadMarkerICT
from camera_pose_tokens import CAMERA_CONDITIONING, add_camera_tokens

LEMON_SEED = 251125
BOARD_SEED = 5261126
SOLVER_BATCH = 8


class FixedBatchVelocity(torch.nn.Module):
    """Keep GEMM dimensions identical as individual physics trials terminate."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, **inputs):
        n = len(inputs["x_t"])
        if n < SOLVER_BATCH:
            inputs = {k:torch.cat([v,v[-1:].expand(SOLVER_BATCH-n,*v.shape[1:])]) for k,v in inputs.items()}
        velocity = self.model(**inputs)["v_pred"]
        return {"v_pred":velocity[:n]}


class ClosedLoopRig(Rig):
    camera_pose_tokens = False
    predict_group = staticmethod(predict)

    def action_to_world(self, trial):
        return trial.world_from_board

    def capture_state(self, trial):
        self.scene.data = trial.data
        views = LAYOUTS[self.layout]
        hand = self.hand_pose(trial.data)
        cameras = self.camera_poses(hand)
        raw, clean = self.capture(hand, trial.grasp, views, trial.texture, screen=self.screen)
        obj, valid, trial.yaw = self.detect(raw, self.layout, cameras, trial.yaw, trial.grasp)
        error = np.linalg.norm(obj[1,:3,3]-trial.fruit.qpos[:3]) if valid[1] else None
        trial.obs_log.append(dict(frame=trial.frames, ring_valid=bool(valid[0]), lemon_valid=bool(valid[1]),
                                  ring_method=self.front_cache[self.layout].ring_method,
                                  lemon_error_mm=None if error is None else float(1000*error)))
        return clean, hand, cameras, obj, valid

    def observe(self, trial, mean, std):
        clean, hand, cameras, obj, valid = self.capture_state(trial)
        ict, mask, uv = self.tokens(trial.board_from_world, hand, trial.grasp, obj, valid, cameras, self.layout, mean, std)
        if self.camera_pose_tokens:
            ict,mask = add_camera_tokens(ict,mask,trial.board_from_world @ cameras[list(LAYOUTS[self.layout])])
        return clean, ict, mask, uv


def evaluate_cell(env, model, cfg, stats, initial, xy, layout, board_mode, out, batch, *,
                  first_trial=0, trial_type=Trial):
    out.mkdir(parents=True, exist_ok=True)
    env.layout = layout
    env.screen = board_mode if board_mode in SCREEN_PATCHES else False
    env.encoder_black_box = None
    if board_mode == "fixed_black":
        box, _ = screen_patch(board_mode, env.cameras[0], env.all_k[0], SIZE[::-1])
        source = (*SIZE, *SIZE)
        target = tuple(cfg.image_size)[::-1] * 2
        env.encoder_black_box = tuple((p*t+s-1)//s for p,t,s in zip(box,target,source))
    mean, std = (np.array(stats["pos"][k],"f4") for k in ("mean","std"))
    trials = []
    static = env.table.texture_for(np.eye(4))
    board_info = []
    for i, p in enumerate(xy, start=first_trial):
        t = trial_type(env, i, p, initial, LEMON_SEED)
        true = moved_board(BOARD_SEED,i) if board_mode == "moved" else np.eye(4)
        t.texture = env.table.texture_for(true) if board_mode == "moved" else static
        env.scene.data = t.data
        t.world_from_board, ids = env.calibrate(t.texture)
        if t.world_from_board is not None:
            t.board_from_world = np.linalg.inv(t.world_from_board)
        trials.append(t)
        board_info.append(dict(trial=i, initial_xy_m=p.tolist(), board_true=true.tolist(), ids=ids,
                               board_est=None if t.world_from_board is None else t.world_from_board.tolist()))
    limit = 14*FPS
    for start in range(0,limit,REPLAN):
        active = [t for t in trials if env.action_to_world(t) is not None and not(t.success or t.dropped_off_table)]
        for offset in range(0,len(active),batch):
            group=active[offset:offset+batch]
            xyz,rot,grasp=env.predict_group(model,group,env,cfg,mean,std,torch.device(cfg.device))
            for i,t in enumerate(group):
                wb=env.action_to_world(t)
                command_xyz = xyz[i] @ wb[:3,:3].T + wb[:3,3]
                command_rot = wb[:3,:3] @ rot[i]
                for k in range(min(REPLAN,limit-start)):
                    t.advance(env,command_xyz[k],command_rot[k],grasp[i,k])
                    if t.success or t.dropped_off_table:
                        break
        if (start+REPLAN) % (4*REPLAN) == 0 or start+REPLAN >= limit:
            print(dict(frames=min(start+REPLAN,limit), active=len(active),
                       successes=sum(t.success for t in trials)), flush=True)
        if not active:
            break
    rows = []
    for t in trials:
        row = t.report(env)
        row.update(calibrated=t.world_from_board is not None, observations=t.obs_log)
        rows.append(row)
        np.savez_compressed(out/f"trace_{t.id:02}.npz", qpos=t.pose_trace, commands=t.actions, fps=FPS)
    obs = [o for t in rows for o in t["observations"]]
    errors = [o["lemon_error_mm"] for o in obs if o["lemon_valid"]]
    result = dict(layout=layout, marker=board_mode, trials=len(trials), successes=sum(t.success for t in trials),
                  lifted=sum(r["lifted"] for r in rows), stable_placements=sum(r["placed_stable"] for r in rows),
                  calibrated=sum(r["calibrated"] for r in rows), observation_count=len(obs),
                  ring_valid=sum(o["ring_valid"] for o in obs), lemon_valid=len(errors),
                  median_lemon_error_mm=None if not errors else float(np.median(errors)))
    result["occluder"] = None
    if env.screen:
        box, color = screen_patch(board_mode, env.cameras[0], env.all_k[0], SIZE[::-1])
        result["occluder"] = dict(camera="FIX", resolution_px=SIZE, xyxy_exclusive=box, rgb=color,
                                  size_px=SCREEN_PATCHES[board_mode][0], reset_calibration_occluded=False,
                                  reapplied_after_gripper_overlay=(board_mode == "fixed_black"))
        if board_mode == "fixed_black":
            result["occluder"].update(encoder_xyxy_exclusive=env.encoder_black_box,
                                      encoder_resolution_px=tuple(cfg.image_size)[::-1])
    sources = [Path(__file__), Path(__file__).with_name("camera_rig.py"), Path(__file__).with_name("eval_rollout.py")]
    result["shared_source_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write_json(out/"trials.json", rows)
    write_json(out/"resets.json", board_info)
    write_json(out/"summary.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("scene","calibration","reset-episode","runs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--batch",type=int,default=SOLVER_BATCH,choices=(SOLVER_BATCH,))
    p.add_argument("--trials",type=int,default=30)
    p.add_argument("--first-trial",type=int,default=0,
                   help="Start at this global trial ID in the same seeded reset sequence")
    p.add_argument("--ring-consensus", action="store_true")
    p.add_argument("--arms", choices=("mixed","static","right","wrist","ego_mixed","ego_static"), nargs="+")
    p.add_argument("--only",nargs=3,metavar=("ARM","LAYOUT","MARKER"))
    args=p.parse_args()
    if not 0 <= args.shard < args.shards or not 0 <= args.first_trial < args.trials or args.batch < 1:
        p.error("Invalid shard or physical trial count")
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    with h5py.File(args.reset_episode) as src:
        initial=src["T_marker_grasp"][0]
    xy=np.random.default_rng(LEMON_SEED).uniform(*XY_BOUNDS,size=(args.trials,2))[args.first_trial:]
    scene=Scene(args.scene,SIZE[0])
    env=ClosedLoopRig(scene,args.scene,args.calibration)
    env.ring_consensus = args.ring_consensus
    try:
        protocol = dict(simulation="MuJoCo "+mujoco.__version__,trials=len(xy),first_trial=args.first_trial,
                        stop_trial=args.trials,lemon_seed=LEMON_SEED,
                        board_seed=BOARD_SEED, board_translation_per_axis_m=MARKER_XY_M,board_yaw_deg=MARKER_YAW_DEG,
                        board_reset="0 and 1 jointly moved at reset; fixed within each trial",
                        initial_gripper=initial.tolist(), initial_lemon_xy_m=xy.tolist(), xy_bounds=XY_BOUNDS.tolist(),
                        policy_s=14, fps=FPS, replanning_frames=REPLAN, layouts=LAYOUTS, rigid_wrist_mount=env.mount.tolist(),
                        fixed_solver_batch=SOLVER_BATCH, ring_consensus=args.ring_consensus,
                        intrinsics=env.all_k.tolist(), fixed_extrinsics=[x.tolist() for x in env.cameras],
                        right_camera=env.measured_right,
                        calibration_rgb="one native fixed camera frame per reset; table plane and calibrated fixed camera",
                        policy_rgb="320x180 overlaid virtual gripper; RGB contour pose fitting on active cameras only",
                        screen="static image-plane occluder on FIX only, centered on the projected workspace midpoint",
                        screen_size_px=SCREEN_SIZE_PX,
                        screen_by_condition=SCREEN_PATCHES,
                        success="bilateral lift >= 30 mm for 0.10 s, release fully inside hoop and settled for 0.50 s",
                        scene_sha256=hashlib.sha256((args.scene/"scene.xml").read_bytes()).hexdigest())
        group_name = "_".join(args.only or args.arms or ["all"])
        write_json(args.out/f"protocol_{group_name}_shard_{args.shard}.json", protocol)
        arms = {"ego_mixed":list(LAYOUTS), "ego_static":list(LAYOUTS), "right":["right"], "wrist":["wrist"],
                "mixed": list(LAYOUTS), "static": list(LAYOUTS)}
        cells = []
        for arm, layouts in arms.items():
            cells.extend((arm,layout,b) for layout in layouts for b in ("fixed","moved"))
            if arm in ("mixed","ego_mixed"):
                cells.extend((arm,layout,"fixed_screen") for layout in ("fix","fix_right","fix_wrist"))
        if args.arms:
            cells = [cell for cell in cells if cell[0] in args.arms]
        if args.only:
            if args.only[2] == "fixed_black" and args.only[:2] in (
                    ["ego_mixed", "fix"], ["ego_mixed", "fix_right"]):
                cells.append(tuple(args.only))
            if tuple(args.only) not in cells:
                p.error("Unexpected test condition")
            cells=[tuple(args.only)]
        loaded = None
        for arm, layout, board in cells[args.shard::args.shards]:
            out = args.out / arm / layout / board
            ckpt = args.runs / arm / "policy.pt"
            digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            if (out/"summary.json").exists():
                current=json.loads((out/"summary.json").read_text())
                if (current.get("checkpoint_sha256") == digest and current["trials"] == len(xy)
                        and current.get("first_trial", 0) == args.first_trial
                        and current.get("fixed_solver_batch") == SOLVER_BATCH
                        and current.get("ring_consensus", False) == args.ring_consensus):
                    continue
            if loaded != arm:
                z = torch.load(ckpt, map_location="cpu", weights_only=True)
                conditioning = z["experiment"].get("camera_conditioning")
                if conditioning not in (None,CAMERA_CONDITIONING):
                    raise ValueError(f"Unknown camera conditioning {conditioning}")
                env.camera_pose_tokens = conditioning == CAMERA_CONDITIONING
                if env.measured_right and z["experiment"].get("right_camera_sha256") != env.measured_right["sha256"]["extrinsics_realsense.yaml"]:
                    raise ValueError("Policy and scene use different right-camera calibration")
                cfg = SimpleNamespace(**z["cfg"])
                model = TwoHeadMarkerICT(cfg).cuda().eval()
                model.load_state_dict(z["model"],strict=True)
                model = FixedBatchVelocity(model).eval()
                stats = z["stats"]
                del z
                loaded = arm
            result = evaluate_cell(env,model,cfg,stats,initial,xy,layout,board,out,args.batch,first_trial=args.first_trial)
            result.update(arm=arm,checkpoint_sha256=digest,fixed_solver_batch=SOLVER_BATCH,first_trial=args.first_trial,
                          ring_consensus=args.ring_consensus,
                          camera_conditioning=CAMERA_CONDITIONING if env.camera_pose_tokens else None)
            write_json(out/"summary.json",result)
            print(result,flush=True)
    finally:
        env.close()


if __name__=="__main__":
    main()
