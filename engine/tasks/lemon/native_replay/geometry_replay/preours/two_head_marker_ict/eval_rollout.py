"""Physics rollouts of the two-view HumanEgo policy with fixed FIX and side RGB-D."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from replay_dataset import CAMERAS, SIZE, Scene, observed_state, write_json
from model import quat
from review import physics as check_scene

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT)]
from two_view_policy import TwoHeadMarkerICT
from utils.utils_math import rot6d_to_R_batch
from rgb_geometry import build_ict, resize_k


FPS = 15
XY_BOUNDS = np.array([[-.38,.18],[-.19,.36]])
MIN_LIFT_M = .030
LIFT_HOLD_S = .10
RELEASE_HOLD_S = .50
MOTION_CAP_M = .025
MOTION_CAP_RAD = np.deg2rad(20)


class ContactScene:
    def __init__(self, model, meta):
        self.model = model
        self.dt = self.model.opt.timestep
        self.radii = np.array(meta["lemon"]["radii_m"])
        ring = np.array(meta["ring"]["centerline_m"])
        self.ring = np.array(meta["ring"]["center_marker_xy_m"])
        self.inner = np.linalg.norm(ring[:,:2]-self.ring,axis=1).min()-meta["ring"]["tube_radius_m"]
        self.support = self.model.geom("support").id
        self.configure_hand()
        self.configure_fruit()

    def configure_hand(self):
        self.closed_positions = np.array([self.model.actuator(name).ctrlrange[0] for name in ("left_drive","right_drive")])
        self.hand_geoms = {self.model.geom(name).id for name in ("left_finger","right_finger","palm","wrist")}
        self.jaws = {self.model.geom(name).id for name in ("left_finger","right_finger")}

    def configure_fruit(self):
        self.fruit = self.model.geom("fruit").id
        mesh = self.model.geom_dataid[self.fruit]
        i,n = self.model.mesh_vertadr[mesh],self.model.mesh_vertnum[mesh]
        self.mesh = self.model.mesh_vert[i:i+n].copy()

    def reset_fruit(self, data, xy, initial_pose):
        fruit = data.joint("lemon_free")
        fruit.qpos[:2] = xy
        if initial_pose is not None:
            fruit.qpos[:] = np.r_[initial_pose[:3,3], quat(initial_pose[:3,:3])]
        return fruit

    def reset_hand(self, data, initial):
        data.mocap_pos[0] = initial[:3,3]
        data.mocap_quat[0] = quat(initial[:3,:3])
        data.joint("gripper_free").qpos[:] = np.r_[data.mocap_pos[0], data.mocap_quat[0]]

    def begin_hand_motion(self, data, goal, quaternion, closed):
        data.ctrl[:] = self.closed_positions * closed

    def set_hand_target(self, data, position, quaternion, fraction, motion):
        data.mocap_pos[0] = position
        data.mocap_quat[0] = quaternion

    def contact(self, data):
        fruit_contacts = set()
        table_hit = False
        for c in data.contact:
            a,b = int(c.geom1),int(c.geom2)
            if a==self.fruit:
                fruit_contacts.add(b)
            elif b==self.fruit:
                fruit_contacts.add(a)
            table_hit |= (a==self.support and b in self.hand_geoms) or (b==self.support and a in self.hand_geoms)
        return fruit_contacts,table_hit

    def table_normal_force(self,data):
        force=np.zeros(6)
        total=0.
        for i,c in enumerate(data.contact):
            a,b=int(c.geom1),int(c.geom2)
            if (a==self.support and b in self.hand_geoms) or (b==self.support and a in self.hand_geoms):
                mujoco.mj_contactForce(self.model,data,i,force)
                total += force[0]
        return total

    def clearance(self,data):
        xyz = self.mesh @ data.geom_xmat[self.fruit].reshape(3,3).T + data.geom_xpos[self.fruit]
        return float(self.inner-np.max(np.linalg.norm(xyz[:,:2]-self.ring,axis=1)))

    @staticmethod
    def hand_pose(data):
        hand = np.eye(4)
        body = data.body("gripper")
        hand[:3,:3],hand[:3,3] = body.xmat.reshape(3,3),body.xpos
        return hand


class Runtime(ContactScene):
    def __init__(self, scene, calibration):
        super().__init__(scene.model,scene.meta)
        values = json.loads(calibration.read_text())
        self.scene = scene
        if values["camera"]["image_size"] != [1280,720]:
            raise ValueError("Expected rectified FIX calibration at 1280x720")
        fix = np.array(values["T_marker_base"]) @ np.array(values["T_base_zed_left"])
        k_fix = np.array(values["camera"]["K"])
        self.cameras = [fix,scene.side_pose]
        self.k = np.stack([resize_k(k_fix),resize_k(scene.intrinsic)])
        scene.camera("head",fix,k_fix)
        self.serial = str(values["camera"]["serial"])

    def observe(self, trial, mean, std):
        self.scene.data = trial.data
        observations = [self.scene.observation(name) for name in CAMERAS]
        poses,valid,trial.yaw = observed_state(observations,self.k,self.cameras,self.radii,trial.yaw)
        hand = self.hand_pose(trial.data)
        ict,mask,uv = build_ict(hand,trial.grasp,poses,valid,self.cameras,self.k,mean,std)
        trial.obs_log.append(dict(frame=trial.frames,object_valid=valid.tolist(),
            lemon_center_estimate_m=poses[1,:3,3].tolist() if valid[1] else None,
            visible_lemon_pixels=[int((o[2]==2).sum()) for o in observations],
            current_tcp_m=hand[:3,3].tolist(),current_grasp=trial.grasp))
        return np.stack([o[0] for o in observations]),ict,mask,uv

class Trial:
    def __init__(self, env, idx, xy, initial, seed, *, initial_lemon_pose=None):
        self.id = idx
        self.spawn = np.asarray(xy)
        self.rng = np.random.default_rng(seed+90000+idx)
        self.data = d = mujoco.MjData(env.model)
        self.fruit = env.reset_fruit(d, xy, initial_lemon_pose)
        env.reset_hand(d, initial)
        mujoco.mj_forward(env.model,d)
        for _ in range(round(.3/env.dt)):
            mujoco.mj_step(env.model,d)
        contacts,_=env.contact(d)
        if env.support not in contacts or np.linalg.norm(self.fruit.qpos[:2]-xy)>.005:
            raise ValueError(f"Unstable spawn for trial {idx}")
        self.settled = self.fruit.qpos[:3].copy()
        self.pose_trace = [d.qpos.copy()]
        self.obs_log = []
        self.actions = []
        self.frames = 0
        self.grasp = 0
        self.yaw = None
        self.max_lift = self.lift_streak = self.lift_best = 0.
        self.bilateral_streak_s = self.bilateral_best_s = 0.
        self.airborne_streak_s = self.airborne_best_s = 0.
        self.release_streak = self.release_best = 0.
        self.any_two_finger = False
        self.touched_table = False
        self.table_contact_s = self.peak_table_force_n = 0.
        self.closest_xy_before_close = float("inf")
        self.max_track_error = 0.
        self.first_close = None
        self.success = False
        self.dropped_off_table = False
        self.limits_applied = 0

    def advance(self, env, xyz, rotation, grasp, *, limit_motion=True, steps=None,
                measure_table_force=False, observe_substep=None):
        d,dt = self.data,env.dt
        if not self.grasp:
            current = env.hand_pose(d)[:3,3]
            self.closest_xy_before_close = min(self.closest_xy_before_close,float(np.linalg.norm(
                current[:2]-self.fruit.qpos[:2])))
            if grasp and self.first_close is None:
                self.first_close = (current-self.fruit.qpos[:3]).tolist()
        self.grasp = int(grasp)
        target = np.asarray(xyz,float)
        start = d.mocap_pos[0].copy()
        delta = target-start
        norm = float(np.linalg.norm(delta))
        rot0 = Rotation.from_quat(d.mocap_quat[0][[1,2,3,0]])
        rel = (rot0.inv()*Rotation.from_matrix(rotation)).as_rotvec()
        angle = float(np.linalg.norm(rel))
        if limit_motion:
            self.limits_applied += int(norm>MOTION_CAP_M or angle>MOTION_CAP_RAD)
            delta *= min(1.,MOTION_CAP_M/max(norm,1e-12))
            rel *= min(1.,MOTION_CAP_RAD/max(angle,1e-12))
        if steps is None:
            steps = round((self.frames+1)/(FPS*dt))-round(self.frames/(FPS*dt))
        blend = (np.arange(steps)+1)/steps
        rotations = (rot0*Rotation.from_rotvec(blend[:,None]*rel)).as_quat()[:,[3,0,1,2]]
        motion = env.begin_hand_motion(d, start+delta, rotations[-1], self.grasp)
        for i in range(steps):
            env.set_hand_target(d, start+blend[i]*delta, rotations[i], blend[i], motion)
            mujoco.mj_step(env.model,d)
            height = float(self.fruit.qpos[2]-self.settled[2])
            self.max_lift = max(self.max_lift,height)
            fruit_contacts,table_hit = env.contact(d)
            if observe_substep is not None:
                observe_substep(d, fruit_contacts)
            both = env.jaws <= fruit_contacts
            self.any_two_finger |= both
            self.bilateral_streak_s = self.bilateral_streak_s+dt if both else 0.
            self.bilateral_best_s = max(self.bilateral_best_s,self.bilateral_streak_s)
            airborne = both and height>=.005 and fruit_contacts <= env.hand_geoms
            self.airborne_streak_s = self.airborne_streak_s+dt if airborne else 0.
            self.airborne_best_s = max(self.airborne_best_s,self.airborne_streak_s)
            self.touched_table |= table_hit
            if table_hit:
                self.table_contact_s += dt
                if measure_table_force:
                    self.peak_table_force_n=max(self.peak_table_force_n,env.table_normal_force(d))
            self.lift_streak = self.lift_streak+dt if both and height>=MIN_LIFT_M else 0.
            self.lift_best = max(self.lift_best,self.lift_streak)
        mujoco.mj_forward(env.model,d)
        self.frames += 1
        self.pose_trace.append(d.qpos.copy())
        self.actions.append([*target.ravel(),*Rotation.from_matrix(rotation).as_quat().tolist(),self.grasp])
        self.max_track_error = max(self.max_track_error,float(np.linalg.norm(d.mocap_pos[0]-env.hand_pose(d)[:3,3])))
        contact,_ = env.contact(d)
        stable_placement = (not self.grasp and env.support in contact and
            not (env.hand_geoms & contact) and env.clearance(d)>=0 and
            np.linalg.norm(self.fruit.qvel[:3])<.015 and np.linalg.norm(self.fruit.qvel[3:])<.5)
        self.release_streak = self.release_streak+steps*dt if stable_placement else 0.
        self.release_best = max(self.release_best,self.release_streak)
        self.success = self.lift_best+1e-8>=LIFT_HOLD_S and self.release_streak+1e-8>=RELEASE_HOLD_S
        self.dropped_off_table = self.fruit.qpos[2]<-.10

    def report(self,env):
        return dict(trial=self.id,initial_xy_m=self.spawn.tolist(),settled_xyz_m=self.settled.tolist(),
            success=bool(self.success),lifted=bool(self.lift_best+1e-8>=LIFT_HOLD_S),two_finger_contact=bool(self.any_two_finger),
            placed_stable=bool(self.release_best+1e-8>=RELEASE_HOLD_S),max_lift_mm=1000*self.max_lift,
            lift_with_two_fingers_s=self.lift_best,stable_release_s=self.release_best,
            longest_bilateral_s=self.bilateral_best_s,airborne_bilateral_s=self.airborne_best_s,
            table_contact_s=self.table_contact_s,
            final_center_distance_mm=1000*float(np.linalg.norm(self.fruit.qpos[:2]-env.ring)),
            final_inner_clearance_mm=1000*env.clearance(self.data),gripper_table_contact=bool(self.touched_table),
            dropped_off_table=bool(self.dropped_off_table),closed_at_least_once=self.first_close is not None,
            closest_preclose_xy_mm=1000*self.closest_xy_before_close if np.isfinite(self.closest_xy_before_close) else None,
            tcp_minus_lemon_at_first_close_mm=None if self.first_close is None else (1000*np.array(self.first_close)).tolist(),
            max_gripper_tracking_error_mm=1000*self.max_track_error,rate_limited_frames=self.limits_applied,
            frames=self.frames,replans=len(self.obs_log))


@torch.inference_mode()
def predict(model,trials,env,cfg,mean,std,device,*,single_model=False):
    rgb,ict,mask,uv = map(np.stack,zip(*(env.observe(trial,mean,std) for trial in trials)))
    image = torch.from_numpy(rgb).to(device).flatten(0,1).permute(0,3,1,2).float().mul_(1/255)
    image = F.interpolate(image,size=tuple(cfg.image_size),mode="bilinear",align_corners=False)
    image = image.reshape(len(trials),rgb.shape[1],3,*cfg.image_size)
    if getattr(env, "encoder_black_box", None) is not None:
        x0,y0,x1,y1 = env.encoder_black_box
        image[:,0,:,y0:y1,x0:x1].zero_()
    anchor = torch.from_numpy(uv).to(device)
    inputs = dict(x_rgb=image[:,0] if single_model else image,x_ict=torch.from_numpy(ict).to(device),
                  ict_mask=torch.from_numpy(mask).to(device),anchor_uv=anchor[:,0] if single_model else anchor)
    x = torch.from_numpy(np.stack([t.rng.standard_normal((cfg.pred_horizon,10),dtype=np.float32) for t in trials])).to(device)
    for i in range(cfg.num_inference_steps):
        time = torch.full((len(trials),1), i/cfg.num_inference_steps, device=device)
        x += model(x_t=x,t=time,**inputs)["v_pred"].float()/cfg.num_inference_steps
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite physical rollout predictions")
    rot = rot6d_to_R_batch(x[...,3:9].reshape(-1,6)).reshape(*x.shape[:2],3,3).cpu().numpy()
    np.testing.assert_allclose(np.linalg.det(rot),1.,atol=2e-4)
    actions = x.cpu().numpy()
    return actions[...,:3]*(std+1e-8)+mean,rot,actions[...,9]>=.5


def write_preview(env, trials, path, setup_trial=None):
    ordered = sorted(trials,key=lambda x:(x.success,x.max_lift),reverse=True)
    selected = [trials[0]]
    for trial in ordered:
        if trial not in selected:
            selected.append(trial)
        if len(selected)==min(3,len(trials)):
            break
    scene,d = env.scene,mujoco.MjData(env.model)
    scene.data = d
    height,width = 216,640
    proc = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}",
        "-r",str(FPS),"-i","-","-c:v","libx264","-threads","2","-preset","fast","-crf","19","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(path)],stdin=subprocess.PIPE)
    try:
        for trial in selected:
            if setup_trial is not None:
                setup_trial(scene, d, trial)
            for i,qpos in enumerate(trial.pose_trace):
                d.qpos[:] = qpos
                mujoco.mj_forward(env.model,d)
                frame = np.full((height,width,3),(23,31,38),np.uint8)
                frame[36:] = np.hstack([scene.rgb(name) for name in CAMERAS])
                result = "SUCCESS" if trial.success else "FAILED"
                line = f"Trial {trial.id:02}   |   {i/FPS:05.2f} s   |   {result}   |   max lift {trial.max_lift*1000:.1f} mm"
                cv2.putText(frame,line,(8,14),cv2.FONT_HERSHEY_SIMPLEX,.48,(238,242,248),1,cv2.LINE_AA)
                for x,text in [(8,"Fixed ZED (FIX)"),(328,"Fixed right-side camera")]:
                    cv2.putText(frame,text,(x,30),cv2.FONT_HERSHEY_SIMPLEX,.40,(178,194,205),1,cv2.LINE_AA)
                proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    return [x.id for x in selected]


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ckpt["variant"]!="two_head_marker_ICT":
        raise ValueError("Expected a two_head_marker_ICT checkpoint")
    cfg=SimpleNamespace(**ckpt["cfg"])
    device=torch.device(args.device)
    model=TwoHeadMarkerICT(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"],strict=True)
    mean,std = [np.asarray(ckpt["stats"]["pos"][k],np.float32) for k in ("mean","std")]
    with h5py.File(args.reset_episode,"r") as record:
        initial=record["T_marker_grasp"][0]
        if record["grasp_state"][0]:
            raise ValueError("Expected an open resting initial pose")
    # Confirm that the dynamic scene can execute a scripted pick/place at its
    # nominal position. Its output is kept separate from the policy trials.
    positive = check_scene(args.scene)
    print("Scripted scene control passed.",flush=True)
    scene=Scene(args.scene,SIZE[0])
    try:
        env=Runtime(scene,args.calibration)
        xy=np.random.default_rng(args.seed).uniform(*XY_BOUNDS,size=(args.trials,2))
        trials=[Trial(env,i,p,initial,args.seed) for i,p in enumerate(xy)]
        write_json(args.out/"protocol.json",dict(trials=args.trials,seed=args.seed,uniform_xy_bounds_m=XY_BOUNDS.tolist(),
            initial_xy_m=xy.tolist(),lemon_yaw_rad=float(scene.path["lemon_yaw"][0]),
            initial_gripper_marker=initial.tolist(),reset_episode=str(args.reset_episode),
            max_policy_s=args.seconds,control_rate_hz=FPS,chunk_frames=args.chunk,
            motion_cap_m_per_frame=MOTION_CAP_M,motion_cap_deg_per_frame=float(np.rad2deg(MOTION_CAP_RAD)),
            cameras=["fixed ZED 19518649 (in formerly HEAD slot)","fixed virtual right"],fix_serial=env.serial,
            calibration=str(args.calibration),cameras_T_marker_camera=[t.tolist() for t in env.cameras],
            cameras_K=[k.tolist() for k in env.k],perception="rendered RGB-D and visible masks; causal shape fit",
            scene="MuJoCo "+mujoco.__version__,checkpoint=str(args.checkpoint),checkpoint_epoch=ckpt["epoch"],
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            success_rule=dict(lift_m=MIN_LIFT_M,two_finger_lift_hold_s=LIFT_HOLD_S,settled_release_s=RELEASE_HOLD_S,
                ring_interior_conservative_radius_m=float(env.inner),released_linear_speed_below_m_s=.015,
                released_angular_speed_below_rad_s=.5)))
        max_frames=round(args.seconds*FPS)
        for start in range(0,max_frames,args.chunk):
            active=[t for t in trials if not (t.success or t.dropped_off_table)]
            if not active:
                break
            for offset in range(0,len(active),args.batch):
                group=active[offset:offset+args.batch]
                xyz,rot,grasp=predict(model,group,env,cfg,mean,std,device)
                for j,trial in enumerate(group):
                    for i in range(min(args.chunk,max_frames-start)):
                        trial.advance(env,xyz[j,i],rot[j,i],grasp[j,i])
                        if trial.success or trial.dropped_off_table:
                            break
            if start%(args.chunk*4)==0 or start+args.chunk>=max_frames:
                print(dict(sim_s=min(start+args.chunk,max_frames)/FPS,completed=sum(t.success for t in trials),
                    lifted=sum(t.lift_best+1e-8>=LIFT_HOLD_S for t in trials),active=len(active)),flush=True)
        rows=[t.report(env) for t in trials]
        for t in trials:
            np.savez_compressed(args.out/f"trace_{t.id:02}.npz",qpos=t.pose_trace,command=t.actions,fps=FPS)
        write_json(args.out/"observations.json",{str(t.id):t.obs_log for t in trials})
        with (args.out/"trials.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        hits=sum(r["success"] for r in rows)
        preview=write_preview(env,trials,args.out/"rollouts.mp4") if not args.no_video else []
        result=dict(successes=hits,trials=len(rows),success_rate=hits/len(rows),
            lifted=sum(r["lifted"] for r in rows),stable_placements=sum(r["placed_stable"] for r in rows),
            two_finger_contact=sum(r["two_finger_contact"] for r in rows),closed=sum(r["closed_at_least_once"] for r in rows),
            gripper_table_contact=sum(r["gripper_table_contact"] for r in rows),preview_trials=preview,
            maximum_lift_mm=max(r["max_lift_mm"] for r in rows),separate_nominal_scripted_control=positive,results=rows)
        write_json(args.out/"summary.json",result)
        print({k:v for k,v in result.items() if k not in {"results","separate_nominal_scripted_control"}},flush=True)
    finally:
        scene.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("scene","checkpoint","calibration","reset-episode","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--trials",type=int,default=30)
    p.add_argument("--seed",type=int,default=251125)
    p.add_argument("--seconds",type=float,default=14.)
    p.add_argument("--chunk",type=int,default=8)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--device",default="cuda")
    p.add_argument("--no-video",action="store_true")
    args=p.parse_args()
    if args.trials<1 or not 1<=args.chunk<=50 or args.batch<1 or args.seconds<1.:
        p.error("Invalid rollout length or batch size")
    args.out.mkdir(parents=True,exist_ok=False)
    run(args)


if __name__=="__main__":
    main()
