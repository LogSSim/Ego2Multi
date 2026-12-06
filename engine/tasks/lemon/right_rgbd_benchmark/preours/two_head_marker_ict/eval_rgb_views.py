"""Paired FIX / FIX+right RGB-only physics evaluation of existing ICT policies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import mujoco
import numpy as np
import torch

from eval_rollout import CAMERAS, FPS, XY_BOUNDS, Runtime, Trial, build_ict, predict, write_preview
from replay_dataset import SIZE, Scene, write_json
from rgb_only_pose import RGBPose
from reconstruct import semantic_masks
from two_view_policy import TwoHeadMarkerICT
from ict_6d_policy import make_policy
from preprocess.EmbodimentCleanRGB import render_virtual_gripper


MODES = ("original_fix","two_fix_only","two_fix_right")


class RGBRuntime(Runtime):
    def __init__(self,scene,calibration,views):
        super().__init__(scene,calibration)
        self.views=views
        self.front=RGBPose(self.cameras,self.k,scene.meta)
        self.sample=None

    def observe(self,trial,mean,std):
        self.scene.data=trial.data
        raw, masks, cleaned = [],[],[]
        for name in CAMERAS[:self.views]:
            raw.append(self.scene.rgb(name))
            masks.append(self.scene.class_mask()[0])
        current=self.hand_pose(trial.data)
        poses,valid,trial.yaw=self.front.fit(raw,trial.yaw,supported=not trial.grasp)
        state=np.r_[current[:3,3],current[:3,:2].ravel(),trial.grasp]
        for i,(rgb,mask) in enumerate(zip(raw,masks)):
            removal=cv2.dilate(np.asarray(mask==4,np.uint8),np.ones((3,3),np.uint8))
            fruit,ring=semantic_masks(rgb)
            removal[(fruit>0)|(ring>0)]=0
            clean=cv2.inpaint(rgb,removal,3,cv2.INPAINT_TELEA)
            rendered,_=render_virtual_gripper(clean,state,self.k[i],self.cameras[i],np.eye(4))
            cleaned.append(rendered)
        if trial.id==0 and (self.sample is None or trial.frames==48):
            self.sample=(np.stack(raw),np.stack(cleaned),trial.frames)
        ict,mask,uv=build_ict(current,trial.grasp,poses,valid,self.cameras[:self.views],self.k[:self.views],mean,std)
        trial.obs_log.append(dict(frame=trial.frames,ring_valid=bool(valid[0]),lemon_valid=bool(valid[1]),
            lemon_center_m=poses[1,:3,3].tolist() if valid[1] else None))
        return np.stack(cleaned),ict,mask,uv

    def save_sample(self,path):
        raw,clean,row=self.sample
        lines=[]
        for i,(a,b) in enumerate(zip(raw,clean)):
            line=np.full((204,640,3),25,np.uint8)
            line[24:]=np.hstack([a,b])
            cam=("FIX","Side")[i]
            cv2.putText(line,f"{cam} raw RGB  /  frame {row}",(7,16),0,.45,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(line,f"{cam} policy RGB + virtual gripper",(327,16),0,.45,(255,255,255),1,cv2.LINE_AA)
            lines.append(line)
        cv2.imwrite(str(path),np.vstack(lines)[:,:,::-1])


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device=torch.device(args.device)
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    cfg=SimpleNamespace(**ckpt["cfg"])
    original=args.mode=="original_fix"
    expected="head_marker_ICT" if original else "two_head_marker_ICT"
    if ckpt["variant"]!=expected:
        raise ValueError(f"Wrong weights for {args.mode}")
    model=(make_policy(dict(horizon=cfg.pred_horizon,max_ict=cfg.max_ict,image_size=cfg.image_size))
           if original else TwoHeadMarkerICT(cfg))
    model.load_state_dict(ckpt["model"],strict=True)
    model=model.to(device).eval()
    mean,std=[np.asarray(ckpt["stats"]["pos"][k],np.float32) for k in ("mean","std")]
    with h5py.File(args.reset_episode,"r") as record:
        initial=record["T_marker_grasp"][0]
    scene=Scene(args.scene,SIZE[0])
    try:
        views=2 if args.mode=="two_fix_right" else 1
        env=RGBRuntime(scene,args.calibration,views)
        xy=np.random.default_rng(args.seed).uniform(*XY_BOUNDS,size=(args.trials,2))
        trials=[Trial(env,i,p,initial,args.seed) for i,p in enumerate(xy)]
        protocol=dict(mode=args.mode,checkpoint_epoch=ckpt["epoch"],
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),scene=str(args.scene),
            scene_sha256=hashlib.sha256((args.scene/"scene.xml").read_bytes()).hexdigest(),
            simulation="MuJoCo "+mujoco.__version__,cameras=["FIX","fixed right"][:views],
            T_marker_camera=[t.tolist() for t in env.cameras[:views]],K=[k.tolist() for k in env.k[:views]],
            source_rgb_only=True,object_frontend="RGB HSV mask and calibrated known-shape silhouette fit",
            policy_image="simulator gripper region inpainted with OpenCV then original 1118 four-segment overlay",
            initial_xy_m=xy.tolist(),initial_gripper_marker=initial.tolist(),seed=args.seed,
            fps=FPS,chunk=args.chunk,seconds=args.seconds)
        write_json(args.out/"protocol.json",protocol)
        limit=round(args.seconds*FPS)
        for start in range(0,limit,args.chunk):
            active=[t for t in trials if not(t.success or t.dropped_off_table)]
            if not active:
                break
            for j in range(0,len(active),args.batch):
                batch=active[j:j+args.batch]
                xyz,rot,grasp=predict(model,batch,env,cfg,mean,std,device,single_model=original)
                for i,trial in enumerate(batch):
                    for k in range(min(args.chunk,limit-start)):
                        trial.advance(env,xyz[i,k],rot[i,k],grasp[i,k])
                        if trial.success or trial.dropped_off_table:
                            break
            if start%(args.chunk*5)==0 or start+args.chunk>=limit:
                print(dict(mode=args.mode,sim_s=min(start+args.chunk,limit)/FPS,active=len(active),
                           successes=sum(t.success for t in trials)),flush=True)
        rows=[]
        for t in trials:
            row=t.report(env)
            row.update(airborne_two_finger_s=t.airborne_best_s,
                airborne_and_placed=bool(t.airborne_best_s>=.10-1e-8 and t.release_streak>=.50-1e-8),
                valid_lemon_windows=sum(o["lemon_valid"] for o in t.obs_log))
            rows.append(row)
            np.savez_compressed(args.out/f"trace_{t.id:02}.npz",qpos=t.pose_trace,command=t.actions,fps=FPS)
        with (args.out/"trials.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(args.out/"observations.json",{str(t.id):t.obs_log for t in trials})
        env.save_sample(args.out/"policy_inputs.jpg")
        result=dict(mode=args.mode,trials=len(rows),successes=sum(r["success"] for r in rows),
            success_rate=sum(r["success"] for r in rows)/len(rows),
            two_finger_contact=sum(r["two_finger_contact"] for r in rows),lifted=sum(r["lifted"] for r in rows),
            sustained_airborne=sum(r["airborne_two_finger_s"]>=.10-1e-8 for r in rows),
            airborne_and_placed=sum(r["airborne_and_placed"] for r in rows),
            stable_placements=sum(r["placed_stable"] for r in rows),
            maximum_lift_mm=max(r["max_lift_mm"] for r in rows),
            pose_valid_windows=sum(r["valid_lemon_windows"] for r in rows),windows=sum(r["replans"] for r in rows),
            preview=write_preview(env,trials,args.out/"rollouts.mp4") if args.video else [],
            results=rows)
        write_json(args.out/"summary.json",result)
        print({k:v for k,v in result.items() if k!="results"},flush=True)
    finally:
        scene.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("scene","calibration","checkpoint","reset-episode","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--trials",type=int,default=30)
    p.add_argument("--seed",type=int,default=251125)
    p.add_argument("--chunk",type=int,default=8)
    p.add_argument("--seconds",type=float,default=14.)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--device",default="cuda")
    p.add_argument("--video",action="store_true")
    args=p.parse_args()
    if min(args.trials,args.chunk,args.batch)<1 or args.chunk>50 or args.seconds<1:
        p.error("Invalid rollouts")
    args.out.mkdir(parents=True,exist_ok=False)
    run(args)


if __name__=="__main__":
    main()
