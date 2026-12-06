"""Run the three drawer policies on the same held-out placements."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import interpolate
from conditions import CONDITIONS, estimate_board, layout, obstruction, training_knob_center, visible_knob_pixels

from drawer_sim import CLOSED_LIMIT_M, Drawer, FPS, STABLE_SECONDS, build_model
from hybrid_model import trajectory
from measure import load_json, write_json
from observations import DUAL_RGBD_POSE, FRONT_FIRST_RGBD, Sensors, combine, front_patch, fuse_rgbd_objects, grip_pose, paint
from pose_source import front_first
from prepare_training import object_local_points, overlay, read_gate
from two_view_policy import TwoHeadMarkerICT
from utils.utils_math import rot6d_to_R_batch


LIMIT_S = 12
REPLAN = 5
PAPER_HZ = 10
PAPER_CONTROL = dict(control_freq=PAPER_HZ,max_history_len=1,step_stride=2,look_ahead_offset=25,
                     alpha=.5,alpha_rot=.5,duration_smooth_param=12,grasp_threshold=.6,
                     should_grasp_method="any",grasp_latch=False,max_pos_step=.08,max_rot_step=.02)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def rotations(value):
    return rot6d_to_R_batch(value.reshape(-1,6)).reshape(*value.shape[:-1],3,3).cpu().numpy()


def prepared_images(images, size, device):
    batch, views, h, w, channels = images.shape
    tensor = torch.from_numpy(images).to(device).flatten(0,1).permute(0,3,1,2).float().mul_(1/255)
    return interpolate(tensor,size=size,mode="bilinear",align_corners=False).reshape(batch,views,channels,*size)


class Reset:
    def __init__(self, row, measured, args):
        self.row = row
        self.name = row["name"]
        self.out = args.out/self.name
        self.out.mkdir(parents=True,exist_ok=True)
        self.rng = np.random.default_rng([22731,int(self.name.rsplit("_",1)[-1])])
        measured,cabinet,board = layout(row,measured,args.condition)
        native = getattr(args, "native_arm", None)
        if native:
            from drawer_native import controller, model_for
            params = args.native_parameters
            model = model_for(measured, row["source"], native, cabinet, board, params[0], *params[5:7])
            arm = controller(model, native, np.asarray(row["initial_tcp"]))
        else:
            model, _ = build_model(measured,self.out,cabinet,board_transform=board)
            arm = None
        self.sensors = Sensors(measured,model,args.dims)
        try:
            self.trial = Drawer(model,row["opening_m"],np.array(row["initial_tcp"]),
                                control_hz=PAPER_HZ if args.method=="humanego" else FPS, arm=arm)
        except Exception:
            self.sensors.close()
            raise
        self.native_training = native if getattr(args, "native_training", False) else None
        self.patch,self.patch_color = obstruction(self.sensors,args.condition,getattr(args,"occluder_center",None))
        if args.condition=="occluded":
            self.patch = front_patch(self.sensors,np.random.default_rng(8971))
        self.board_to_world, tag_ids = (estimate_board(measured,self)
                                        if args.condition=="moved" else (np.eye(4),[]))
        self.world_to_board = None if self.board_to_world is None else np.linalg.inv(self.board_to_world)
        self.init_frames = getattr(args,"humanego_init_frames",1)
        self.layout = dict(condition=args.condition,simulated_cabinet=cabinet.tolist(),board_true=board.tolist(),
                           board_est=None if self.board_to_world is None else self.board_to_world.tolist(),
                           marker_ids=tag_ids,front_camera=measured["T_marker_fix"],secondary_camera=measured["T_marker_head"],
                           patch_box=self.patch,patch_color=self.patch_color)
        if args.condition in CONDITIONS:
            self.layout["initial_knob_pixels"] = visible_knob_pixels(self)
        self.grasp = 0
        self.visible = []
        self.rgbd_view_visibility = []
        self.pose_sources = []

    def front(self, depth=False):
        rgb, z = self.sensors.capture(self.trial.data,0,depth=depth)
        if self.patch is not None:
            rgb = paint(rgb,self.patch,self.patch_color)
            if depth:
                z = paint(z,self.patch)
        return rgb,z

    def marker_observation(self, stats, dual, protocol=None):
        sensor = self.sensors
        image,front_depth = self.front(depth=dual and protocol is not None)
        estimate = sensor.visible_rgbd if dual and protocol == FRONT_FIRST_RGBD else sensor.objects
        objects = estimate(image,front_depth,0)
        pose = grip_pose(self.trial.data)
        rgb = sensor.clean(image,0,pose,self.grasp)
        rgb = paint(rgb,self.patch,self.patch_color) if self.patch is not None else rgb
        images = [rgb]
        if dual:
            secondary,depth = sensor.capture(self.trial.data,1,depth=True)
            side_objects = estimate(secondary,depth,1)
            if protocol:
                self.rgbd_view_visibility.append([[p is not None for p in view] for view in (objects,side_objects)])
                if protocol == FRONT_FIRST_RGBD:
                    objects, sources = front_first(objects,side_objects)
                    self.pose_sources.append(dict(zip(("cabinet","knob"),sources,strict=True)))
                else:
                    objects = fuse_rgbd_objects(objects,side_objects)
            else:
                objects = combine(objects,side_objects)
            images.append(sensor.clean(secondary,1,pose,self.grasp))
        tokens, mask, uv, valid = sensor.tokens(pose,self.grasp,objects,stats,(0,1) if dual else (0,),self.world_to_board)
        if self.native_training:
            from embodiment_tokens import add_arm_token
            mask[6] = False
            tokens, mask = add_arm_token(tokens, mask, self.native_training)
        self.visible.append(valid.tolist())
        return np.stack(images), tokens, mask, uv

    def complete(self):
        return (self.trial.stable_steps*self.trial.dt >= STABLE_SECONDS-1e-8
                and self.trial.slide[-1] <= CLOSED_LIMIT_M and self.trial.report()["success"])

    def record(self):
        if self.trial.data.warning.number.any():
            raise RuntimeError(f"MuJoCo solver warning in {self.name}")
        self.trial.trace(self.out/"trace.npz")
        result = dict(self.row, **self.trial.report(), visible=self.visible, layout=self.layout)
        if self.rgbd_view_visibility:
            result["rgbd_view_visibility"] = self.rgbd_view_visibility
        if self.pose_sources:
            result["pose_sources"] = self.pose_sources
        write_json(self.out/"result.json",result)
        return result


class MarkerPolicy:
    def __init__(self,args):
        saved = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        manifest_path = args.data/"marker/manifest.json"
        if saved["experiment"]["data_manifest_sha256"] != digest(manifest_path):
            raise ValueError("Marker checkpoint does not match this run's training data")
        protocol = load_json(manifest_path).get("dual_rgbd_pose")
        if protocol not in (None, DUAL_RGBD_POSE, FRONT_FIRST_RGBD):
            raise ValueError(f"Unknown Drawer RGB-D pose protocol {protocol}")
        self.dual_rgbd = protocol
        self.cfg = SimpleNamespace(**saved["cfg"])
        self.model = TwoHeadMarkerICT(self.cfg).to(self.cfg.device).eval()
        self.model.load_state_dict(saved["model"],strict=True)
        self.stats = tuple(np.asarray(saved["stats"]["pos"][k],"f4") for k in ("mean","std"))
        self.dual = args.method == "dual"

    @torch.inference_mode()
    def step(self, states, frames):
        for state in states:
            if state.world_to_board is None:
                for _ in range(frames):
                    state.trial.advance(state.trial.position,state.trial.rotation,0)
        states = [s for s in states if s.world_to_board is not None]
        if not states:
            return
        images, ict, masks, uv = map(np.stack,zip(*(s.marker_observation(self.stats,self.dual,self.dual_rgbd)
                                                  for s in states),strict=True))
        cfg = self.cfg
        rgb = prepared_images(images,tuple(cfg.image_size),cfg.device)
        tokens, visible, coordinates = [torch.from_numpy(array).to(cfg.device) for array in (ict,masks,uv)]
        noise = np.stack([s.rng.standard_normal((cfg.pred_horizon,10),dtype=np.float32) for s in states])
        samples = trajectory(self.model,rgb,tokens,visible,coordinates,
                             torch.from_numpy(noise).to(cfg.device),cfg.num_inference_steps)
        rotation = rotations(samples[...,3:9])
        values = samples.cpu().numpy()
        positions = values[...,:3]*(self.stats[1]+1e-8)+self.stats[0]
        for s, xyz, orient, grasp in zip(states,positions,rotation,values[...,9],strict=True):
            board = s.board_to_world
            xyz = xyz @ board[:3,:3].T + board[:3,3]
            orient = board[:3,:3] @ orient
            for j in range(frames):
                s.grasp = int(grasp[j]>=.5)
                s.trial.advance(xyz[j],orient[j],s.grasp)
                if s.complete():
                    break


class Gripper:
    def __init__(self, trial, camera):
        from humanego_sim.driver import CartesianInterpolator

        self.trial = trial
        self.camera = camera
        self.camera_from_world = np.linalg.inv(camera)
        self.interpolator = CartesianInterpolator(self.camera_from_world @ grip_pose(trial.data))
        self.grasp = False

    def get_p_in_cam(self):
        from humanego_sim.driver import T_to_p

        return T_to_p(self.camera_from_world @ grip_pose(self.trial.data))

    def move_p_in_cam(self, command, duration, blocking=False, safe_z_min=-.2, v_ff_in_cam=None):
        from humanego_sim.driver import p_to_T

        self.interpolator.set_goal(p_to_T(command),duration,self.trial.data.time,v_ff_in_cam)
        return True

    def close_gripper(self, goal_time):
        self.grasp = True

    def open_gripper(self, goal_time):
        self.grasp = False

    def step(self):
        target = self.camera @ self.interpolator.update(self.trial.data.time+1/PAPER_HZ)
        self.trial.advance(target[:3,3],target[:3,:3],int(self.grasp))


class HumanPolicy:
    def __init__(self,args):
        from inference.policy import ICTPolicy
        from preprocess.VisualKpts import VisualKptsEngine

        self.policy = ICTPolicy({"ckpt":str(args.checkpoint),"num_inference_steps":20},device="cuda")
        if self.policy.sides!=["left"] or self.policy.frame_mode!="camera_frame" or self.policy.use_done_in_flow:
            raise ValueError("Expected the single-view, camera-frame HumanEgo paper configuration")
        self.visual = VisualKptsEngine(str(args.upstream/"cfg/preprocess/base/VisualKpts.yaml"))
        self.local = object_local_points(args.dims)

    def initialize(self,s):
        from humanego_sim.controller import SimController

        s.arm = Gripper(s.trial,s.sensors.cameras[0])
        s.controller = SimController({"left":s.arm},PAPER_CONTROL)
        rgb,depth = s.front(depth=True)
        if s.init_frames > 1:
            samples = [depth] + [s.front(depth=True)[1] for _ in range(s.init_frames-1)]
            depth = np.median(np.stack(samples),axis=0)
        case, drawer = s.sensors.objects(rgb,depth,0)
        s.init_objects = {key:pose for key,pose in (("obj1",drawer),("obj2",case)) if pose is not None}
        s.previous_grasp = False
        s.relative = None

    def observation(self,s):
        from interfaces import ObjectState

        hand = grip_pose(s.trial.data)
        grasp = s.arm.grasp
        poses = dict(s.init_objects)
        if grasp and not s.previous_grasp and "obj1" in poses:
            if np.linalg.norm(hand[:3,3]-poses["obj1"][:3,3]) < .16:
                s.relative = np.linalg.solve(hand,poses["obj1"])
        if not grasp:
            s.relative = None
        if s.relative is not None:
            poses["obj1"] = hand @ s.relative
        s.previous_grasp = grasp
        rgb,_ = s.front()
        k = s.sensors.k[0]
        image,_ = overlay(self.visual,rgb,k,s.arm.camera,hand,grasp,poses,self.local)
        if s.patch is not None:
            image = paint(image,s.patch,s.patch_color)
        objects = {key:ObjectState(s.arm.camera_from_world@pose,self.local[key])
                   for key,pose in poses.items()}
        token,mask = self.policy.build_ict({"left":s.arm.camera_from_world@hand},{"left":float(grasp)},objects)
        anchor = self.policy.compute_anchor_uv(objects.get("obj1"),k,*image.shape[1::-1])
        s.visible.append(["obj2" in objects,"obj1" in objects])
        return self.policy.prepare_image(image),token,mask,anchor

    @torch.inference_mode()
    def step(self,states,frames):
        policy = self.policy
        for group in ([s for s in states if ("obj1" in s.init_objects) == available]
                      for available in (False,True)):
            if not group:
                continue
            images, tokens, masks, anchors = zip(*(self.observation(s) for s in group),strict=True)
            rgb, ict, mask = map(torch.cat,(images,tokens,masks))
            uv = None if anchors[0] is None else torch.cat(anchors)
            values = trajectory(policy.model,rgb,ict,mask,uv,
                                policy.noise.expand(len(group),-1,-1),policy.num_inference_steps)
            xyz = values[...,:3].cpu().numpy()*policy.pos_std+policy.pos_mean
            rotation = Rotation.from_matrix(rotations(values[...,3:9]).reshape(-1,3,3)).as_rotvec().reshape(xyz.shape)
            target = np.concatenate((xyz,rotation),axis=-1)
            grasp = values[...,9].sigmoid().cpu().numpy()
            for s,pose,g in zip(group,target,grasp,strict=True):
                s.controller.update_target({"left":pose},{"left":g})
                s.controller.tick()
                s.arm.step()


def evaluate(args):
    read_gate(args.run)
    placement = load_json(args.data/"placements.json")
    args.dims = np.array(placement["dimensions"])
    if args.condition in ("fixed_screen","fixed_black"):
        args.occluder_center = training_knob_center(placement,args.run/"measurements")
    test = placement["test"]
    names = [row["name"] for row in test]
    if len(names)!=len(set(names)) or any(row["source"] not in placement["sources"]["test"] for row in test):
        raise ValueError("Held-out reset bank is not disjoint")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.method == "humanego":
        estimator = HumanPolicy(args)
        frequency,replan = PAPER_HZ,1
    else:
        estimator = MarkerPolicy(args)
        frequency,replan = FPS,REPLAN
    rows = []
    chosen = test[args.shard::args.shards]
    if args.limit:
        chosen = chosen[:args.limit]
    for begin in range(0,len(chosen),args.batch):
        states = []
        try:
            for row in chosen[begin:begin+args.batch]:
                scene = load_json(args.run/"measurements"/(row["source"]+".json"))
                state = Reset(row,scene,args)
                states.append(state)
                if args.method=="humanego":
                    estimator.initialize(state)
            for start in range(0,LIMIT_S*frequency,replan):
                pending = [state for state in states if not state.complete()]
                if not pending:
                    break
                estimator.step(pending,min(replan,LIMIT_S*frequency-start))
            rows.extend(state.record() for state in states)
            print(dict(method=args.method,condition=args.condition,trials=len(rows),
                       successful=sum(row["success"] for row in rows)),flush=True)
        finally:
            for state in states:
                state.sensors.close()
    count = sum(row["success"] for row in rows)
    result = dict(method=args.method,condition=args.condition,trials=len(rows),successes=count,
                  success_rate=count/len(rows), checkpoint_sha256=digest(args.checkpoint),
                  placement_sha256=digest(args.data/"placements.json"), shard=args.shard, shards=args.shards,
                  initial_cabinet_seen=sum(bool(row["visible"] and row["visible"][0][0]) for row in rows),
                  initial_drawer_seen=sum(bool(row["visible"] and row["visible"][0][1]) for row in rows),
                  threshold_mm=CLOSED_LIMIT_M*1000,unloaded_duration_s=STABLE_SECONDS,
                  control_hz=frequency,replan_frames=replan,max_time_s=LIMIT_S,results=rows)
    write_json(args.out/"summary.json",result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","data","out","checkpoint","upstream"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--method",choices=("humanego","single","dual"),required=True)
    parser.add_argument("--condition",choices=("clear","occluded",*CONDITIONS),required=True)
    parser.add_argument("--humanego-init-frames",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--batch",type=int,default=6)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.batch<1:
        parser.error("Invalid shard or batch settings")
    if os.environ.get("DRAWER_PAPER_RUNTIME"):
        sys.path.append(os.environ["DRAWER_PAPER_RUNTIME"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    evaluate(args)


if __name__=="__main__":
    main()
