"""Run the released HumanEgo policy and controller on the red-block physics reset bank."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
import preprocess
from scipy.spatial.transform import Rotation
import torch

# The sim scene helper supplies the project-specific virtual gripper renderer.
# All published HumanEgo policy, controller, and preprocessing imports stay upstream.
preprocess.__path__.append("/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess")
sys.path.append("/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/runtime")

from evaluate_red_flow import CONDITIONS, setup_trial, sha, write
from red100_placements import add_placement_args, trial_plan
from humanego_sim.controller import SimController
from humanego_sim.driver import CartesianInterpolator, T_to_p, p_to_T
from humanego_sim.perception import CFG_BASE, _make_lifter, postprocess_kpts_3d
from inference.policy import ICTPolicy
from interfaces import ObjectState
from preprocess.KptsSelector import KeypointsSelectorEngine
from preprocess.VisualKpts import VisualKptsEngine
from red_observations import SIZE, aligned_depth_center, camera_setup, segment
from utils.utils_math import rot6d_to_R_batch


CONTROL_HZ = 10
TIMEOUT = 14
SOLVER_BATCH = 8
N_INIT_DEPTH = 10
CONTROLLER = dict(control_freq=CONTROL_HZ,step_stride=2,look_ahead_offset=25,max_history_len=1,
                  alpha=.5,alpha_rot=.5,duration_smooth_param=12,grasp_threshold=.6,
                  should_grasp_method="any",grasp_latch=True,max_pos_step=.08,max_rot_step=.02)


class Gripper:
    def __init__(self, env, trial, camera_from_world):
        self.env,self.trial,self.camera = env,trial,camera_from_world
        self.interpolator = CartesianInterpolator(self.camera@env.hand_pose(trial.data))
        self.closed,self.close_time,self.previous_jaws = False,None,None

    def get_p_in_cam(self):
        return T_to_p(self.camera@self.env.hand_pose(self.trial.data))

    def move_p_in_cam(self, command, duration, blocking, safe_z_min, v_ff_in_cam):
        self.interpolator.set_goal(p_to_T(command),duration,self.trial.data.time,v_ff_in_cam)
        return True

    def close_gripper(self, goal_time):
        if not self.closed:
            self.close_time = self.trial.data.time+goal_time
        self.closed = True

    def open_gripper(self, goal_time):
        self.closed,self.close_time = False,None

    def measured_grasp(self):
        data = self.trial.data
        jaws = np.array([data.joint(side+"_slide").qpos[0] for side in ("left","right")])
        nominal = self.env.closed_positions
        fraction = jaws @ nominal / float(nominal @ nominal)
        settled = self.previous_jaws is not None and np.linalg.norm(jaws-self.previous_jaws)<.02*np.linalg.norm(nominal)
        self.previous_jaws = jaws
        stalled = self.close_time is not None and data.time>=self.close_time and settled
        return float(self.closed and (fraction>.5 or stalled))

    def step(self):
        env,trial = self.env,self.trial
        steps = round((trial.frames+1)/(CONTROL_HZ*env.dt))-round(trial.frames/(CONTROL_HZ*env.dt))
        target = np.linalg.solve(self.camera,self.interpolator.update(trial.data.time+steps*env.dt))
        trial.advance(env,target[:3,3],target[:3,:3],self.closed,limit_motion=False,steps=steps)


class Front:
    def __init__(self, env, trial):
        self.env,self.trial = env,trial
        self.camera,self.K = env.cameras[0],env.k[0]
        self.camera_from_world = np.linalg.inv(self.camera)
        self.selector = KeypointsSelectorEngine(str(Path(CFG_BASE)/"KptsSelector.yaml"))
        self.visual = VisualKptsEngine(str(Path(CFG_BASE)/"VisualKpts.yaml"))
        self.lifter = _make_lifter()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 0
        self.geoms = sorted(env.hand_geoms)

    def cover(self, image, color):
        if self.trial.patch:
            x0,y0,x1,y1 = self.trial.patch[0]
            image[y0:y1,x0:x1] = color

    def initial_state(self):
        self.env.data = self.trial.data
        rgb,depth,_ = self.env.view(self.env.front,"head",depth=True)
        self.cover(rgb,self.trial.patch[1] if self.trial.patch else 0)
        self.cover(depth,0)
        stack = [np.where(depth>0,depth+self.trial.rng.normal(0,.0015,depth.shape),0) for _ in range(N_INIT_DEPTH)]
        objects = {}
        for name,mask in zip(("obj1","obj2"),segment(rgb)[:2]):
            if np.count_nonzero(mask)<20:
                continue
            dense = cv2.resize(mask,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
            uv = (np.asarray(self.selector.select_points(dense))+.5)/3-.5
            points = postprocess_kpts_3d([self.lifter.lift3d_for_multi_frames(q,stack,mask,self.K)[0] for q in uv])
            if len(points)<4:
                continue
            center = points.mean(axis=0)
            _,_,basis = np.linalg.svd(points-center,full_matrices=False)
            x,z = basis[0].copy(),basis[2].copy()
            if name=="obj1":
                estimated_center = aligned_depth_center(rgb,depth,self.camera,self.K,self.env.edge)
                if estimated_center is not None:
                    center = (self.camera_from_world@np.r_[estimated_center,1])[:3]
                if x[0]<0:
                    x *= -1
                if z@center>0:
                    z *= -1
            else:
                if z@self.camera_from_world[:3,2]<0:
                    z *= -1
                world_x = self.camera_from_world[:3,0]
                x = world_x-z*(world_x@z)
                x /= np.linalg.norm(x)
                contour = cv2.findNonZero(mask)
                if contour is not None and len(contour)>=5:
                    ray = np.linalg.solve(self.K,np.r_[cv2.fitEllipse(contour)[0],1.])
                    if abs(z@ray)>.1:
                        center = ray*((z@center)/(z@ray))
            pose = np.eye(4)
            pose[:3,:3],pose[:3,3] = np.column_stack([x,np.cross(z,x),z]),center
            objects[name] = ObjectState(pose,(points-center)@pose[:3,:3])
        return objects

    def image(self, hand, grasp, objects):
        env = self.env
        groups = env.model.geom_group[self.geoms].copy()
        env.model.geom_group[self.geoms] = 5
        try:
            env.front.update_scene(self.trial.data,camera="head",scene_option=self.options)
            rgb = cv2.cvtColor(env.front.render(),cv2.COLOR_RGB2BGR)
        finally:
            env.model.geom_group[self.geoms] = groups
        for rank,name in enumerate(("obj1","obj2")):
            if name in objects:
                obj = objects[name]
                points = obj.kpts_local@obj.T_in_cam[:3,:3].T+obj.T_in_cam[:3,3]
                pixels = points[points[:,2]>.05]@self.K.T
                rgb = self.visual.process_single_obj(rgb,pixels[:,:2]/pixels[:,2:],self.visual.cfg.obj_colors[rank])
        rgb = self.visual.process_single_gripper(rgb,hand,bool(grasp),self.K)
        self.cover(rgb,self.trial.patch[1][::-1] if self.trial.patch else 0)
        return rgb


class Episode:
    def __init__(self, env, trial, name):
        self.env,self.trial,self.name = env,trial,name
        self.front = Front(env,trial)
        self.objects = self.front.initial_state()
        self.initial_objects = {key:obj.T_in_cam.tolist() for key,obj in self.objects.items()}
        self.arm = Gripper(env,trial,self.front.camera_from_world)
        self.controller = SimController({"left":self.arm},CONTROLLER)
        self.relative = None
        self.was_grasping,self.ever_grasped = False,False
        self.grasp_start,self.release_reason = None,None
        self.max_grasp,self.max_done = 0.,0.

    def inputs(self, policy):
        hand = self.arm.camera@self.env.hand_pose(self.trial.data)
        grasp = self.arm.measured_grasp()
        anchor = self.objects.get("obj1")
        if grasp and not self.was_grasping:
            self.ever_grasped = True
            self.grasp_start = self.trial.data.time
            if anchor is not None and np.linalg.norm(hand[:3,3]-anchor.T_in_cam[:3,3])<.20:
                self.relative = np.linalg.solve(hand,anchor.T_in_cam)
        if not grasp:
            self.relative = None
        if self.relative is not None:
            anchor.T_in_cam = hand@self.relative
        self.was_grasping = bool(grasp)
        image = self.front.image(hand,grasp,self.objects)
        token,mask = policy.build_ict({"left":hand},{"left":grasp},self.objects)
        uv = policy.compute_anchor_uv(anchor,self.front.K,*SIZE)
        self.trial.obs_log.append(dict(t=round(self.trial.data.time,4),red_visible=anchor is not None,
                                       bowl_visible="obj2" in self.objects,grasp=grasp))
        return policy.prepare_image(image),token,mask,uv

    def execute(self, trajectory, grasp, done):
        self.max_grasp,self.max_done = max(self.max_grasp,float(grasp.max())),max(self.max_done,float(done))
        target = self.objects.get("obj2")
        near = target is not None and np.linalg.norm(self.arm.get_p_in_cam()[:3]-target.T_in_cam[:3,3])<.13
        if self.ever_grasped and done>.99:
            self.release_reason = "policy_done"
        elif self.was_grasping and near and self.trial.data.time-self.grasp_start>=1.5:
            self.release_reason = "idle_over_target"
        if self.release_reason:
            self.hold_open()
        else:
            self.controller.update_target({"left":trajectory},{"left":grasp})
            self.controller.tick()
            self.arm.step()

    def hold_open(self):
        self.arm.open_gripper(goal_time=.5)
        self.arm.move_p_in_cam(self.arm.get_p_in_cam(),.5,False,-.2,None)
        self.arm.step()


@torch.no_grad()
def batch_predict(policy, episodes):
    inputs = [episode.inputs(policy) for episode in episodes]
    inputs.extend([inputs[-1]]*(SOLVER_BATCH-len(inputs)))
    images,tokens,masks,anchors = zip(*inputs)
    rgb,ict,mask = map(torch.cat,(images,tokens,masks))
    uv = torch.cat(anchors) if anchors[0] is not None else None
    action = policy.noise.expand(SOLVER_BATCH,-1,-1).clone()
    dt = 1/policy.num_inference_steps
    for i in range(policy.num_inference_steps):
        t = torch.full((SOLVER_BATCH,1),i*dt,device=policy.device)
        result = policy.model(x_rgb=rgb,x_ict=ict,ict_mask=mask,anchor_uv=uv,x_t=action,t=t)
        action = action+dt*result["v_pred"]
    action = action[:len(episodes)]
    if not torch.isfinite(action).all():
        raise FloatingPointError("Nonfinite HumanEgo trajectory")
    position = action[...,:3].cpu().numpy()*policy.pos_std+policy.pos_mean
    rotation = Rotation.from_matrix(rot6d_to_R_batch(action[...,3:9]).cpu().numpy()).as_rotvec().reshape(position.shape)
    return (np.concatenate([position,rotation],axis=-1),action[...,9].sigmoid().cpu().numpy(),
            result["done_logit"][:len(episodes),0].sigmoid().cpu().numpy())


def rollouts(args, policy, setup, plan):
    episodes = []
    try:
        for i,name,directory,placement in plan:
            env,trial = setup_trial(directory,setup,i,args.condition,placement)
            item = Episode(env,trial,name)
            item.directory = directory
            episodes.append(item)
        print(dict(initialized=len(episodes),red_observed=sum("obj1" in item.objects for item in episodes)),flush=True)
        limit = 2 if args.preflight else TIMEOUT*CONTROL_HZ
        for tick in range(limit):
            active = [item for item in episodes if not(item.trial.success or item.trial.dropped_off_table)]
            if not active:
                break
            for item in active:
                if item.release_reason:
                    item.hold_open()
            for visible in (True,False):
                group = [item for item in active if not item.release_reason and ("obj1" in item.objects)==visible]
                if group:
                    for item,trajectory,grasp,done in zip(group,*batch_predict(policy,group)):
                        item.execute(trajectory,grasp,done)
                        if item.trial.data.warning.number.any():
                            raise RuntimeError(f"MuJoCo warning for {item.name}")
            if (tick+1)%20==0:
                print(dict(tick=tick+1,active=len(active),successes=sum(item.trial.success for item in episodes)),flush=True)
        if args.preflight:
            print("HumanEgo closed-loop preflight complete",flush=True)
            return []
        rows = []
        for item in episodes:
            t = item.trial
            row = t.report(item.env)
            if not np.isfinite(row["closest_preclose_xy_mm"]):
                row["closest_preclose_xy_mm"] = None
            row.update(episode=item.name,scene_dir=str(item.directory),reset=t.reset,
                       initial_camera_objects=item.initial_objects,release_reason=item.release_reason,
                       max_grasp_probability=item.max_grasp,max_done_probability=item.max_done,observations=t.obs_log)
            rows.append(row)
            np.savez_compressed(args.out/(item.name+".npz"),qpos=t.pose_trace,
                                commands=np.asarray(t.actions).reshape(-1,8),fps=CONTROL_HZ)
        return rows
    finally:
        for item in episodes:
            item.env.close()


def run(args, policy):
    manifest = json.loads(args.manifest.read_text())
    setup = camera_setup(args.calibration,args.reference_scene,manifest["preparation"]["retargeted"])
    plan = trial_plan(args,manifest)
    if args.preflight:
        rollouts(args,policy,setup,plan[:SOLVER_BATCH])
        return
    rows = []
    for start in range(0,len(plan),SOLVER_BATCH):
        rows.extend(rollouts(args,policy,setup,plan[start:start+SOLVER_BATCH]))
        write(args.out/"progress.json",dict(completed=len(rows),total=len(plan),
                                          successes=sum(t["success"] for t in rows)))
    successes = sum(row["success"] for row in rows)
    summary = dict(condition=args.condition,trials=len(rows),successes=successes,success_rate=successes/len(rows),
                   lifted=sum(r["lifted"] for r in rows),stable_placement=sum(r["placed_stable"] for r in rows),
                   checkpoint_sha256=sha(args.checkpoint),held_out=manifest["held_out"],control_hz=CONTROL_HZ,
                   controller=CONTROLLER,maximum_seconds=TIMEOUT,solver_steps=policy.num_inference_steps,
                   initial_red_observed=sum("obj1" in r["initial_camera_objects"] for r in rows),
                   initial_bowl_observed=sum("obj2" in r["initial_camera_objects"] for r in rows))
    if args.placements:
        summary.update(placements_sha256=sha(args.placements),trial_start=plan[0][0],trial_stop=plan[-1][0]+1)
    write(args.out/"trials.json",rows)
    write(args.out/"summary.json",summary)
    print(summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","manifest","calibration","reference-scene","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--condition",choices=CONDITIONS,required=True)
    parser.add_argument("--preflight",action="store_true")
    add_placement_args(parser)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    args.out.mkdir(parents=True,exist_ok=True)
    checkpoint = torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if checkpoint["epoch"]!=400:
        raise ValueError("Expected the final 400-epoch HumanEgo EMA checkpoint")
    del checkpoint
    policy = ICTPolicy({"ckpt":str(args.checkpoint),"num_inference_steps":20},device="cuda")
    if policy.sides!=["left"] or policy.frame_mode!="camera_frame" or policy.use_done_in_flow:
        raise ValueError("Expected the released single-view, absolute camera-frame HumanEgo policy")
    run(args,policy)


if __name__=="__main__":
    main()
