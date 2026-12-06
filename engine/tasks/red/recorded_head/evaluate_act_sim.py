"""Evaluate the selected ACT checkpoint with live rendered RGB-D in held-out scenes."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np

from replay_block import FPS, BlockScene, BlockTrial, build_scene, replay, scripted, video
from new_skill_1118_remote_runtime import read, sha, write
from marker_rgbd_policy import MarkerRGBDPolicy, encode_pose

TEST_STEPS=225
FIRST="episode_20261130_144559_647849_65eadf"


def scene_template(previous, target):
    original=previous/"replay"/FIRST
    target.mkdir(exist_ok=True)
    assets=target/"assets"
    assets.mkdir(exist_ok=True)
    for item in ("desk.obj","desk.png"):
        shutil.copyfile(original/"assets"/item,assets/item)
    model=ET.parse(original/"scene.xml")
    world=model.find("worldbody")
    for item in tuple(world):
        if item.get("name") in {"red_body","green_body","bowl_body","lemon_distractor","grapes_distractor"}:
            world.remove(item)
    source_assets=model.find("asset")
    for item in tuple(source_assets):
        if item.get("name","").startswith("bowl_"):
            source_assets.remove(item)
    model.write(target/"scene.xml",encoding="utf-8",xml_declaration=True)
    shutil.copyfile(original/"reconstruction.json",target/"reconstruction.json")
    return json.loads((original/"reconstruction.json").read_text())["dimensions"]


def transform(action):
    value=np.eye(4)
    value[:3,3]=action[:3]
    value[:3,:2]=action[3:9].reshape(3,2)
    value[:3,2]=np.cross(value[:3,0],value[:3,1])
    np.testing.assert_allclose(value[:3,:3].T@value[:3,:3],np.eye(3),atol=2e-4,rtol=0)
    return value


class CleanSimulatorView:
    def __init__(self, env):
        self.renderer=mujoco.Renderer(env.model,height=180,width=320)
        self.camera=env.model.camera("head").id
        self.hidden=mujoco.MjvOption()
        self.visible=mujoco.MjvOption()
        self.hidden.geomgroup[5]=0
        self.visible.geomgroup[5]=1
        self.hand=list(env.hand_geoms)
        for geom in self.hand:
            env.model.geom_group[geom]=5

    def mask(self,data,options):
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(data,camera=self.camera,scene_option=options)
        seg=self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        return seg

    def observe(self,data):
        shown=self.mask(data,self.visible)
        covered=np.isin(shown[:,:,0],self.hand)&(shown[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
        self.renderer.update_scene(data,camera=self.camera,scene_option=self.hidden)
        rgb=self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth=self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        clean=self.mask(data,self.hidden)
        good=(clean[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&np.isfinite(depth)&(depth>.05)&(depth<5.)
        depth=np.where(good&~covered,depth,0.).astype(np.float32)
        return rgb,depth,covered

    def close(self):
        self.renderer.close()


def episode_scene(out,previous,template,dimensions,ep,folder):
    with np.load(out/"dataset/episodes"/f"{ep}.npz",allow_pickle=False) as capture:
        valid=np.flatnonzero(capture["valid"])
        if not len(valid):
            raise ValueError(f"No observed starting pose: {ep}")
        index=int(valid[0])
        camera, k=capture["T_marker_head"][index],capture["K_head"]
        initial=transform(capture["state_action10"][index])
        initial_rgb=capture["rgb"][index]
        meta=json.loads(str(capture["metadata_json"]))
    new=out/"reset_geometry"/f"{ep}.json"
    if new.is_file():
        record=json.loads(new.read_text())
    else:
        record=json.loads((previous/"replay_geometry.json").read_text())[ep]
    record["camera"].update(T_marker_camera=camera.tolist(),K=k.tolist())
    build_scene(template,folder,record,dimensions)
    return camera,initial,initial_rgb,index,meta["source_target_sha256"]


def recorded_actions(out,previous,ep,expected):
    for base in (out,previous,previous/"local_results"):
        path=base/"actions"/ep/"actions_marker_ours.npz"
        if path.is_file() and sha(path)==expected:
            return read(path)
    raise FileNotFoundError(f"Cannot identify exact recorded controls: {ep}")


def read_json(file):
    return json.loads(file.read_text()) if file.is_file() else {}


def result_summary(dest,order,rows,policy_hash,execution_steps):
    results=[rows[name] for name in order if name in rows]
    count=len(results)
    complete=count==len(order)
    successes=sum(item["success"] for item in results)
    recorded_successes=sum(item["recorded_replay_success"] for item in results)
    result=dict(status="complete" if complete else "running",tested=count,requested=len(order),
                successes=successes,success_rate=successes/count if complete else None,
                recorded_replay_successes=recorded_successes,
                recorded_replay_success_rate=recorded_successes/count if complete else None,
                checkpoint_sha256=policy_hash,
                observation_mode="closed loop, live rendered HEAD RGB-D and current simulated gripper pose",
                camera_policy="initial measured HEAD camera pose fixed during rollout",
                controller=f"15 Hz, execute {execution_steps} predicted steps per query",
                execution_steps=execution_steps,
                control_horizon_s=TEST_STEPS/FPS,results=results)
    write(dest/"summary.json",result)
    columns=["episode","success","lifted","placed_stable","two_finger_contact","max_lift_mm",
             "stable_release_s","gripper_table_contact","frames","recorded_replay_success"]
    partial=dest/"trials.csv.partial"
    with partial.open("w") as file:
        table=csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        table.writeheader()
        table.writerows(results)
    partial.replace(dest/"trials.csv")
    return result


def evaluate_one(policy,folder,out,previous,template,dimensions,ep,trial_number,execution_steps=1):
    camera,initial,actual_rgb,index,action_hash=episode_scene(out,previous,template,dimensions,ep,folder)
    env=BlockScene(folder)
    recorded,recorded_result=replay(env,trial_number,recorded_actions(out,previous,ep,action_hash))
    write(folder/"recorded_replay.json",recorded_result)
    trial=BlockTrial(env,trial_number,initial)
    view=CleanSimulatorView(env)
    optical=trial.data.cam_xmat[view.camera].reshape(3,3)@np.diag([1.,-1.,-1.])
    np.testing.assert_allclose(optical,camera[:3,:3],atol=1e-6,rtol=0)
    np.testing.assert_allclose(trial.data.cam_xpos[view.camera],camera[:3,3],atol=1e-7,rtol=0)
    cameras_from_marker=np.linalg.inv(camera)
    predicted=[]
    states=[]
    depths_valid=[]
    query_steps=[]
    try:
        for step in range(TEST_STEPS):
            offset=step%execution_steps
            if offset==0:
                rgb,depth,mask=view.observe(trial.data)
                if not np.any(depth>0):
                    raise RuntimeError(f"HEAD camera has no valid live depth: {ep} frame {step}")
                state=np.r_[encode_pose(env.hand_pose(trial.data)),trial.grasp].astype(np.float32)
                result=policy.predict_preprocessed(rgb,depth,state,cameras_from_marker)
                predicted.append(result["actions_marker10"])
                states.append(state)
                depths_valid.append(int(np.count_nonzero(depth)))
                query_steps.append(step)
                if len(query_steps) in (1,6,11):
                    panel=np.hstack([actual_rgb,rgb,np.repeat((mask*255).astype(np.uint8)[:,:,None],3,axis=-1)])
                    if not cv2.imwrite(str(folder/f"observation_{step:03}.jpg"),panel[:,:,::-1]):
                        raise IOError(f"Cannot save observation preview {ep}")
            pose=result["T_marker_grasp"][offset]
            commanded=int(result["grasp_state"][offset])
            trial.advance(env,pose[:3,3],pose[:3,:3],commanded)
            if trial.success or trial.dropped_off_table:
                break
    finally:
        view.close()
    row=trial.report(env)
    env.close()
    row.update(episode=ep,first_source_row=index,recorded_replay_success=recorded_result["success"],
               source_action_sha256=action_hash,scene_xml_sha256=sha(folder/"scene.xml"),
               inference_queries=len(predicted),execution_steps=execution_steps)
    np.savez_compressed(folder/"trace.npz",qpos=np.asarray(trial.pose_trace),commands=np.asarray(trial.actions),
                       predicted_chunks=np.asarray(predicted),feedback_state10=np.asarray(states),
                       valid_depth_pixel_count=np.asarray(depths_valid),inference_steps=np.asarray(query_steps))
    video(folder,folder/"rollout.mp4",np.asarray(trial.pose_trace),f"ACT {execution_steps} step   {ep.split('_')[2]}   {'success' if row['success'] else 'failed'}")
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("out","previous"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--execution-steps",type=int,choices=(1,8),default=1)
    a=p.parse_args()
    cv2.setNumThreads(1)
    run=a.out/"act_head_rgbd_100ep"
    dest=a.out/("sim_smoke" if a.smoke else "sim_test_chunk8" if a.execution_steps==8 else "sim_test")
    dest.mkdir(exist_ok=True)
    lock=(dest/"rollout.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    template=dest/"fixture"
    dimensions=scene_template(a.previous,template)
    if a.smoke:
        episode_dir=dest/FIRST
        camera,initial,actual_rgb,index,_=episode_scene(a.out,a.previous,template,dimensions,FIRST,episode_dir)
        env=BlockScene(episode_dir)
        trial=scripted(env,0)
        assert trial.success,trial.report(env)
        view=CleanSimulatorView(env)
        rgb,depth,mask=view.observe(trial.data)
        assert rgb.shape==(180,320,3) and 0<np.count_nonzero(depth)<=depth.size
        assert np.isfinite(encode_pose(env.hand_pose(trial.data))).all()
        cv2.imwrite(str(dest/"observation.jpg"),np.hstack([actual_rgb,rgb])[:,:,::-1])
        view.close()
        env.close()
        print("Simulation scene, table texture, gripper feedback, live RGB-D and scripted task succeeded",flush=True)
        return
    deadline=time.monotonic()+46800
    while time.monotonic()<deadline:
        status=read_json(run/"job.json")
        if status.get("stage")=="training_and_offline_test_complete":
            break
        if status.get("stage")=="failed":
            raise RuntimeError(f"Training stopped: {status.get('error')}")
        time.sleep(20)
    else:
        raise TimeoutError("ACT training never completed")
    checkpoint=run/"best.pt"
    h=sha(checkpoint)
    assert h==status["checkpoint_sha256"]
    policy=MarkerRGBDPolicy(run,device="cuda:0")
    split=json.loads((a.out/"dataset/split.json").read_text())
    names=split["test"]
    assert len(names)==5 and not set(names)&set(split["train"]+split["validation"])
    rows={}
    result_summary(dest,names,rows,h,a.execution_steps)
    for index,ep in enumerate(names):
        folder=dest/ep
        folder.mkdir(exist_ok=True)
        result=read_json(folder/"result.json")
        if result.get("checkpoint_sha256")!=h or result.get("execution_steps",1)!=a.execution_steps:
            result=evaluate_one(policy,folder,a.out,a.previous,template,dimensions,ep,index,a.execution_steps)
            result.update(checkpoint_sha256=h,checkpoint_epoch=policy.checkpoint_epoch)
            write(folder/"result.json",result)
        rows[ep]=result
        result_summary(dest,names,rows,h,a.execution_steps)
        print(ep,result["success"],result["recorded_replay_success"],flush=True)


if __name__=="__main__":
    main()
