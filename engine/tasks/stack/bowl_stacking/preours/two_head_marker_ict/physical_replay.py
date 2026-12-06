"""Evaluate recorded 1118 actions on a free, contact-driven lemon in MuJoCo."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import cv2
import h5py
import mujoco
import numpy as np

from eval_rollout import FPS, MIN_LIFT_M, Runtime, Trial, check_scene, quat, write_preview
from replay_dataset import SIZE, Scene, write_json


def replay(env, idx, file):
    with h5py.File(file, "r") as f:
        if not f.attrs["complete"] or not f["action_valid"][:].all():
            raise ValueError(f"Incomplete source actions in {file}")
        labels, closed = f["T_marker_grasp"][:], f["grasp_state"][:]
        lemon = f["T_marker_lemon_replay"][:]
    if closed[0]:
        raise ValueError(f"Expected a released gripper at the start of {file}")
    initial = lemon[0]
    trial = Trial(env,idx,initial[:2,3],labels[0],0,initial_lemon_pose=initial)
    before_close = None
    closed_lift = 0.
    target_motion = np.concatenate((labels[1:], np.repeat(labels[-1:], 8, axis=0)))
    target_closed = np.r_[closed[1:], np.repeat(closed[-1], 8)]
    for label, grasp in zip(target_motion,target_closed):
        if grasp and before_close is None:
            hand = env.hand_pose(trial.data)
            before_close = hand[:3,:3].T@(trial.fruit.qpos[:3]-hand[:3,3])
        trial.advance(env,label[:3,3],label[:3,:3],grasp)
        if trial.grasp:
            closed_lift = max(closed_lift,float(trial.fruit.qpos[2]-trial.settled[2]))
        if trial.dropped_off_table:
            break
    row = trial.report(env)
    row.update(episode=file.stem,source_frames=len(labels),
        reconstructed_peak_lift_mm=1000*float(lemon[:,2,3].max()-lemon[0,2,3]),
        max_lift_sampled_while_closed_mm=1000*closed_lift,
        lemon_relative_to_tcp_at_first_close_mm=None if before_close is None else (1000*before_close).tolist())
    return trial,row,initial


def scripted_controls(scene, initial_poses):
    # Reuse the v1 position-known script, loading identical scene assets with
    # only the lemon's recorded reset pose specified in the temporary MJCF.
    with tempfile.TemporaryDirectory(prefix="humanego_replay_control_") as folder:
        path = Path(folder)
        for name in ("assets","reconstruction.json"):
            (path/name).symlink_to((scene/name).resolve())
        xml = ET.parse(scene/"scene.xml")
        fruit = xml.find("./worldbody/body[@name='lemon_body']")
        results = []
        for idx,initial in enumerate(initial_poses):
            pos = initial[:3,3]
            yaw = np.arctan2(initial[1,0],initial[0,0])
            fruit.set("pos"," ".join(map(str,pos)))
            fruit.set("quat"," ".join(map(str,quat(initial[:3,:3]))))
            xml.write(path/"scene.xml")
            np.savez(path/"trajectory.npz",lemon_xyz=pos[None,:],lemon_yaw=np.array([yaw]))
            try:
                result = check_scene(path)
                results.append(dict(trial=idx,passed=True,
                    lift_mm=1000*result["scripted_pinch"]["lift_m"],
                    final_center_error_mm=1000*result["scripted_place"]["center_to_target_m"]))
            except ValueError as error:
                results.append(dict(trial=idx,passed=False,error=str(error)))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene","data","calibration","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    manifest=json.loads((args.data/"manifest.json").read_text())
    names=manifest["split"]["train"]+manifest["split"]["validation"]
    if len(names)!=50 or len(set(names))!=50:
        raise ValueError("Expected all 50 original recordings")
    args.out.mkdir(parents=True,exist_ok=False)
    scene = Scene(args.scene,SIZE[0])
    try:
        env = Runtime(scene,args.calibration)
        trials,rows,resets = [],[],[]
        for i,name in enumerate(names):
            trial,row,initial = replay(env,i,args.data/(name+".h5"))
            trials.append(trial)
            rows.append(row)
            resets.append(initial)
            np.savez_compressed(args.out/f"trace_{i:02}.npz",qpos=trial.pose_trace,command=trial.actions,fps=FPS)
            if (i+1)%10==0:
                print(dict(completed=i+1,stable_lifts=sum(r["lifted"] for r in rows),
                           successes=sum(r["success"] for r in rows)),flush=True)
        with (args.out/"trials.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        controls=scripted_controls(args.scene,resets)
        write_json(args.out/"scripted_control.json",dict(trials=len(controls),
            successes=sum(r["passed"] for r in controls),results=controls))
        selected=write_preview(env,trials,args.out/"physical_replay.mp4")
        maximum=np.array([r["max_lift_mm"] for r in rows])
        results=dict(mujoco=mujoco.__version__,source=str(args.data),scene=str(args.scene),
            contact_model="the unmodified rigid lemon, joints and friction from the v1 scene",
            reset_rule="each recording's fitted initial lemon pose and first recorded grasp pose",
            commands="1118 marker grasp pose and binary jaw commands at 15 Hz, plus eight final hold ticks",
            solver_steps_per_second=round(1/env.dt),trials=len(rows),input_frames=sum(r["source_frames"] for r in rows),
            reconstructed_lifts_over_30mm=sum(r["reconstructed_peak_lift_mm"]>=1000*MIN_LIFT_M for r in rows),
            two_finger_contact=sum(r["two_finger_contact"] for r in rows),
            stable_lifts=sum(r["lifted"] for r in rows),max_height_over_30mm=int(np.sum(maximum>=1000*MIN_LIFT_M)),
            pick_and_place_successes=sum(r["success"] for r in rows),placed_stable=sum(r["placed_stable"] for r in rows),
            peak_lift_median_mm=float(np.median(maximum)),peak_lift_max_mm=float(maximum.max()),
            gripper_table_contact=sum(r["gripper_table_contact"] for r in rows),
            scripted_pick_and_place_successes=sum(r["passed"] for r in controls),preview_trials=selected,
            results=rows)
        write_json(args.out/"summary.json",results)
        print(json.dumps({k:v for k,v in results.items() if k!="results"}),flush=True)
    finally:
        scene.close()


if __name__=="__main__":
    main()
