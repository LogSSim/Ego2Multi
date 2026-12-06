"""Calibrate a single rigid gripper across 1112 recordings with fixed SE(3) waypoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from itertools import product
import json
import multiprocessing
from pathlib import Path
import shutil
import tempfile
from xml.etree import ElementTree as ET

import cv2
import h5py
import mujoco
import numpy as np

from eval_rollout import ContactScene, Runtime, Trial, quat, write_preview
from replay_dataset import ACTIONS, SIZE, Scene, write_json


BASE = dict(offset_mm=0,half_width_mm=10,tip_mm=4,opening_mm=85,friction=.95,force_n=22)
_SCENE = _META = _RECORDS = None


def candidates():
    return [dict(BASE)] + [dict(BASE,offset_mm=z,half_width_mm=w,tip_mm=t,opening_mm=o)
        for z,w,t,o in product((12,18,23,28),(8,12,16),(4,14),(85,105))]


def vector(numbers):
    return " ".join(f"{n:.9g}" for n in numbers)


def edit_scene(source, target, profile):
    xml = ET.parse(source)
    hand = xml.find("./worldbody/body[@name='gripper']")
    palm = hand.find("./geom[@name='palm']")
    opening = profile["opening_mm"]/1000
    travel = (opening-.005)/2
    half_x = .0045
    tip,back = profile["tip_mm"]/1000,-.064
    offset = profile["offset_mm"]/1000
    width = profile["half_width_mm"]/1000
    taper = profile.get("rear_taper_mm",0)/1000
    bevel = profile.get("inner_bevel_mm",0)/1000
    float_travel = profile.get("pad_travel_mm",0)/1000
    xml.find("./equality/weld").set("solref",vector([profile.get("weld_time_s",.012),1]))
    palm.set("size",vector([max(.054,opening/2+.0115+bevel),.014,.017]))
    for name,sign in (("left",-1),("right",1)):
        jaw = hand.find(f"./body[@name='{name}_jaw']")
        jaw.set("pos",vector([sign*(opening/2+half_x+bevel),0,0]))
        slide = jaw.find("./joint")
        slide.set("range",vector([-travel,0]))
        slide.set("damping",vector([profile.get("jaw_damping",2)]))
        finger = jaw.find("./geom")
        if taper or bevel:
            # A tapered rear preserves mounting clearance. A shallow incline
            # on the inside face gives a squeeze a component toward the palm
            # side of the pad instead of relying on an edge contact.
            lo, hi = offset-width,offset+width
            outline = [(back,lo),(tip,lo),(tip,hi),(back,hi)]
            if taper:
                outline = [(back,min(-.008,lo)),(tip,lo),(tip,hi),(-.022,hi),(back,hi-taper)]
            points = [(sign*half_x,y,z) for y,z in outline]
            points += [(-sign*(half_x+bevel*np.clip((z-lo)/(2*width),0,1)),y,z) for y,z in outline]
            mesh = name+"_finger_pad"
            ET.SubElement(xml.find("./asset"),"mesh",name=mesh,vertex=vector(np.ravel(points)))
            finger.set("type","mesh")
            finger.set("mesh",mesh)
            finger.set("pos","0 0 0")
            del finger.attrib["size"]
        else:
            finger.set("pos",vector([0,(back+tip)/2,offset]))
            finger.set("size",vector([half_x,(tip-back)/2,width]))
        finger.set("friction",vector([profile["friction"],.008,.0002]))
        if float_travel:
            # Give the pad a short spring-loaded stroke along local Z.
            # The closing-axis actuator still drives the entire jaw.
            jaw.remove(finger)
            ET.SubElement(jaw,"inertial",pos="0 0 0",mass=".012",diaginertia="5e-6 5e-6 5e-6")
            pad_name = name+"_pad"
            pad = ET.SubElement(jaw,"body",name=pad_name)
            ET.SubElement(pad,"joint",name=name+"_pad_travel",type="slide",axis="0 0 1",
                range=vector([-float_travel,.001]),stiffness=vector([profile["pad_stiffness"]]),damping="2.5")
            pad.append(finger)
            finger.set("mass",".023")
            ET.SubElement(xml.find("./contact"),"exclude",body1="gripper",body2=pad_name)
        drive = xml.find(f"./actuator/position[@name='{name}_drive']")
        drive.set("ctrlrange",vector([-travel,0]))
        drive.set("forcerange",vector([-profile["force_n"],profile["force_n"]]))
    xml.write(target,encoding="utf-8",xml_declaration=True)


def load_records(root, dt):
    manifest = json.loads((root/"manifest.json").read_text())
    names = manifest["split"]["train"]+manifest["split"]["validation"]
    if len(set(names))!=50:
        raise ValueError("Expected 50 source recordings")
    fields = ("T_marker_grasp","grasp_state","frame_index","head_image_timestamp_ns","action_valid")
    digest = hashlib.sha256()
    records = []
    for name in names:
        with h5py.File(root/(name+".h5"),"r") as file, np.load(ACTIONS/name/"actions_marker_ours.npz") as original:
            state = {k:file[k][:] for k in fields}
            if not file.attrs["complete"] or not state["action_valid"].all() or state["grasp_state"][0]:
                raise ValueError(f"Invalid source recording {name}")
            for k in fields:
                np.testing.assert_array_equal(state[k],original[k])
                digest.update(state[k].tobytes())
            timestamps = state["head_image_timestamp_ns"]
            ticks = np.rint((timestamps-timestamps[0])/(1e9*dt)).astype(int)
            if not (np.diff(ticks)>0).all():
                raise ValueError(f"Nonmonotonic capture time in {name}")
            records.append(dict(episode=name,ticks=ticks,poses=state["T_marker_grasp"],grasp=state["grasp_state"],
                initial=file["T_marker_lemon_replay"][0],frame_index=state["frame_index"],time_ns=timestamps))
    return records,digest.hexdigest()


def rollout(env, idx, record, audit=False, measure_force=True):
    points,states,ticks = record["poses"],record["grasp"],record["ticks"]
    initial = record["initial"]
    try:
        trial = Trial(env,idx,initial[:2,3],points[0],0,initial_lemon_pose=initial)
    except ValueError as e:
        if not str(e).startswith("Unstable spawn"):
            raise
        return None,dict(trial=idx,episode=record["episode"],success=False,lifted=False,spawn_invalid=True,
            gripper_table_contact=False,max_gripper_tracking_error_mm=None,max_lift_mm=0.,source_frames=len(points),
            target_translation_max_mm=None,target_rotation_max_deg=None)
    pos_err,rot_err = 0.,0.
    actual = trial.data
    expected_quat = np.stack([quat(x[:3,:3]) for x in points]) if audit else None
    for row in range(1,len(points)):
        point=points[row]
        trial.advance(env,point[:3,3],point[:3,:3],states[row],limit_motion=False,
                      steps=int(ticks[row]-ticks[row-1]),measure_table_force=measure_force)
        if audit:
            pos_err=max(pos_err,1000*float(np.linalg.norm(actual.mocap_pos[0]-point[:3,3])))
            dot=float(abs(actual.mocap_quat[0]@expected_quat[row]))
            rot_err=max(rot_err,float(np.rad2deg(2*np.arccos(np.clip(dot,0.,1.)))))
    for _ in range(8):
        trial.advance(env,points[-1,:3,3],points[-1,:3,:3],states[-1],limit_motion=False,
                      steps=round(1/(15*env.dt)),measure_table_force=measure_force)
    summary = trial.report(env)
    summary.update(episode=record["episode"],source_frames=len(points),spawn_invalid=False,
        target_translation_max_mm=pos_err if audit else None,target_rotation_max_deg=rot_err if audit else None,
        table_contact_s=trial.table_contact_s,peak_table_normal_force_n=trial.peak_table_force_n if measure_force else None,
        airborne_two_finger_s=trial.airborne_best_s,
        airborne_and_placed=bool(trial.airborne_best_s>=.10-1e-8 and trial.release_streak>=.50-1e-8))
    if audit:
        if pos_err>1e-6 or rot_err>.001 or trial.limits_applied:
            raise ValueError("Replayed targets differed from the source waypoints")
        np.testing.assert_array_equal(np.array(trial.actions)[:len(points)-1,-1],states[1:])
    return trial,summary


def score(rows):
    return dict(trials=len(rows),successes=sum(r["success"] for r in rows),lifted=sum(r["lifted"] for r in rows),
        table_contacts=sum(r["gripper_table_contact"] for r in rows),
        spawn_invalid=sum(r["spawn_invalid"] for r in rows),
        median_peak_lift_mm=float(np.median([r["max_lift_mm"] for r in rows])))


def rank(result):
    errors = [r["max_gripper_tracking_error_mm"] for r in result["per_episode"] if not r["spawn_invalid"]]
    forces = [r["peak_table_normal_force_n"] for r in result["per_episode"]
              if r.get("peak_table_normal_force_n") is not None]
    return (result["successes"],result["lifted"],-result["spawn_invalid"],-result["table_contacts"],
            -float(np.median(forces)) if forces else 0.,
            -sum(r.get("table_contact_s",0.) for r in result["per_episode"]),
            -float(np.median(errors)) if errors else -float("inf"))


def evaluate(profile, ids):
    with tempfile.TemporaryDirectory(prefix="humanego_jaw_") as temp:
        temp = Path(temp)
        (temp/"assets").symlink_to(_SCENE/"assets")
        edit_scene(_SCENE/"scene.xml",temp/"scene.xml",profile)
        env=ContactScene(mujoco.MjModel.from_xml_path(str(temp/"scene.xml")),_META)
        rows=[rollout(env,i,_RECORDS[i])[1] for i in ids]
    return dict(profile=profile,**score(rows),per_episode=rows)


def save_best(out, winner, scene, calibration, digest):
    folder = out/"scene"
    folder.mkdir()
    shutil.copytree(scene/"assets",folder/"assets")
    shutil.copy2(scene/"trajectory.npz",folder/"trajectory.npz")
    edit_scene(scene/"scene.xml",folder/"scene.xml",winner["profile"])
    meta = json.loads((scene/"reconstruction.json").read_text())
    meta["gripper_profile"] = winner["profile"]
    meta["physics_assumptions"]["gripper"] = "parallel jaws configured by gripper_profile; +X opening, +Y toward tips"
    write_json(folder/"reconstruction.json",meta)
    view = Scene(folder,SIZE[0])
    try:
        env=Runtime(view,calibration)
        trials,rows=[],[]
        for i,record in enumerate(_RECORDS):
            trial,row = rollout(env,i,record,audit=True)
            rows.append(row)
            if trial is not None:
                trials.append(trial)
                np.savez_compressed(out/f"trace_{i:02}.npz", qpos=trial.pose_trace,commands_xyz_quat_xyzw_grasp=trial.actions,
                    source_T_marker_grasp=record["poses"],source_grasp_state=record["grasp"],
                    frame_index=record["frame_index"],source_head_image_timestamp_ns=record["time_ns"])
        if score(rows)!=score(winner["per_episode"]):
            raise ValueError("Camera-enabled replay did not reproduce the contact sweep result")
        with (out/"trials.csv").open("w",newline="") as f:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        preview=write_preview(env,sorted(trials,key=lambda t:t.max_lift),out/"replay.mp4")
        forces=[r["peak_table_normal_force_n"] for r in rows if not r["spawn_invalid"]]
        result=dict(**score(rows),profile=winner["profile"],waypoint_count=sum(r["source_frames"] for r in rows),
            source_label_sha256=digest,xyz_target_max_mm=max(r["target_translation_max_mm"] for r in rows if not r["spawn_invalid"]),
            rotation_target_max_deg=max(r["target_rotation_max_deg"] for r in rows if not r["spawn_invalid"]),
            max_tcp_tracking_error_mm=max(r["max_gripper_tracking_error_mm"] for r in rows if not r["spawn_invalid"]),
            recorded_timing_rounding_s=env.dt/2,lemon_dynamics="unchanged free rigid body",
            gripper_binary_command_changes=0,preview_trials=preview,per_episode=rows,
            peak_table_force_median_n=float(np.median(forces)),peak_table_force_max_n=max(forces),
            sustained_airborne_grasp=sum(r.get("airborne_two_finger_s",0.)>=.10-1e-8 for r in rows),
            airborne_and_placed=sum(r.get("airborne_and_placed",False) for r in rows),
            airborne_grasp_rule="both fingers in contact, no fruit contact with the scene outside the gripper, "
                                "center rise >=5 mm, maintained for >=0.10 s",
            clearance_threshold_lift_mm=30.)
        write_json(out/"summary.json",result)
        print(json.dumps({k:v for k,v in result.items() if k!="per_episode"}),flush=True)
    finally:
        view.close()


def main():
    global _SCENE, _META, _RECORDS
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("scene","data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--profiles",type=Path)
    p.add_argument("--screen",action="store_true")
    p.add_argument("--ids",type=int,nargs="+")
    p.add_argument("--calibration",type=Path)
    p.add_argument("--workers",type=int,default=16)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    _SCENE = args.scene.resolve()
    _META = json.loads((_SCENE/"reconstruction.json").read_text())
    dt=mujoco.MjModel.from_xml_path(str(_SCENE/"scene.xml")).opt.timestep
    _RECORDS,digest = load_records(args.data,dt)
    profiles = candidates() if args.profiles is None else json.loads(args.profiles.read_text())
    ids = list(range(50))
    if args.screen:
        ids = sorted(set(np.linspace(0,49,13,dtype=int).tolist()+[20,25]))
    if args.ids is not None:
        if not args.screen or not all(0<=i<50 for i in args.ids):
            p.error("--ids is supported for screening on trial IDs from 0 to 49")
        ids = sorted(set(args.ids))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(evaluate,profile,ids) for profile in profiles]
        for j,future in enumerate(as_completed(jobs),1):
            results.append(future.result())
            if j%5==0 or j==len(jobs):
                best=max(results,key=rank)
                print(f"{j}/{len(jobs)} profiles  best {best['successes']}/{len(ids)}  {best['profile']}",flush=True)
    results.sort(key=rank,reverse=True)
    write_json(args.out/"candidates.json",dict(episodes=ids,source_label_sha256=digest,profiles=results))
    write_json(args.out/"top_profiles.json",[r["profile"] for r in results[:8]])
    if not args.screen and args.calibration:
        save_best(args.out,results[0],_SCENE,args.calibration,digest)


if __name__=="__main__":
    main()
