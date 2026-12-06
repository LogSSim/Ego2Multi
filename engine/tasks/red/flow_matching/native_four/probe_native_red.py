"""Calibrate the red TCP on training captures and run native-arm grasp controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from embodiment_tokens import ARM_NAMES
from native_red import HOME, NativeRedRig, red_plan


def locate(old,new,episode):
    hits=[r/episode for r in (old,new) if (r/episode/"trace.npz").is_file()]
    if len(hits)!=1:
        raise ValueError(f"Expected one replay for {episode}")
    return hits[0]


def estimate_tcp(old,new,manifest):
    values,data = [],[]
    for episode in manifest["splits"]["train"]:
        folder=locate(old,new,episode)
        with np.load(folder/"trace.npz",allow_pickle=False) as trace:
            qpos,commands=trace["qpos"],trace["commands"]
        model=mujoco.MjModel.from_xml_path(str(folder/"scene.xml"))
        addr=model.jnt_qposadr[model.joint("red_free").id]
        row=np.flatnonzero(commands[:,7].astype(bool))[0]
        command=commands[row]
        nearby=qpos[row,addr:addr+3]-command[:3]
        # Ignore early grasp labels well outside the measured block.
        if np.linalg.norm(nearby)<=.075:
            offset=nearby@Rotation.from_quat(command[3:7]).as_matrix()
            values.append(offset);data.append(dict(episode=episode,offset_m=offset.tolist()))
    if len(values)<25:
        raise ValueError("Too few measured training grasps for red TCP calibration")
    return np.median(values,axis=0),data


def probe(args,name,scene,offset):
    rig=NativeRedRig(scene,name,args.menagerie,offset)
    try:
        trial=red_plan(rig,0)
        row=trial.report(rig)
        if not np.isfinite(row["closest_preclose_xy_mm"]):
            row["closest_preclose_xy_mm"]=None
        row.update(robot=name,ik_calls=rig.controller.ik_calls,ik_misses=rig.controller.ik_misses,
                   table_lifts=rig.controller.table_lifts,reset_joints=rig.controller.reset_q.tolist(),
                   physics_warnings=trial.data.warning.number.tolist())
        np.savez_compressed(args.out/(name+".npz"),qpos=trial.pose_trace,
                            commands=trial.actions)
        (args.out/(name+".json")).write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
        return row
    finally:
        rig.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","manifest","menagerie","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--episode")
    parser.add_argument("--robot",choices=ARM_NAMES,action="append")
    a=parser.parse_args()
    truth=json.loads(a.manifest.read_text())
    xy,measured=estimate_tcp(a.old,a.new,truth)
    a.out.mkdir(parents=True,exist_ok=True)
    chosen=a.episode or truth["splits"]["train"][0]
    scene=locate(a.old,a.new,chosen)
    (a.out/"geometry.json").write_text(json.dumps(dict(offset_m=xy.tolist(),samples=measured,
                                                       home=HOME.tolist(),scene_episode=chosen),indent=2)+"\n")
    with ProcessPoolExecutor(4) as pool:
        jobs=[pool.submit(probe,a,name,scene,xy) for name in (a.robot or ARM_NAMES)]
        for task in as_completed(jobs):
            row=task.result()
            print(f"{row['robot']} success={row['success']} lift_mm={row['max_lift_mm']:.1f} "
                  f"close_xy={row['closest_preclose_xy_mm']} ik_misses={row['ik_misses']}/{row['ik_calls']}",flush=True)


if __name__=="__main__":
    main()
