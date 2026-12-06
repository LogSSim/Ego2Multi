"""Compile each held-out task fixture and certify the common 100 native reset layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import mujoco
import numpy as np

from arx_r5_asset import R5_NAME, set_mount
from native_red import HOME, NativeRedRig
from prepare_red_replays import load, sha, write
from probe_native_red import locate
from replay_block import BlockTrial


def robot_cache(args,name,bank,geometry):
    saved={}
    folder=args.out/name
    folder.mkdir(parents=True,exist_ok=True)
    joints=load(args.geometry.parent/(name+".json"))["reset_joints"]
    for source in bank["source_captures"]:
        original=locate(args.old,args.new,source)
        model=folder/(source+".mjb")
        rig=NativeRedRig(original,name,args.menagerie,np.asarray(geometry["offset_m"]),
                         reset_q=np.asarray(joints))
        try:
            set_mount(rig, geometry["r5_mount_xyz_m"])
            pending=model.with_suffix(".partial")
            mujoco.mj_saveModel(rig.model,str(pending),None)
            pending.replace(model)
            for row in bank["placements"]:
                if row["source_episode"]!=source:
                    continue
                rig.set_scene(row["red_spawn_xy_m"],row["bowl_spawn_xy_m"])
                trial=BlockTrial(rig,row["index"],HOME)
                red,bowl=trial.settled.copy(),trial.data.body("bowl_body").xpos.copy()
                displacement=max(np.linalg.norm(red[:2]-row["red_spawn_xy_m"]),
                                 np.linalg.norm(bowl[:2]-row["bowl_spawn_xy_m"]))
                if trial.data.warning.number.any() or displacement>.005:
                    raise ValueError(f"Unstable native reset {name} {row['id']}")
                saved[row["id"]]=dict(red=red.tolist(),bowl=bowl.tolist(),source_episode=source,
                                      scene_sha256=sha(original/"scene.xml"),model=str(model))
        finally:
            rig.close()
    if len(saved)!=100:
        raise ValueError(f"Missing preflight resets for {name}")
    print(f"{name} 100/100 stable native starts",flush=True)
    return name,saved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","bank","geometry","menagerie","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    bank=load(a.bank)
    geometry=load(a.geometry)
    with ProcessPoolExecutor(4) as pool:
        records={}
        jobs=[pool.submit(robot_cache,a,name,bank,geometry) for name in (R5_NAME,)]
        for task in as_completed(jobs):
            name,result=task.result()
            records[name]=result
    write(a.out/"resets.json",dict(robots=records,placements_sha256=sha(a.bank),geometry_sha256=sha(a.geometry),
                                   mujoco=mujoco.__version__))


if __name__=="__main__":
    main()
