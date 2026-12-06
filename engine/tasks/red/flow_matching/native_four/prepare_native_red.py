"""Qualify native-arm replays and create the original Lemon ICT training layout."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from embodiment_tokens import ARM_NAMES, EMBODIMENT_CONDITIONING, RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES, RGBD_VIEW_LAYOUTS
from native_red import NativeRedRig, red_plan
from prepare_red_replays import load, randomized_patch, record_windows, replay_windows, sha, write
from red_observations import camera_setup
from expand_physical_red_replays import marker_for


COUNTS = dict(train=80,validation=16)
SEEDS = dict(train=5261201,validation=5261203)


def placements(args):
    source = load(args.source/"manifest.json")
    receipts = load(args.source/"receipts.json")
    targets = load(args.test_bank)["placements"]
    unseen = np.asarray([p["red_settled_xyz_m"][:2] for p in targets])
    if source["held_out"] != load(args.test_bank)["source_captures"]:
        raise ValueError("Test bank differs from the real holdout split")
    tasks = []
    for role,count in COUNTS.items():
        allowed = []
        for identity in source["splits"][role]:
            row = receipts[identity]
            if row["kind"]!="physical_replay_retarget" or row["initial_red_xyz_m"][2]>.04:
                continue
            xy = np.asarray(row["initial_red_xyz_m"][:2])
            if np.min(np.linalg.norm(unseen-xy,axis=1))<.004:
                continue
            allowed.append(row)
        rng = np.random.default_rng(SEEDS[role])
        sorted_rows = [allowed[i] for i in rng.permutation(len(allowed))]
        if len(sorted_rows)<count:
            raise ValueError(f"Too few eligible recorded red layouts for {role}")
        for index in range(count):
            tasks.append((role,index,sorted_rows[index::count]))
    return tasks


def shard(args,name,work,identity):
    cv2.setNumThreads(1)
    meta = load(args.metadata)
    stats = tuple(np.asarray(meta["dataset_stats"]["pos"][k],"f4") for k in ("mean","std"))
    cfg = load(args.geometry)
    pilot = load(args.geometry.parent/(name+".json"))
    if not pilot["success"]:
        raise ValueError(f"Native robot control replay failed for {name}")
    setup = camera_setup(args.calibration,args.reference_scene)
    rig = NativeRedRig(args.scene,name,args.menagerie,np.asarray(cfg["offset_m"]),setup,
                      reset_q=np.asarray(pilot["reset_joints"]))
    report = []
    try:
        for role,index,candidates in work:
            key = f"{name}_{role}_{index:03d}"
            dest,stamp = args.out/(key+".h5"),args.out/"receipts"/(key+".json")
            if dest.exists() and stamp.exists():
                receipt=load(stamp)
                if receipt["identity"]!=identity or receipt["h5_sha256"]!=sha(dest):
                    raise ValueError(f"Stale native-arm training example {key}")
                report.append(receipt)
                continue
            rejected = []
            for source in candidates:
                rig.set_scene(source["initial_red_xyz_m"][:2],source["initial_bowl_xyz_m"][:2])
                trial_index = index if role=="train" else 1000+index
                try:
                    trial=red_plan(rig,trial_index)
                except ValueError as error:
                    if not str(error).startswith("Unstable spawn"):
                        raise
                    rejected.append(dict(layout=source["name"],reason="unstable reset"))
                    continue
                physical=trial.report(rig)
                if not physical["success"] or trial.data.warning.number.any():
                    rejected.append(dict(layout=source["name"],reason="failed physical replay",lift=physical["max_lift_mm"]))
                    continue
                qpos,cmd=np.asarray(trial.pose_trace),np.asarray(trial.actions)
                board,estimate,tags = marker_for(rig,qpos,SEEDS[role]+1,trial_index)
                if estimate is None:
                    rejected.append(dict(layout=source["name"],reason="marker detection"))
                    continue
                inv=np.linalg.inv(estimate)
                rows,targets,done=replay_windows(cmd,inv,stats)
                patch=randomized_patch(rig,np.random.default_rng([SEEDS[role],index]))
                observations, errors = record_windows(rig,qpos,cmd,rows,inv,stats,patch)
                temporary=dest.with_suffix(".partial")
                with h5py.File(temporary,"w") as output:
                    fields=dict(observations,y_action=targets,y_done=done,frames=rows,commands=cmd,
                                qpos=qpos,board_true=board,board_est=estimate)
                    for field,value in fields.items():
                        output.create_dataset(field,data=value,compression="lzf" if field=="rgb" else None)
                    output.attrs.update(episode=key,robot=name,right_rgbd_pose=RIGHT_RGBD_POSE)
                temporary.replace(dest)
                data = dict(name=key,robot=name,role=role,index=index,identity=identity,
                            layout=source["name"],source_capture=source["episode"],h5_sha256=sha(dest),
                            windows=len(rows),depth_windows=len(errors),tags=tags,
                            lift_s=physical["lift_with_two_fingers_s"],
                            stable_release_s=physical["stable_release_s"],red_reset_m=trial.settled.tolist(),
                            bowl_reset_m=source["initial_bowl_xyz_m"],rejected=rejected)
                write(stamp,data)
                print(f"{key} {len(rows)} windows {data['layout']}",flush=True)
                report.append(data)
                break
            else:
                raise RuntimeError(f"No passing physical replay for {key}: {rejected}")
    finally:
        rig.close()
    return report


def collect(args,identity):
    meta=load(args.metadata)
    count={}
    splits={}
    for role,amount in COUNTS.items():
        names=[]
        for arm in ARM_NAMES:
            part=[f"{arm}_{role}_{i:03d}" for i in range(amount)]
            seen=set()
            for name in part:
                row=load(args.out/"receipts"/(name+".json"))
                if (row["identity"]!=identity or row["role"]!=role or row["robot"]!=arm
                        or row["lift_s"]<.1-1e-8 or row["stable_release_s"]<.5-1e-8
                        or row["layout"] in seen):
                    raise ValueError(f"Invalid native replay provenance: {name}")
                seen.add(row["layout"])
                count[name]=row["windows"]
            names.extend(part)
        splits[role]=names
    write(args.out/"manifest.json",dict(
        task="put red block in bowl",splits=splits,counts=count,layouts=RGBD_VIEW_LAYOUTS,robots=ARM_NAMES,
        arm_conditioning=EMBODIMENT_CONDITIONING,init_sha256=meta["reference_sha256"],
        profiles_sha256=sha(args.geometry),right_rgbd_pose=RIGHT_RGBD_POSE,identity=identity,
        front_augmentation=dict(dual_view_probabilities=dict(zip(RGBD_VIEW_LAYOUTS[1:],RGBD_DUAL_VIEW_PROBABILITIES)),
                                mask="random black rectangle held for the replay",
                                dropout="front rgb zeroed and excluded from geometry"),
        paired_eval_bank_sha256=sha(args.test_bank),
        prep=dict(scene=str(args.scene),native_real_control=True,rigid_cube=True,
                  recorded_placement_manifest_sha256=sha(args.source/"manifest.json"))))
    print({k:len(v) for k,v in splits.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","test-bank","geometry","scene","calibration","reference-scene","metadata","menagerie","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--robot",choices=ARM_NAMES)
    p.add_argument("--workers",default=6,type=int)
    p.add_argument("--collect",action="store_true")
    p.add_argument("--trial-limit",type=int)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"receipts").mkdir(exist_ok=True)
    bases = (Path(__file__),Path(__file__).with_name("native_red.py"),a.source/"receipts.json",
             a.test_bank,a.geometry,a.scene/"scene.xml",a.metadata,a.calibration,a.reference_scene)
    import hashlib
    identity=hashlib.sha256("".join(sha(x) for x in bases).encode()).hexdigest()
    if a.collect:
        collect(a,identity)
        return
    if not a.robot:
        p.error("--robot or --collect is required")
    tasks=placements(a)
    if a.trial_limit is not None:
        tasks=tasks[:a.trial_limit]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        calls=[pool.submit(shard,a,a.robot,tasks[i::a.workers],identity)
               for i in range(a.workers) if i<len(tasks)]
        for result in as_completed(calls):
            result.result()


if __name__=="__main__":
    main()
