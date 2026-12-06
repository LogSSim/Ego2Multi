"""Hold the scene state fixed and measure what a second RGB view recovers."""
import argparse
from collections import defaultdict
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from eval_rollout import CAMERAS, Runtime, quat
from replay_dataset import SIZE, Scene, write_json
from rgb_only_pose import RGBPose


CONDITIONS = ("clear","fix_partial","fix_blocked","both_blocked")
VIEW_SETS = ("fix", "fix_right", "right")
SYMMETRIES = np.array([np.diag(x) for x in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]])


def add_occluders(source, out):
    for name in ("assets","trajectory.npz","reconstruction.json"):
        (out/name).symlink_to((source/name).resolve())
    tree=ET.parse(source/"scene.xml")
    for i in range(2):
        blocker=ET.SubElement(tree.find("./worldbody"),"body",name=f"cover_{i}",mocap="true",pos="0 0 3")
        ET.SubElement(blocker,"geom",name=f"screen_{i}",type="box",size=".041 .042 .002",
            rgba=".26 .27 .29 1",contype="0",conaffinity="0")
    tree.write(out/"scene.xml")


def pose_error(pred, gt_pos, gt_rot):
    angle=np.rad2deg(np.arccos(np.clip(abs(pred[:3,0]@gt_rot[:,0]),0,1)))
    diffs = np.swapaxes(pred[:3,:3],0,1) @ gt_rot @ SYMMETRIES
    rotations=np.rad2deg(np.arccos(np.clip((np.trace(diffs,axis1=1,axis2=2)-1)/2,-1,1)))
    return dict(position_error_mm=float(1000*np.linalg.norm(pred[:3,3]-gt_pos)),
        long_axis_error_deg=float(angle),symmetric_rotation_error_deg=float(np.min(rotations)))


def capture(env, front, right_front, d, condition, pos, rot, supported):
    d.mocap_pos[1:]=[0,0,3]
    for i,camera in enumerate(env.cameras):
        if condition=="both_blocked" or i==0 and condition in ("fix_partial","fix_blocked"):
            cid=env.model.body(f"cover_{i}").mocapid[0]
            eye=camera[:3,3]
            d.mocap_pos[cid]=eye+.57*(pos-eye)+(.044*camera[:3,0] if condition=="fix_partial" else 0.)
            d.mocap_quat[cid]=quat(camera[:3,:3])
    mujoco.mj_forward(env.model,d)
    raw,counts=[],[]
    for camera in CAMERAS:
        raw.append(env.scene.rgb(camera))
        # Visibility is measured for scoring independently of RGB pose inference.
        counts.append(int(np.sum(env.scene.class_mask()[0]==2)))
    scores={}
    for name, estimator, images in (
        ("fix", front, raw[:1]),
        ("fix_right", front, raw),
        ("right", right_front, raw[1:]),
    ):
        estimates,valid,_=estimator.fit(images,supported=supported)
        result=dict(valid=bool(valid[1]))
        if valid[1]:
            result.update(pose_error(estimates[1],pos,rot))
        scores[name]=result
    return raw,counts,scores


def summarize(rows):
    out=dict(samples=len(rows))
    for name in VIEW_SETS:
        subset=[r[name] for r in rows if r[name]["valid"]]
        result=dict(valid=len(subset),valid_rate=len(subset)/max(len(rows),1),
            within_10mm=sum(x["position_error_mm"]<=10 for x in subset),
            within_10mm_axis20deg=sum(x["position_error_mm"]<=10 and x["long_axis_error_deg"]<=20 for x in subset),
            within_10mm_rot20deg=sum(x["position_error_mm"]<=10 and x["symmetric_rotation_error_deg"]<=20 for x in subset))
        if subset:
            for key in ("position_error_mm","long_axis_error_deg","symmetric_rotation_error_deg"):
                result["median_"+key]=float(np.median([x[key] for x in subset]))
        out[name]=result
    return out


def tile_sample(samples, out):
    picture=[]
    for condition, raw, counts, values in samples:
        part=np.zeros((208,640,3),np.uint8)
        part[:28]=[25,32,37]
        part[28:]=np.hstack(raw)
        names=["FIX","Right"]
        for i,name in enumerate(names):
            msg=f"{condition}  /  {name}  /  {counts[i]} visible px"
            cv2.putText(part,msg,(8+320*i,18),cv2.FONT_HERSHEY_SIMPLEX,.38,(244,248,250),1,cv2.LINE_AA)
        picture.append(part)
    cv2.imwrite(str(out),np.vstack(picture)[:,:,::-1])


def run(args):
    rows,example=[],[]
    cv2.setNumThreads(1)
    traces=sorted(args.traces.glob("trace_*.npz"))
    if len(traces)!=50:
        raise ValueError("Expected the 50 completed physics replays")
    with tempfile.TemporaryDirectory(prefix="humanego_rgb_block_") as temp:
        scene_path=Path(temp)
        add_occluders(args.scene,scene_path)
        scene=Scene(scene_path,SIZE[0])
        try:
            env=Runtime(scene,args.calibration)
            front=RGBPose(env.cameras,env.k,scene.meta)
            right_front=RGBPose(env.cameras[1:],env.k[1:],scene.meta)
            d=scene.data
            adr=env.model.jnt_qposadr[env.model.joint("lemon_free").id]
            for idx,path in enumerate(traces):
                with np.load(path) as f:
                    qpos=f["qpos"]
                    commands=f["commands_xyz_quat_xyzw_grasp"]
                if len(commands)+1 != len(qpos):
                    raise ValueError(f"Physical state and gripper commands are misaligned in {path}")
                gripper_closed=np.r_[False, commands[:,-1].astype(bool)]
                peak=int(np.argmax(qpos[:,adr+2]))
                for phase,frame in (("rest",0),("lifted",peak)):
                    d.qpos[:]=qpos[frame]
                    p=qpos[frame,adr:adr+3]
                    v=qpos[frame,adr+3:adr+7]
                    rotation=Rotation.from_quat(v[[1,2,3,0]]).as_matrix()
                    for condition in CONDITIONS:
                        raw,vis,scored=capture(
                            env,front,right_front,d,condition,p,rotation,supported=not gripper_closed[frame]
                        )
                        rows.append(dict(trial=idx,phase=phase,frame=int(frame),condition=condition,
                            gripper_closed=bool(gripper_closed[frame]),visible_lemon_px=vis,**scored))
                        if idx==0 and phase=="rest":
                            example.append((condition,raw,vis,scored))
                if (idx+1)%10==0:
                    print(f"{idx+1}/50 replays scored",flush=True)
        finally:
            scene.close()
    by=defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
        by[r["condition"]+"/"+r["phase"]].append(r)
        if r["condition"]=="fix_blocked" and r["visible_lemon_px"][0]==0 and r["visible_lemon_px"][1]>=22:
            by["fix_hidden_right_visible"].append(r)
    group={k:summarize(v) for k,v in by.items()}
    write_json(args.out/"occlusion_metrics.json",dict(replays=50,matched_states=100,
        scene=str(args.scene),input="calibrated RGB and known object mesh; no depth, simulated masks or ground-truth object pose",
        support_hint="same as closed loop: assume tabletop support when the logged gripper command is open; no temporal prior",
        accuracy_reference="MuJoCo pose from saved physics trajectory at that frame",
        rotation_symmetry="minimum over 180-degree flips about the three axes of the known tapered lemon mesh",
        protocol="each state repeated clear, partial FIX occlusion, full FIX occlusion, and both covered",
        accuracy_groups=group,rows=rows))
    tile_sample(example,args.out/"occlusion_views.jpg")
    for k in (*CONDITIONS,"fix_hidden_right_visible"):
        if k in group:
            print(k,group[k],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("scene","traces","calibration","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    run(a)


if __name__=="__main__":
    main()
