"""Audit RGB reset calibration and paired pose recovery on the entire reserved set of windows."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from camera_rig import LAYOUTS, REPLAN, Rig, VIEWS, fixed_screen
from eval_rgb_occlusion import pose_error
from reconstruct import semantic_masks
from replay_dataset import SIZE, Scene, write_json


def inputs_preview(file, save):
    rows=file["rows"][:]
    closed=np.flatnonzero(file["source_grasp"][:])
    j=int(np.argmin(abs(rows-closed[0]))) if len(closed) else len(rows)//2
    panel=[]
    for t in (0,j):
        for board in (0,1):
            rgb = file["rgb"][t,board]
            part=np.full((210,960,3),(28,32,35),np.uint8)
            part[30:]=np.hstack(rgb)
            for i,v in enumerate(("Fixed front","Fixed right","Wrist")):
                label=f"{v}  /  {'moved' if board else 'fixed'} board  /  frame {rows[t]}"
                cv2.putText(part,label,(320*i+7,20),cv2.FONT_HERSHEY_SIMPLEX,.44,(245,245,245),1,cv2.LINE_AA)
            panel.append(part)
    cv2.imwrite(str(save),np.vstack(panel)[:,:,::-1])


def summarize(group):
    result={"frames":len(group)}
    for condition in ("clear","screen"):
        result[condition]={}
        for layout in LAYOUTS:
            valid=[row[condition][layout] for row in group if row[condition][layout] is not None]
            result[condition][layout]=dict(valid=len(valid),
                xyz_10mm=sum(p["position_error_mm"]<=10 for p in valid),
                xyz10_axis20=sum(p["position_error_mm"]<=10 and p["long_axis_error_deg"]<=20 for p in valid),
                xyz10_rot20=sum(p["position_error_mm"]<=10 and p["symmetric_rotation_error_deg"]<=20 for p in valid),
                median_pos_mm=float(np.median([p["position_error_mm"] for p in valid])) if valid else None)
    return result


def run(args):
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.data/"manifest.json").read_text())
    split=manifest["split"]
    calibrations=[]
    bounds=[]
    for name in split["train"]+split["validation"]:
        with h5py.File(args.data/(name+".h5")) as f:
            for i,(truth,estimate,ids) in enumerate(zip(f["board_true"][:],f["board_est"][:],json.loads(f.attrs["reset_tags"]))):
                err=np.linalg.inv(truth)@estimate
                calibrations.append(dict(episode=name,moved=bool(i),ids=ids,translation_error_mm=1000*float(np.linalg.norm(err[:3,3])),
                                         yaw_error_deg=float(abs(np.rad2deg(np.arctan2(err[1,0],err[0,0]))))))
            cameras=f["cameras"][:]
            bounds.append(np.ptp(cameras[:,:,:3,3],axis=0))
    name=split["validation"][0]
    folder=args.scene or args.replay/"scene"
    scene=Scene(folder,SIZE[0])
    rig=Rig(scene,folder,args.calibration)
    all_rows=[]
    try:
        data=scene.data
        with h5py.File(args.data/(name+".h5")) as f, np.load(args.replay/f"trace_{int(f.attrs['trace']):02}.npz") as trace:
            inputs_preview(f,args.out/"policy_inputs.jpg")
            prior={layout:{} for layout in LAYOUTS}
            valid_rows=f["rows"][:]
            clear_poses=f["object_poses"][:,0]
            clear_valid=f["object_valid"][:,0]
            tex=rig.table.texture_for(np.eye(4))
            for j,row in enumerate(valid_rows):
                data.qpos[:]=trace["qpos"][row]
                mujoco.mj_forward(scene.model,data)
                hand=rig.hand_pose(data)
                cams=rig.camera_poses(hand)
                grasp=trace["source_grasp_state"][row]
                raw,_=rig.capture(hand,grasp,range(3),tex)
                changed=fixed_screen(raw[0],cams[0],rig.all_k[0])
                counts=[int(np.count_nonzero(semantic_masks(img)[0])) for img in (raw[0],changed)]
                raw[0]=changed
                fruit=data.joint("lemon_free").qpos
                pos=fruit[:3]
                rot=Rotation.from_quat(fruit[[4,5,6,3]]).as_matrix()
                record=dict(frame=int(row),fix_yellow_pixels_clear=counts[0],fix_yellow_pixels_screen=counts[1],clear={},screen={})
                for k,(layout,views) in enumerate(LAYOUTS.items()):
                    if 0 in views:
                        obj,valid,updated=rig.detect([raw[v] for v in views],layout,cams,prior[layout].get(row-REPLAN),grasp)
                        prior[layout][row]=updated
                    else:
                        obj,valid=clear_poses[j,k],clear_valid[j,k]
                    record["screen"][layout]=pose_error(obj[1],pos,rot) if valid[1] else None
                    record["clear"][layout]=pose_error(clear_poses[j,k,1],pos,rot) if clear_valid[j,k,1] else None
                all_rows.append(record)
    finally:
        rig.close()
    weak=[r for r in all_rows if r["fix_yellow_pixels_clear"]>=22 and r["fix_yellow_pixels_screen"]<22]
    partial=[r for r in all_rows if r["fix_yellow_pixels_clear"]>=22 and r["fix_yellow_pixels_screen"]<.5*r["fix_yellow_pixels_clear"]]
    moving=[r for r in calibrations if r["moved"]]
    result=dict(held_out_recording=name,window_count=len(all_rows),
        calibrations=len(calibrations),calibrations_with_two_ids=sum(len(r["ids"])==2 for r in calibrations),
        moved_reset_translation_median_mm=float(np.median([r["translation_error_mm"] for r in moving])),
        moved_reset_translation_max_mm=max(r["translation_error_mm"] for r in moving),
        moved_reset_yaw_median_deg=float(np.median([r["yaw_error_deg"] for r in moving])),
        moved_reset_yaw_max_deg=max(r["yaw_error_deg"] for r in moving),
        max_position_span_m_by_view=np.max(bounds,axis=0).tolist(),
        groups=dict(all=summarize(all_rows),lost_half_of_fix_lemon_pixels=summarize(partial),
                    fewer_than_22_fix_lemon_pixels_after_screen=summarize(weak)))
    write_json(args.out/"audit.json",result)
    write_json(args.out/"pose_frames.json",all_rows)
    write_json(args.out/"recording_calibrations.json",calibrations)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","replay","calibration","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--scene",type=Path)
    run(p.parse_args())
