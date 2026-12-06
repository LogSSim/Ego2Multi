"""Verify all paired observations and render a preview of the held-out recording."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import numpy as np

from replay_dataset import ACTIONS, GEOMETRY, SPLIT, write_json


def review(data):
    manifest = json.loads((data/"manifest.json").read_text())
    split = json.loads(SPLIT.read_text())
    expected = split["train"]+split["validation"]
    names = sorted(p.stem for p in data.glob("*.h5"))
    if names!=sorted(expected) or manifest["split"]!=split:
        raise ValueError("Rendered recordings disagree with the original split")
    side = None
    error,vis,valids = [],[],[]
    fallback = 0
    for name in names:
        with h5py.File(data/(name+".h5"),"r") as f, np.load(ACTIONS/name/"actions_marker_ours.npz") as a, np.load(
                GEOMETRY/name/"head/geometry.npz") as g:
            n = len(f["frame_index"])
            if not f.attrs["complete"] or f["rgb"].shape!=(n,2,180,320,3):
                raise ValueError(f"Invalid paired RGB in {name}")
            assert f["depth_mm"].shape==f["mask"].shape==f["rgb"].shape[:-1]
            for field in ("frame_index","head_image_timestamp_ns","T_marker_grasp","grasp_state","action_valid"):
                np.testing.assert_array_equal(f[field][:],a[field])
            np.testing.assert_allclose(f["T_marker_head"][:],np.linalg.inv(g["T_head_marker"]),rtol=0,atol=1e-12)
            assert np.ptp(f["T_marker_head"][:,:3,3],axis=0).max()>.003
            if side is None:
                side = f["T_marker_side"][:]
            np.testing.assert_array_equal(side,f["T_marker_side"][:])
            for i in (0,n//2,n-1):
                rgb,depth,mask = f["rgb"][i],f["depth_mm"][i],f["mask"][i]
                assert np.isin(mask,np.arange(5)).all()
                assert (mask==1).any(axis=(1,2)).all() and (depth[mask==1]>0).all()
                assert (np.linalg.norm(rgb[0].astype(float)-rgb[1],axis=-1)>10).mean()>.1
            pose = f["object_poses"][:,:,1,:3,3]
            gt = f["T_marker_lemon_replay"][:,:3,3]
            error.append(1000*np.linalg.norm(pose-gt[:,None],axis=-1))
            valids.append(f["object_valid"][:,:,1])
            vis.append(f["lemon_visibility"][:])
            fallback += int(f["replay_fit_fallback"][:].sum())
    error, vis, valid = map(np.concatenate,(error,vis,valids))
    partial = (vis[:,0]<.8)&(vis[:,1]>vis[:,0]+.15)
    severe = (vis[:,0]<.5)&(vis[:,1]>.65)
    def median(rows):
        return [float(np.median(error[rows & valid[:,j],j])) for j in range(3)] if rows.any() else []
    return dict(status="passed",recordings=len(names),frames=len(vis),side_position_marker_m=side[:3,3].tolist(),
        physical_units="Optical Z converted to uint16 mm; 0 invalid",
        preserved_source_action_and_frame_arrays=True,replay_fit_fallback_frames=fallback,
        pose_metrics_reference="reconstructed lemon pose used to render, not real ground truth",
        pose_estimate_order=["head","side","fused"],
        lemon_pose_valid_frames=valid.sum(0).tolist(),lemon_center_median_mm=median(np.ones(len(vis),bool)),
        head_severely_occluded_side_visible_frames=int(severe.sum()),
        head_severely_occluded_side_visible_center_median_mm=median(severe),
        head_partly_occluded_side_clearer_frames=int(partial.sum()),
        head_partly_occluded_side_clearer_center_median_mm=median(partial))


def caption(image,title,detail):
    out = np.full((410,640,3),(24,30,37),np.uint8)
    out[50:] = cv2.resize(image,(640,360),interpolation=cv2.INTER_LINEAR)
    cv2.putText(out,title,(13,21),cv2.FONT_HERSHEY_SIMPLEX,.58,(238,243,247),1,cv2.LINE_AA)
    cv2.putText(out,detail,(13,41),cv2.FONT_HERSHEY_SIMPLEX,.43,(166,190,205),1,cv2.LINE_AA)
    return out


def preview(source,out):
    proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s","1280x410","-r","15","-i","-","-an","-c:v","libx264","-crf","18","-threads","2",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(out/"validation_replay.mp4")],stdin=subprocess.PIPE)
    stills=[]
    try:
        with h5py.File(source,"r") as f:
            visibility=f["lemon_visibility"][:]
            cover=np.argmax(visibility[:,1]-visibility[:,0])
            for i,(head,side) in enumerate(f["rgb"]):
                frame=np.hstack([caption(head,"MuJoCo / Moving ego HEAD",f"Frame {i:03}  |  reconstructed camera pose"),
                    caption(side,"MuJoCo / Fixed right-side camera",f"Frame {i:03}  |  fixed in marker coordinates")])
                proc.stdin.write(frame.tobytes())
                if i in {0,int(cover),len(visibility)-1}:
                    stills.append(frame)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg could not encode the paired replay")
    cv2.imwrite(str(out/"validation_replay.jpg"),np.vstack(stills)[:,:,::-1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    result=review(args.data)
    name=json.loads(SPLIT.read_text())["validation"][0]
    preview(args.data/(name+".h5"),args.out)
    write_json(args.out/"replay_validation.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
