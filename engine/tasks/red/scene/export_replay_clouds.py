"""Publish the recorded HEAD point clouds and tracked hand joints in the legacy viewer format."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import cv2
import h5py
import numpy as np

from build_skill_marker_pilot import gripper_segments
from new_skill_1118_remote_runtime import read, sample, sha, transform, write

VIRTUAL_GRIPPER = SimpleNamespace(gripper_open_m=.085, gripper_closed_m=.025,
                                  gripper_finger_length_m=.078, gripper_root_depth_m=.028)


def pose_input(root, episode, expected_action_hash):
    for base in (root, root/"local_results"):
        path = base/"actions"/episode/"actions_marker_ours.npz"
        if not path.is_file() or sha(path) != expected_action_hash:
            continue
        labels = read(path)
        if base.name == "local_results":
            values = read(root/"overlay_inputs"/(episode+".npz"))
            if str(values["action_sha"]) != expected_action_hash:
                raise ValueError(f"Local skeleton and replay input disagree: {episode}")
            return labels, values, "desktop_1118"
        geometry_dir = root/"baseline/episodes"/episode/"head"
        prediction = read(root/"hawor/head"/episode/"hawor.npz")
        geometry = read(geometry_dir/"geometry.npz")
        raw = read(geometry_dir/"normal/actions_marker_raw.npz")
        normal = read(geometry_dir/"normal.npz")
        for a,field in ((prediction,"image_timestamp_ns"),(raw,"head_image_timestamp_ns"),
                        (normal,"head_image_timestamp_ns")):
            np.testing.assert_array_equal(a[field],geometry["head_image_timestamp_ns"])
            np.testing.assert_array_equal(a["frame_index"],geometry["frame_index"])
        d = dict(time=geometry["head_image_timestamp_ns"], indexes=geometry["frame_index"],
                 t_camera_marker=geometry["T_head_marker"], marker_valid=geometry["head_marker_valid"],
                 k=geometry["K_head"], marker_size_m=geometry["marker_size_m"],
                 marker_id=geometry["reference_marker_id"], skeleton_marker=prediction["joints_marker_m"][0],
                 skeleton_valid=prediction["valid"][0], original_action=raw["T_marker_grasp"],
                 original_valid=raw["action_valid"], normal_action=normal["T_marker_grasp"],
                 normal_valid=normal["action_valid"])
        return labels,d,"h20_1118"
    raise FileNotFoundError(f"Replay source actions could not be identified: {episode}")


def export_episode(root, output, template, result):
    cv2.setNumThreads(1)
    ep=result["episode"]
    source=root/"head_input"/ep/"episode.hdf5"
    receipt=root/"head_input"/ep/"head_verified.json"
    verified=json.loads(receipt.read_text())
    if verified["role"]!="head" or verified["episode"]!=ep:
        raise ValueError(f"Unverified source head arrays: {ep}")
    action_hash=result["source_actions_sha256"]
    actions,d,provenance=pose_input(root,ep,action_hash)
    indexes=d["indexes"]
    times=d["time"]
    np.testing.assert_array_equal(indexes,actions["frame_index"])
    np.testing.assert_array_equal(times,actions["head_image_timestamp_ns"])
    n=len(indexes)
    if n!=verified["frames"]:
        raise ValueError(f"Verified capture size differs from trajectory: {ep}")
    folder=output/"pointcloud/head"/ep
    (folder/"frames").mkdir(parents=True,exist_ok=True)
    valid=actions["action_valid"].astype(bool)
    if not np.isfinite(actions["T_marker_grasp"][valid]).all():
        raise ValueError(f"Nonfinite active grasp poses: {ep}")
    marker=d["marker_valid"].astype(bool)
    k=d["k"]
    frames=[]
    checked_error=0.
    checked_samples=0
    skipped_gaps=0
    total_points=0
    pose_count=0
    first,stop=result["first_source_row"],result["exclusive_stop_row"]
    with h5py.File(source,"r") as capture:
        metadata=json.loads(capture.attrs["metadata_json"])
        records=[json.loads(x) for x in capture["frames"]]
        np.testing.assert_array_equal(indexes,[x["index"] for x in records])
        np.testing.assert_array_equal(times,[x["head"]["image_timestamp_ns"] for x in records])
        np.testing.assert_allclose(k,np.array(metadata["cameras"]["head"]["left"]["K"]),atol=1e-9,rtol=0)
        rgb_data,depth_data=capture["data/head_left_rgb"],capture["data/head_depth_m"]
        for row in range(n):
            matrix=d["t_camera_marker"][row]
            rgb,depth=rgb_data[row],depth_data[row]
            joint_camera=np.full((21,3),np.nan)
            skeleton=None
            if valid[row] and marker[row] and d["skeleton_valid"][row]:
                joints=np.asarray(d["skeleton_marker"][row],float)
                if np.isfinite(joints).all():
                    translation=actions["position_marker_m"][row]-(joints[4]+joints[8])/2
                    skeleton=joints+translation
                    joint_camera=transform(matrix,skeleton)
                    np.testing.assert_allclose((skeleton[4]+skeleton[8])/2,actions["position_marker_m"][row],atol=1e-8,rtol=0)
                    pose_count+=1
            cam_points,colors,pixels,local_count=sample(depth,rgb,k,joint_camera,local_limit=4000,scene_limit=5000)
            points=transform(np.linalg.inv(matrix),cam_points) if marker[row] else cam_points
            stored=points.astype("<f4")
            if row in (0,n//2,n-1):
                pixels_y,pixels_x=pixels.T
                optical=np.c_[pixels_x,pixels_y,np.ones(len(pixels))]@np.linalg.inv(k).T
                expected=optical*depth[pixels_y,pixels_x,None]
                expected=transform(np.linalg.inv(matrix),expected) if marker[row] else expected
                np.testing.assert_allclose(stored,expected,atol=3e-7,rtol=0)
                np.testing.assert_array_equal(colors,rgb[pixels_y,pixels_x])
                checked_error=max(checked_error,float(np.max(np.abs(stored-expected),initial=0)))
                checked_samples+=len(points)
            prefix=f"frames/{row:06d}"
            cloud=prefix+".cloud.bin"
            image=prefix+".jpg"
            (folder/cloud).write_bytes(stored.tobytes()+colors.astype("u1").tobytes())
            small=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(folder/image),small[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,86]):
                raise IOError(f"Could not encode frame {ep}/{row}")
            grasp=int(actions["grasp_state"][row])
            gap=float((times[row]-times[row-1])/1e6) if row else 0.
            path_break=gap>120.
            skipped_gaps+=int(path_break)
            f=dict(row=row,index=int(indexes[row]),time_s=float((times[row]-times[0])/1e9),
                   T_head_marker=matrix,marker_valid=bool(marker[row]),point_count=len(points),local_count=local_count,
                   cloud=cloud,rgb=image,grasp_state=grasp,grasp_valid=bool(actions["grasp_valid"][row]),
                   phase="闭合" if grasp==1 else "打开",skeleton=skeleton,
                   replayed=first<=row<stop,path_break_before=path_break,gap_ms=gap,grippers={})
            for variant,pose,is_valid in (("raw",d["original_action"][row],d["original_valid"][row]),
                  ("baseline",d["normal_action"][row],d["normal_valid"][row]),
                  ("optimized",actions["T_marker_grasp"][row],valid[row])):
                okay=bool(is_valid and marker[row])
                f[variant]=pose if okay else None
                f["grippers"][variant]=gripper_segments(pose,grasp,okay,VIRTUAL_GRIPPER)
            frames.append(f)
            total_points+=len(points)
    initial=next((r["T_head_marker"] for r in frames if r["marker_valid"]),np.eye(4))
    write(folder/"episode.json",dict(episode=ep,frames=n,frames_data=frames,camera="head",
            K=k,image_size=[1280,720],fps=1e9/float(np.median(np.diff(times))),
            marker_id=int(d["marker_id"]),marker_size_m=float(d["marker_size_m"]),
            initial_T_head_marker=initial,clean_ready=False,gripper_ready=True,optimized_ready=True,
            replay_success=result["success"],replay_frame_count=result["replayed_source_frames"],
            replay_result=result.get("error"),stacked_start=result["stacked_start"]))
    shutil.copyfile(template,folder/"viewer.html")
    report=dict(episode=ep,frames=n,positions=int(valid.sum()),skeleton_frames=pose_count,
                point_count=total_points,sampled_coordinates_checked=checked_samples,
                max_backprojection_error_m=checked_error,source=provenance,
                capture_head_sha=verified["hashes"]["episode.hdf5"],source_action_sha=action_hash,
                gaps_over_120ms=skipped_gaps)
    write(folder/"validation.json",report)
    print(ep,n,pose_count,total_points,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","out","template"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    summary=json.loads((a.root/"replay/summary.json").read_text())
    assert summary["complete"] and summary["replayed"]==21
    a.out.mkdir(parents=True,exist_ok=True)
    captures=summary["results"]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        jobs=[pool.submit(export_episode,a.root,a.out,a.template,row) for row in captures]
        reports=[f.result() for f in as_completed(jobs)]
    reports.sort(key=lambda x:x["episode"])
    tasks={r["episode"]+"_head":dict(episode=r["episode"],camera="head",
              viewer=f'pointcloud/head/{r["episode"]}/viewer.html',status="complete")
           for r in reports}
    write(a.out/"pointcloud_status.json",dict(status="complete",tasks=tasks))
    write(a.out/"validation.json",dict(status="verified",episodes=len(reports),frames=sum(r["frames"] for r in reports),
           samples=sum(r["sampled_coordinates_checked"] for r in reports),
           skeleton_frames=sum(r["skeleton_frames"] for r in reports),
           points=sum(r["point_count"] for r in reports),episodes_data=reports))
    first=reports[0]["episode"]
    link=f"pointcloud/head/{first}/viewer.html"
    html=("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
          "<meta name='viewport' content='width=device-width,initial-scale=1'>"
          "<title>红块入碗 · 点云回放</title>"
          f"<meta http-equiv='refresh' content='0; URL={link}'>"
          f"<a href='{link}'>打开点云回放</a></html>")
    (a.out/"index.html").write_text(html)
    for name,file in (("trials.csv",a.root/"replay/trials.csv"),):
        shutil.copyfile(file,a.out/name)


if __name__=="__main__":
    main()
