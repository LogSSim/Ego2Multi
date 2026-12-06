"""Render the 50 recordings in the shared 1112 MuJoCo scene, with paired RGB-D."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ego_scene_v1"))
from model import lemon_vertices, pose, yaw_rotation
from reconstruct import largest_component, project, semantic_masks
from render import Scene


HOME_RUNS = Path("/opt/ego2multi/workspace/others/humanego")
BASELINE = HOME_RUNS/"1112_50_head_ICT_49train1val_20261119"
GEOMETRY = HOME_RUNS/"new_skill_1118/baseline_cache/episodes"
ACTIONS = HOME_RUNS/"1112_50_new_skill_1118_20261119/data/head/ours"
CAPTURES = Path("/opt/ego2multi/workspace/data/humanego/1112_50")
SIZE = (320, 180)
SPLIT = BASELINE/"dataset/split.json"
POSE_NAMES = ["ring", "lemon"]
CAMERAS = ["head", "side"]
SUPPORT = np.column_stack([np.cos(np.arange(16)*np.pi/8), np.sin(np.arange(16)*np.pi/8)])


def write_json(path, value):
    partial = path.with_name(path.name+".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    partial.replace(path)


def lift(uv, z, k, twc):
    pc = (uv-k[:2,2]) / np.diag(k)[:2] * z[:,None]
    return np.column_stack([pc,z]) @ twc[:3,:3].T + twc[:3,3]


def load_npz(path, fields):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in fields}


def fit_replay(capture, k, twc, source, binary, template, radii, power):
    count = len(twc)
    valid = source["object_valid2"][:,0]
    if not valid[0] or not valid[-1]:
        raise ValueError("Missing lemon at an endpoint")
    source_pos = source["T_marker_object"][:,0,:3,3]
    rough = np.column_stack([np.interp(np.arange(count), np.flatnonzero(valid), source_pos[valid,i])
                             for i in range(3)])
    grasp_rows = np.flatnonzero(binary)
    if not len(grasp_rows):
        raise ValueError("Recording has no closed interval")
    close, opened = grasp_rows[0], grasp_rows[-1]+1
    t_cams = np.linalg.inv(twc)
    state = np.r_[rough[0,:2], radii[2], 0.]
    refined = np.zeros((count,4))
    fallback = np.zeros(count, bool)
    for i in range(count):
        rgb = capture["data/head_left_rgb"][i]
        depth = capture["data/head_depth_m"][i]
        uv0 = project(rough[i:i+1],t_cams[i],k)[0]
        u0,v0 = np.rint(uv0).astype(int)
        x,y = max(0,u0-115),max(0,v0-115)
        roi=rgb[y:v0+116,x:u0+116]
        rest = i < max(2,close-12) or i >= min(count-3,opened+13)
        guess = state.copy()
        ray = rough[i] - twc[i,:3,3]
        center = rough[i] + .010*ray/max(.1, np.linalg.norm(ray))
        guess[:3] = .78*center + .22*guess[:3]
        guess[2] = radii[2] if rest else max(radii[2],guess[2])
        mask = largest_component(semantic_masks(roi)[0])
        vv,uu = np.nonzero(mask)
        if len(uu)<250:
            refined[i] = state = guess
            fallback[i]=True
            continue
        pixels = np.column_stack([uu+x,vv+y])
        outline = (pixels[::2] @ SUPPORT.T).max(axis=0)
        vv,uu = np.nonzero(cv2.erode(mask,np.ones((5,5),np.uint8)))
        z = depth[vv+y,uu+x]
        keep = np.isfinite(z) & (z>.12) & (z<1.5)
        if keep.sum()<30:
            refined[i] = state = guess
            fallback[i]=True
            continue
        v,u,z = vv[keep]+y,uu[keep]+x,z[keep]
        keep = abs(z-np.median(z)) < .031
        v,u,z = v[keep],u[keep],z[keep]
        p = np.linspace(0,len(z)-1,min(len(z),32),dtype=int)
        xyz = lift(np.column_stack([u[p],v[p]]),z[p],k,twc[i])
        def residual(st):
            rot = yaw_rotation(st[3])
            silhouette = project(template@rot.T+st[:3],t_cams[i],k)
            support = (silhouette@SUPPORT.T).max(axis=0)-outline
            if not rest:
                support = np.minimum(support,0)+.50*np.maximum(support,0)
            local = (xyz-st[:3])@rot/radii
            radial = np.hypot(local[:,1],local[:,2])
            implicit = local[:,0]**2+radial**(1/power)-1.
            return np.r_[support/2.8, .75*implicit, (st[:3]-center)/.020, (st[3]-state[3])/.45]
        low = np.r_[center[:2]-.060, radii[2]-1e-6, state[3]-1.35]
        high = np.r_[center[:2]+.060, radii[2]+1e-6 if rest else .32, state[3]+1.35]
        state = least_squares(residual,np.clip(guess,low,high),bounds=(low,high),
                              loss="soft_l1",x_scale="jac",max_nfev=18).x
        refined[i] = state
    refined[:max(2,close-12)] = np.median(refined[:max(2,close-12)],axis=0)
    refined[min(count-3,opened+13):] = np.median(refined[min(count-3,opened+13):],axis=0)
    refined = median_filter(refined, size=(3,1), mode="nearest")
    if not np.isfinite(refined).all() or np.max(np.linalg.norm(np.diff(refined[:,:3],axis=0),axis=1))>.14:
        raise ValueError("Lemon fitting yielded an implausible trajectory")
    return refined,fallback


def view_points(depth, mask, k, t, cls, limit):
    v,u = np.where((mask==cls) & np.isfinite(depth))
    n = len(u)
    if n:
        keep = np.linspace(0,n-1,min(n,limit),dtype=int)
        v,u = v[keep],u[keep]
    return lift(np.column_stack([u,v]),depth[v,u],k,t), n


def observed_state(views, k, cameras, radii, initial_yaw):
    """Estimate marker-frame poses from visible RGB-D masks and the common shape."""
    out = np.tile(np.eye(4),(2,1,1))
    valid = np.zeros(2,bool)
    ring_pts, fruit_pts, fruit_seeds = [],[],[]
    intrinsics = np.broadcast_to(k, (len(views),3,3))
    for (_,depth,labels), camera, intr in zip(views,cameras,intrinsics):
        ring,n = view_points(depth,labels,intr,camera,3,250)
        if n >= 40:
            ring_pts.append(ring[:,:2])
        fruit,n = view_points(depth,labels,intr,camera,2,56)
        if n >= 23:
            fruit_pts.append(fruit)
            center = np.median(fruit,axis=0)
            ray = center-camera[:3,3]
            fruit_seeds.append(center+.016*ray/np.linalg.norm(ray))
    if ring_pts:
        xy = np.concatenate(ring_pts)
        x,y = xy.T
        params,*_ = np.linalg.lstsq(np.column_stack([2*x,2*y,np.ones(len(x))]), x*x+y*y,rcond=None)
        center = params[:2]
        radial = np.linalg.norm(xy-center,axis=1)
        if .097 < np.median(radial) < .136 and np.max(np.ptp(xy,axis=0))>.115:
            out[0] = pose([*center,0.])
            valid[0] = True
    if fruit_pts:
        points = np.concatenate(fruit_pts)
        center = np.mean(fruit_seeds,axis=0)
        center[2] = max(center[2],radii[2]-.001)
        xy = np.ptp(points,axis=0)[:2]
        if xy.max()>.014:
            axis = np.linalg.eigh(np.cov(points[:,:2].T))[1][:,-1]
            yaw_seed = np.arctan2(axis[1],axis[0]) if initial_yaw is None else initial_yaw
            def residual(st):
                local = (points-st[:3])@yaw_rotation(st[3])/radii
                return np.r_[(np.sum(local**2,axis=1)-1.)*.6,
                             (st[:3]-center)/.014,(st[3]-yaw_seed)/.5]
            low = np.r_[center[:2]-.03,radii[2]-.001,yaw_seed-1.3]
            high = np.r_[center[:2]+.03,max(.27,center[2]+.02),yaw_seed+1.3]
            estimate = least_squares(residual, np.r_[center,yaw_seed], bounds=(low,high),
                                     loss="soft_l1", max_nfev=13).x
            out[1] = pose(estimate[:3],estimate[3])
            valid[1]=True
            initial_yaw = estimate[3]
    return out,valid,initial_yaw


def unobstructed_area(template, t, camera, k):
    uv = project(template @ t[:3,:3].T + t[:3,3],np.linalg.inv(camera),k)
    hull = cv2.convexHull(np.rint(uv).astype("int32"))
    mask = np.zeros(SIZE[::-1],np.uint8)
    cv2.fillConvexPoly(mask,hull,1)
    return int(mask.sum())


def render_capture(name, root, scene_folder):
    cv2.setNumThreads(1)
    output = root/(name+".h5")
    if output.is_file():
        with h5py.File(output,"r") as existing:
            if existing.attrs.get("complete",False):
                return json.loads(existing.attrs["receipt"])
        raise ValueError(f"Incomplete final output {output}")
    g = load_npz(GEOMETRY/name/"head/geometry.npz",["frame_index","head_image_timestamp_ns",
        "T_head_marker","head_marker_valid","K_head"])
    a = load_npz(ACTIONS/name/"actions_marker_ours.npz",["frame_index","head_image_timestamp_ns",
        "T_marker_grasp","grasp_state","action_valid"])
    b = load_npz(BASELINE/"dataset/sessions"/name/"object_poses.npz",["frame_index",
        "camera_image_timestamp_ns","T_marker_object","object_valid2"])
    idx, ts = g["frame_index"],g["head_image_timestamp_ns"]
    for source,key in [(a,"head_image_timestamp_ns"),(b,"camera_image_timestamp_ns")]:
        np.testing.assert_array_equal(idx,source["frame_index"])
        np.testing.assert_array_equal(ts,source[key])
    if not (g["head_marker_valid"].all() and a["action_valid"].all()):
        raise ValueError(f"No camera or action at some frames of {name}")
    twc = np.linalg.inv(g["T_head_marker"])
    scene = Scene(scene_folder, SIZE[0])
    try:
        radii = np.asarray(scene.meta["lemon"]["radii_m"])
        power = scene.meta["lemon"]["profile_power"]
        template = lemon_vertices(13,24,power)*radii
        k_full = g["K_head"]
        np.testing.assert_allclose(k_full,scene.intrinsic,atol=.001)
        k = k_full.copy()
        k[:2] *= .25
        k[:2,2] -= .375
        with h5py.File(CAPTURES/name/"episode.hdf5","r") as capture:
            records = [json.loads(row) for row in capture["frames"]]
            np.testing.assert_array_equal(idx,[r["index"] for r in records])
            np.testing.assert_array_equal(ts,[r["head"]["image_timestamp_ns"] for r in records])
            fitted,fallback = fit_replay(capture,k_full,twc,b,a["grasp_state"],template,radii,power)
        scene.path = dict(frame_index=idx, time_s=(ts-ts[0])/1e9, T_marker_head=twc,
            lemon_xyz=fitted[:,:3],lemon_yaw=fitted[:,3],T_marker_grasp=a["T_marker_grasp"],
            grasp_state=a["grasp_state"],grasp_valid=a["action_valid"])
        n,w,h = len(idx),*SIZE
        shape = (n,2,h,w)
        with h5py.File(output.with_suffix(".partial"),"w") as dest:
            rgb = dest.create_dataset("rgb",shape+(3,),"u1",chunks=(1,2,h,w,3),compression="lzf")
            depth = dest.create_dataset("depth_mm",shape,"u2",chunks=(1,2,h,w),compression="lzf")
            mask = dest.create_dataset("mask",shape,"u1",chunks=(1,2,h,w),compression="lzf")
            visibility = np.zeros((n,2),np.float32)
            clean_visibility = np.zeros((n,2),int)
            gt = np.stack([pose(x[:3],x[3]) for x in fitted])
            estimated = np.zeros((n,3,2,4,4))
            valid = np.zeros((n,3,2),bool)
            history = [None]*3
            for i in range(n):
                scene.frame(i)
                views = [scene.observation(camera) for camera in CAMERAS]
                cameras = [twc[i],scene.side_pose]
                for j,(color,d,labels) in enumerate(views):
                    rgb[i,j] = color
                    depth[i,j] = np.rint(np.clip(np.nan_to_num(d,nan=0.)*1000,0,65535)).astype("u2")
                    mask[i,j] = labels
                    clean_visibility[i,j] = unobstructed_area(template,gt[i],cameras[j],k)
                    visibility[i,j] = min(1.,np.sum(labels==2)/max(1,clean_visibility[i,j]))
                for j,selected in enumerate([(0,),(1,),(0,1)]):
                    estimate = observed_state([views[v] for v in selected],k,
                                              [cameras[v] for v in selected],radii,history[j])
                    estimated[i,j],valid[i,j],history[j] = estimate
            for key,value in dict(frame_index=idx,head_image_timestamp_ns=ts,K=k,
                T_marker_head=twc,T_marker_side=scene.side_pose,
                T_marker_grasp=a["T_marker_grasp"],grasp_state=a["grasp_state"],action_valid=a["action_valid"],
                T_marker_lemon_replay=gt,replay_fit_fallback=fallback,object_poses=estimated,
                object_valid=valid,lemon_visibility=visibility,lemon_unoccluded_area_px=clean_visibility).items():
                dest.create_dataset(key,data=value)
            receipt = dict(episode=name,frames=n,head_motion_m=float(np.ptp(twc[:,:3,3],axis=0).max()),
                replay_fit_fallback_frames=int(fallback.sum()),lemon_valid_head_side_fused=valid[:,:,1].sum(0).tolist(),
                ring_valid_head_side_fused=valid[:,:,0].sum(0).tolist(),
                head_occluded_side_visible=int(((visibility[:,0]<.5)&(visibility[:,1]>.65)).sum()))
            dest.attrs["episode"] = name
            dest.attrs["views"] = json.dumps(CAMERAS)
            dest.attrs["estimated_views"] = json.dumps(["head","side","fused"])
            dest.attrs["object_order"] = json.dumps(POSE_NAMES)
            dest.attrs["depth_definition"] = "Optical Z in mm; 0 means invalid"
            dest.attrs["receipt"] = json.dumps(receipt)
            dest.attrs["complete"] = True
        output.with_suffix(".partial").replace(output)
        return receipt
    finally:
        scene.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--scene",type=Path,default=HOME_RUNS/"ego_scene_v1_20261124")
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--episode",action="append")
    args = p.parse_args()
    args.data.mkdir(parents=True,exist_ok=True)
    split = json.loads(SPLIT.read_text())
    names = split["train"]+split["validation"]
    requested = names if args.episode is None else args.episode
    if len(names)!=50 or len(set(names))!=50 or not set(requested)<=set(names):
        raise ValueError("Invalid source split or episode selection")
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(render_capture,name,args.data,args.scene) for name in requested]
        reports=[]
        for job in as_completed(jobs):
            receipt=job.result()
            reports.append(receipt)
            print(json.dumps(dict(progress=f"{len(reports)}/{len(jobs)}",**receipt)),flush=True)
    if args.episode is None:
        report=dict(recordings=len(reports),frames=sum(r["frames"] for r in reports),
            image_size=list(SIZE),cameras=CAMERAS,
            split=split,source_scene=str(args.scene),masks="MuJoCo geometry class masks",
            episodes=sorted(reports,key=lambda r:r["episode"]))
        write_json(args.data/"manifest.json",report)


if __name__ == "__main__":
    main()
