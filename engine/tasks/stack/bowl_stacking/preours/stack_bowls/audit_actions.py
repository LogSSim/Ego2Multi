"""Check HEAD grasp waypoints against recorded views and controlled replay changes."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from geometry import ROOT
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from new_skill_1118_remote_runtime import read, sha, write
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from hawor_pinch_frame import frames_from_joints
from replay import replay_one
from simulation import BowlRig


def project(points,intrinsic):
    uvw = np.asarray(points)@intrinsic.T
    return np.divide(uvw[...,:2],uvw[...,2,None],
                     out=np.full_like(uvw[...,:2],np.nan),where=uvw[...,2,None]>.05)


def distribution(values):
    finite = np.asarray(values)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return dict(count=0)
    return dict(count=len(finite),median=float(np.median(finite)),p95=float(np.percentile(finite,95)),
                maximum=float(np.max(finite)))


def apply_rotation(data,rotation,rows,publish_valid=False):
    for key in ('T_marker_grasp','rotation_matrix','action','action_valid'):
        data[key] = data[key].copy()
    data['T_marker_grasp'][rows,:3,:3] = rotation[rows]
    data['rotation_matrix'][rows] = rotation[rows]
    data['action'][rows,3:9] = rotation[rows,:,:2].reshape(-1,6)
    if publish_valid:
        data['action_valid'][rows] = True
    return data


def close_offset_candidates(ours,hawor,fit,marker_from_head):
    native = np.einsum('nij,nkj->nki',marker_from_head[:,:3,:3],fit['keypoints_camera_m_standard21'])
    native += marker_from_head[:,None,:3,3]
    stereo, stereo_valid, _ = frames_from_joints(native,fit['valid'])
    supported = stereo_valid & fit['stereo_measurement_valid'][:,[4,8]].all(axis=1)
    closed_bad = (ours['grasp_state']==1) & ours['grasp_valid'] & ours['position_valid'] & ours['marker_valid']
    closed_bad &= ~ours['orientation_valid'] & hawor['valid'][0] & (ours['orientation_tip_gap_m']<.015)

    stereo_only = closed_bad & supported
    candidates = {}
    if stereo_only.any():
        candidates['measured_stereo_during_close'] = apply_rotation(dict(ours),stereo,stereo_only,publish_valid=True)

    # Estimate a per-frame orientation from independently observed distal joints.
    # The local distal-to-pinch orientation is calibrated in the same closed phase.
    proxy = hawor['joints_marker_m'][0].copy()
    proxy[:,[4,8]] = proxy[:,[3,7]]
    distal, usable, _ = frames_from_joints(proxy,hawor['valid'][0] & ours['marker_valid'])
    rotations = ours['rotation_matrix'].copy()
    timestamp = (ours['head_image_timestamp_ns']-ours['head_image_timestamp_ns'][0])*1.e-9
    grasp = ours['grasp_state']
    resolved = np.zeros(len(grasp),bool)
    edges = np.r_[0,np.flatnonzero(grasp[1:]!=grasp[:-1])+1,len(grasp)]
    for start,stop in zip(edges[:-1],edges[1:]):
        available = np.flatnonzero(ours['action_valid'][start:stop]&usable[start:stop])+start
        if grasp[start]!=1 or not len(available):
            continue
        offsets = distal[available].transpose(0,2,1)@rotations[available]
        for row in np.flatnonzero(closed_bad[start:stop]&usable[start:stop])+start:
            place = np.searchsorted(available,row)
            lo = max(0,place-1)
            hi = min(len(available)-1,place)
            near = min(abs(timestamp[row]-timestamp[available[[lo,hi]]]))
            if near>1.0:
                continue
            if lo==hi:
                local = offsets[lo]
            else:
                times = timestamp[available[[lo,hi]]]
                pair = Rotation.from_matrix(offsets[[lo,hi]])
                local = Slerp(times,pair)(np.clip(timestamp[row],*times)).as_matrix()
            rotations[row] = distal[row]@local
            resolved[row] = True
    if resolved.any():
        candidates['distal_joints_during_close'] = apply_rotation(dict(ours),rotations,resolved,publish_valid=True)
    return candidates,dict(gap_invalid_while_closed=int(closed_bad.sum()),
                           recoverable_from_measured_stereo=int(stereo_only.sum()),
                           recoverable_from_distal_joints=int(resolved.sum()))


def delayed_close(data,gap_m=.030):
    """Diagnostic timed to two observed near-pinch frames, with original release."""
    source = data['grasp_state']
    edges = np.r_[0,np.flatnonzero(source[1:]!=source[:-1])+1,len(source)]
    grasp = source.copy()
    events = []
    for start,stop in zip(edges[:-1],edges[1:]):
        if source[start]!=1:
            continue
        gap = data['orientation_tip_gap_m'][start:stop]
        near = (gap<=gap_m)&data['action_valid'][start:stop]
        good = np.flatnonzero(near[:-1]&near[1:])
        if len(good) and good[0]>0:
            end = start+int(good[0])
            grasp[start:end] = 0
            events.append(dict(recorded_close=int(start),near_pinch_close=end))
    if not events:
        return None,[]
    actions = data['action'].copy()
    actions[:,9] = grasp
    return dict(data,grasp_state=grasp,action=actions),events


def draw_montage(path, source, ours, fit, geometry):
    grip = ours['grasp_state']
    close = np.flatnonzero(grip[1:]>grip[:-1])+1
    opened = np.flatnonzero(grip[1:]<grip[:-1])+1
    if not len(close) or not len(opened):
        return
    start,end = int(close[0]),int(opened[-1])
    picks = sorted(set(np.clip([start-5,start,start+9,(start+end)//2,end,end+15],0,len(grip)-1)))
    K = geometry['K_head']
    world = np.linalg.inv(geometry['T_head_marker'])
    wrist = fit['keypoints_camera_m_standard21']
    pictures = []
    with h5py.File(source,'r') as capture:
        for i in picks:
            image = capture['data/head_left_rgb'][i]
            if ours['action_valid'][i]:
                image,_ = render_virtual_gripper(image,ours['action'][i],K,world[i],np.eye(4))
            view = cv2.resize(image,(480,270),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            tips = project(wrist[i,[4,8]],K)*.375
            for pos in tips:
                if np.isfinite(pos).all():
                    cv2.circle(view,tuple(np.rint(pos).astype(int)),4,(40,120,255),-1,cv2.LINE_AA)
            mid = fit['grasp_center_camera_m'][i]
            pixel = project(mid,K)*.375
            if np.isfinite(pixel).all():
                cv2.drawMarker(view,tuple(np.rint(pixel).astype(int)),(0,245,255),cv2.MARKER_CROSS,13,2,cv2.LINE_AA)
            valid = bool(ours['action_valid'][i])
            dt = (ours['head_image_timestamp_ns'][i]-ours['head_image_timestamp_ns'][0])/1e9
            gap = 1000*ours['orientation_tip_gap_m'][i]
            label = f'#{i}  {dt:.2f}s  {"closed" if grip[i] else "open"}  {gap:.1f} mm  {"valid" if valid else "invalid"}'
            cv2.rectangle(view,(0,0),(480,25),(17,22,29),-1)
            cv2.putText(view,label,(8,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,239,230),1,cv2.LINE_AA)
            pictures.append(view)
    blank = np.zeros_like(pictures[0])
    while len(pictures)%2:
        pictures.append(blank)
    canvas = np.vstack([np.hstack(pictures[i:i+2]) for i in range(0,len(pictures),2)])
    cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,90])


def basic_checks(ours,raw,normal,fit,hawor,geometry,tracks):
    actions = ours['action_valid']
    closed = ours['grasp_state']==1
    K = geometry['K_head']
    center = fit['grasp_center_camera_m']
    source = geometry['T_head_marker']
    final_cam = np.einsum('nij,nj->ni',source[:,:3,:3],ours['position_marker_m'])+source[:,:3,3]
    support = fit['stereo_measurement_valid'][:,[4,8]].all(axis=1)
    direct = fit['left_uv'][:,[4,8]].mean(axis=1)
    midpoint_raw = np.linalg.norm(project(center,K)-direct,axis=1)
    midpoint_final = np.linalg.norm(project(final_cam,K)-direct,axis=1)
    model = (ours['orientation_tip_gap_m']<.015)&hawor['valid'][0]
    rotation = ours['rotation_matrix']
    pair = actions[:-1]&actions[1:]
    angles = np.asarray([])
    if pair.any():
        changes = rotation[:-1][pair].transpose(0,2,1)@rotation[1:][pair]
        angles = np.rad2deg(Rotation.from_matrix(changes).magnitude())
    good_tips = hawor['valid'][0]&closed
    close = np.flatnonzero(np.diff(closed.astype(int))==1)+1
    opens = np.flatnonzero(np.diff(closed.astype(int))==-1)+1
    edge = []
    for event,rows in (('close',close),('open',opens)):
        for i in rows:
            p = ours['position_marker_m'][i]
            detected = tracks['object_valid'][i,1]
            top = tracks['T_marker_object'][i,1]
            edge.append(dict(event=event,frame=int(i),action_valid=bool(actions[i]),
              position_marker_m=p,observed_upper_rim_center_m=top[:3,3] if detected else None,
              midpoint_minus_observed_rim_m=p-top[:3,3] if detected else None))
    return dict(frames=len(actions),valid_action_frames=int(actions.sum()),
        invalid_during_close=int((closed&~actions).sum()),tip_gap_under_15mm=int(model.sum()),
        marker_invalid=int((~ours['marker_valid']).sum()),hawor_missing=int((~hawor['valid'][0]).sum()),
        closed_haWor_tip_gap_mm=distribution(1000*ours['orientation_tip_gap_m'][good_tips]),
        midpoint_in_camera_reprojection_px=distribution(midpoint_raw[support]),
        selected_in_camera_reprojection_px=distribution(midpoint_final[support&actions]),
        midpoint_change_from_native_stereo_mm=distribution(1000*np.linalg.norm(
            (ours['position_marker_m']-raw['position_marker_m'])[actions],axis=1)),
        midpoint_change_from_lemon_normal_mm=distribution(1000*np.linalg.norm(
            (ours['position_marker_m']-normal['position_marker_m'])[actions],axis=1)),
        consecutive_orientation_delta_deg=distribution(angles),grasp_edges=edge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','raw','out','scene','calibration'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--episode',action='append')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    bounds = np.array([[-.43,.18],[-.20,.40]])
    env = BowlRig(args.scene,args.calibration,bounds)
    stage = args.run
    names = args.episode or sorted(p.parent.name for p in (stage/'actions').glob('*/receipt.json'))
    report = []
    try:
        for i,name in enumerate(names):
            base = stage/'baseline/episodes'/name/'head'
            root = stage/'nn_v5_stage'/name
            normal = read(base/'normal.npz')
            raw = read(base/'normal/actions_marker_raw.npz')
            ours = read(stage/'actions'/name/'actions_marker_ours.npz')
            g = read(base/'geometry.npz')
            h = read(stage/'hawor/head'/name/'hawor.npz')
            fit = read(root/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz')
            tracks = read(stage/'object_tracks'/f'{name}.npz')
            check = basic_checks(ours,raw,normal,fit,h,g,tracks)
            valid = ours['action_valid']
            raw_xyz = dict(ours,T_marker_grasp=ours['T_marker_grasp'].copy())
            raw_xyz['T_marker_grasp'][valid,:3,3] = raw['position_marker_m'][valid]
            n = apply_rotation(dict(ours),normal['rotation_matrix'],valid&normal['pose_valid'])
            cases, info = close_offset_candidates(ours,h,fit,np.linalg.inv(g['T_head_marker']))
            late, events = delayed_close(cases.get('distal_joints_during_close',ours))
            if late is not None:
                cases['near_pinch_close'] = late
            info['near_pinch_close_edges'] = events
            cases = dict(original=ours,native_xyz_only=raw_xyz,normal_orientation_only=n,**cases)
            draw_montage(args.out/f'{name}.jpg',args.raw/name/'episode.hdf5',ours,fit,g)
            for method,value in cases.items():
                folder = args.out/method
                action = folder/'actions'/name
                action.mkdir(parents=True,exist_ok=True)
                if not (folder/'object_tracks').is_symlink():
                    (folder/'object_tracks').symlink_to(stage/'object_tracks',target_is_directory=True)
                np.savez_compressed(action/'actions_marker_ours.npz',**value)
                try:
                    row,_ = replay_one(env,folder,name,i,sha(args.scene/'scene.xml'))
                    cases[method] = {k:row[k] for k in ('success','lifted','max_lift_mm','included_frame_count',
                                                         'complete_grasp_cycle','stable_release_s','two_finger_contact')}
                except ValueError as error:
                    cases[method] = dict(error=str(error))
                print(json.dumps(dict(episode=name,case=method,**cases[method])),flush=True)
            report.append(dict(episode=name,**check,**info,replay=cases))
        write(args.out/'summary.json',dict(cameras=['head'],scene=str(args.scene),episodes=report,
              validation_basis='synchronized HEAD images, stereo midpoint reprojection, controlled physical replay'))
    finally:
        env.close()


if __name__=='__main__':
    main()
