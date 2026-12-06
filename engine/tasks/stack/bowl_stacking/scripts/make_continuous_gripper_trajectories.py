#!/usr/bin/env python3
"""Offline continuous-aperture candidate for saved Sapiens2/WiLoR trajectories.

Reads the existing complete, model-assisted poses. A time-domain Gaussian
smooths translation, rotation on SO(3), and a geometric opening proxy.
Never interprets binary grasp as geometry or sends hardware commands.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(np.bool_,np.integer)):return value.item()
    if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
    return value


def write_json(path,value):
    path.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def valid_segments(valid,time,max_gap_s):
    start=None
    for i,good in enumerate(valid):
        if start is not None and (not good or time[i]-time[i-1]>max_gap_s):
            yield np.arange(start,i);start=None
        if good and start is None:start=i
    if start is not None:yield np.arange(start,len(valid))


def smooth_pose(time,T,valid,sigma_s,max_gap_s):
    result=np.full_like(T,np.nan,dtype=float)
    for segment in valid_segments(valid,time,max_gap_s):
        for i in segment:
            ids=segment[np.abs(time[segment]-time[i])<=3*sigma_s+1e-12]
            weights=np.exp(-.5*((time[ids]-time[i])/sigma_s)**2)
            result[i]=np.eye(4)
            result[i,:3,3]=np.average(T[ids,:3,3],axis=0,weights=weights)
            result[i,:3,:3]=Rotation.from_matrix(T[ids,:3,:3]).mean(weights=weights).as_matrix()
    return result


def smooth_scalar(time,values,valid,sigma_s,max_gap_s):
    out=np.full(len(time),np.nan)
    for segment in valid_segments(valid,time,max_gap_s):
        for i in segment:
            ids=segment[np.abs(time[segment]-time[i])<=3*sigma_s+1e-12]
            weights=np.exp(-.5*((time[ids]-time[i])/sigma_s)**2)
            out[i]=np.average(values[ids],weights=weights)
    return out


def rotation_encodings(T,valid,time,max_gap_s):
    n=len(T);quat=np.full((n,4),np.nan);rpy=np.full((n,3),np.nan);unwrapped=rpy.copy()
    for ids in valid_segments(valid,time,max_gap_s):
        rot=Rotation.from_matrix(T[ids,:3,:3]);q=rot.as_quat()
        for i in range(1,len(q)):
            if q[i]@q[i-1]<0:q[i]*=-1
        quat[ids]=q;rpy[ids]=rot.as_euler('xyz');unwrapped[ids]=np.unwrap(rpy[ids],axis=0)
    return quat,rpy,unwrapped


def step_values(T,valid):
    n=len(T);trans=np.full(n,np.nan);angle=np.full(n,np.nan)
    ids=np.flatnonzero(valid[1:]&valid[:-1])+1
    trans[ids]=np.linalg.norm(T[ids,:3,3]-T[ids-1,:3,3],axis=1)
    angle[ids]=np.rad2deg(Rotation.from_matrix(T[ids-1,:3,:3].transpose(0,2,1)@T[ids,:3,:3]).magnitude())
    return trans,angle


def statistics(values):
    v=np.asarray(values);v=v[np.isfinite(v)]
    return dict(median=float(np.median(v)),p95=float(np.percentile(v,95)),maximum=float(v.max())) if len(v) else None


def build_episode(ep,source,refs,args):
    time=source['time_s'];original=source['T_camera_gripper']
    valid=source['valid']&np.isfinite(original).all(axis=(1,2))
    ratio=source['pinch_ratio'].astype(float)
    aperture_valid=source['grasp_valid']&np.isfinite(ratio)
    open_raw=np.full(len(time),np.nan)
    open_raw[aperture_valid]=np.clip((ratio[aperture_valid]-refs[0])/(refs[1]-refs[0]),0,1)
    opened=smooth_scalar(time,open_raw,aperture_valid,args.sigma_s,args.max_gap_s)
    closure=1-opened
    pose=smooth_pose(time,original,valid,args.sigma_s,args.max_gap_s)
    quat,rpy,rpy_unwrapped=rotation_encodings(pose,valid,time,args.max_gap_s)
    _,rpy_raw,rpy_raw_unwrapped=rotation_encodings(original,valid,time,args.max_gap_s)
    n=len(time);relative=np.full_like(pose,np.nan)
    if valid.any():relative[valid]=np.linalg.inv(pose[np.flatnonzero(valid)[0]])@pose[valid]
    action_valid=valid&aperture_valid
    a7=np.full((n,7),np.nan);a10=np.full((n,10),np.nan)
    a7[action_valid]=np.c_[pose[action_valid,:3,3],rpy_unwrapped[action_valid],closure[action_valid]]
    a10[action_valid]=np.c_[pose[action_valid,:3,3],pose[action_valid,:3,:2].reshape(-1,6),closure[action_valid]]
    raw_step,raw_angle=step_values(original,valid);new_step,new_angle=step_values(pose,valid)
    dt=np.r_[np.nan,np.diff(time)]
    step_valid=valid & np.r_[False,valid[:-1]] & (dt>0) & (dt<=args.max_gap_s)
    raw_speed=np.full(n,np.nan);new_speed=np.full(n,np.nan)
    raw_angular_speed=np.full(n,np.nan);new_angular_speed=np.full(n,np.nan)
    raw_speed[step_valid]=raw_step[step_valid]/dt[step_valid]
    new_speed[step_valid]=new_step[step_valid]/dt[step_valid]
    raw_angular_speed[step_valid]=raw_angle[step_valid]/dt[step_valid]
    new_angular_speed[step_valid]=new_angle[step_valid]/dt[step_valid]
    displacement=np.linalg.norm(pose[:,:3,3]-original[:,:3,3],axis=1)
    rot_change=np.full(n,np.nan)
    rot_change[valid]=np.rad2deg(Rotation.from_matrix(original[valid,:3,:3].transpose(0,2,1)@pose[valid,:3,:3]).magnitude())
    data={k:source[k] for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s','camera_matrix')}
    data.update(T_camera_gripper=pose,T_camera_gripper_raw=original,T_first_gripper=relative,
        valid=valid,aperture_valid=aperture_valid,action_valid=action_valid,
        quaternion_xyzw=quat,rpy_xyz_rad=rpy,rpy_xyz_unwrapped_rad=rpy_unwrapped,
        rpy_raw_xyz_rad=rpy_raw,rpy_raw_xyz_unwrapped_rad=rpy_raw_unwrapped,
        gripper_open_fraction=opened,gripper_open_fraction_raw=open_raw,
        gripper_closure_fraction=closure,grasp_state_binary=source['grasp_state'],
        hand_pinch_distance_m=source['pinch_distance_m'],hand_pinch_ratio=ratio,
        action_camera_xyz_rpy_closure=a7,action_camera_10d_closure=a10,
        raw_position_source=source['position_source'],position_source=np.full(n,'offline_smoothed_model_assisted'),
        translation_step_raw_m=raw_step,translation_step_m=new_step,rotation_step_raw_deg=raw_angle,rotation_step_deg=new_angle,
        delta_time_s=dt,step_valid=step_valid,
        translation_speed_raw_m_s=raw_speed,translation_speed_m_s=new_speed,
        angular_speed_raw_deg_s=raw_angular_speed,angular_speed_deg_s=new_angular_speed,
        smoothing_translation_change_m=displacement,smoothing_rotation_change_deg=rot_change,
        camera_name=np.asarray('zed_left'),hand=np.asarray('right'),robot_base_calibrated=np.asarray(False))
    metadata=dict(episode=ep.name,frames=n,source_file='sapiens2_depth_fused_actions.npz',
        source_sha256=digest(ep/'sapiens2_depth_fused_actions.npz'),
        position_input='Sapiens2 2D + ZED depth correction of WiLoR virtual fingertip midpoint',
        rotation_input='WiLoR MCP/wrist frame; no aperture-dependent frame switch',
        aperture_source='WiLoR 3D thumb-index distance / wrist-to-middle-MCP palm length; no unreliable fingertip surface depth',
        opening_mapping='clip((pinch_ratio - observed_low)/(observed_high-observed_low),0,1), then temporal filter',
        observed_low=float(refs[0]),observed_high=float(refs[1]),
        reference_policy='Shared 5th and 95th percentiles across all valid input episodes; dataset-relative opening, not measured physical gripper endpoints',
        closure_convention='0=open, 1=closed, intermediate values retained; not probability/contact or calibrated robot jaw width',
        binary_role='Original grasp events retained only for comparison; they do not define new aperture or pose',
        validity='valid refers to pose; aperture_valid refers to opening; action_valid requires both. step_valid additionally requires two consecutive valid poses and 0 < dt <= max_gap_s',
        translation_filter='Time-domain normalized Gaussian average',
        rotation_filter='Time-domain Gaussian weighted quaternion chordal mean on SO(3), scipy Rotation.mean; never smooth Euler components',
        aperture_filter='Time-domain Gaussian weighted average of continuously mapped geometric opening',
        sigma_s=args.sigma_s,support_s=3*args.sigma_s,max_gap_s=args.max_gap_s,
        endpoint_policy='Truncated and renormalized weights; do not mirror, cross invalid frames or gaps exceeding max_gap_s',
        offline_future_frames_used=True,maximum_future_context_s=3*args.sigma_s,
        rotation_encoding='Matrix or sign-continuous XYZW quaternion recommended; unwrapped extrinsic xyz RPY is for export/inspection',
        action_7d_order=['x_m','y_m','z_m','roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad','closure_fraction'],
        action_10d_order=['x_m','y_m','z_m','R00','R01','R10','R11','R20','R21','closure_fraction'],
        coordinate_frame='ZED-left optical camera, metres; no camera motion compensation or robot-base/TCP calibration',
        accuracy_note='Offline smoothing changes the demonstrated motion and can round off fast genuine motion; lower steps are not evidence of better pose accuracy',
        robot_base_calibrated=False,actual_robot_commands_sent=False)
    switches=np.flatnonzero(np.diff(source['grasp_state'])!=0)+1
    events=[dict(frame_index=int(data['frame_index'][i]),time_s=float(time[i]),from_state=int(source['grasp_state'][i-1]),
        to_state=int(source['grasp_state'][i]),translation_raw_mm=raw_step[i]*1000,translation_new_mm=new_step[i]*1000,
        rotation_raw_deg=raw_angle[i],rotation_new_deg=new_angle[i],
        opening_raw_before_after=open_raw[i-1:i+1],opening_new_before_after=opened[i-1:i+1]) for i in switches]
    summary=dict(episode=ep.name,frames=n,events=events,
        raw_translation_step_mm=statistics(raw_step*1000),new_translation_step_mm=statistics(new_step*1000),
        raw_rotation_step_deg=statistics(raw_angle),new_rotation_step_deg=statistics(new_angle),
        raw_translation_speed_m_s=statistics(raw_speed),new_translation_speed_m_s=statistics(new_speed),
        raw_angular_speed_deg_s=statistics(raw_angular_speed),new_angular_speed_deg_s=statistics(new_angular_speed),
        largest_new_translation_step=dict(frame_index=int(data['frame_index'][np.nanargmax(new_step)]),
            dt_s=float(dt[np.nanargmax(new_step)]),raw_mm=float(raw_step[np.nanargmax(new_step)]*1000),
            new_mm=float(np.nanmax(new_step)*1000)),
        opening_max_step=float(np.nanmax(np.abs(np.diff(opened)))),
        smoothing_translation_change_mm=statistics(displacement*1000),smoothing_rotation_change_deg=statistics(rot_change))
    out=args.output_root/ep.name;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'robot_trajectory_continuous.npz',**data,metadata_json=np.asarray(json.dumps(metadata)))
    columns=['frame_index','zed_image_timestamp_ns','time_s','valid','aperture_valid','action_valid','x_m','y_m','z_m',
        'roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad','qx','qy','qz','qw',
        'gripper_open_fraction','gripper_closure_fraction','grasp_state_binary','raw_position_source']
    records=[]
    with (out/'robot_trajectory_continuous.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for i in range(n):
            row=plain([data['frame_index'][i],data['zed_image_timestamp_ns'][i],time[i],valid[i],aperture_valid[i],action_valid[i],
                *pose[i,:3,3],*rpy_unwrapped[i],*quat[i],opened[i],closure[i],source['grasp_state'][i],source['position_source'][i]])
            writer.writerow(row);records.append(dict(zip(columns,row)))
    write_json(out/'robot_trajectory_continuous.json',dict(metadata=metadata,frames=records))
    write_json(out/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--output-root',type=Path,default=ROOT/'new_data/sapiens2_continuous_gripper')
    parser.add_argument('--sigma-s',type=float,default=.10)
    parser.add_argument('--max-gap-s',type=float,default=.20)
    args=parser.parse_args()
    if not np.isfinite(args.sigma_s) or args.sigma_s<=0:parser.error('sigma-s must be positive')
    if not np.isfinite(args.max_gap_s) or args.max_gap_s<=0:parser.error('max-gap-s must be positive')
    eps=sorted(p.parent for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    if not eps:parser.error('No Sapiens2 model-assisted trajectory input')
    inputs=[load(ep/'sapiens2_depth_fused_actions.npz') for ep in eps]
    ratios=np.concatenate([d['pinch_ratio'][d['grasp_valid']&np.isfinite(d['pinch_ratio'])] for d in inputs])
    refs=np.percentile(ratios,[5,95])
    if refs[1]-refs[0]<1e-6:parser.error('Insufficient observed opening range')
    args.output_root.mkdir(parents=True,exist_ok=True)
    reports=[]
    for ep,source in zip(eps,inputs):
        report=build_episode(ep,source,refs,args);reports.append(report);print(json.dumps(plain(report)),flush=True)
    write_json(args.output_root/'summary.json',dict(episodes=reports,total_frames=sum(r['frames'] for r in reports),
        opening_reference_ratio=refs,gaussian_sigma_s=args.sigma_s))


if __name__=='__main__':main()
