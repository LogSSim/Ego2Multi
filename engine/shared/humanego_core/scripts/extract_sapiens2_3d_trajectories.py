#!/usr/bin/env python3
"""Export direct Sapiens2/ZED depth observations and separate assisted actions.

Direct observations use RGB keypoints, aligned optical-Z and intrinsics only.
The companion robot trajectory retains the existing WiLoR shape/orientation.
Missing surface depth stays missing; this exporter never drives a robot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = ['wrist'] + [f'{finger}_{joint}' for finger in ('thumb','index','middle','ring','pinky')
    for joint in (('cmc','mcp','ip','tip') if finger=='thumb' else ('mcp','pip','dip','tip'))]
POLICY = dict(patch_radius_px=3, min_valid_pixels=20, min_depth_m=.2, max_depth_m=3.,
    maximum_p90_p10_m=.04, thumb_tip_to_mcp_max_m=.10, index_tip_to_mcp_max_m=.12)


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def write_json(path,value):
    path.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sample_frame(depth,uv,valid_2d,K):
    n=len(uv);h,w=depth.shape
    xyz=np.full((n,3),np.nan);z_m=np.full(n,np.nan);center=np.full(n,np.nan)
    mad=np.full(n,np.nan);span=np.full(n,np.nan);count=np.zeros(n,np.int16)
    status=np.full(n,'invalid_2d',dtype='<U24')
    for j,(u,v) in enumerate(uv):
        if not valid_2d[j] or not np.isfinite([u,v]).all():continue
        x,y=np.rint([u,v]).astype(int)
        if 0<=x<w and 0<=y<h:
            value=float(depth[y,x])
            if np.isfinite(value) and .2<value<3.:center[j]=value
        if not (3<=x<w-3 and 3<=y<h-3):
            status[j]='image_border';continue
        patch=depth[y-3:y+4,x-3:x+4]
        values=patch[np.isfinite(patch)&(patch>.2)&(patch<3.)]
        count[j]=len(values)
        if len(values):
            span[j]=np.percentile(values,90)-np.percentile(values,10)
            mad[j]=np.median(np.abs(values-np.median(values)))
        if len(values)<20:
            status[j]='insufficient_depth';continue
        if span[j]>.04:
            status[j]='depth_discontinuity';continue
        z_m[j]=float(np.median(values))
        xyz[j]=[(u-K[0,2])*z_m[j]/K[0,0],(v-K[1,2])*z_m[j]/K[1,1],z_m[j]]
        status[j]='local_depth_pass'
    return dict(keypoints_depth_camera_m=xyz,depth_sample_m=z_m,depth_center_pixel_m=center,
        depth_sample_valid=status=='local_depth_pass',depth_sample_status=status,
        depth_patch_count=count,depth_patch_span_m=span,depth_patch_mad_m=mad)


def write_direct_csv(out,data):
    fields=['frame_index','zed_image_timestamp_ns','timestamp_unix_ns','time_s']
    fields += [f'{finger}_{key}' for finger in ('thumb','index') for key in
        ('u_px','v_px','score','depth_local_valid','geometry_valid','depth_status','x_m','y_m','z_m')]
    fields += ['pair_depth_local_valid','pair_geometry_valid','midpoint_x_m','midpoint_y_m','midpoint_z_m',
        'pinch_distance_m','palm_valid','palm_midpoint_x_m','palm_midpoint_y_m','palm_midpoint_z_m']
    with (out/'direct_depth_trajectory.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for i in range(len(data['frame_index'])):
            row=[data[k][i] for k in fields[:4]]
            for finger,j in (('thumb',4),('index',8)):
                row.extend([*data['keypoints_2d_px'][i,j],data['keypoint_scores'][i,j],
                    data['depth_sample_valid'][i,j],data[f'{finger}_geometry_valid'][i],
                    data['depth_sample_status'][i,j],*data[f'{finger}_tip_camera_m'][i]])
            row.extend([data['pair_valid'][i],data['pair_geometry_valid'][i],*data['midpoint_camera_m'][i],
                data['pinch_distance_m'][i],data['palm_valid'][i],*data['palm_midpoint_camera_m'][i]])
            writer.writerow(plain(row))
    with (out/'thumb_index_joints.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame_index','zed_image_timestamp_ns','time_s','joint_id','joint_name',
            'u_px','v_px','score','depth_local_valid','depth_status','x_m','y_m','z_m'])
        for i in range(len(data['frame_index'])):
            for j in range(9):
                writer.writerow(plain([data['frame_index'][i],data['zed_image_timestamp_ns'][i],data['time_s'][i],
                    j,JOINT_NAMES[j],*data['keypoints_2d_px'][i,j],data['keypoint_scores'][i,j],
                    data['depth_sample_valid'][i,j],data['depth_sample_status'][i,j],*data['keypoints_depth_camera_m'][i,j]]))


def export_assisted(ep,out,direct):
    source=ep/'sapiens2_depth_fused_actions.npz';data=load(source)
    for key in ('frame_index','zed_image_timestamp_ns','camera_matrix'):
        np.testing.assert_array_equal(data[key],direct[key])
    meta=json.loads(str(data['metadata_json']))
    meta.update(trajectory_kind='model_assisted_robot_trajectory',
        exported_source_file=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source.resolve()),
        exported_source_sha256=sha256(source),
        tip_positions_definition='WiLoR 3D finger shape translated by Sapiens2/ZED palm or fingertip depth correction; not direct per-fingertip depth',
        coordinates='ZED-left optical camera: X right, Y down, Z forward; metres',
        actual_robot_commands_sent=False)
    data['metadata_json']=np.asarray(json.dumps(meta,ensure_ascii=False))
    np.savez_compressed(out/'robot_trajectory.npz',**data)
    headers=['frame_index','zed_image_timestamp_ns','time_s','valid','depth_fused','position_source',
        'x_m','y_m','z_m','roll_rad','pitch_rad','yaw_rad','grasp',
        'qx','qy','qz','qw','gripper_open_fraction','thumb_assisted_x_m','thumb_assisted_y_m','thumb_assisted_z_m',
        'index_assisted_x_m','index_assisted_y_m','index_assisted_z_m']
    frames=[]
    with (out/'robot_trajectory.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(headers)
        for i in range(len(data['frame_index'])):
            row=[data['frame_index'][i],data['zed_image_timestamp_ns'][i],data['time_s'][i],data['valid'][i],
                data['fused_valid'][i],data['position_source'][i],*data['action_camera_xyz_rpy_grasp'][i],
                *data['quaternion_xyzw'][i],data['gripper_open_fraction'][i],
                *data['thumb_tip_camera_m'][i],*data['index_tip_camera_m'][i]]
            writer.writerow(plain(row));frames.append(dict(zip(headers,plain(row))))
    write_json(out/'robot_trajectory.json',dict(metadata=meta,frames=frames))
    return {s:int(np.sum(data['position_source']==s)) for s in ('tip_depth','palm_depth','wilor_fallback')}


def extract(ep,output_root):
    prediction=ep/'hand_pose_sapiens2.npz';p=load(prediction)
    capture=json.loads((ep/'metadata.json').read_text())['cameras']['zed']
    assert capture['left']['rectified'] and 'optical Z in meters' in capture['saved_depth']
    K=np.asarray(capture['left']['K']);np.testing.assert_array_equal(K,p['camera_matrix'])
    assert str(p['camera_name'])=='zed_left' and str(p['hand'])=='right'
    records=[json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    n=len(records);assert p['keypoints_2d_px'].shape==(n,21,2)
    np.testing.assert_array_equal(p['frame_index'],[r['index'] for r in records])
    np.testing.assert_array_equal(p['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
    assert np.all(np.diff(p['zed_image_timestamp_ns'])>0)
    samples=[]
    for i,r in enumerate(records):
        with np.load(ep/r['file'],allow_pickle=False) as raw:
            depth=raw['zed_depth_m'];assert depth.shape==raw['zed_left_rgb'].shape[:2]
        samples.append(sample_frame(depth,p['keypoints_2d_px'][i],p['keypoint_valid'][i],K))
    data={key:p[key].copy() for key in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','camera_matrix',
        'keypoints_2d_px','keypoint_scores','keypoint_valid')}
    data.update({key:np.stack([s[key] for s in samples]) for key in samples[0]})
    xyz=data['keypoints_depth_camera_m'];valid=data['depth_sample_valid']
    thumb=xyz[:,4];index=xyz[:,8];pair=valid[:,4]&valid[:,8]
    midpoint=np.full((n,3),np.nan);midpoint[pair]=(thumb[pair]+index[pair])/2
    distance=np.full(n,np.nan);distance[pair]=np.linalg.norm(index[pair]-thumb[pair],axis=1)
    palm_valid=valid[:,2]&valid[:,5]
    palm=np.full((n,3),np.nan);palm[palm_valid]=xyz[palm_valid][:,[2,5]].mean(axis=1)
    thumb_geometry=valid[:,4]&valid[:,2]&(np.linalg.norm(thumb-xyz[:,2],axis=1)<=.10)
    index_geometry=valid[:,8]&valid[:,5]&(np.linalg.norm(index-xyz[:,5],axis=1)<=.12)
    data.update(time_s=(p['zed_image_timestamp_ns']-p['zed_image_timestamp_ns'][0])/1e9,
        thumb_tip_camera_m=thumb,index_tip_camera_m=index,midpoint_camera_m=midpoint,pair_valid=pair,
        thumb_geometry_valid=thumb_geometry,index_geometry_valid=index_geometry,
        pair_geometry_valid=thumb_geometry&index_geometry,pinch_distance_m=distance,
        palm_midpoint_camera_m=palm,palm_valid=palm_valid,camera_name=np.asarray('zed_left'),hand=np.asarray('right'))
    metadata=dict(episode=ep.name,frames=n,trajectory_kind='direct_surface_depth_observations',
        position_source='Sapiens2-1B independent 2D + aligned ZED depth + camera intrinsics; no WiLoR 3D input',
        model_metadata=json.loads(str(p['metadata_json'])),joint_names=JOINT_NAMES,
        coordinate_frame='ZED-left optical camera; X right, Y down, Z forward; metres',
        world_or_robot_base_calibrated=False,depth_policy=POLICY,
        depth_valid_semantics='Local depth patch passed numerical quality checks only; surface can still belong to background or an occluding object',
        geometry_valid_semantics='Additional loose tip-to-MCP length heuristic; not proof of anatomical correctness or visibility; raw observations remain saved',
        palm_midpoint_definition='Mean of directly backprojected thumb MCP (2) and index MCP (5); not fingertip midpoint',
        missing_values='NaN in NPZ, blank in CSV, null in JSON; no interpolation or forward fill',
        temporal_smoothing=False,actual_robot_commands_sent=False,
        source_files_sha256={name:sha256(ep/name) for name in ('hand_pose_sapiens2.npz','metadata.json','frames.jsonl')})
    out=output_root/ep.name;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'direct_depth_trajectory.npz',**data,metadata_json=np.asarray(json.dumps(metadata,ensure_ascii=False)))
    write_direct_csv(out,data)
    frame_keys=('frame_index','zed_image_timestamp_ns','timestamp_unix_ns','time_s','keypoints_2d_px','keypoint_scores',
        'depth_sample_m','depth_sample_valid','depth_sample_status','keypoints_depth_camera_m',
        'thumb_tip_camera_m','index_tip_camera_m','midpoint_camera_m','pair_valid','thumb_geometry_valid',
        'index_geometry_valid','pair_geometry_valid','pinch_distance_m','palm_midpoint_camera_m','palm_valid')
    write_json(out/'direct_depth_trajectory.json',dict(metadata=metadata,
        frames=[{key:data[key][i] for key in frame_keys} for i in range(n)]))
    assisted=export_assisted(ep,out,data)
    report=dict(episode=ep.name,frames=n,duration_s=float(data['time_s'][-1]),
        thumb_local_depth_frames=int(valid[:,4].sum()),index_local_depth_frames=int(valid[:,8].sum()),
        pair_local_depth_frames=int(pair.sum()),thumb_geometry_frames=int(thumb_geometry.sum()),
        index_geometry_frames=int(index_geometry.sum()),pair_geometry_frames=int((thumb_geometry&index_geometry).sum()),
        palm_midpoint_frames=int(palm_valid.sum()),robot_trajectory_frames=n,robot_position_sources=assisted)
    write_json(out/'summary.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--output-root',type=Path,default=ROOT/'new_data/sapiens2_3d_trajectories')
    args=parser.parse_args()
    episodes=sorted(p.parent for p in args.data_root.glob('episode_*/hand_pose_sapiens2.npz'))
    if not episodes:raise FileNotFoundError('No completed Sapiens2 predictions')
    args.output_root.mkdir(parents=True,exist_ok=True)
    reports=[]
    for ep in episodes:
        report=extract(ep,args.output_root);reports.append(report);print(json.dumps(report),flush=True)
    write_json(args.output_root/'summary.json',dict(episodes=reports,total_frames=sum(r['frames'] for r in reports)))


if __name__=='__main__':main()
