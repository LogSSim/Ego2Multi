#!/usr/bin/env python3
"""Compare directly sampled 2D fingertip-midpoint depth with existing fusion.

Position is the only variable: the saved WiLoR rotation and continuous opening
are identical for all alternatives. Depth validity is numerical, not evidence
of a hand/contact surface. Missing samples remain missing, without fallback.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from extract_sapiens2_3d_trajectories import sample_frame
from make_continuous_gripper_trajectories import load, plain, smooth_scalar, statistics, write_json

ROOT=Path(__file__).resolve().parents[1]
METHODS=('baseline','center','patch')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def unproject(uv,z,K):
    return np.c_[(uv[:,0]-K[0,2])*z/K[0,0],(uv[:,1]-K[1,2])*z/K[1,1],z]


def pose_at(rotation,xyz):
    T=np.repeat(np.eye(4)[None],len(xyz),axis=0)
    T[:,:3,:3]=rotation;T[:,:3,3]=xyz
    return T


def motion(xyz,valid,time,max_gap):
    dt=np.r_[np.nan,np.diff(time)]
    ok=valid&np.r_[False,valid[:-1]]&(dt>0)&(dt<=max_gap)
    steps=np.full(len(time),np.nan);speed=steps.copy()
    steps[ok]=np.linalg.norm(xyz[ok]-xyz[np.flatnonzero(ok)-1],axis=1)
    speed[ok]=steps[ok]/dt[ok]
    return steps,speed,ok


def extract(ep,args):
    pred=load(ep/'hand_pose_sapiens2.npz')
    baseline=load(ep/'sapiens2_depth_fused_actions.npz')
    common_path=args.model_root/ep.name/'wilor_raw.npz'
    common=load(common_path)
    capture=json.loads((ep/'metadata.json').read_text())['cameras']['zed']
    if not capture['left']['rectified'] or 'optical Z in meters' not in capture['saved_depth']:
        raise ValueError('Expected aligned rectified ZED optical depth in metres')
    K=pred['camera_matrix'];n=len(pred['frame_index'])
    for data in (baseline,common):
        for k in ('frame_index','zed_image_timestamp_ns','camera_matrix'):
            np.testing.assert_array_equal(pred[k],data[k])
    np.testing.assert_array_equal(K,capture['left']['K'])
    np.testing.assert_array_equal(baseline['T_camera_gripper'][:,:3,3],common['position_camera_m'])
    records=[json.loads(line) for line in (ep/'frames.jsonl').read_text().splitlines() if line.strip()]
    np.testing.assert_array_equal(pred['frame_index'],[r['index'] for r in records])
    np.testing.assert_array_equal(pred['zed_image_timestamp_ns'],[r['zed']['image_timestamp_ns'] for r in records])
    thumb=pred['keypoints_2d_px'][:,4];index=pred['keypoints_2d_px'][:,8]
    uv=(thumb+index)/2
    uv_valid=pred['keypoint_valid'][:,[4,8]].all(axis=1)&np.isfinite(uv).all(axis=1)
    anchors=[0,2,5,9]  # wrist, thumb MCP, index MCP, middle MCP
    sampled=[];depth_hashes=[]
    for i,record in enumerate(records):
        with np.load(ep/record['file'],allow_pickle=False) as raw:
            depth=raw['zed_depth_m']
            if depth.shape!=raw['zed_left_rgb'].shape[:2]:raise ValueError('Depth/RGB shape mismatch')
        sample_uv=np.vstack([uv[i],pred['keypoints_2d_px'][i,anchors]])
        valid_2d=np.r_[uv_valid[i],pred['keypoint_valid'][i,anchors]]
        sampled.append(sample_frame(depth,sample_uv,valid_2d,K))
        depth_hashes.append(hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest())
    sampled={k:np.stack([s[k] for s in sampled]) for k in sampled[0]}
    center_z=sampled['depth_center_pixel_m'][:,0]
    center_xyz=unproject(uv,center_z,K)
    center_valid=uv_valid&np.isfinite(center_xyz).all(axis=1)
    patch_xyz=sampled['keypoints_depth_camera_m'][:,0]
    patch_valid=sampled['depth_sample_valid'][:,0]
    rotation=common['T_camera_gripper'][:,:3,:3].copy()
    time=common['time_s'];rotation_valid=common['rotation_valid']
    open_fraction=common['gripper_open_fraction'].copy()
    pbaseline=common['position_camera_m'].copy();valid_baseline=common['position_valid']
    palm_z=np.full(n,np.nan)
    for i in range(n):
        vals=sampled['depth_sample_m'][i,1:]
        vals=vals[np.isfinite(vals)]
        if len(vals)>=2:palm_z[i]=np.median(vals)
    data={k:pred[k].copy() for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','camera_matrix')}
    data.update(time_s=time,uv_midpoint_px=uv,uv_thumb_px=thumb,uv_index_px=index,midpoint_2d_valid=uv_valid,
        midpoint_2d_score=np.min(pred['keypoint_scores'][:,[4,8]],axis=1),
        center_depth_m=center_z,patch_depth_m=sampled['depth_sample_m'][:,0],
        center_status=np.where(center_valid,'center_depth_pass',np.where(uv_valid,'invalid_center_depth','invalid_2d')),
        patch_status=sampled['depth_sample_status'][:,0],patch_count=sampled['depth_patch_count'][:,0],
        patch_span_m=sampled['depth_patch_span_m'][:,0],patch_mad_m=sampled['depth_patch_mad_m'][:,0],
        palm_reference_depth_m=palm_z,palm_anchor_depth_m=sampled['depth_sample_m'][:,1:],
        orientation_matrix=rotation,rotation_valid=rotation_valid,
        gripper_open_fraction=open_fraction,gripper_closure_fraction=1-open_fraction,
        aperture_valid=common['aperture_valid'],baseline_position_source=baseline['position_source'],
        camera_name=np.asarray('zed_left'),hand=np.asarray('right'),robot_base_calibrated=np.asarray(False),
        source_frame_file=np.asarray([r['file'] for r in records]),source_depth_array_sha256=np.asarray(depth_hashes))
    methods={}
    for name,xyz,valid in [('baseline',pbaseline,valid_baseline),('center',center_xyz,center_valid),('patch',patch_xyz,patch_valid)]:
        smoothed=np.stack([smooth_scalar(time,xyz[:,j],valid,args.sigma_s,args.max_gap_s) for j in range(3)],axis=1)
        steps,speed,step_valid=motion(xyz,valid,time,args.max_gap_s)
        smooth_steps,smooth_speed,_=motion(smoothed,valid,time,args.max_gap_s)
        data.update({f'{name}_xyz_m':xyz,f'{name}_valid':valid,f'{name}_xyz_smoothed_m':smoothed,
            f'{name}_step_m':steps,f'{name}_speed_m_s':speed,f'{name}_step_valid':step_valid,
            f'{name}_step_smoothed_m':smooth_steps,f'{name}_speed_smoothed_m_s':smooth_speed,
            f'T_camera_gripper_{name}':pose_at(rotation,xyz),
            f'T_camera_gripper_{name}_smoothed_position':pose_at(rotation,smoothed),
            f'{name}_action_valid':valid&rotation_valid&common['aperture_valid']})
        delta=np.linalg.norm(xyz-pbaseline,axis=1);delta_z=xyz[:,2]-pbaseline[:,2]
        methods[name]=dict(local_depth_valid_frames=int(valid.sum()),invalid_frames=pred['frame_index'][~valid],
            adjacent_step_mm=statistics(steps*1000),speed_m_s=statistics(speed),
            smoothed_step_mm=statistics(smooth_steps*1000),
            difference_from_fusion_mm=statistics(delta*1000),
            z_signed_difference_from_fusion_m=statistics(delta_z),
            abs_z_difference_over_5cm_frames=int(np.sum(valid&valid_baseline&(np.abs(delta_z)>.05))),
            abs_z_difference_from_palm_over_5cm_frames=int(np.sum(valid&np.isfinite(palm_z)&(np.abs(xyz[:,2]-palm_z)>.05))))
    metadata=dict(episode=ep.name,frames=n,position_experiment='Sapiens2 fingertip 2D midpoint -> aligned ZED optical-Z -> intrinsics backprojection',
        midpoint_definition='(standard21 thumb_tip[4] + index_tip[8])/2 in pixel coordinates; not mean of independently backprojected 3D fingertips',
        pixel_policy='np.rint midpoint to integer center pixel for depth sampling; use original subpixel midpoint in XYZ backprojection',
        projection_formula='XYZ=[(u-cx)*Z/fx,(v-cy)*Z/fy,Z]',
        center_policy='single rounded pixel; finite and 0.2<Z<3m; both tip 2D validity flags required',
        patch_policy='full 7x7 centred patch; no border truncation; >=20 finite 0.2<Z<3m samples; p90-p10<=0.04m; median Z',
        validity_note='Numerical sample validity only; midpoint can hit background/object surface rather than hand or desired grasp center',
        fallback_policy='none; no fused XYZ substitution, interpolation or forward filling',
        baseline_policy='current Sapiens2/depth-assisted WiLoR midpoint fusion, unchanged raw XYZ',
        rotation_and_opening='identical saved wilor_raw R and continuous opening for all methods; no rotation/opening smoothing in this experiment',
        position_smoothing='Additional saved XYZ candidates only: offline Gaussian sigma=100ms +/-300ms; does not cross invalid samples or >0.2s gaps; not shown in raw comparison video',
        sigma_s=args.sigma_s,max_gap_s=args.max_gap_s,support_s=3*args.sigma_s,
        palm_reference='Median optical Z from at least two numerically valid wrist/thumbMCP/indexMCP/middleMCP patches; diagnostic surface reference only',
        coordinate_frame='ZED left optical camera XYZ metres; no robot base/TCP calibration',
        robot_base_calibrated=False,actual_robot_commands_sent=False,
        evaluation_limit='Differences, support rate and step size are diagnostic comparisons, not ground-truth errors or accuracy',
        source_sha256={name:sha(ep/name) for name in ('hand_pose_sapiens2.npz','sapiens2_depth_fused_actions.npz','metadata.json','frames.jsonl')},
        common_orientation_opening_file=str(common_path.relative_to(ROOT)) if common_path.is_relative_to(ROOT) else str(common_path),
        common_orientation_opening_sha256=sha(common_path))
    out=args.output_root/ep.name;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'midpoint_depth_comparison.npz',**data,metadata_json=np.asarray(json.dumps(metadata)))
    fields=['frame_index','zed_image_timestamp_ns','time_s','midpoint_u_px','midpoint_v_px','midpoint_2d_valid',
        'center_depth_m','patch_depth_m','patch_status','patch_count','patch_span_m','palm_reference_depth_m']
    for method in METHODS:
        fields += [f'{method}_valid',f'{method}_x_m',f'{method}_y_m',f'{method}_z_m',f'{method}_step_m',f'{method}_action_valid']
    records_json=[]
    with (out/'midpoint_depth_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for i in range(n):
            row=plain([data['frame_index'][i],data['zed_image_timestamp_ns'][i],time[i],*uv[i],uv_valid[i],
                center_z[i],data['patch_depth_m'][i],data['patch_status'][i],data['patch_count'][i],data['patch_span_m'][i],palm_z[i]]+
                [value for method in METHODS for value in [data[f'{method}_valid'][i],*data[f'{method}_xyz_m'][i],data[f'{method}_step_m'][i],data[f'{method}_action_valid'][i]]])
            writer.writerow(row);record=dict(zip(fields,row));record['zed_image_timestamp_ns']=str(int(data['zed_image_timestamp_ns'][i]));records_json.append(record)
    write_json(out/'midpoint_depth_comparison.json',dict(metadata=metadata,frames=records_json))
    report=dict(episode=ep.name,frames=n,midpoint_2d_valid_frames=int(uv_valid.sum()),
        patch_status_counts={s:int(np.sum(data['patch_status']==s)) for s in np.unique(data['patch_status'])},methods=methods)
    write_json(out/'summary.json',report)
    print(json.dumps(plain(report)),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    p.add_argument('--model-root',type=Path,default=ROOT/'new_data/model_gripper_comparison')
    p.add_argument('--output-root',type=Path,default=ROOT/'new_data/midpoint_depth_comparison')
    p.add_argument('--sigma-s',type=float,default=.1)
    p.add_argument('--max-gap-s',type=float,default=.2)
    args=p.parse_args()
    if not np.isfinite(args.sigma_s) or args.sigma_s<=0:p.error('sigma-s must be positive')
    if not np.isfinite(args.max_gap_s) or args.max_gap_s<=0:p.error('max-gap-s must be positive')
    eps=sorted(f.parent for f in args.data_root.glob('episode_*/hand_pose_sapiens2.npz'))
    if not eps:p.error('No Sapiens2 input')
    args.output_root.mkdir(parents=True,exist_ok=True)
    reports=[extract(ep,args) for ep in eps]
    write_json(args.output_root/'summary.json',dict(total_frames=sum(r['frames'] for r in reports),episodes=reports))


if __name__=='__main__':main()
