#!/usr/bin/env python3
"""Extract conservative visible-surface RGB-D observations; not joint-center truth."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
JOINT_NAMES=['wrist','thumb_cmc','thumb_mcp','thumb_ip','thumb_tip',
             'index_mcp','index_pip','index_dip','index_tip',
             'middle_mcp','middle_pip','middle_dip','middle_tip',
             'ring_mcp','ring_pip','ring_dip','ring_tip',
             'pinky_mcp','pinky_pip','pinky_dip','pinky_tip']
CHAINS=[[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]]
EDGES=[(a,b) for chain in CHAINS for a,b in zip(chain[:-1],chain[1:])]
CONFIG=dict(depth_range_m=[.2,3.],patch_radius_px=3,raw_min_valid_pixels=20,
            raw_p90_p10_max_m=.04,conservative_p90_p10_max_m=.020,
            conservative_mad_max_m=.006,patch3_min_valid_pixels=3,
            patch3_min_when_center_invalid=5,patch3_to_patch7_max_m=.008,
            center_to_patch7_max_m=.015,normal_radius_px=6,
            normal_chain_tube_radius_px=5.,normal_depth_band_m=.015,
            normal_min_points=15,normal_trim_residual_m=.003,
            normal_max_rmse_m=.003,normal_max_eigenvalue_ratio=.1,
            normal_min_second_axis_std_m=.001,normal_min_incidence=.2)


def valid_depth(a):
    return np.isfinite(a)&(a>.2)&(a<3.)


def backproject(uv,z,K):
    uv=np.asarray(uv,float);z=np.asarray(z,float)
    return np.column_stack(((uv[...,0]-K[0,2])*z/K[0,0],
                            (uv[...,1]-K[1,2])*z/K[1,1],z))


def segment_distance(p,a,b):
    v=b-a;t=np.clip(((p-a)*v).sum(1)/max(float(v@v),1e-8),0,1)
    return np.linalg.norm(p-(a+t[:,None]*v),axis=1)


def surface_normal(depth,uv,j,observed_z,K,keypoint_valid):
    x,y=np.rint(uv[j]).astype(int);h,w=depth.shape;r=CONFIG['normal_radius_px']
    xx,yy=np.meshgrid(np.arange(max(0,x-r),min(w,x+r+1)),np.arange(max(0,y-r),min(h,y+r+1)))
    pixels=np.column_stack((xx.ravel(),yy.ravel()));z=depth[yy,xx].ravel()
    good=valid_depth(z)&(np.abs(z-observed_z)<=CONFIG['normal_depth_band_m'])
    # Chain tubes are geometric proposal masks only; they are not a hand segmentation.
    tube=np.linalg.norm(pixels-uv[j],axis=1)<=CONFIG['normal_chain_tube_radius_px']
    for a,b in EDGES:
        if j in (a,b) and keypoint_valid[a] and keypoint_valid[b] and np.isfinite(uv[[a,b]]).all():
            tube|=segment_distance(pixels,uv[a],uv[b])<=CONFIG['normal_chain_tube_radius_px']
    points=backproject(pixels[good&tube],z[good&tube],K)
    npoints=len(points)
    if npoints<CONFIG['normal_min_points']:
        return np.full(3,np.nan),False,npoints,np.nan,np.nan,0.
    for _ in range(2):
        center=points.mean(0);cov=(points-center).T@(points-center)/len(points)
        eig,vec=np.linalg.eigh(cov);normal=vec[:,0]
        residual=np.abs((points-center)@normal)
        keep=residual<=CONFIG['normal_trim_residual_m']
        if keep.all() or keep.sum()<CONFIG['normal_min_points']:break
        points=points[keep]
    center=points.mean(0);cov=(points-center).T@(points-center)/len(points)
    eig,vec=np.linalg.eigh(cov);normal=vec[:,0]
    if normal@center>0:normal=-normal
    rmse=float(np.sqrt(max(0.,eig[0])))
    ratio=float(max(0.,eig[0])/max(float(eig[1]),1e-12))
    incidence=float(-normal@center/np.linalg.norm(center))
    ok=(len(points)>=CONFIG['normal_min_points'] and rmse<=CONFIG['normal_max_rmse_m']
        and ratio<=CONFIG['normal_max_eigenvalue_ratio']
        and eig[1]>=CONFIG['normal_min_second_axis_std_m']**2
        and incidence>=CONFIG['normal_min_incidence'])
    stability=float(np.clip((1-ratio/.1)*np.exp(-rmse/.003)*min(1.,len(points)/40.)*incidence,0,1)) if ok else 0.
    return normal,bool(ok),len(points),rmse,ratio,stability


def extract(ep,data_root,out_root):
    source=ep/'hand_pose_sapiens2.npz'
    with np.load(source) as z:
        keep=['frame_index','timestamp_unix_ns','zed_image_timestamp_ns','camera_matrix',
              'keypoints_2d_px','keypoint_scores','keypoint_valid']
        d={k:z[k].copy() for k in keep}
    n=len(d['frame_index']);shape=(n,21);K=d['camera_matrix']
    arrays={name:np.full(shape,np.nan) for name in [
        'depth_patch_mad_m','depth_span_m','depth_sample_m','raw_depth_sample_m',
        'depth_center_m','depth_patch3_m','depth_patch3_to_patch7_difference_m',
        'depth_center_to_patch7_difference_m','normal_plane_rmse_m','normal_eigenvalue_ratio']}
    arrays.update({name:np.zeros(shape,bool) for name in [
        'raw_depth_rule_pass','raw_depth_sample_valid','depth_sample_valid','depth_center_valid','normal_valid']})
    arrays.update({name:np.zeros(shape,np.int16) for name in [
        'depth_valid_count','depth_patch3_valid_count','normal_support_count']})
    arrays.update({name:np.zeros(shape,np.float32) for name in ['observation_confidence','normal_stability']})
    arrays.update({name:np.full((n,21,3),np.nan) for name in [
        'depth_surface_camera_m','raw_depth_surface_camera_m','normal_camera']})
    # Rejection flags are additive, so all causes remain inspectable.
    reject=np.zeros(shape,np.uint16)
    for i,frame in enumerate(d['frame_index']):
        path=data_root/'raw/policy_data'/ep.name/'frames'/f'{int(frame):06d}.npz'
        with np.load(path) as z:depth=z['zed_depth_m']
        h,w=depth.shape
        for j,uv in enumerate(d['keypoints_2d_px'][i]):
            if not d['keypoint_valid'][i,j]:reject[i,j]|=1
            if not np.isfinite(uv).all():reject[i,j]|=2;continue
            x,y=np.rint(uv).astype(int)
            if not (3<=x<w-3 and 3<=y<h-3):reject[i,j]|=2;continue
            patch=depth[y-3:y+4,x-3:x+4];v7=patch[valid_depth(patch)]
            p3=depth[y-1:y+2,x-1:x+2];v3=p3[valid_depth(p3)]
            arrays['depth_valid_count'][i,j]=len(v7);arrays['depth_patch3_valid_count'][i,j]=len(v3)
            if len(v7):
                z7=float(np.median(v7));span=float(np.percentile(v7,90)-np.percentile(v7,10))
                mad=float(np.median(np.abs(v7-z7)))
                arrays['raw_depth_sample_m'][i,j]=z7
                arrays['depth_span_m'][i,j]=span;arrays['depth_patch_mad_m'][i,j]=mad
                arrays['raw_depth_surface_camera_m'][i,j]=backproject(uv[None],np.array([z7]),K)[0]
            else:z7=span=mad=np.nan
            center=float(depth[y,x]);cv=bool(valid_depth(np.asarray(center)))
            arrays['depth_center_valid'][i,j]=cv
            if cv:arrays['depth_center_m'][i,j]=center
            if len(v3):arrays['depth_patch3_m'][i,j]=float(np.median(v3))
            delta3=abs(float(np.median(v3))-z7) if len(v3) and len(v7) else np.nan
            deltac=abs(center-z7) if cv and len(v7) else np.nan
            arrays['depth_patch3_to_patch7_difference_m'][i,j]=delta3
            arrays['depth_center_to_patch7_difference_m'][i,j]=deltac
            raw=len(v7)>=20 and span<=.04
            arrays['raw_depth_rule_pass'][i,j]=raw
            arrays['raw_depth_sample_valid'][i,j]=raw and bool(d['keypoint_valid'][i,j])
            if not raw:reject[i,j]|=4
            if len(v7) and (span>.020 or mad>.006):reject[i,j]|=8
            if len(v3)<3 or not np.isfinite(delta3) or delta3>.008:reject[i,j]|=16
            if cv and deltac>.015:reject[i,j]|=32
            if not cv and len(v3)<5:reject[i,j]|=64
            accepted=reject[i,j]==0
            arrays['depth_sample_valid'][i,j]=accepted
            if accepted:
                arrays['depth_surface_camera_m'][i,j]=arrays['raw_depth_surface_camera_m'][i,j]
                arrays['depth_sample_m'][i,j]=z7
                arrays['observation_confidence'][i,j]=min(1.,len(v7)/49.)*np.exp(-mad/.006)*np.exp(-delta3/.008)
                normal,ok,count,rmse,ratio,stability=surface_normal(depth,d['keypoints_2d_px'][i],j,z7,K,d['keypoint_valid'][i])
                arrays['normal_camera'][i,j]=normal;arrays['normal_valid'][i,j]=ok
                arrays['normal_support_count'][i,j]=count;arrays['normal_plane_rmse_m'][i,j]=rmse
                arrays['normal_eigenvalue_ratio'][i,j]=ratio;arrays['normal_stability'][i,j]=stability
    out=out_root/'episodes'/ep.name;out.mkdir(parents=True,exist_ok=True)
    meta=dict(episode=ep.name,frames=n,joint_order='standard21',joint_names=JOINT_NAMES,
              config=CONFIG,coordinate_system='rectified ZED-left optical: X right, Y down, Z forward; metres',
              surface_semantics='Backprojected visible depth surface, NOT anatomical joint center or reliable skin identity',
              normal_semantics='Local point-cloud plane normal oriented toward camera; valid only when normal_valid',
              normal_use='An assumed interior joint offset would be surface - radius * normal; no radius is applied in these observations',
              chain_mask='Only incident 2D skeleton segments with 5px tubes, plus central 5px disk; not semantic segmentation',
              rejection_bits={'1':'2D invalid','2':'UV invalid or 7x7 outside image','4':'original 7x7 rule failed',
                              '8':'7x7 span>20mm or MAD>6mm','16':'3x3 insufficient or median differs from 7x7>8mm',
                              '32':'center differs from 7x7>15mm','64':'center missing and fewer than 5/9 valid 3x3 pixels'},
              raw_semantics='raw_depth_surface_camera_m stores available unfiltered 7x7 medians; use raw_depth_rule_pass/raw_depth_sample_valid flags before use',
              input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_2d=str(source),
              limits=['A coherent depth patch can belong to object/background; hand/object labels are unavailable.',
                      'Local normals from stereo may be noisy or biased; normal_valid is a geometric stability gate only.',
                      'No bone length, hand scale, radius, articulation, translation, robot calibration, or trajectory is optimized here.'])
    np.savez_compressed(out/'multijoint_depth_observations.npz',**d,**arrays,
                        depth_rejection_flags=reject,joint_names=np.asarray(JOINT_NAMES),
                        metadata_json=np.asarray(json.dumps(meta)))
    closed=np.load(ep/'sapiens2_depth_fused_actions.npz')['grasp_state']
    changes=np.flatnonzero(closed[1:]!=closed[:-1])+1
    close=int(next(t for t in changes if closed[t]==1))
    summary=dict(meta,close_frame=close,scopes={})
    for scope,mask in {'all':np.ones(n,bool),'close_pm5':abs(np.arange(n)-close)<=5}.items():
        summary['scopes'][scope]=dict(frames=int(mask.sum()),joints={name:dict(
            raw_rule_pass=int(arrays['raw_depth_rule_pass'][mask,j].sum()),
            raw_2d_and_depth_pass=int(arrays['raw_depth_sample_valid'][mask,j].sum()),
            conservative_depth_pass=int(arrays['depth_sample_valid'][mask,j].sum()),
            normal_valid=int(arrays['normal_valid'][mask,j].sum())) for j,name in enumerate(JOINT_NAMES)})
    (out/'observation_report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(ep.name,'done',n,'frames;', 'valid',int(arrays['depth_sample_valid'].sum()),
          'normals',int(arrays['normal_valid'].sum()),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'our_data/20261023')
    parser.add_argument('--output-root',type=Path,default=ROOT/'our_data/20261023/multijoint_rgbd')
    args=parser.parse_args();args.output_root.mkdir(parents=True,exist_ok=True)
    eps=sorted((args.data_root/'work_v6/episodes').glob('episode_*'))
    reports=[extract(ep,args.data_root,args.output_root) for ep in eps]
    report=dict(episodes=reports,total_frames=sum(r['frames'] for r in reports),
                method='Conservative multi-joint visible-surface observations, no pose optimization')
    (args.output_root/'observation_report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
