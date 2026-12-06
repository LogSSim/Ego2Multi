#!/usr/bin/env python3
"""Evaluate independent 2D hand predictions with the existing ZED-depth policy.

Keeps WiLoR shape, orientation and grasp; replaces only depth sampling pixels.
Writes separate actions. Model scores are not calibrated visibility probabilities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hand_selection import operation_hand

from convert_wilor_to_robot_actions import actions, continuous_quaternions, safe_json
from fuse_wilor_zed_depth_actions import sample_depth, anchor_offset, TIP_AGREEMENT_M

ROOT = Path(__file__).resolve().parents[1]
STANDARD_TO_MPS = [4,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19]


def to_mps(uv, scores, valid):
    n = len(uv)
    points = np.full((n,21,2),np.nan)
    confidence = np.full((n,21),np.nan)
    present = np.zeros((n,21),bool)
    points[:,:20] = uv[:,STANDARD_TO_MPS]
    confidence[:,:20] = scores[:,STANDARD_TO_MPS]
    present[:,:20] = valid[:,STANDARD_TO_MPS]
    points[:,20] = uv[:,[0,5,9]].mean(axis=1)
    confidence[:,20] = scores[:,[0,5,9]].min(axis=1)
    present[:,20] = valid[:,[0,5,9]].all(axis=1)
    present &= np.isfinite(points).all(axis=2) & np.isfinite(confidence)
    return points, confidence, present


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def fuse(ep, model):
    prediction_path=ep/f'hand_pose_{model}.npz'
    prediction=load(prediction_path)
    old=load(ep/'wilor_robot_actions.npz')
    wilor=load(ep/'hand_pose_wilor_official.npz')
    for key in ('frame_index','zed_image_timestamp_ns','camera_matrix'):
        np.testing.assert_array_equal(prediction[key],old[key])
    hand, slot = operation_hand(wilor)
    assert str(prediction['hand'])==str(old['hand'])==hand and str(prediction['camera_name'])=='zed_left'
    n=len(old['frame_index'])
    assert prediction['keypoints_2d_px'].shape==(n,21,2)
    assert prediction['keypoint_scores'].shape==prediction['keypoint_valid'].shape==(n,21)
    uv,score,uv_valid=to_mps(prediction['keypoints_2d_px'],prediction['keypoint_scores'],prediction['keypoint_valid'])
    sampling_uv=uv.copy();sampling_uv[~uv_valid]=np.nan
    original=old['T_camera_gripper'].copy()
    pose=original.copy(); valid=old['valid'].copy()
    xyz=wilor['keypoints_camera_m'][:,slot].astype(float)
    K=old['camera_matrix']
    z_values=np.full((n,21),np.nan); depth_points=np.full((n,21,3),np.nan)
    depth_valid=np.zeros((n,21),bool); mad=np.full((n,21),np.nan)
    inlier=np.zeros((n,21),bool)
    offsets=np.full((n,3),np.nan);offsets[valid]=0
    sources=np.full(n,'wilor_fallback',dtype='<U14')
    records=[json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    assert len(records)==n
    for i,r in enumerate(records):
        assert r['index']==int(old['frame_index'][i])
        assert r['zed']['image_timestamp_ns']==int(old['zed_image_timestamp_ns'][i])
        if not valid[i]:continue
        with np.load(ep/r['file'],allow_pickle=False) as z:depth=z['zed_depth_m']
        z_values[i],depth_points[i],depth_valid[i],mad[i]=sample_depth(depth,sampling_uv[i],K)
        correction,inlier[i]=anchor_offset(depth_points[i],depth_valid[i],xyz[i])
        if correction is None:continue
        tip=all(depth_valid[i,j] and np.linalg.norm(depth_points[i,j]-xyz[i,j]-correction)<=TIP_AGREEMENT_M for j in (0,1))
        position=depth_points[i,:2].mean(axis=0) if tip else original[i,:3,3]+correction
        pose[i,:3,3]=position;offsets[i]=position-original[i,:3,3]
        sources[i]='tip_depth' if tip else 'palm_depth'
    fused_valid=valid&(sources!='wilor_fallback')
    relative=np.full_like(pose,np.nan)
    if valid.any():relative[valid]=np.linalg.inv(pose[np.flatnonzero(valid)[0]])@pose[valid]
    action10,action7=actions(pose,old['grasp_state'],valid)
    rel10,rel7=actions(relative,old['grasp_state'],valid)
    data={k:v for k,v in old.items() if k!='metadata_json'}
    data.update(T_camera_gripper=pose,T_camera_gripper_wilor=original,
        keypoints_input_mps_px=uv,keypoint_input_scores=score,keypoint_input_valid=uv_valid,
        keypoints_fused_camera_m=xyz+offsets[:,None,:],keypoints_wilor_camera_m=xyz,
        thumb_tip_camera_m=xyz[:,0]+offsets,index_tip_camera_m=xyz[:,1]+offsets,
        thumb_tip_camera_m_wilor=xyz[:,0],index_tip_camera_m_wilor=xyz[:,1],
        T_first_gripper=relative,action_camera_10d=action10,action_camera_xyz_rpy_grasp=action7,
        relative_first_action_10d=rel10,relative_first_xyz_rpy_grasp=rel7,
        quaternion_xyzw=continuous_quaternions(pose,valid),
        depth_sample_m=z_values,keypoints_depth_camera_m=depth_points,
        depth_sample_valid=depth_valid,depth_patch_mad_m=mad,anchor_inlier=inlier,
        depth_support_count=inlier.sum(axis=1).astype(np.int16),translation_offset_m=offsets,
        position_source=sources,fused_valid=fused_valid)
    model_meta=json.loads(str(prediction['metadata_json']))
    counts={s:int(np.sum(sources==s)) for s in ('tip_depth','palm_depth','wilor_fallback')}
    summary=dict(episode=ep.name,model=model,hand=hand,frames=n,position_sources=counts,
        depth_fused_frames=int(fused_valid.sum()),model_metadata=model_meta,
        source_2d_file=prediction_path.name,
        source_2d_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        rotation_and_grasp='unchanged from original WiLoR actions',
        depth_policy='same 7x7 depth + wrist/thumb MCP anchor agreement as WiLoR projection baseline',
        comparison_limit='Depth support is consistency with retained WiLoR shape, not ground-truth accuracy; low-score 2D points do not sample depth',
        no_temporal_smoothing=True,robot_base_calibrated=False,actual_robot_commands_sent=False)
    # Reuse the compatible serializer with an explicit new filename prefix.
    import fuse_wilor_zed_depth_actions as serializer
    old_stem=serializer.STEM
    try:
        serializer.STEM=f'{model}_depth_fused_actions'
        serializer.write_episode(ep,data,summary)
    finally:serializer.STEM=old_stem
    np.testing.assert_array_equal(pose[:,:3,:3],original[:,:3,:3])
    np.testing.assert_array_equal(data['grasp_state'],old['grasp_state'])
    if valid.any():np.testing.assert_allclose((data['thumb_tip_camera_m'][valid]+data['index_tip_camera_m'][valid])/2,pose[valid,:3,3],atol=1e-12)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--models',nargs='+',default=['vitpose2d','sapiens2'],choices=['vitpose2d','sapiens2'])
    args=parser.parse_args()
    reports=[]
    for model in args.models:
        episodes=sorted(p.parent for p in args.data_root.glob(f'episode_*/hand_pose_{model}.npz'))
        if not episodes:raise FileNotFoundError(f'No completed predictions for {model}')
        for ep in episodes:
            report=fuse(ep,model);reports.append(report)
            print(json.dumps({k:report[k] for k in ('episode','model','frames','position_sources')}),flush=True)
    dest=args.data_root/'independent_2d_depth_fusion_summary.json'
    dest.write_text(json.dumps(safe_json(reports),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
