#!/usr/bin/env python3
"""Audit new 2D predictions, independent depth fusion and source integrity."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from check_wilor_depth_fusion import reference_depth_observations, reference_position, check_pose_encodings

ROOT=Path(__file__).resolve().parents[1]
NATIVE_BY_MPS=[4,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19]


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as s:
        for block in iter(lambda:s.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def stats(values):
    a=np.asarray(values);a=a[np.isfinite(a)]
    return {'count':len(a),'median':float(np.median(a)) if len(a) else None,
            'p95':float(np.percentile(a,95)) if len(a) else None,
            'maximum':float(a.max()) if len(a) else None}


def check(ep,model):
    old=load(ep/'wilor_robot_actions.npz')
    baseline=load(ep/'wilor_depth_fused_actions.npz')
    wilor=load(ep/'hand_pose_wilor_official.npz')
    p=load(ep/f'hand_pose_{model}.npz')
    a=load(ep/f'{model}_depth_fused_actions.npz')
    n=len(old['frame_index'])
    for k in ('frame_index','zed_image_timestamp_ns','camera_matrix'):
        np.testing.assert_array_equal(p[k],old[k]);np.testing.assert_array_equal(a[k],old[k])
    assert p['keypoints_2d_px'].shape==(n,21,2)
    assert p['keypoint_scores'].shape==p['keypoint_valid'].shape==(n,21)
    assert p['keypoint_valid'].dtype==np.bool_
    meta=json.loads(str(p['metadata_json']))
    threshold=meta.get('validity_threshold',meta.get('score_threshold'))
    assert threshold is not None and np.isfinite(threshold)
    rows=[json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    assert len(rows)==n
    with np.load(ep/rows[0]['file'],allow_pickle=False) as z:height,width=z['zed_depth_m'].shape
    points=p['keypoints_2d_px'];scores=p['keypoint_scores']
    expected_valid=(scores>=threshold)&np.isfinite(scores)&np.isfinite(points).all(axis=-1)
    expected_valid&=(points>=0).all(axis=-1)&(points<=[width-1,height-1]).all(axis=-1)
    np.testing.assert_array_equal(p['keypoint_valid'],expected_valid)
    assert np.isfinite(p['keypoints_2d_px'][p['keypoint_valid']]).all()
    assert str(p['hand'])=='right' and str(p['camera_name'])=='zed_left'
    np.testing.assert_array_equal(a['T_camera_gripper'][:,:3,:3],old['T_camera_gripper'][:,:3,:3])
    for k in ('grasp_state','grasp_state_raw','gripper_open_fraction','valid'):
        np.testing.assert_array_equal(a[k],old[k])
    assert not bool(a['robot_base_calibrated']) and 'T_base_tcp' not in a
    check_pose_encodings(a)
    uv=np.full((n,21,2),np.nan); mask=np.zeros((n,21),bool)
    uv[:,:20]=p['keypoints_2d_px'][:,NATIVE_BY_MPS]
    mask[:,:20]=p['keypoint_valid'][:,NATIVE_BY_MPS]
    uv[:,20]=p['keypoints_2d_px'][:,[0,5,9]].mean(axis=1)
    mask[:,20]=p['keypoint_valid'][:,[0,5,9]].all(axis=1)
    mask &= np.isfinite(uv).all(axis=2)
    np.testing.assert_allclose(a['keypoints_input_mps_px'],uv,equal_nan=True)
    np.testing.assert_array_equal(a['keypoint_input_valid'],mask)
    uv[~mask]=np.nan
    xyz=wilor['keypoints_camera_m'][:,1].astype(float)
    for i,r in enumerate(rows):
        assert r['index']==int(p['frame_index'][i])
        assert r['zed']['image_timestamp_ns']==int(p['zed_image_timestamp_ns'][i])
        with np.load(ep/r['file'],allow_pickle=False) as z:depth=z['zed_depth_m']
        samples,valid,mad,points,_=reference_depth_observations(depth,uv[i],old['camera_matrix'])
        np.testing.assert_array_equal(a['depth_sample_valid'][i],valid)
        np.testing.assert_allclose(a['depth_sample_m'][i],samples,equal_nan=True,atol=1e-7)
        np.testing.assert_allclose(a['keypoints_depth_camera_m'][i],points,equal_nan=True,atol=1e-7)
        position,offset,inliers,source=reference_position(xyz[i],points,valid,old['T_camera_gripper'][i,:3,3])
        assert str(a['position_source'][i])==source
        np.testing.assert_allclose(a['T_camera_gripper'][i,:3,3],position,atol=1e-7)
        np.testing.assert_allclose(a['translation_offset_m'][i],offset,atol=1e-7)
        np.testing.assert_array_equal(a['anchor_inlier'][i],inliers)
        assert a['depth_support_count'][i]==inliers.sum()
    np.testing.assert_array_equal(a['fused_valid'],a['position_source']!='wilor_fallback')
    np.testing.assert_allclose(a['keypoints_fused_camera_m'],xyz+a['translation_offset_m'][:,None,:],atol=1e-12)
    np.testing.assert_allclose((a['thumb_tip_camera_m']+a['index_tip_camera_m'])/2,a['T_camera_gripper'][:,:3,3],atol=1e-12)
    assert len(json.loads((ep/f'{model}_depth_fused_actions.json').read_text())['frames'])==n
    with (ep/f'{model}_depth_fused_actions.csv').open() as s:assert len(list(csv.DictReader(s)))==n
    disagreement=np.linalg.norm(uv[:,:2]-wilor['keypoints_projection_px'][:,1,:2],axis=2)
    step=np.linalg.norm(np.diff(a['T_camera_gripper'][:,:3,3],axis=0),axis=1)
    delta=np.linalg.norm(a['T_camera_gripper'][:,:3,3]-baseline['T_camera_gripper'][:,:3,3],axis=1)
    return dict(episode=ep.name,model=model,frames=n,
        validity_threshold=float(threshold),
        keypoints_2d_valid=int(p['keypoint_valid'].sum()),keypoints_2d_total=n*21,
        fingertips_2d_valid=int(p['keypoint_valid'][:,[4,8]].sum()),fingertips_2d_total=n*2,
        both_fingertips_2d_valid_frames=int(p['keypoint_valid'][:,[4,8]].all(axis=1).sum()),
        position_sources={s:int(np.sum(a['position_source']==s)) for s in ('tip_depth','palm_depth','wilor_fallback')},
        fingertip_difference_from_wilor_pixels=stats(disagreement),
        fused_position_difference_from_wilor_depth_m=stats(delta),fused_step_m=stats(step),
        prediction_sha256=digest(ep/f'hand_pose_{model}.npz'),actions_sha256=digest(ep/f'{model}_depth_fused_actions.npz'),
        numerical_checks_passed=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--models',nargs='+',default=['vitpose2d','sapiens2'])
    args=parser.parse_args()
    baseline=json.loads((args.data_root/'hand_2d_comparison_source_baseline.json').read_text())
    for name,record in baseline.items():
        p=args.data_root/name
        assert digest(p)==record['sha256'] and p.stat().st_size==record['size'] and p.stat().st_mtime_ns==record['mtime_ns'],name
    reports=[]
    expected_episodes=sorted(p.parent for p in args.data_root.glob('episode_*/hand_pose_wilor_official.npz'))
    assert expected_episodes
    for model in args.models:
        episodes=sorted(p.parent for p in args.data_root.glob(f'episode_*/hand_pose_{model}.npz'))
        assert episodes==expected_episodes,f'Missing or unexpected episodes for {model}'
        reports.extend(check(ep,model) for ep in episodes)
    report=dict(passed=True,source_files_unchanged=len(baseline),reports=reports,
        scope='2D mapping, timestamps, raw depth reprojection and action representation; no annotated 2D/3D ground truth',
        warning='Model disagreement, confidence coverage, depth-support rate and smaller temporal motion are not accuracy rankings')
    (args.data_root/'hand_2d_comparison_qa.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
