#!/usr/bin/env python3
"""Audit stereo support, kinematic invariants and per-frame review diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASES=[1,5,9,13,17]
PARENTS=np.asarray([b+k for b in BASES for k in range(3)])
CHILDREN=PARENTS+1


def read(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def project(points,k):
    return points[...,:2]/points[...,2:]*[k[0,0],k[1,1]]+k[:2,2]


def summary(values):
    x=np.asarray(values);x=x[np.isfinite(x)]
    return {'median':float(np.median(x)),'p95':float(np.percentile(x,95)),
            'max':float(np.max(x))} if len(x) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'our_data/20261023')
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--cache-root',type=Path)
    parser.add_argument('--review-step-mm',type=float,default=30.)
    parser.add_argument('--review-tip-reprojection-px',type=float,default=6.)
    args=parser.parse_args();out=args.output_root or args.data_root/'nn_v5';reports=[]
    calibration=json.loads((out/'hand_calibration.json').read_text())
    for p in sorted((out/'episodes').glob('*/nn_v5_stereo_fit.npz')):
        fit=read(p);obs=read(p.parent/'stereo_observations.npz');name=p.parent.name
        cache=(args.cache_root or args.data_root/'work_v6/episodes')/name
        left=read(cache/'hand_pose_sapiens2.npz');old=read(cache/'sapiens2_depth_fused_actions.npz')
        xyz=fit['keypoints_camera_m_standard21'];n=len(xyz)
        for key in ['frame_index','timestamp_unix_ns','zed_image_timestamp_ns']:
            np.testing.assert_array_equal(fit[key],obs[key]);np.testing.assert_array_equal(fit[key],left[key])
        assert xyz.shape==(n,21,3) and np.isfinite(xyz).all() and (xyz[...,2]>.1).all()
        np.testing.assert_array_equal(obs['keypoints_left_2d_px'],left['keypoints_2d_px'])
        np.testing.assert_array_equal(fit['grasp_state'],old['grasp_state'])
        np.testing.assert_allclose(fit['grasp_center_camera_m'],xyz[:,[4,8]].mean(1),atol=1.e-8)
        support=obs['stereo_valid'];np.testing.assert_array_equal(fit['stereo_measurement_valid'],support)
        assert np.isnan(obs['triangulated_camera_m'][~support]).all()
        assert np.isfinite(obs['triangulated_camera_m'][support]).all()
        np.testing.assert_array_equal(fit['joint_source']=='stereo_supported',support)
        bones=np.linalg.norm(xyz[:,CHILDREN]-xyz[:,PARENTS],axis=-1)
        lengths=np.asarray(calibration['bone_lengths_m'])
        np.testing.assert_allclose(fit['fixed_bone_lengths_m'],lengths,atol=1.e-8)
        np.testing.assert_allclose(bones,np.broadcast_to(lengths,bones.shape),atol=2.e-7,rtol=1.e-5)
        # Fixed rigid-palm pairwise lengths must also hold under arbitrary root motion.
        palm=xyz[:,[0,*BASES]]
        distances=np.linalg.norm(palm[:,:,None]-palm[:,None,:],axis=-1)
        assert np.max(np.ptp(distances,axis=0))<2.e-7
        direction=(xyz[:,CHILDREN]-xyz[:,PARENTS])/bones[...,None]
        direction=direction.reshape(n,5,3,3)
        bend=np.rad2deg(np.arccos(np.clip((direction[:,:,:-1]*direction[:,:,1:]).sum(-1),-1,1)))
        limits=np.array([[145,115]]+[[120,100]]*4)
        assert np.max(bend-limits)<.01
        kl=obs['camera_matrix_left'];kr=obs['camera_matrix_right'];baseline=float(obs['stereo_baseline_m'])
        el=np.linalg.norm(project(xyz,kl)-obs['keypoints_left_2d_px'],axis=-1)
        er=np.linalg.norm(project(xyz-np.array([baseline,0,0]),kr)-obs['keypoints_right_2d_px'],axis=-1)
        # Synthetic stereo baseline/sign test, independent of detector outputs.
        synthetic=np.array([[.02,-.03,.6],[-.1,.02,1.2]])
        ul=project(synthetic,kl);ur=project(synthetic-np.array([baseline,0,0]),kr)
        z=baseline/((ul[:,0]-kl[0,2])/kl[0,0]-(ur[:,0]-kr[0,2])/kr[0,0])
        np.testing.assert_allclose(z,synthetic[:,2],atol=1.e-12)
        center=fit['grasp_center_camera_m'];step=np.r_[0,np.linalg.norm(np.diff(center,axis=0),axis=-1)*1000]
        both=support[:,[4,8]].all(1)
        high_reprojection=(el[:,[4,8]]>args.review_tip_reprojection_px).any(1)
        high_reprojection|=((er[:,[4,8]]>args.review_tip_reprojection_px)&support[:,[4,8]]).any(1)
        flags=(~both).astype(np.uint8)+2*(step>args.review_step_mm)+4*high_reprojection
        with (p.parent/'frame_quality.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['frame_index','stereo_joint_count','thumb_stereo_supported',
                   'index_stereo_supported','thumb_measurement_sigma_z_mm','index_measurement_sigma_z_mm',
                   'thumb_left_reprojection_px','index_left_reprojection_px','center_step_mm','review_bits'])
            for i,index in enumerate(fit['frame_index']):
                writer.writerow([int(index),int(support[i].sum()),int(support[i,4]),int(support[i,8]),
                       float(obs['depth_sigma_m'][i,4]*1000),float(obs['depth_sigma_m'][i,8]*1000),
                       float(el[i,4]),float(el[i,8]),float(step[i]),int(flags[i])])
        prior=args.data_root/'nn_v4/episodes'/name/'nn_v4_mano_fit.npz'
        previous=read(prior) if prior.exists() else None
        prev_step=np.linalg.norm(np.diff(previous['grasp_center_camera_m'],axis=0),axis=-1)*1000 if previous else None
        report=dict(episode=name,frames=n,all_invariant_checks_passed=True,
                    accepted_stereo_joint_frames=int(support.sum()),total_joint_frames=int(support.size),
                    thumb_stereo_supported_frames=int(support[:,4].sum()),index_stereo_supported_frames=int(support[:,8].sum()),
                    both_tips_stereo_supported_frames=int(both.sum()),
                    fixed_bone_max_error_mm=float(np.max(np.abs(bones-lengths))*1000),
                    thumb_index_left_reprojection_px=summary(el[:,:9][obs['keypoint_valid_left'][:,:9]]),
                    fingertips_left_reprojection_px=summary(el[:,[4,8]][obs['keypoint_valid_left'][:,[4,8]]]),
                    fingertips_right_reprojection_px=summary(er[:,[4,8]][support[:,[4,8]]]),
                    center_step_mm=summary(step[1:]),nn_v4_center_step_mm=summary(prev_step) if prev_step is not None else None,
                    inferred_tip_frames=np.flatnonzero(~both).tolist(),
                    frames_exceeding_review_step=np.flatnonzero(step>args.review_step_mm).tolist(),
                    frames_exceeding_review_tip_reprojection=np.flatnonzero(high_reprojection).tolist(),
                    warnings=['Input heatmap/photometric acceptance is not proof of visibility.',
                              'Measurement sigma is input stereo uncertainty, not posterior fitted-joint uncertainty.',
                              'Reprojection/stability metrics do not measure physical grasp accuracy.'])
        reports.append(report);print(json.dumps(report,ensure_ascii=False),flush=True)
    result=dict(version='nn_v5',episodes=reports,frames_checked=sum(r['frames'] for r in reports),
                hand_scale_source=calibration['scale_source'],
                review_flags={'1':'At least one tip has no accepted stereo observation; fitted value is inferred',
                              '2':f'Centre step exceeds {args.review_step_mm} mm',
                              '4':f'A tip reprojection residual exceeds {args.review_tip_reprojection_px} px'},
                scope='Diagnostics for inspection and batch triage, not a robot execution approval or physical accuracy certificate')
    (out/'validation_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
