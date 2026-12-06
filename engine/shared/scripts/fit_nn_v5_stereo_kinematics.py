#!/usr/bin/env python3
"""Sequence-level calibrated stereo hand fitting with exactly fixed bone lengths.

No object pose, grasp-event frame, robot frame, or per-episode XYZ offset is used.
Missing stereo is filled by a kinematic model and full-sequence regularization,
and is explicitly labelled as inferred. All distances are in metres.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from smplx.lbs import batch_rodrigues

from fit_nn_v4_depth_kinematics import mano_model

ROOT = Path(__file__).resolve().parents[1]
BASES = [1, 5, 9, 13, 17]
CHAINS = [[b, b+1, b+2, b+3] for b in BASES]
PARENTS = np.asarray([j for c in CHAINS for j in c[:-1]])
CHILDREN = PARENTS + 1
PALM = [0, *BASES]


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def normalize_stereo(d):
    aliases={'left_uv':'keypoints_left_2d_px','right_uv':'keypoints_right_2d_px',
             'left_scores':'scores_left','right_scores':'scores_right',
             'left_valid':'keypoint_valid_left','right_valid':'keypoint_valid_right',
             'stereo_points_camera_m':'triangulated_camera_m','sigma_z_m':'depth_sigma_m'}
    return dict(d,**{a:d[b] for a,b in aliases.items()})


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-9)


def palm_frames(j):
    x = unit(j[:, 5] - j[:, 17])
    y = j[:, [5, 9, 13, 17]].mean(1) - j[:, 0]
    y = unit(y - (y*x).sum(-1, keepdims=True)*x)
    z = unit(np.cross(x, y))
    return np.stack([x, y, z], axis=-1)


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(finite_json(value), indent=2, allow_nan=False)+'\n')


def original_joints(source, model, device):
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    with torch.no_grad():
        result = model(global_orient=t(source['mano_global_orient'][:, 0]),
                       hand_pose=t(source['mano_hand_pose'][:, 0]),
                       betas=t(source['mano_betas'][:, 0]), pose2rot=False)
        j = result.joints*t([-1., 1., 1.])+t(source['pred_cam_t_full'][:, 0, None])
    return j.cpu().numpy()


def build_hand_calibration(inputs, override=None):
    """Share one hand identity across the batch; allow reusing it in other scenes.

    The rigid palm scale is refined only on sufficiently supported stereo
    frames. If no such frames exist, the metric WiLoR hand-size prior is kept.
    """
    if override:
        data=json.loads(override.read_text())
        if data['hand'] != inputs[0]['hand']:
            raise ValueError('Calibration belongs to another anatomical hand')
        return data
    locals_, lengths_, candidates = [], [], []
    for d in inputs:
        j=d['original']; r=d['rotation0']
        local=np.einsum('nji,nkj->nki', r, j-j[:, :1])
        locals_.append(local)
        lengths_.append(np.linalg.norm(j[:, CHILDREN]-j[:, PARENTS], axis=-1))
    offsets=np.median(np.concatenate(locals_)[:, BASES], axis=0)
    lengths=np.median(np.concatenate(lengths_), axis=0)
    template=np.concatenate([np.zeros((1, 3)), offsets])
    # Estimating a person's size needs substantially better precision than
    # merely retaining a stereo observation. Avoid shrinking the hand to fit
    # noisy short-baseline palm triangulations.
    size_sigma_limit=.10*float(np.linalg.norm(np.ptp(template,axis=0)))
    for d in inputs:
        obs=d['stereo']; measured=obs['stereo_points_camera_m']; valid=obs['stereo_valid']
        sigma=obs['sigma_z_m']
        for i in range(len(valid)):
            keep=valid[i, PALM] & (sigma[i, PALM] < size_sigma_limit)
            if keep.sum()<4:
                continue
            a,b=template[keep], measured[i, PALM][keep]
            ac,bc=a-a.mean(0),b-b.mean(0)
            if np.linalg.norm(np.ptp(a,axis=0))<.045:
                continue
            u,_,vt=np.linalg.svd(ac.T@bc)
            sign=np.diag([1.,1.,np.linalg.det(u@vt)])
            rot=u@sign@vt
            scale=float(np.sum((ac@rot)*bc)/max(np.sum(ac*ac),1.e-9))
            residual=float(np.sqrt(np.mean(np.sum((scale*ac@rot-bc)**2,axis=1))))
            if .65<scale<1.5 and residual<.012:
                candidates.append((scale,residual))
    supported=len(candidates)>=8
    scale=float(np.median(np.asarray(candidates)[:,0])) if supported else 1.
    return dict(version='nn_v5_hand_calibration_v1',hand=inputs[0]['hand'],
                palm_base_offsets_m=(offsets*scale).tolist(),bone_lengths_m=(lengths*scale).tolist(),
                scale_relative_to_batch_wilor=scale,stereo_scale_supported=supported,
                stereo_scale_candidate_frames=len(candidates),
                scale_calibration_max_joint_sigma_m=size_sigma_limit,
                scale_source='robust_rigid_palm_stereo_fit' if supported else 'WiLoR metric hand-size prior; insufficient stereo palm support',
                note='Identity/lengths are fixed across all frames and episodes; reuse this file for the same person and hand in new scenes. No known physical hand-length reference was supplied.',
                source_episodes=[d['name'] for d in inputs])


def clipped_direction(parent, direction, radians):
    """Project onto a maximum-bend cone, preserving exact segment lengths."""
    cosine=(parent*direction).sum(-1,keepdim=True).clamp(-1.,1.)
    tangent=F.normalize(direction-cosine*parent, dim=-1, eps=1.e-8)
    max_cos=float(np.cos(radians));max_sin=float(np.sin(radians))
    boundary=max_cos*parent+max_sin*tangent
    return F.normalize(torch.where(cosine < max_cos, boundary, direction),dim=-1)


def fit(d, calibration, args):
    t0=time.monotonic();source=d['source'];obs=d['stereo'];original=d['original']
    n=len(original);device=args.device
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    r0=tensor(d['rotation0']);wrist0=tensor(original[:,0])
    offset=tensor(calibration['palm_base_offsets_m']);length=tensor(calibration['bone_lengths_m'])
    direction0=unit(np.einsum('nji,nkj->nki',d['rotation0'],original[:,CHILDREN]-original[:,PARENTS]))
    direction0=tensor(direction0)
    root_delta=torch.zeros((n,3),device=device,requires_grad=True)
    direction_delta=torch.zeros((n,15,3),device=device,requires_grad=True)
    translation=torch.zeros((n,3),device=device,requires_grad=True)
    valid=np.asarray(obs['stereo_valid'],bool)
    left=tensor(np.nan_to_num(obs['left_uv']));right=tensor(np.nan_to_num(obs['right_uv']))
    left_good=np.asarray(obs['left_valid'],bool)
    lw=tensor(np.clip(obs['left_scores'],0,1)*left_good)
    rw=tensor(np.clip(obs['right_scores'],0,1)*valid)
    # The requested task concerns thumb/index; remaining fingers stabilize the
    # palm but must not outweigh the nine task landmarks in a hand-object scene.
    lw[:,9:]*=.15;rw[:,9:]*=.15
    # Do not let poorly triangulated, low-disparity correspondences dominate.
    rw*=tensor(np.minimum(1.,.025/np.maximum(np.nan_to_num(obs['sigma_z_m'],nan=1.),1.e-5)))
    kl=tensor(obs['camera_matrix_left']);kr=tensor(obs['camera_matrix_right'])
    baseline=float(obs['stereo_baseline_m'])
    measured=np.asarray(obs['stereo_points_camera_m'])
    # Initial global translation uses observed rigid-palm correspondences when
    # present, otherwise other observed joints. Missing frames are interpolated
    # in time for initialization only; measurements remain missing.
    init=np.full((n,3),np.nan)
    for i in range(n):
        keep=valid[i].copy();palm_keep=keep.copy();palm_keep[[j for j in range(21) if j not in PALM]]=False
        if palm_keep.sum()>=2:keep=palm_keep
        if keep.sum()>=2:init[i]=np.median(measured[i,keep]-original[i,keep],axis=0)
    for axis in range(3):
        good=np.isfinite(init[:,axis])
        init[:,axis]=np.interp(np.arange(n),np.flatnonzero(good),init[good,axis]) if good.any() else 0.
    with torch.no_grad():translation.copy_(tensor(init))
    timestamps=np.asarray(source['zed_image_timestamp_ns'],dtype=np.float64)*1.e-9
    dt=tensor(np.diff(timestamps)).clamp_min(1.e-3)
    missing=tensor(~valid)

    def forward():
        rotation=batch_rodrigues(root_delta)@r0
        wrist=wrist0+translation
        local=F.normalize(direction0+direction_delta,dim=-1,eps=1.e-8)
        directions=torch.einsum('nij,nkj->nki',rotation,local)
        points=[None]*21;points[0]=wrist
        for f,b in enumerate(BASES):
            points[b]=wrist+torch.einsum('nij,j->ni',rotation,offset[f])
            previous=None
            for k in range(3):
                index=f*3+k;vec=directions[:,index]
                if previous is not None:
                    limit=np.deg2rad((145 if k==1 else 115) if f==0 else (120 if k==1 else 100))
                    vec=clipped_direction(previous,vec,limit)
                points[b+k+1]=points[b+k]+length[index]*vec
                previous=vec
        return torch.stack(points,dim=1),local,rotation

    def project(j,k,b=0.):
        shifted=j-tensor([b,0.,0.])
        return shifted[...,:2]/shifted[...,2:].clamp_min(.05)*torch.stack([k[0,0],k[1,1]])+k[:2,2]

    def robust(value,weight):
        error=F.smooth_l1_loss(value,torch.zeros_like(value),reduction='none').sum(-1)
        return (error*weight).sum()/weight.sum().clamp_min(1.)

    optimizer=torch.optim.Adam([{'params':[translation],'lr':.0025},
                                {'params':[root_delta],'lr':.008},
                                {'params':[direction_delta],'lr':.008}])
    logs=[];best=float('inf');snapshot=None
    for step in range(args.steps):
        optimizer.zero_grad();j,local,rotation=forward()
        ll=robust((project(j,kl)-left)/args.pixel_sigma,lw)
        lr=robust((project(j,kr,baseline)-right)/args.pixel_sigma,rw)
        velocity=(j[1:]-j[:-1])/dt[:,None,None]
        acceleration=2*(velocity[1:]-velocity[:-1])/(dt[1:]+dt[:-1])[:,None,None]
        la=(acceleration/args.acceleration_scale).square().mean()
        lv=F.smooth_l1_loss(velocity/1.,torch.zeros_like(velocity))
        # The stronger model prior applies to joints lacking stereo support.
        bone_missing=missing[:,CHILDREN]
        lp=((local-direction0).square().sum(-1)*(.25+.75*bone_missing)).mean()
        root_prior=root_delta.square().mean()
        # Successive phalanges approximately share a bend plane. This is soft,
        # and does not claim complete anatomical hinge/ligament constraints.
        vectors=j[:,CHILDREN]-j[:,PARENTS]
        vectors=F.normalize(vectors,dim=-1)
        shaped=vectors.reshape(n,5,3,3)
        torsion=(torch.cross(shaped[:,:,0],shaped[:,:,1],dim=-1)*shaped[:,:,2]).sum(-1).square()
        lplane=torsion.mean()
        positive=F.relu(.15-j[...,2]).square().mean()*1000.
        loss=ll+lr+.10*la+.015*lv+.035*lp+.01*root_prior+.05*lplane+positive
        value=float(loss.detach())
        if value<best:
            best=value;snapshot=[x.detach().clone() for x in [translation,root_delta,direction_delta]]
        loss.backward();optimizer.step()
        if step%100==0 or step==args.steps-1:
            row=dict(step=step,loss=value,left_px_loss=float(ll.detach()),right_px_loss=float(lr.detach()),acceleration_loss=float(la.detach()))
            logs.append(row);print(d['name'],json.dumps(row),flush=True)
    with torch.no_grad():
        for p,q in zip([translation,root_delta,direction_delta],snapshot):p.copy_(q)
        j,_,_=forward();fitted=j.cpu().numpy()
    output=args.output_root/'episodes'/d['name'];output.mkdir(parents=True,exist_ok=True)
    center=fitted[:,[4,8]].mean(1)
    joint_source=np.full((n,21),'kinematic_temporal_inferred',dtype='<U32')
    joint_source[valid]='stereo_supported'
    # A view that supplies a keypoint is not necessarily observing visible skin.
    # These labels identify optimizer input support, never independent truth.
    epmeta=json.loads((args.data_root/'raw/policy_data'/d['name']/'metadata.json').read_text())
    frame_source=np.where(valid.sum(1)>=3,'multi_joint_stereo_supported','sparse_stereo_or_model_inferred')
    old=read(args.cache_root/d['name']/'sapiens2_depth_fused_actions.npz')
    payload={k:source[k] for k in ['frame_index','timestamp_unix_ns','zed_image_timestamp_ns','camera_matrix']}
    payload.update(keypoints_camera_m_standard21=fitted,keypoints_wilor_camera_m_standard21=original,
                   grasp_center_camera_m=center,grasp_state=old['grasp_state'],
                   fixed_bone_lengths_m=np.asarray(calibration['bone_lengths_m']),
                   fixed_palm_base_offsets_m=np.asarray(calibration['palm_base_offsets_m']),
                   stereo_measurement_valid=valid,stereo_points_camera_m=measured,
                   joint_source=joint_source,frame_source=frame_source,
                   left_uv=obs['left_uv'],right_uv=obs['right_uv'],
                   stereo_sigma_z_m=obs['sigma_z_m'],root_delta_axis_angle=root_delta.detach().cpu().numpy(),
                   camera_matrix_right=obs['camera_matrix_right'],stereo_baseline_m=obs['stereo_baseline_m'],
                   valid=np.isfinite(fitted).all((1,2)))
    projection=lambda points,k:points[...,:2]/points[...,2:]*[k[0,0],k[1,1]]+k[:2,2]
    errors_left=np.linalg.norm(projection(fitted,np.asarray(obs['camera_matrix_left']))-obs['left_uv'],axis=-1)
    errors_right=np.linalg.norm(projection(fitted-np.array([baseline,0.,0.]),np.asarray(obs['camera_matrix_right']))-obs['right_uv'],axis=-1)
    bone=np.linalg.norm(fitted[:,CHILDREN]-fitted[:,PARENTS],axis=-1)
    steps=np.linalg.norm(np.diff(center,axis=0),axis=-1)*1000
    changes=np.flatnonzero(np.diff(old['grasp_state'])!=0)+1
    close=next((int(i) for i in changes if old['grasp_state'][i]==1),0)
    meta=dict(version='nn_v5',method='independent stereo 2D + fixed-length rigid-palm kinematic skeleton + full-sequence robust fit',
              episode=d['name'],frames=n,steps=args.steps,elapsed_s=time.monotonic()-t0,
              hand=d['hand'],camera_serial=epmeta['cameras']['zed']['serial'],
              camera_baseline_m=baseline,calibration=calibration,
              valid_stereo_observations=int(valid.sum()),total_joint_frames=int(valid.size),
              per_joint_stereo_valid=valid.sum(0).tolist(),tip_joint_ids=[4,8],
              close_frame=close,close_pm5_stereo_valid=valid[max(0,close-5):close+6].sum(0).tolist(),
              fixed_bone_max_error_mm=float(np.max(np.abs(bone-np.asarray(calibration['bone_lengths_m'])))*1000),
              reprojection_left_median_px=float(np.median(errors_left[left_good])),
              reprojection_left_p95_px=float(np.percentile(errors_left[left_good],95)),
              reprojection_right_median_px=float(np.median(errors_right[valid])) if valid.any() else None,
              center_step_mm=dict(median=float(np.median(steps)),p95=float(np.percentile(steps,95)),max=float(np.max(steps))),
              constraints=dict(pixel_sigma=args.pixel_sigma,acceleration_scale_m_s2=args.acceleration_scale,
                               temporal_acceleration_weight=.10,direction_prior_weight=.035,
                               maximum_unsigned_bend_deg={'thumb':[145,115],'other_fingers':[120,100]}),
              limitations=['Stereo measurements are filtered predictions, not independent 3D joint ground truth.',
                           'Small stereo baseline and keypoint correspondence errors cause depth uncertainty.',
                           'No semantic hand/object segmentation or explicit occlusion renderer is used; stable patch correlation is not proof of joint visibility.',
                           'Fixed bone lengths and maximum unsigned bend constraints do not implement complete anatomical hinge/twist limits.',
                           'A fully occluded joint remains kinematic/temporal/model inferred, even when a detector returns high scores.',
                           'No point-tracker measurements are used in this version; temporal completion is a full-sequence optimization.',
                           'Recorded RGB-D surfaces are visual comparison only and are not forced onto internal joint centres.',
                           'No independent metric ground truth or cross-scene benchmark has yet validated generalization.'],
              optimization_log=logs)
    payload['metadata_json']=np.asarray(json.dumps(finite_json(meta)))
    np.savez_compressed(output/'nn_v5_stereo_fit.npz',**payload)
    write_json(output/'fit_report.json',meta)
    return meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'our_data/20261023')
    parser.add_argument('--cache-root',type=Path)
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--hand-calibration',type=Path)
    parser.add_argument('--episode',action='append')
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--pixel-sigma',type=float,default=2.5)
    parser.add_argument('--acceleration-scale',type=float,default=4.)
    args=parser.parse_args();args.cache_root=args.cache_root or args.data_root/'work_v6/episodes'
    args.output_root=args.output_root or args.data_root/'nn_v5';torch.set_num_threads(4)
    model=mano_model(args.device);inputs=[]
    paths=[args.output_root/'episodes'/name/'stereo_observations.npz' for name in args.episode] if args.episode else sorted((args.output_root/'episodes').glob('*/stereo_observations.npz'))
    if not paths:raise FileNotFoundError('Run estimate_stereo_sapiens2.py first')
    for path in paths:
        name=path.parent.name;obs=normalize_stereo(read(path));source=read(args.cache_root/name/'hand_pose_wilor_official.npz')
        for key in ['frame_index','zed_image_timestamp_ns']:
            np.testing.assert_array_equal(source[key],obs[key])
        np.testing.assert_allclose(source['camera_matrix'],obs['camera_matrix_left'],atol=1.e-8)
        original=original_joints(source,model,args.device)
        hand=str(read(args.cache_root/name/'hand_pose_sapiens2.npz')['hand'])
        inputs.append(dict(name=name,source=source,stereo=obs,original=original,rotation0=palm_frames(original),hand=hand))
    if len({d['hand'] for d in inputs})!=1:raise ValueError('Use a separate calibration/output root for each anatomical hand')
    calibration=build_hand_calibration(inputs,args.hand_calibration)
    args.output_root.mkdir(parents=True,exist_ok=True)
    write_json(args.output_root/'hand_calibration.json',calibration)
    reports=[fit(d,calibration,args) for d in inputs]
    write_json(args.output_root/'processing_report.json',dict(version='nn_v5',episodes=reports,
               total_frames=sum(r['frames'] for r in reports),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':main()
