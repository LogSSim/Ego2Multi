#!/usr/bin/env python3
"""Fit articulated MANO to independent 2D and multi-joint RGB-D surface patches.

This is an offline experiment. Depth points constrain nearby MANO skin vertices,
never the anatomical joint centers. Only wrist and thumb/index articulation are
adjusted. There is no robot trajectory export or execution in this script.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import time
import numpy as np
import torch
from smplx.lbs import batch_rodrigues

ROOT = Path(__file__).resolve().parents[1]
MPS = [4,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19]
ARTICULATED = [0,1,2,12,13,14]  # MANO index and thumb local rotations
DEPTH_JOINTS = list(range(9))


def axis_angle_to_matrix(x):
    return batch_rodrigues(x.reshape(-1,3)).reshape(*x.shape[:-1],3,3)


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def mano_model(device):
    spec=importlib.util.spec_from_file_location('nn_v4_mano',ROOT/'preours/vendor/WiLoR/wilor/models/mano_wrapper.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.MANO(model_path=str(ROOT/'preours/vendor/WiLoR/mano_data'),is_rhand=True).to(device).eval()


def mps(x):
    return np.concatenate([x[:,MPS],x[:,[0,5,9]].mean(axis=1,keepdims=True)],axis=1)


def fit_episode(ep, output, model, args):
    source=read(ep/'hand_pose_wilor_official.npz')
    obs=read(ROOT/'our_data/20261023/multijoint_rgbd/episodes'/ep.name/'multijoint_depth_observations.npz')
    old=read(ep/'sapiens2_depth_fused_actions.npz')
    for key in ['frame_index','zed_image_timestamp_ns','camera_matrix']:
        np.testing.assert_array_equal(source[key],obs[key])
    n=len(source['frame_index']); device=args.device
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    global0=tensor(source['mano_global_orient'][:,0])
    hand0=tensor(source['mano_hand_pose'][:,0])
    betas=tensor(source['mano_betas'][:,0])
    camera0=tensor(source['pred_cam_t_full'][:,0])
    reflect=tensor([-1.,1.,1.])
    with torch.no_grad():
        initial=model(global_orient=global0,hand_pose=hand0,betas=betas,pose2rot=False)
        verts_original=initial.vertices*reflect+camera0[:,None]
        joints_original=initial.joints*reflect+camera0[:,None]
        reproduction=float((verts_original-tensor(source['vertices_camera_m'][:,0])).abs().max())
        if reproduction>1e-5:raise ValueError(f'MANO reproduction failed: {reproduction}')
    # A single identity/scale for the sequence avoids changing bone lengths.
    shared_betas=betas.median(dim=0).values[None].expand(n,-1).contiguous()
    with torch.no_grad():
        base=model(global_orient=global0,hand_pose=hand0,betas=shared_betas,pose2rot=False)
        # Fixed anatomical neighborhoods, independent of observed scene depth.
        rest_distance=torch.cdist(base.joints[:,:9],base.vertices)
        candidate_count=40
        candidates=rest_distance.topk(candidate_count,largest=False).indices
    surfaces=tensor(np.nan_to_num(obs['depth_surface_camera_m'][:,:9]))
    good=tensor(obs['depth_sample_valid'][:,:9])
    weights=tensor(obs['observation_confidence'][:,:9])*good
    weights[:,0]*=.35
    weights[:,[4,8]]*=.8
    normals=tensor(np.nan_to_num(obs['normal_camera'][:,:9]))
    normal_good=tensor(obs['normal_valid'][:,:9])
    uv=tensor(np.nan_to_num(obs['keypoints_2d_px']))
    kp_valid=tensor(obs['keypoint_valid'])
    # Scores only weight predictions; they are not visibility probabilities.
    kp_weight=tensor(np.clip(obs['keypoint_scores'],0,1))*kp_valid
    kp_weight[:,9:]*=.2
    K=tensor(obs['camera_matrix']); focal=torch.stack([K[0,0],K[1,1]])
    principal=torch.stack([K[0,2],K[1,2]])
    root_delta=torch.zeros((n,3),device=device,requires_grad=True)
    finger_delta=torch.zeros((n,6,3),device=device,requires_grad=True)
    translation=torch.zeros((n,3),device=device,requires_grad=True)
    log_scale=torch.zeros((),device=device,requires_grad=True)
    # Robust initial translation from broad palm/thumb surfaces, with a small
    # interior offset used ONLY for initialization, not as a joint data target.
    with torch.no_grad():
        p=obs['depth_surface_camera_m'][:,[0,1,2,5]].copy()
        v=obs['depth_sample_valid'][:,[0,1,2,5]]
        delta=p-joints_original[:,[0,1,2,5]].cpu().numpy()
        delta[~v]=np.nan
        for i in range(n):
            if v[i].sum()>=2:
                d=np.nanmedian(delta[i],axis=0);d[2]+=.008
                translation[i]=tensor(np.clip(d,-.22,.22))
    optimizer=torch.optim.Adam([
        {'params':[translation],'lr':.003},
        {'params':[root_delta,finger_delta],'lr':.015},
        {'params':[log_scale],'lr':.003}])
    batch=torch.arange(n,device=device)[:,None,None]
    logs=[];t0=time.monotonic()
    best_loss=float('inf');best=None
    def forward():
        hp=hand0.clone()
        hp[:,ARTICULATED]=axis_angle_to_matrix(finger_delta)@hand0[:,ARTICULATED]
        go=(axis_angle_to_matrix(root_delta)@global0[:,0])[:,None]
        o=model(global_orient=go,hand_pose=hp,betas=shared_betas,pose2rot=False)
        scale=log_scale.exp()
        # Scale around the model wrist rather than camera origin.
        wrist=o.joints[:,0:1]
        j=(wrist+(o.joints-wrist)*scale)*reflect+camera0[:,None]+translation[:,None]
        v=(wrist+(o.vertices-wrist)*scale)*reflect+camera0[:,None]+translation[:,None]
        return j,v,hp,go,scale
    for step in range(args.steps):
        optimizer.zero_grad()
        joints,vertices,_,_,scale=forward()
        pred_uv=joints[...,:2]/joints[...,2:3].clamp_min(.1)*focal+principal
        r2=(pred_uv-uv)/5.
        l2=(torch.nn.functional.smooth_l1_loss(r2,torch.zeros_like(r2),reduction='none').sum(-1)*kp_weight).sum()/kp_weight.sum().clamp_min(1)
        # Correspondences are chosen in each joint's anatomical skin region.
        # Closest local surface is reselected on every update, unlike the old
        # fixed pre-translation mesh projections.
        candidate_vertices=vertices[batch,candidates]
        dist3=(candidate_vertices-surfaces[:,:,None]).square().sum(-1)
        chosen=dist3.detach().argmin(-1)
        nearest=candidate_vertices.gather(2,chosen[:,:,None,None].expand(-1,-1,1,3)).squeeze(2)
        residual=(nearest-surfaces)/.008
        point_loss=torch.nn.functional.smooth_l1_loss(residual,torch.zeros_like(residual),reduction='none').sum(-1)
        plane=((nearest-surfaces)*normals).sum(-1)/.005
        plane_loss=torch.nn.functional.smooth_l1_loss(plane,torch.zeros_like(plane),reduction='none')
        # A normal is an optional surface-plane constraint, not an assumed
        # fixed radius between skin and internal joint center.
        ldepth=((point_loss+.3*plane_loss*normal_good)*weights).sum()/weights.sum().clamp_min(1)
        lpose=(finger_delta/.65).square().mean()+.5*(root_delta/.65).square().mean()
        lscale=(log_scale/.16).square()
        # Weak sequence regularity on corrections, with no event-frame lock.
        lsmooth=((translation[1:]-translation[:-1])/.025).square().mean()+.2*((finger_delta[1:]-finger_delta[:-1])/.3).square().mean()
        loss=l2+2.5*ldepth+.12*lpose+.12*lscale+.035*lsmooth
        loss.backward();optimizer.step()
        with torch.no_grad():
            translation.clamp_(-.25,.25);root_delta.clamp_(-1.,1.)
            finger_delta.clamp_(-1.2,1.2);log_scale.clamp_(np.log(.85),np.log(1.3))
        if float(loss)<best_loss:
            best_loss=float(loss)
            best=[q.detach().clone() for q in [translation,root_delta,finger_delta,log_scale]]
        if step%50==0 or step==args.steps-1:
            row={'step':step,'loss':float(loss),'2d':float(l2),'depth':float(ldepth),'scale':float(scale)}
            logs.append(row);print(ep.name,json.dumps(row),flush=True)
    with torch.no_grad():
        for param,value in zip([translation,root_delta,finger_delta,log_scale],best):param.copy_(value)
        j,v,hp,go,scale=forward()
        fitted=j.cpu().numpy();mesh=v.cpu().numpy()
    original=joints_original.cpu().numpy()
    key_mps=mps(fitted);orig_mps=mps(original)
    center=key_mps[:,:2].mean(1)
    data=dict(frame_index=source['frame_index'],timestamp_unix_ns=source['timestamp_unix_ns'],
              zed_image_timestamp_ns=source['zed_image_timestamp_ns'],camera_matrix=source['camera_matrix'],
              keypoints_camera_m_standard21=fitted,keypoints_camera_m=key_mps,
              keypoints_wilor_camera_m_standard21=original,keypoints_wilor_camera_m=orig_mps,
              vertices_camera_m=mesh,vertices_wilor_camera_m=source['vertices_camera_m'][:,0],
              mano_faces=source['mano_faces'],mano_hand_pose=hp.cpu().numpy(),
              mano_global_orient=go.cpu().numpy(),mano_betas=shared_betas.cpu().numpy(),
              shared_scale=np.float32(scale.cpu()),root_delta_axis_angle=root_delta.detach().cpu().numpy(),
              finger_delta_axis_angle=finger_delta.detach().cpu().numpy(),
              translation_correction_m=translation.detach().cpu().numpy(),
              grasp_center_camera_m=center,grasp_state=old['grasp_state'],
              valid=np.isfinite(fitted).all((1,2)),depth_sample_valid=obs['depth_sample_valid'],
              depth_surface_camera_m=obs['depth_surface_camera_m'],keypoints_2d_px=obs['keypoints_2d_px'],
              keypoint_valid=obs['keypoint_valid'])
    meta=dict(version='nn_v4',method='articulated MANO multi-joint local skin-surface correspondence and independent Sapiens2 reprojection',
              frames=n,episode=ep.name,elapsed_s=time.monotonic()-t0,steps=args.steps,
              original_mano_reproduction_max_abs_m=reproduction,shared_scale=float(scale.cpu()),
              optimized=['global orientation','camera translation','thumb 3-joint rotations','index 3-joint rotations','shared isotropic hand scale'],
              fixed=['sequence median MANO betas','middle/ring/pinky local rotations'],
              depth_joints_standard21=DEPTH_JOINTS,articulated_mano_indices=ARTICULATED,
              constraints='Sapiens2 2D + 40 nearest local anatomical skin vertices per observed joint; optional stable normal plane loss; pose and weak temporal correction priors',
              limitations=['No semantic skin segmentation; coherent depth patches may belong to an object or background.',
                           'Nearest local surface correspondence is approximate and is not a rasterized visibility-aware depth renderer.',
                           'Depth support and optimizer residual are not independent physical accuracy measurements.',
                           'Missing distal depth remains model-constrained; no measured fingertip claim.',
                           'No robot target conversion, no robot command, no event-frame pose replacement.'],optimization_log=logs)
    output.mkdir(parents=True,exist_ok=True)
    data['metadata_json']=np.asarray(json.dumps(meta))
    np.savez_compressed(output/'nn_v4_mano_fit.npz',**data)
    (output/'fit_report.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=350)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',type=Path,default=ROOT/'our_data/20261023/nn_v4/episodes')
    args=parser.parse_args();torch.set_num_threads(4)
    model=mano_model(args.device);reports=[]
    for ep in sorted((ROOT/'our_data/20261023/work_v6/episodes').glob('episode_*')):
        reports.append(fit_episode(ep,args.output/ep.name,model,args))
    (args.output.parent/'processing_report.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
