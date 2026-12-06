#!/usr/bin/env python3
"""Conservative articulated MANO fit for the two 2026-10-23 episodes.

The WiLoR MANO shape and articulation are the initialization.  Per frame we
optimize camera translation and the global rotation plus thumb/index joint
rotations (six MANO local joints); the other fingers stay fixed.  Sapiens2 2-D
keypoints provide reprojection constraints and conservative RGB-D observations
provide depth constraints for the wrist, thumb and index.  Surface depth is
never treated as a complete joint-center target: depth residuals are clipped
and down-weighted, while an articulation prior keeps the result near WiLoR.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'our_data/20261023/work_v6/episodes'
OBS=ROOT/'our_data/20261023/multijoint_rgbd/episodes'
OUT=ROOT/'our_data/20261023/multijoint_rgbd/episodes'
NAMES=('episode_20261023_174416_266780_b13ac5','episode_20261023_174433_555011_78cef7')
MPS_TO_MANO=np.array([5,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19,20])
OBS_J=np.array([0,1,2,3,4,5,6,7,8])
POSE_J=np.array([0,1,2,3,4,5]) # global + thumb 0:3 + index 3:6

def rodrigues(v):
    # torch-native axis-angle to rotation matrix
    th=torch.linalg.norm(v,dim=-1,keepdim=True).clamp_min(1e-8); k=v/th
    K=torch.zeros((*v.shape[:-1],3,3),device=v.device,dtype=v.dtype)
    K[...,0,1]=-k[...,2];K[...,0,2]=k[...,1];K[...,1,0]=k[...,2];K[...,1,2]=-k[...,0];K[...,2,0]=-k[...,1];K[...,2,1]=k[...,0]
    I=torch.eye(3,device=v.device,dtype=v.dtype).expand(K.shape)
    return I+torch.sin(th)[...,None]*K+(1-torch.cos(th))[...,None]*(K@K)

def mps(j):
    # WiLoR MANO wrapper order is [wrist, thumb..., index..., middle...].
    out=j[...,MPS_TO_MANO,:].clone();out[...,20,:]=out[...,0:1,:]*0.0+(out[...,5,:]+out[...,9,:]+out[...,13,:])/3.0
    return out

def project(x,K):
    return x[...,:2]/x[...,2:3].clamp_min(1e-4)*torch.tensor([K[0,0],K[1,1]],device=x.device)+torch.tensor([K[0,2],K[1,2]],device=x.device)

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def fit_episode(ep,device,steps=36):
    src=load(SRC/ep/'hand_pose_wilor_official.npz'); obs=load(OBS/ep/'multijoint_depth_observations.npz'); act=load(SRC/ep/'wilor_robot_actions.npz')
    n=len(src['frame_index']);K=src['camera_matrix'].astype(np.float32); hand=0
    from wilor.models.mano_wrapper import MANO
    model=MANO(model_path=str(ROOT/'preours/vendor/WiLoR/mano_data/MANO_RIGHT.pkl'),is_rhand=True,use_pca=False,num_betas=10,flat_hand_mean=False).to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    go0=src['mano_global_orient'][:,hand].astype(np.float32); hp0=src['mano_hand_pose'][:,hand].astype(np.float32); bet=src['mano_betas'][:,hand].astype(np.float32); trans0=src['pred_cam_t_full'][:,hand].astype(np.float32)
    rv0=Rotation.from_matrix(np.concatenate([go0,hp0],1)).as_rotvec().astype(np.float32)
    out_mps=np.full((n,21,3),np.nan,np.float32); out_std=np.full((n,21,3),np.nan,np.float32); out_v=np.full((n,778,3),np.nan,np.float32)
    fitted=np.zeros(n,bool); losses=np.full((n,6),np.nan,np.float32); depth_used=np.zeros((n,21),bool); reproj_px=np.full((n,),np.nan,np.float32); depth_rmse=np.full((n,),np.nan,np.float32); prior_rad=np.full((n,),np.nan,np.float32)
    prev=None
    for i in range(n):
        if not src['output_present'][i,hand]:continue
        # optimize global orientation, thumb CMC/MCP/IP, index MCP/PIP/DIP,
        # plus camera translation; all other MANO rotations and betas fixed.
        base=torch.tensor(rv0[i],device=device); pidx=np.r_[0,1,2,3,4,5,6,7,8] # 9 rotvec blocks: global + 3 thumb + 3 index (last 2 are index joints)
        # MANO block indices: 0 global; hand blocks 1..15. thumb=1..3, index=4..6
        pidx=np.array([0,1,2,3,4,5,6],int)
        q=torch.tensor(np.r_[base[pidx].reshape(-1),trans0[i]],device=device,requires_grad=True)
        opt=torch.optim.Adam([q],lr=.025)
        uv=torch.tensor(obs['keypoints_2d_px'][i],device=device);score=torch.tensor(obs['keypoint_scores'][i],device=device).clamp(.3,1.);valid2=torch.tensor(obs['keypoint_valid'][i],device=device)
        depth=torch.tensor(obs['depth_surface_camera_m'][i],device=device);dv=torch.tensor(obs['depth_sample_valid'][i],device=device)&torch.tensor(obs['observation_confidence'][i],device=device).gt(.35)
        dv[9:]=False;depth_used[i,:len(dv)]=dv.detach().cpu().numpy()
        orig_std=torch.tensor(src['keypoints_camera_m'][i,hand],device=device)
        for _ in range(steps):
            opt.zero_grad(); allrv=base.clone();allrv[pidx]=q[:21].reshape(-1,3); mats=rodrigues(allrv.reshape(-1,3)).reshape(16,3,3)[None];
            o=model(global_orient=mats[:,0],hand_pose=mats[:,1:],betas=torch.tensor(bet[i],device=device)[None],return_verts=True)
            j=o.joints[0];v=o.vertices[0];j=j.clone();v=v.clone();j[:,0]*=-1;v[:,0]*=-1;j+=q[21:];v+=q[21:];pred=mps(j)
            pu=project(pred,K); good=valid2 & torch.isfinite(uv).all(1) & (score>.4)
            r2=(pu[good]-uv[good])/(18.0)*torch.sqrt(score[good,None]);rd=(pred[dv]-depth[dv])/.035
            # Surface observations are biased outward; only robustly constrain Z.
            rd=rd.clamp(-3,3)*.28
            prior=(q[:21]-torch.tensor(base[pidx].reshape(-1),device=device))/.38
            temporal=0 if prev is None else (q[21:]-torch.tensor(prev[21:],device=device))/.08
            loss=(r2.square().mean() if r2.numel() else q.sum()*0)+(rd.square().mean() if rd.numel() else q.sum()*0)+.16*prior.square().mean()+(.03*temporal.square().mean() if isinstance(temporal,torch.Tensor) else 0)
            loss.backward();torch.nn.utils.clip_grad_norm_([q],.5);opt.step()
        with torch.no_grad():
            allrv=base.clone();allrv[pidx]=q[:21].reshape(-1,3);mats=rodrigues(allrv.reshape(-1,3)).reshape(16,3,3)[None];o=model(global_orient=mats[:,0],hand_pose=mats[:,1:],betas=torch.tensor(bet[i],device=device)[None],return_verts=True);j=o.joints[0];v=o.vertices[0];j[:,0]*=-1;v[:,0]*=-1;j+=q[21:];v+=q[21:];pred=mps(j);out_mps[i]=pred.cpu().numpy();out_std[i]=j.cpu().numpy();out_v[i]=v.cpu().numpy();fitted[i]=True;prev=q.detach().cpu().numpy()
            pp=project(pred,K);good=valid2 & torch.isfinite(uv).all(1)&(score>.4);reproj_px[i]=torch.linalg.norm(pp[good]-uv[good],dim=1).mean().item() if good.any() else np.nan;depth_rmse[i]=torch.linalg.norm(pred[dv]-depth[dv],dim=1).mean().item() if dv.any() else np.nan;prior_rad[i]=torch.linalg.norm(q[:21]-torch.tensor(base[pidx].reshape(-1),device=device)).item();losses[i,0]=reproj_px[i];losses[i,1]=depth_rmse[i];losses[i,2]=prior_rad[i]
    meta={'method':'WiLoR MANO + articulated RGB-D optimization','episode':ep,'joint_order_mps21':'MPS21 [thumb tip,index tip,middle tip,ring tip,pinky tip,wrist,thumb MCP,thumb IP,index MCP,index PIP,index DIP,middle MCP,middle PIP,middle DIP,ring MCP,ring PIP,ring DIP,pinky MCP,pinky PIP,pinky DIP,palm center]','standard21_order':'wrist, thumb CMC/MCP/IP/tip, index MCP/PIP/DIP/tip, middle MCP/PIP/DIP/tip, ring MCP/PIP/DIP/tip, pinky MCP/PIP/DIP/tip','variables':'camera translation + MANO global orientation + thumb three local rotations + index three local rotations; other local rotations and betas fixed','depth_semantics':'conservative visible ZED surface observations; weighted 0.28 and robust clipped; not joint center truth','2d_source':'Sapiens2 keypoints with score > 0.4','actual_robot_commands_sent':False}
    dst=OUT/ep;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'hand_pose_multijoint_rgbd.npz',frame_index=src['frame_index'],timestamp_unix_ns=src['timestamp_unix_ns'],zed_image_timestamp_ns=src['zed_image_timestamp_ns'],camera_matrix=K,keypoints_fitted_camera_m=out_mps,keypoints_camera_m=out_mps,keypoints_standard21_camera_m=out_std,vertices_fitted_camera_m=out_v,vertices_camera_m=out_v,mano_faces=src['mano_faces'],valid=fitted,depth_observation_used=depth_used,reprojection_rmse_px=reproj_px,depth_rmse_m=depth_rmse,pose_prior_norm_rad=prior_rad,original_keypoints_camera_m=src['keypoints_camera_m'][:,hand],original_vertices_camera_m=src['vertices_camera_m'][:,hand],grasp_state=act['grasp_state'],metadata_json=np.asarray(json.dumps(meta)))
    report={**meta,'frames':n,'valid_frames':int(fitted.sum()),'median_reprojection_rmse_px':float(np.nanmedian(reproj_px)),'median_depth_rmse_m':float(np.nanmedian(depth_rmse)),'depth_observed_joints':int(depth_used.sum())}
    (dst/'processing_report.json').write_text(json.dumps(report,indent=2)+'\n');return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');ap.add_argument('--steps',type=int,default=36);a=ap.parse_args();
    import sys;sys.path.insert(0,str(ROOT/'preours/vendor/WiLoR'));reports=[]
    for e in NAMES:reports.append(fit_episode(e,torch.device(a.device),a.steps));print(json.dumps(reports[-1],indent=2),flush=True)
    (OUT/'multijoint_fit_report.json').write_text(json.dumps({'episodes':reports},indent=2)+'\n')
if __name__=='__main__':main()
